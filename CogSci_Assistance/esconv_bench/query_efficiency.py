"""
Query-efficiency benchmark for the support tool's memory (single thread, pure NumPy/Python).

A. Memory maintenance. Memories form a sparse kNN similarity graph; the memory tree is its
   minimum spanning tree (edge weight = 1 - similarity, where similarity blends context
   cosine and VAD closeness, as in the support engine). We compare
     * dynamic: batched insertions (offline consolidation) and deletions (forgetting of the
       oldest memories), updating the tree from the old tree, and
     * recompute: a fresh Kruskal over the whole graph after every batch.
   The two must give the same total tree weight; we check that.
   This is OUR implementation inspired by Dwivedi & Banerjee (HPEC 2024; ContraMST, FGCS 2025),
   not their code: sequential Python, no tree contraction, no GPU or parallelism, so speed-ups
   here say nothing about theirs.
B. Retrieval of K similar memories for a query, against exact flat scan:
     * flat       exact top-K over all memories (reference),
     * kg_index   KG-style inverted index: scan only memories sharing the query's
                  (emotion, problem) node pair (fall back to emotion, then all),
     * tree       enter the memory tree at the best of a few landmarks of the query's bucket,
                  then borrow the K nearest tree neighbours (breadth first).
   Measured: latency, recall of flat's top-K, error in borrowed valence/arousal (mean of the
   retrieved memories against flat's), and top-1 of a similarity-weighted strategy vote.
C. Scaling with memory size N (first N of a seeded shuffle of the train memories), including
   the full support engine (KG + routing + memory), whose fast path never scans memory.

Queries are held-out TEST examples. Run:  python CogSci_Assistance/esconv_bench/query_efficiency.py
"""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import sys
import time
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import support_engine as S  # noqa: E402
import build_support_kg as K  # noqa: E402

SEED = 0
KNN = 10          # graph degree
TOPK = 25         # memories retrieved per query
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#666666"
INK, GRID = "#191919", "#e4e4e4"


# ------------------------------------------------------------------ similarity and kNN graph
class Mem:
    def __init__(self, eng: S.SupportEngine, ids: np.ndarray):
        self.ids = ids
        self.ctx, self.vad, self.lab = eng.mem_ctx[ids], eng.mem_vad[ids], eng.mem_label[ids]
        ex = [eng.train[i] for i in ids]
        self.emo = np.array([e["emotion"] for e in ex]); self.prob = np.array([e["problem"] for e in ex])
        self.vw, self.sig = eng.p.mem_vad_weight, eng.p.mem_vad_sigma
        self.n = len(ids)

    def sims(self, qc, qv, sel=None):
        ctx, vad = (self.ctx, self.vad) if sel is None else (self.ctx[sel], self.vad[sel])
        d2 = ((vad - qv) ** 2).sum(1)
        return (1 - self.vw) * (ctx @ qc) + self.vw * np.exp(-d2 / (2 * self.sig ** 2))


def knn_edges(m: Mem, rows: np.ndarray, pool: np.ndarray, k: int = KNN, chunk: int = 256):
    us, vs, ws = [], [], []
    for s in range(0, len(rows), chunk):
        r = rows[s:s + chunk]
        cos = m.ctx[r] @ m.ctx[pool].T
        d2 = ((m.vad[r][:, None, :] - m.vad[pool][None, :, :]) ** 2).sum(2)
        sim = (1 - m.vw) * cos + m.vw * np.exp(-d2 / (2 * m.sig ** 2))
        sim[r[:, None] == pool[None, :]] = -9.0
        kk = min(k, len(pool) - 1)
        ix = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
        us.append(np.repeat(r, kk)); vs.append(pool[ix].ravel()); ws.append(1.0 - np.take_along_axis(sim, ix, 1).ravel())
    return dedup(np.concatenate(us), np.concatenate(vs), np.maximum(np.concatenate(ws), 0.0))


def dedup(u, v, w, cap: int = 1 << 20):
    a, b = np.minimum(u, v), np.maximum(u, v)
    _, ix = np.unique(a.astype(np.int64) * cap + b, return_index=True)
    return a[ix], b[ix], w[ix]


def find(parent: list, x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def kruskal(eu, ev, ew, parent: list) -> np.ndarray:
    order = np.argsort(ew, kind="stable")
    u, v = eu.tolist(), ev.tolist()
    keep = []
    for i in order.tolist():
        a, b = find(parent, u[i]), find(parent, v[i])
        if a != b:
            parent[a] = b
            keep.append(i)
    return np.array(keep, dtype=np.int64)


class MemoryTree:
    """Minimum spanning forest of the memory kNN graph, with batched insert/delete."""

    def __init__(self, m: Mem, cap: int):
        self.m, self.cap = m, cap
        self.active = np.zeros(cap, bool)
        self.g = (np.empty(0, int), np.empty(0, int), np.empty(0))     # graph edges
        self.t = (np.empty(0, int), np.empty(0, int), np.empty(0))     # tree edges

    def copy(self):
        o = MemoryTree(self.m, self.cap)
        o.active = self.active.copy(); o.g = tuple(x.copy() for x in self.g); o.t = tuple(x.copy() for x in self.t)
        return o

    def total(self):
        return float(self.t[2].sum()), len(self.t[2])

    def insert(self, new: np.ndarray) -> dict:
        t0 = time.perf_counter()
        pool = np.concatenate([np.where(self.active)[0], new])
        eu, ev, ew = knn_edges(self.m, new, pool)
        t1 = time.perf_counter()
        self.active[new] = True
        self.g = dedup(np.concatenate([self.g[0], eu]), np.concatenate([self.g[1], ev]), np.concatenate([self.g[2], ew]))
        cu, cv, cw = (np.concatenate([self.t[i], x]) for i, x in enumerate((eu, ev, ew)))
        keep = kruskal(cu, cv, cw, list(range(self.cap)))
        self.t = (cu[keep], cv[keep], cw[keep])
        t2 = time.perf_counter()
        return {"edge_gen_s": t1 - t0, "tree_update_s": t2 - t1}

    def delete(self, gone: np.ndarray) -> dict:
        t0 = time.perf_counter()
        self.active[gone] = False
        ok = self.active[self.g[0]] & self.active[self.g[1]]
        self.g = tuple(x[ok] for x in self.g)
        okt = self.active[self.t[0]] & self.active[self.t[1]]
        fu, fv, fw = (x[okt] for x in self.t)            # surviving tree edges stay in the new tree
        parent = list(range(self.cap))
        for a, b in zip(fu.tolist(), fv.tolist()):
            ra, rb = find(parent, a), find(parent, b)
            if ra != rb:
                parent[ra] = rb
        lab = np.array([find(parent, i) for i in range(self.cap)])
        cross = lab[self.g[0]] != lab[self.g[1]]           # only edges that can reconnect pieces
        cu, cv, cw = (x[cross] for x in self.g)
        keep = kruskal(cu, cv, cw, parent)
        self.t = (np.concatenate([fu, cu[keep]]), np.concatenate([fv, cv[keep]]), np.concatenate([fw, cw[keep]]))
        return {"tree_update_s": time.perf_counter() - t0}

    def recompute(self) -> tuple[dict, tuple]:
        t0 = time.perf_counter()
        keep = kruskal(*self.g, list(range(self.cap)))
        tree = (self.g[0][keep], self.g[1][keep], self.g[2][keep])
        return {"tree_update_s": time.perf_counter() - t0}, tree

    def adjacency(self) -> list[list[int]]:
        adj = [[] for _ in range(self.cap)]
        for a, b in zip(self.t[0].tolist(), self.t[1].tolist()):
            adj[a].append(b); adj[b].append(a)
        return adj


# ------------------------------------------------------------------ A. maintenance
def bench_maintenance(m: Mem, perm: np.ndarray) -> dict:
    n0 = 8000
    base_ids = perm[:n0]
    base = MemoryTree(m, m.n)
    t0 = time.perf_counter()
    base.insert(base_ids)
    build_s = time.perf_counter() - t0
    out = {"initial_memories": n0, "initial_build_s": build_s, "graph_edges": int(len(base.g[2])), "tree_edges": base.total()[1], "runs": []}
    rest = perm[n0:]
    for B in (50, 200, 500):
        dyn = base.copy(); ref = base.copy()
        rows = {"insert": [], "delete": []}
        for b in range(4):
            new = rest[b * B:(b + 1) * B]
            d = dyn.insert(new)
            ref.active[new] = True; ref.g = dyn.g        # identical graph for the reference
            rt, tree = ref.recompute()
            same = abs(float(tree[2].sum()) - dyn.total()[0]) < 1e-6 and len(tree[2]) == dyn.total()[1]
            rows["insert"].append({"batch": B, "dynamic_tree_s": d["tree_update_s"], "recompute_tree_s": rt["tree_update_s"], "edge_gen_s": d["edge_gen_s"], "equal_weight": bool(same)})
            ref.t = tree
        for b in range(2):
            gone = perm[b * 400:(b + 1) * 400]          # forget the oldest memories (first inserted)
            gone = gone[dyn.active[gone]]
            d = dyn.delete(gone)
            ref.active[gone] = False
            ok = ref.active[ref.g[0]] & ref.active[ref.g[1]]
            ref.g = tuple(x[ok] for x in ref.g)
            rt, tree = ref.recompute()
            same = abs(float(tree[2].sum()) - dyn.total()[0]) < 1e-6 and len(tree[2]) == dyn.total()[1]
            rows["delete"].append({"batch": int(len(gone)), "dynamic_tree_s": d["tree_update_s"], "recompute_tree_s": rt["tree_update_s"], "equal_weight": bool(same)})
            ref.t = tree
        out["runs"].append({"insert_batch_size": B, **rows})
    return out


# ------------------------------------------------------------------ B/C. retrieval
class Retriever:
    def __init__(self, m: Mem, tree: MemoryTree, landmarks_per_bucket: int = 8):
        self.m = m
        self.adj = tree.adjacency()
        self.buckets: dict = {}
        self.emo: dict = {}
        for i in range(m.n):
            self.buckets.setdefault((m.emo[i], m.prob[i]), []).append(i)
            self.emo.setdefault(m.emo[i], []).append(i)
        self.buckets = {k: np.array(v) for k, v in self.buckets.items()}
        self.emo = {k: np.array(v) for k, v in self.emo.items()}
        rng = np.random.default_rng(SEED)
        pick = lambda a: rng.choice(a, size=min(landmarks_per_bucket, len(a)), replace=False)
        self.lm = {k: pick(v) for k, v in self.buckets.items()}
        self.lm_emo = {k: pick(v) for k, v in self.emo.items()}
        self.all_ids = np.arange(m.n)

    def flat(self, qc, qv, e):
        s = self.m.sims(qc, qv)
        ix = np.argpartition(-s, TOPK - 1)[:TOPK]
        return ix, s[ix]

    def kg_index(self, qc, qv, e):
        cand = self.buckets.get((e["emotion"], e["problem"]))
        if cand is None or len(cand) < TOPK:
            cand = self.emo.get(e["emotion"])
        if cand is None or len(cand) < TOPK:
            cand = self.all_ids
        s = self.m.sims(qc, qv, cand)
        ix = np.argpartition(-s, TOPK - 1)[:TOPK]
        return cand[ix], s[ix]

    def tree(self, qc, qv, e):
        lm = self.lm.get((e["emotion"], e["problem"]))
        if lm is None:
            lm = self.lm_emo.get(e["emotion"])
        if lm is None:
            lm = self.all_ids[:8]
        entry = lm[int(np.argmax(self.m.sims(qc, qv, lm)))]
        seen, order, dq = {int(entry)}, [int(entry)], deque([int(entry)])
        while dq and len(order) < TOPK:
            for nb in self.adj[dq.popleft()]:
                if nb not in seen:
                    seen.add(nb); order.append(nb); dq.append(nb)
                    if len(order) >= TOPK:
                        break
        ix = np.array(order)
        return ix, self.m.sims(qc, qv, ix)


def evaluate_retrieval(ret: Retriever, eng: S.SupportEngine, queries: list[dict], qvec: list, methods=("flat", "kg_index", "tree")) -> dict:
    res = {k: {"lat": [], "recall": [], "dv": [], "da": [], "hit": []} for k in methods}
    flat_sets, flat_vad = [], []
    for (qc, qv), e in zip(qvec, queries):
        ix, _ = ret.flat(qc, qv, e)
        flat_sets.append(set(ix.tolist())); flat_vad.append(ret.m.vad[ix][:, :2].mean(0))
    for name in methods:
        fn = getattr(ret, name)
        for j, ((qc, qv), e) in enumerate(zip(qvec, queries)):
            t0 = time.perf_counter_ns()
            ix, s = fn(qc, qv, e)
            votes = np.bincount(ret.m.lab[ix], weights=np.maximum(s, 0) + 1e-9, minlength=8)
            top = int(votes.argmax())
            dt = (time.perf_counter_ns() - t0) / 1e6
            r = res[name]
            r["lat"].append(dt); r["recall"].append(len(flat_sets[j] & set(np.asarray(ix).tolist())) / TOPK)
            bv = ret.m.vad[np.asarray(ix)][:, :2].mean(0)
            r["dv"].append(abs(bv[0] - flat_vad[j][0])); r["da"].append(abs(bv[1] - flat_vad[j][1]))
            r["hit"].append(int(top == C.STRATEGIES.index(e["strategy"])))
    return {k: {"median_ms": float(np.median(v["lat"])), "p95_ms": float(np.percentile(v["lat"], 95)), "mean_ms": float(np.mean(v["lat"])),
                "recall_at_k": float(np.mean(v["recall"])), "abs_err_valence": float(np.mean(v["dv"])), "abs_err_arousal": float(np.mean(v["da"])),
                "vote_top1": float(np.mean(v["hit"])), "n_queries": len(v["lat"])} for k, v in res.items()}


def main() -> None:
    t_start = time.time()
    r0 = json.loads((C.REPORTS / "esconv_results.json").read_text(encoding="utf-8"))
    params = S.Params(**r0["tuned"]["params"]); ob = r0["tuned"]["outcome_blend"]
    eng = S.load_engine(params, outcome_blend=ob)
    full = Mem(eng, np.arange(len(eng.train)))
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(full.n)
    test = C.load_bench("test")
    qs = [test[i] for i in np.random.default_rng(SEED).permutation(len(test))[:1000]]

    def qvecs(engine, queries):
        out = []
        for e in queries:
            qc = engine._ctx_vec(e).astype(np.float32); n = np.linalg.norm(qc)
            out.append((qc / n if n > 0 else qc, np.array([e["vad"]["valence"], e["vad"]["arousal"], e["vad"]["dominance"]], np.float32)))
        return out

    results = {"seed": SEED, "knn_degree": KNN, "top_k": TOPK, "threads": 1, "memory_size": full.n}
    print("A. maintenance ...", flush=True)
    results["maintenance"] = bench_maintenance(full, perm)

    print("B. retrieval at full size ...", flush=True)
    tree_full = MemoryTree(full, full.n); t0 = time.perf_counter(); tree_full.insert(np.arange(full.n)); build_full = time.perf_counter() - t0
    ret = Retriever(full, tree_full)
    results["retrieval_full_memory"] = {"tree_build_s": build_full, **evaluate_retrieval(ret, eng, qs, qvecs(eng, qs))}

    print("C. scaling ...", flush=True)
    stats = json.loads((C.KG_DIR / "support_kg_stats.json").read_text(encoding="utf-8"))
    qs5 = qs[:500]
    scal = []
    for N in (1000, 2000, 4000, 8000, full.n):
        ids = np.sort(perm[:N]) if N < full.n else np.arange(full.n)
        sub_train = [eng.train[i] for i in ids]
        graph, info = K.build(sub_train, {**stats["params"], "outcome_blend": ob, "min_df": 10 if N >= 4000 else max(3, N // 400)})
        e2 = S.SupportEngine(sub_train, graph, info["concept_vocab"], params)
        m = Mem(e2, np.arange(N))
        tr = MemoryTree(m, N); t0 = time.perf_counter(); tr.insert(np.arange(N)); bs = time.perf_counter() - t0
        rt = Retriever(m, tr)
        qv = qvecs(e2, qs5)
        row = {"N": int(N), "tree_build_s": bs, **evaluate_retrieval(rt, e2, qs5, qv)}
        lat = {"reflex": [], "deliberative": [], "all": []}; hit = 0
        for e in qs5:
            r = e2.predict(e, with_trace=False)
            lat[r["path"]].append(r["latency_ms"]); lat["all"].append(r["latency_ms"]); hit += r["ranking"][0][0] == e["strategy"]
        row["engine"] = {k: ({"n": len(v), "median_ms": float(np.median(v)), "mean_ms": float(np.mean(v))} if v else None) for k, v in lat.items()}
        row["engine"]["top1"] = hit / len(qs5)
        scal.append(row); print("  N", N, flush=True)
    results["scaling"] = scal
    results["runtime_seconds"] = round(time.time() - t_start, 1)
    out = C.REPORTS / "esconv_efficiency.json"
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    figures(results); write_md(results)
    print(json.dumps({"maintenance": results["maintenance"]["runs"], "full": results["retrieval_full_memory"]}, indent=1)[:3500])


def figures(res: dict) -> None:
    fig_dir = C.REPORTS / "figures"; fig_dir.mkdir(exist_ok=True)
    def style(ax):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=GREY, labelsize=9); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    # 1. tree maintenance per batch
    runs = res["maintenance"]["runs"]
    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=150)
    x = np.arange(len(runs)); w = 0.36
    dyn = [1000 * np.mean([r["dynamic_tree_s"] for r in run["insert"]]) for run in runs]
    rec = [1000 * np.mean([r["recompute_tree_s"] for r in run["insert"]]) for run in runs]
    ax.bar(x - w / 2, dyn, w * 0.92, color=BLUE, label="Incremental update"); ax.bar(x + w / 2, rec, w * 0.92, color=ORANGE, label="Full recompute")
    for i, (d, r) in enumerate(zip(dyn, rec)):
        ax.text(i - w / 2, d + 4, f"{d:.0f}", ha="center", fontsize=8, color=INK); ax.text(i + w / 2, r + 4, f"{r:.0f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['insert_batch_size']} memories\nper batch" for r in runs])
    ax.set_ylabel("Tree update time per batch (ms)", color=INK); style(ax); ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"Memory-tree update after an insertion batch ({res['maintenance']['initial_memories']} memories before)", fontsize=10, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(fig_dir / "esconv_tree_update.png"); plt.close(fig)
    # 2. query latency against memory size
    sc = res["scaling"]; N = [r["N"] for r in sc]
    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=150)
    for key, name, col, ls in (("flat", "Flat scan (exact)", ORANGE, "-"), ("kg_index", "KG-indexed scan", AQUA, "-"), ("tree", "Tree borrowing", GREY, "-")):
        ax.plot(N, [r[key]["median_ms"] for r in sc], color=col, ls=ls, marker="o", lw=1.8, ms=4, label=name)
    ax.plot(N, [r["engine"]["all"]["median_ms"] for r in sc], color=BLUE, marker="o", lw=2.0, ms=4, label="Support engine, all turns (KG + routing + memory)")
    ax.plot(N, [r["engine"]["reflex"]["median_ms"] for r in sc if r["engine"]["reflex"]], color=BLUE, ls="--", marker="o", lw=1.4, ms=3, label="Support engine, fast path only")
    ax.set_xlabel("Memories stored", color=INK); ax.set_ylabel("Median time per query (ms)", color=INK); style(ax); ax.legend(frameon=False, fontsize=7.5)
    ax.set_title("Query time against memory size (single thread)", fontsize=10, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(fig_dir / "esconv_query_latency.png"); plt.close(fig)


def write_md(res: dict) -> None:
    mt = res["maintenance"]; f = res["retrieval_full_memory"]
    L = ["# Query efficiency of the support tool's memory\n",
         "From `CogSci_Assistance/esconv_bench/query_efficiency.py` and `esconv_efficiency.json`. Single thread, NumPy and plain Python, one laptop, so timings are indicative. "
         f"Memories are the {res['memory_size']} ESConv train examples; queries are held-out test turns; K = {res['top_k']} retrieved memories, kNN graph degree {res['knn_degree']}.\n",
         "The memory tree is our implementation inspired by Dwivedi & Banerjee (HPEC 2024; ContraMST, FGCS 2025). It is not their code and has no tree contraction, GPU or parallelism, so nothing here says how their method performs.\n",
         "## A. Keeping the memory tree up to date\n",
         f"Start: {mt['initial_memories']} memories, {mt['graph_edges']} graph edges, built once in {mt['initial_build_s']:.2f} s. Each row averages 4 insertion batches (the new memories' kNN edges are generated separately, identically for both methods) "
         "or 2 deletion batches (forgetting the 400 oldest memories). 'Same tree weight' checks that the incremental tree has exactly the total weight and edge count of a fresh recompute.\n",
         "| Operation | Batch | Incremental (ms) | Full recompute (ms) | Speed-up (tree update only) | Edge generation (ms, both) | Speed-up including edge generation | Same tree weight |", "|---|---|---|---|---|---|---|---|"]
    for run in mt["runs"]:
        B = run["insert_batch_size"]; ins = run["insert"]
        d, r = np.mean([x["dynamic_tree_s"] for x in ins]) * 1e3, np.mean([x["recompute_tree_s"] for x in ins]) * 1e3
        eg = np.mean([x['edge_gen_s'] for x in ins]) * 1e3
        L.append(f"| insert | {B} | {d:.1f} | {r:.1f} | {r / d:.1f}x | {eg:.1f} | {(r + eg) / (d + eg):.1f}x | {all(x['equal_weight'] for x in ins)} |")
    dl = mt["runs"][0]["delete"]
    d, r = np.mean([x["dynamic_tree_s"] for x in dl]) * 1e3, np.mean([x["recompute_tree_s"] for x in dl]) * 1e3
    L.append(f"| delete (forget oldest) | {dl[0]['batch']} | {d:.1f} | {r:.1f} | {r / d:.1f}x | n/a | {r / d:.1f}x | {all(x['equal_weight'] for x in dl)} |")
    L += ["\n## B. Retrieving similar memories at full size\n", f"Tree build for {res['memory_size']} memories: {f['tree_build_s']:.2f} s (one-off). {f['flat']['n_queries']} queries.\n",
          "| Method | Median (ms) | p95 (ms) | Recall of flat top-K | Abs. error, borrowed valence | Abs. error, borrowed arousal | Vote top-1 (%) |", "|---|---|---|---|---|---|---|"]
    for k, lab in (("flat", "Flat scan (exact)"), ("kg_index", "KG-indexed scan"), ("tree", "Tree borrowing")):
        v = f[k]
        L.append(f"| {lab} | {v['median_ms']:.3f} | {v['p95_ms']:.3f} | {v['recall_at_k']:.3f} | {v['abs_err_valence']:.4f} | {v['abs_err_arousal']:.4f} | {100 * v['vote_top1']:.1f} |")
    L += ["\nThe vote is a similarity-weighted strategy vote over the retrieved memories only (no KG), scored against the human strategy. Errors compare the mean valence and arousal of the retrieved memories with those of the exact top-K.\n",
          "## C. Scaling with the number of memories\n",
          "| Memories | Flat (ms) | KG-indexed (ms) | Tree (ms) | Tree build (s) | Engine, all turns (ms) | Engine, fast path (ms) | Engine, slow path (ms) | Fast-path share | Engine top-1 (%) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["scaling"]:
        e = r["engine"]; share = e["reflex"]["n"] / e["all"]["n"] if e["reflex"] else 0.0
        L.append(f"| {r['N']} | {r['flat']['median_ms']:.3f} | {r['kg_index']['median_ms']:.3f} | {r['tree']['median_ms']:.3f} | {r['tree_build_s']:.2f} | {e['all']['median_ms']:.2f} | "
                 f"{(e['reflex'] or {}).get('median_ms', float('nan')):.2f} | {(e['deliberative'] or {}).get('median_ms', float('nan')):.2f} | {100 * share:.0f}% | {100 * e['top1']:.1f} |")
    L += ["\nMedians over 500 test queries per size. 'Engine' is the full support engine (KG seeds, spreading activation, routing, and the memory scan only on the slow path); its KG is rebuilt from the same subset of memories. "
          "Flat, KG-indexed and tree timings exclude building the query vector, which is identical for all three.\n",
          "## Caveats\n", "- Timings are from one laptop, single thread, Python loops for the tree; absolute numbers will differ elsewhere and say nothing about GPU or parallel implementations.\n"
          "- Memory sizes stop at the ESConv train set (12,374). Larger sizes would need more real data, so no extrapolation is claimed.\n"
          "- The KG-indexed and tree methods are approximations of the flat scan; recall and borrowed-affect error say how much they lose.\n"]
    (C.REPORTS / "QUERY_EFFICIENCY.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
