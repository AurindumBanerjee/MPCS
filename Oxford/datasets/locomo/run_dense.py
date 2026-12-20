"""
LoCoMo with dense embeddings (bge-small-en-v1.5) and hybrid retrieval, plus MPCS routing between the
lexical concept-graph fast path (no model call) and the hybrid slow path (pays for the query encoder).

Run (TogAI env):  C:/Users/aurin/anaconda3/envs/TogAI/python.exe Oxford/datasets/locomo/run_dense.py
Needs results/locomo_results.json (the tuned lexical parameters) from run_experiment.py.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SH = HERE.parents[1] / "shared"
sys.path.insert(0, str(SH))
import denselib as DL  # noqa: E402
import embed as E  # noqa: E402
import memlib as M  # noqa: E402

spec = importlib.util.spec_from_file_location("locomo_lex", HERE / "run_experiment.py")
LX = importlib.util.module_from_spec(spec)
spec.loader.exec_module(LX)

OUT = HERE / "results"
PROC = HERE / "processed"
PROC.mkdir(exist_ok=True)
K = 10


def cached_embeddings(data, tasks):
    f = PROC / "locomo_bge_small.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return list(z["vecs"]), list(z["qvecs"]), list(z["enc_ms"])
    vecs, qvecs, enc = [], [], []
    for ci, (ix, qs) in enumerate(tasks):
        t0 = time.time()
        vecs.append(E.embed(ix.c.texts, batch=64, max_len=128))
        qv, ms = [], []
        for q in qs:
            t1 = time.perf_counter()
            qv.append(E.embed([q["text"]], query=True)[0])
            ms.append((time.perf_counter() - t1) * 1e3)
        qvecs.append(np.array(qv)); enc.append(np.array(ms))
        print(f"conversation {ci}: {len(ix.c.texts)} turns, {len(qs)} queries, {time.time() - t0:.0f}s", flush=True)
    np.savez(f, vecs=np.array(vecs, dtype=object), qvecs=np.array(qvecs, dtype=object), enc_ms=np.array(enc, dtype=object))
    return vecs, qvecs, enc


def metrics(top, q, ids):
    return {"recall@5": M.recall_at_k(top, q["gold"], ids, 5), "recall@10": M.recall_at_k(top, q["gold"], ids, 10),
            "hit@10": M.hit_at_k(top, q["gold"], ids, 10), "mrr": M.mrr(top, q["gold"], ids)}


def summarize(rows):
    lat = np.array([r["ms"] for r in rows])
    out = {"n": len(rows), "latency_ms_median": float(np.median(lat)), "latency_ms_mean": float(lat.mean()),
           "latency_ms_p95": float(np.percentile(lat, 95)), "encoder_share": float(np.mean([r.get("slow", False) for r in rows]))}
    for k in ("recall@5", "recall@10", "mrr"):
        out[k] = M.boot_ci([r[k] for r in rows])
    return out


def main() -> None:
    t_all = time.time()
    data = json.load(open(LX.RAW, encoding="utf-8"))
    tasks = [LX.build_task(c) for c in data]
    lex = json.load(open(OUT / "locomo_results.json", encoding="utf-8"))
    params = M.Params(**lex["tuned_params"])
    tune_idx, test_idx = lex["info"]["tuning_conversations"], lex["info"]["test_conversations"]
    vecs, qvecs, enc = cached_embeddings(data, tasks)
    for ix, _ in tasks:
        ix.neighbours("x")

    def build(ci):
        ix, qs = tasks[ci]
        h, hs = DL.build_hnsw(vecs[ci])
        return ix, qs, DL.DenseMem(vecs[ci], None, ix.N, h), hs

    # ---- hybrid weight on the tuning conversations ----------------------------
    wgrid = [0.0, 0.3, 0.5, 0.7, 1.0]
    wscore = {w: [] for w in wgrid}
    for ci in tune_idx:
        ix, qs, dm, _ = build(ci)
        for qi, q in enumerate(qs):
            if not q["answerable"]:
                continue
            qt = M.tokens(q["text"])
            sl = ix.score_terms({t: 1.0 for t in set(qt)})
            sd = dm.mem_scores(qvecs[ci][qi])
            for w in wgrid:
                top = DL.topk(w * DL.z(sd) + (1 - w) * DL.z(sl), K)
                wscore[w].append(M.recall_at_k(top, q["gold"], ix.c.ids, K))
    wmean = {w: float(np.mean(v)) for w, v in wscore.items()}
    w_best = max(wmean, key=wmean.get)
    print("hybrid weight (tuning conversations)", wmean, "->", w_best, flush=True)

    def records(conv_list, answerable_only):
        out = []
        for ci in conv_list:
            ix, qs, dm, hs = build(ci)
            ret = M.Retriever(ix, params)
            for qi, q in enumerate(qs):
                if answerable_only and not q["answerable"]:
                    continue
                rec = DL.query_record(ret, dm, q["text"], qvecs[ci][qi], float(enc[ci][qi]), q["now"], q["qvad"], w_best, K)
                out.append((q, ix.c.ids, rec))
        return out

    tune_recs = records(tune_idx, True)
    test_recs = records(test_idx, False)
    test_ans = [t for t in test_recs if t[0]["answerable"]]
    print("records", len(tune_recs), len(test_recs), round(time.time() - t_all), "s", flush=True)

    def sys_rows(recs, name):
        return [{**metrics(r[name][0], q, ids), "ms": r[name][1], "slow": name in ("dense", "hybrid", "hnsw")} for q, ids, r in recs]

    # ---- tune the router on the tuning conversations --------------------------
    margins = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1e9]

    def routed_rows(recs, m, nov=0.35, cmin=10, cov=0.0):
        rows = []
        for q, ids, r in recs:
            top, ms, slow = DL.routed_result(r, m, nov, cmin, cov)
            rows.append({**metrics(top, q, ids), "ms": ms, "slow": slow})
        return rows

    hyb_tune = float(np.mean([x["recall@10"] for x in sys_rows(tune_recs, "hybrid")]))
    sweep_tune = []
    chosen = None
    for m in margins:
        rows = routed_rows(tune_recs, m)
        rec_ = float(np.mean([x["recall@10"] for x in rows]))
        share = float(np.mean([x["slow"] for x in rows]))
        sweep_tune.append((m, round(rec_, 4), round(share, 3)))
    for m, rec_, share in sorted(sweep_tune, key=lambda x: x[2]):
        if rec_ >= hyb_tune - 0.01:
            chosen = m
            break
    chosen = 1e9 if chosen is None else chosen
    print("router margin chosen on tuning set:", chosen, sweep_tune, flush=True)

    res = {"info": {**lex["info"], "model": E.MODEL, "hybrid_weight_tuning": wmean, "hybrid_weight": w_best,
                    "tune_hybrid_recall@10": hyb_tune, "router_margin": chosen, "router_sweep_tune": sweep_tune,
                    "median_query_encode_ms": float(np.median(np.concatenate([np.asarray(e) for e in enc])))},
           "systems": {}, "routing_ablation": {}, "pareto_test": [], "paired": {}, "abstention": {}}
    base_rows = {n: sys_rows(test_ans, n) for n in ("lex", "fast", "dense", "hybrid", "hnsw")}
    for n, rows in base_rows.items():
        res["systems"][n] = summarize(rows)
    mp = routed_rows(test_ans, chosen)
    res["systems"]["mpcs_routed"] = summarize(mp)
    share = res["systems"]["mpcs_routed"]["encoder_share"]
    rng = np.random.default_rng(0)
    rand_runs = []
    for s in range(20):
        sel = rng.random(len(test_ans)) < share
        rows = []
        for (q, ids, r), sl in zip(test_ans, sel):
            top, ms = (r["hybrid"][0], r["hybrid"][1] + r["fast"][1]) if sl else r["fast"]
            rows.append({**metrics(top, q, ids), "ms": ms, "slow": bool(sl)})
        rand_runs.append(rows)
    res["systems"]["random_routing_same_share"] = {
        **summarize(rand_runs[0]), "recall@10": M.boot_ci(np.mean([[x["recall@10"] for x in rr] for rr in rand_runs], axis=0)),
        "recall@5": M.boot_ci(np.mean([[x["recall@5"] for x in rr] for rr in rand_runs], axis=0)),
        "mrr": M.boot_ci(np.mean([[x["mrr"] for x in rr] for rr in rand_runs], axis=0)),
        "encoder_share": share, "note": "mean over 20 random draws"}
    orows = []
    for q, ids, r in test_ans:
        a, b = metrics(r["fast"][0], q, ids), metrics(r["hybrid"][0], q, ids)
        use_slow = b["recall@10"] > a["recall@10"]
        orows.append({**(b if use_slow else a), "ms": (r["hybrid"][1] + r["fast"][1]) if use_slow else r["fast"][1], "slow": use_slow})
    res["systems"]["oracle_routing"] = summarize(orows)
    # routing-signal ablations, each with its own threshold picked on the tuning set to the same rule
    def pick(kind):
        best = None
        grid = {"margin": [(m, 9, 0, 0.0) for m in margins], "novelty": [(-1, n, 0, 0.0) for n in (0.0, 0.1, 0.2, 0.35, 0.5)],
                "coverage": [(-1, 9, 0, c) for c in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)],
                "candidates": [(-1, 9, c, 0.0) for c in (1, 5, 10, 20, 40, 80)]}[kind]
        cand = []
        for m, n, c, cv in grid:
            rows = routed_rows(tune_recs, m, n, c, cv)
            cand.append(((m, n, c, cv), float(np.mean([x["recall@10"] for x in rows])), float(np.mean([x["slow"] for x in rows]))))
        for cfg, rc, sh in sorted(cand, key=lambda x: x[2]):
            if rc >= hyb_tune - 0.01:
                return cfg
        return grid[-1]
    for kind in ("margin", "novelty", "coverage", "candidates"):
        cfg = pick(kind)
        rows = routed_rows(test_ans, cfg[0], cfg[1], cfg[2], cfg[3])
        res["routing_ablation"][f"signal_{kind}_only"] = {"cfg": cfg, **summarize(rows)}
    # Pareto sweep on test, router vs random at matched share
    for m in margins:
        rows = routed_rows(test_ans, m)
        sh = float(np.mean([x["slow"] for x in rows]))
        rr = []
        for s in range(10):
            sel = np.random.default_rng(100 + s).random(len(test_ans)) < sh
            rr.append(np.mean([metrics((r["hybrid"][0] if sl else r["fast"][0]), q, ids)["recall@10"] for (q, ids, r), sl in zip(test_ans, sel)]))
        res["pareto_test"].append({"margin": m, "slow_share": sh, "recall@10": float(np.mean([x["recall@10"] for x in rows])),
                                   "mean_ms": float(np.mean([x["ms"] for x in rows])), "random_same_share_recall@10": float(np.mean(rr))})
    # hybrid weight on the test side, as an ablation of fusion
    for w in wgrid:
        rows = []
        for ci in test_idx:
            ix, qs, dm, _ = build(ci)
            for qi, q in enumerate(qs):
                if not q["answerable"]:
                    continue
                qt = M.tokens(q["text"])
                fused = w * DL.z(dm.mem_scores(qvecs[ci][qi])) + (1 - w) * DL.z(ix.score_terms({t: 1.0 for t in set(qt)}))
                rows.append(M.recall_at_k(DL.topk(fused, K), q["gold"], ix.c.ids, K))
        res.setdefault("hybrid_weight_test", {})[str(w)] = M.boot_ci(rows)
    # paired tests (recall@10)
    r10 = lambda rows: [x["recall@10"] for x in rows]  # noqa: E731
    res["paired"] = {"hybrid_minus_lex": M.paired_boot(r10(base_rows["hybrid"]), r10(base_rows["lex"])),
                     "dense_minus_lex": M.paired_boot(r10(base_rows["dense"]), r10(base_rows["lex"])),
                     "mpcs_routed_minus_hybrid": M.paired_boot(r10(mp), r10(base_rows["hybrid"])),
                     "mpcs_routed_minus_fast": M.paired_boot(r10(mp), r10(base_rows["fast"])),
                     "hnsw_minus_dense": M.paired_boot(r10(base_rows["hnsw"]), r10(base_rows["dense"]))}
    # hold back: separate evidence-backed from adversarial (wrong speaker) questions
    sig = {"lexical_coverage": lambda r: r["feat"]["coverage"], "lexical_top_score": lambda r: r["feat"]["lex_top_score"],
           "dense_top_cosine": lambda r: r["feat"]["dense_top"], "hybrid_top_score": lambda r: r["feat"]["hybrid_top"]}
    for name, fn in sig.items():
        pos = np.array([fn(r) for q, ids, r in test_recs if q["answerable"]])
        neg = np.array([fn(r) for q, ids, r in test_recs if not q["answerable"]])
        res["abstention"][name] = {"auroc": M.auroc(pos, neg), "n_pos": len(pos), "n_neg": len(neg)}
    r10_of = lambda it, name: M.recall_at_k(it[2][name][0], it[0]["gold"], it[1], 10)  # noqa: E731
    res["learned_router"] = DL.learned_router(tune_recs, test_ans, r10_of)
    lr = res["learned_router"]
    print("learned router AUROC", round(lr["auroc_test_learned"], 3), "single", {k: round(v, 3) for k, v in lr["auroc_test_single_feature"].items()}, "chosen", lr.get("chosen_test"))
    res["runtime_s"] = round(time.time() - t_all, 1)
    json.dump(res, open(OUT / "locomo_dense_results.json", "w", encoding="utf-8"), indent=1)
    for n, s in res["systems"].items():
        print(f"{n:28s} R@10 {s['recall@10'][0]:.3f}  median {s['latency_ms_median']:.2f} ms  mean {s['latency_ms_mean']:.2f}  encoder {100 * s['encoder_share']:.0f}%")
    print("abstention", {k: round(v["auroc"], 3) for k, v in res["abstention"].items()})


if __name__ == "__main__":
    main()
