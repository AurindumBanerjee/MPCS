"""
LongMemEval subset with dense (bge-small) and hybrid retrieval and MPCS routing.

A. Per-question haystacks (memories = sessions; a session's dense score is its best chunk).
B. Scaling: one pooled memory of up to all 7,930 embedded sessions.
C. Timing only: exact scan vs HNSW on up to 1,000,000 chunk vectors made by replicating the real ones with
   small noise. No recall is claimed for C.

Run order (TogAI env): embed_subset.py, embed_queries.py, then this script (it does not load torch).
Every system sees the same truncated session text (at most 6 chunks, about 1,000 words).
"""

from __future__ import annotations

import gc
import glob
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "shared"))
sys.path.insert(0, str(HERE))
import denselib as DL  # noqa: E402
import memlib as M  # noqa: E402
import embed as E  # noqa: E402  (only chunk_text and MODEL are used; torch is not imported)
from embed_subset import MAX_CHUNKS, session_chunks  # noqa: E402

OUT = HERE / "results"
PROC = HERE / "processed"
THREADS = 4


def day(s: str) -> float:
    return float(datetime(int(s[:4]), int(s[5:7]), int(s[8:10])).toordinal())


def main() -> None:
    import faiss
    faiss.omp_set_num_threads(THREADS)
    t_all = time.time()
    data = json.load(open(HERE / "raw" / "longmemeval_s_cleaned.json", encoding="utf-8"))
    sel = json.load(open(PROC / "subset_selection.json"))
    lex = json.load(open(OUT / "longmemeval_results.json", encoding="utf-8"))
    params = M.Params(**lex["tuned_params"])

    vec: dict[str, np.ndarray] = {}
    for f in sorted(glob.glob(str(PROC / "lme_shard_*.npz"))):
        z = np.load(f)
        start = 0
        V = z["vecs"]
        for sid, c in zip(z["ids"], z["counts"]):
            vec[str(sid)] = V[start:start + c]
            start += c
    Q = np.load(PROC / "lme_queries.npz")
    qvec = {int(i): (Q["vecs"][k], float(Q["enc_ms"][k])) for k, i in enumerate(Q["idx"])}

    toks: dict[str, list[str]] = {}
    times: dict[str, float] = {}
    for i in qvec:
        q = data[i]
        for sid, s, d in zip(q["haystack_session_ids"], q["haystack_sessions"], q["haystack_dates"]):
            if sid not in toks:
                toks[sid] = M.tokens(" ".join(session_chunks(s)))
                times[sid] = day(d)

    def query_of(i):
        q = data[i]
        qt = M.tokens(q["question"])
        return {"text": q["question"], "gold": set(q["answer_session_ids"]), "now": day(q["question_date"]),
                "qvad": M.text_vad(qt)[:3], "cat": q["question_type"], "answerable": not q["question_id"].endswith("_abs")}

    def build(sids, with_hnsw=True):
        sids = [s for s in sids if s in vec and len(vec[s])]
        corpus = M.Corpus(sids, [""] * len(sids), np.array([times[s] for s in sids], dtype=np.float32),
                          [toks[s] for s in sids]).with_vad()
        ix = M.Index(corpus)
        ix.neighbours("x")
        V = np.concatenate([vec[s] for s in sids])
        starts = np.concatenate([[0], np.cumsum([len(vec[s]) for s in sids])[:-1]]).astype(np.int64)
        h, hs = DL.build_hnsw(V) if with_hnsw else (None, 0.0)
        return ix, DL.DenseMem(V, starts, len(sids), h), hs

    # ---- A. per-question haystacks ---------------------------------------------
    built = {i: build(data[i]["haystack_session_ids"]) for i in qvec}
    print("built", len(built), "haystacks in", round(time.time() - t_all), "s", flush=True)

    wgrid = [0.0, 0.3, 0.5, 0.7, 1.0]

    def fused_recall(i, w):
        ix, dm, _ = built[i]
        q = query_of(i)
        sl = ix.score_terms({t: 1.0 for t in set(M.tokens(q["text"]))})
        top = DL.topk(w * DL.z(dm.mem_scores(qvec[i][0])) + (1 - w) * DL.z(sl), 10)
        return M.recall_at_k(top, q["gold"], ix.c.ids, 10)

    wmean = {w: float(np.mean([fused_recall(i, w) for i in sel["tune_answerable"]])) for w in wgrid}
    w_best = max(wmean, key=wmean.get)
    print("hybrid weight", wmean, "->", w_best, flush=True)

    def items(idx):
        out = []
        for i in idx:
            ix, dm, _ = built[i]
            q = query_of(i)
            qv, ms = qvec[i]
            out.append((q, ix.c.ids, DL.query_record(M.Retriever(ix, params), dm, q["text"], qv, ms, q["now"], q["qvad"], w_best)))
        return out

    tune, test, neg = items(sel["tune_answerable"]), items(sel["test_answerable"]), items(sel["test_abstention"])
    res = {"info": {"model": E.MODEL, "tune": len(tune), "test": len(test), "test_abstention": len(neg),
                    "sessions_embedded": len(vec), "chunks": int(sum(len(v) for v in vec.values())),
                    "max_chunks_per_session": MAX_CHUNKS, "hybrid_weight_tuning": wmean, "hybrid_weight": w_best,
                    "median_query_encode_ms": float(np.median(Q["enc_ms"])), "threads_scan": THREADS}}
    res.update(DL.evaluate_routing(tune, test))
    res["hybrid_weight_test"] = {str(w): M.boot_ci([fused_recall(i, w) for i in sel["test_answerable"]]) for w in wgrid}
    res["abstention"] = DL.abstention(test, neg)
    types = sorted({q["cat"] for q, _, _ in test})
    res["by_type"] = {n: {t: {"n": sum(q["cat"] == t for q, _, _ in test),
                              "recall@10": float(np.mean([M.recall_at_k(r[n][0], q["gold"], ids, 10) for q, ids, r in test if q["cat"] == t]))}
                          for t in types} for n in ("lex", "dense", "hybrid")}
    for n, s in res["systems"].items():
        print(f"{n:28s} R@10 {s['recall@10'][0]:.3f}  median {s['latency_ms_median']:.2f} ms  encoder {100 * s['encoder_share']:.0f}%", flush=True)
    del built
    gc.collect()

    # ---- B. scaling over one pooled memory --------------------------------------
    gold = sorted({g for k in ("tune_answerable", "test_answerable") for i in sel[k] for g in data[i]["answer_session_ids"] if g in vec})
    others = sorted(set(vec) - set(gold))
    others = [others[j] for j in np.random.default_rng(2).permutation(len(others))]
    res["scaling"] = {}
    for size in (500, 1000, 2000, 4000, len(vec)):
        sids = sorted(set(gold) | set(others[: max(0, size - len(gold))]))
        ix, dm, hnsw_s = build(sids)
        ret = M.Retriever(ix, params)

        def recs(idx):
            out = []
            for i in idx:
                q = query_of(i)
                qv, ms = qvec[i]
                out.append((q, ix.c.ids, DL.query_record(ret, dm, q["text"], qv, ms, q["now"], q["qvad"], w_best)))
            return out

        tu, te = recs(sel["tune_answerable"]), recs(sel["test_answerable"])
        margin, _ = DL.pick_margin(tu)
        entry = {"memories": ix.N, "chunks": int(len(dm.V)), "lexical_index_build_s": round(ix.build_s, 2),
                 "concept_graph_build_s": round(ix.cooc_s, 2), "hnsw_build_s": round(hnsw_s, 2), "router_margin": margin,
                 "systems": {n: DL.summarize(DL.system_rows(te, n)) for n in ("lex", "fast", "dense", "hybrid", "hnsw")}}
        entry["systems"]["mpcs_routed"] = DL.summarize(DL.routed_rows(te, margin))
        entry["scan_ms_without_encoder"] = {n: float(np.median([r[n][1] - r["enc_ms"] for _, _, r in te])) for n in ("dense", "hybrid", "hnsw")}
        res["scaling"][str(size)] = entry
        print("N", ix.N, {k: (round(v["recall@10"][0], 3), round(v["latency_ms_median"], 2)) for k, v in entry["systems"].items()},
              entry["scan_ms_without_encoder"], flush=True)
        del ix, dm, ret
        gc.collect()

    # ---- C. timing only, replicated vectors -------------------------------------
    base = np.concatenate([vec[s] for s in sorted(vec)])
    rng = np.random.default_rng(3)
    queries = Q["vecs"][:50]
    res["timing_only_replicated"] = {"note": "real chunk vectors replicated with gaussian noise (sd 0.02) and renormalised; no recall claim",
                                     "sizes": {}}
    for n in (50_000, 100_000, 200_000, 500_000, 1_000_000):
        V = base[rng.integers(0, len(base), size=n)] + rng.normal(0, 0.02, size=(n, base.shape[1])).astype(np.float32)
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        flat = []
        for qv in queries:
            t0 = time.perf_counter()
            DL.topk(V @ qv, 10)
            flat.append((time.perf_counter() - t0) * 1e3)
        e = {"flat_scan_ms": float(np.median(flat))}
        if n <= 200_000:
            h, hs = DL.build_hnsw(V)
            tt = []
            for qv in queries:
                t0 = time.perf_counter()
                h.search(qv[None, :], 50)
                tt.append((time.perf_counter() - t0) * 1e3)
            e.update({"hnsw_search_ms": float(np.median(tt)), "hnsw_build_s": round(hs, 1)})
            del h
        res["timing_only_replicated"]["sizes"][str(n)] = e
        print("timing", n, e, flush=True)
        del V
        gc.collect()
    res["runtime_s"] = round(time.time() - t_all, 1)
    json.dump(res, open(OUT / "longmemeval_dense_results.json", "w", encoding="utf-8"), indent=1)
    print("saved", res["runtime_s"], "s")


if __name__ == "__main__":
    main()
