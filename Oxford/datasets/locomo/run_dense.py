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

    res = {"info": {**lex["info"], "model": E.MODEL, "hybrid_weight_tuning": wmean, "hybrid_weight": w_best,
                    "median_query_encode_ms": float(np.median(np.concatenate([np.asarray(e) for e in enc])))}}
    res.update(DL.evaluate_routing(tune_recs, test_ans))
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
    res["abstention"] = DL.abstention(test_ans, [t for t in test_recs if not t[0]["answerable"]])
    res["runtime_s"] = round(time.time() - t_all, 1)
    json.dump(res, open(OUT / "locomo_dense_results.json", "w", encoding="utf-8"), indent=1)
    for n, s in res["systems"].items():
        print(f"{n:28s} R@10 {s['recall@10'][0]:.3f}  median {s['latency_ms_median']:.2f} ms  mean {s['latency_ms_mean']:.2f}  encoder {100 * s['encoder_share']:.0f}%")
    print("abstention", {k: round(v["auroc"], 3) for k, v in res["abstention"].items()})


if __name__ == "__main__":
    main()
