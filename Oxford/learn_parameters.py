"""
Runs the parameter learner on LoCoMo and LongMemEval (see LEARNER_PROTOCOL.md).
TogAI env, from the repository root:  python Oxford/learn_parameters.py
"""

from __future__ import annotations

import glob
import importlib.util
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# One math thread: the matrices are small and the machine is shared.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402

OX = Path(__file__).resolve().parent
sys.path.insert(0, str(OX / "shared"))
sys.path.insert(0, str(OX / "datasets" / "longmemeval"))
import denselib as DL  # noqa: E402
import learner as LN  # noqa: E402
import memlib as M  # noqa: E402
from embed_subset import session_chunks  # noqa: E402

LME = OX / "datasets" / "longmemeval"
LOC = OX / "datasets" / "locomo"


def day(s):
    return float(datetime(int(s[:4]), int(s[5:7]), int(s[8:10])).toordinal())


def longmemeval_tasks():
    data = json.load(open(LME / "raw" / "longmemeval_s_cleaned.json", encoding="utf-8"))
    params = M.Params(**json.load(open(LME / "results" / "longmemeval_results.json", encoding="utf-8"))["tuned_params"])
    wh = json.load(open(LME / "results" / "longmemeval_dense_results.json", encoding="utf-8"))["info"]["hybrid_weight"]
    proc = LME / "processed"
    vec = {}
    for f in sorted(glob.glob(str(proc / "lme_shard_*.npz"))) + sorted(glob.glob(str(proc / "lme_rep_shard_*.npz"))):
        z = np.load(f)
        V, start = z["vecs"], 0
        for sid, c in zip(z["ids"], z["counts"]):
            vec[str(sid)] = V[start:start + c]
            start += c
    qvec, order = {}, []
    for name in ("lme_queries.npz", "lme_rep_queries.npz"):
        z = np.load(proc / name)
        V, ms = z["vecs"], z["enc_ms"]
        for k, i in enumerate(z["idx"]):
            qvec[int(i)] = (V[k], float(ms[k]))
            order.append(int(i))
    toks, times, tasks = {}, {}, []
    for i in order:  # same order as the earlier runs, so shared session dates match
        q = data[i]
        sids = []
        for sid, s, d in zip(q["haystack_session_ids"], q["haystack_sessions"], q["haystack_dates"]):
            if sid not in toks:
                toks[sid] = M.tokens(" ".join(session_chunks(s)))
                times[sid] = day(d)
            if sid in vec and len(vec[sid]):
                sids.append(sid)
        if q["question_id"].endswith("_abs"):
            continue
        corpus = M.Corpus(sids, [""] * len(sids), np.array([times[s] for s in sids], dtype=np.float32),
                          [toks[s] for s in sids]).with_vad()
        V = np.concatenate([vec[s] for s in sids])
        starts = np.concatenate([[0], np.cumsum([len(vec[s]) for s in sids])[:-1]]).astype(np.int64)
        query = {"text": q["question"], "gold": set(q["answer_session_ids"]), "now": day(q["question_date"]),
                 "qvad": M.text_vad(M.tokens(q["question"]))[:3]}
        qv, ms = qvec[i]
        tasks.append(LN.make_task(M.Index(corpus), DL.DenseMem(V, starts, len(sids)), params, query, qv, ms, wh))
    return tasks


def locomo_tasks():
    spec = importlib.util.spec_from_file_location("locomo_lex", LOC / "run_experiment.py")
    LX = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(LX)
    params = M.Params(**json.load(open(LOC / "results" / "locomo_results.json", encoding="utf-8"))["tuned_params"])
    wh = json.load(open(LOC / "results" / "locomo_dense_results.json", encoding="utf-8"))["info"]["hybrid_weight"]
    z = np.load(LOC / "processed" / "locomo_bge_small.npz", allow_pickle=True)  # written by our own run_dense.py
    tasks = []
    for ci, conv in enumerate(json.load(open(LX.RAW, encoding="utf-8"))):
        ix, qs = LX.build_task(conv)
        ix.neighbours("x")
        dm = DL.DenseMem(np.asarray(z["vecs"][ci], dtype=np.float32), None, ix.N)
        qv = np.asarray(z["qvecs"][ci], dtype=np.float32)
        tasks += [LN.make_task(ix, dm, params, q, qv[k], float(z["enc_ms"][ci][k]), wh, group=ci)
                  for k, q in enumerate(qs) if q["answerable"]]
    return tasks


def summarise(tasks, folds, groups):
    r = LN.cross_validate(tasks, folds)
    q = r.pop("per_query")
    r["n"] = len(tasks)
    r["recall@10"] = {k: float(v.mean()) for k, v in q.items() if k != "slow_used"}
    r["slow_share"] = float(q["slow_used"].mean())
    ci = lambda a, b: LN.diff_ci(q[a], q[b], groups)
    r["primary"] = {"learned_minus_fixed": ci("learned", "fixed"), "router_minus_random": ci("router", "random")}
    r["secondary"] = {"router_minus_learned": ci("router", "learned"),
                      **{f"learned_minus_without_{s}": ci("learned", f"without_{s}") for s in LN.SIGNALS}}
    return r


def report(name, r, res):
    """Save and print one benchmark as soon as it is done, so a later time-out cannot lose it."""
    (OX / "results").mkdir(exist_ok=True)
    json.dump(res, open(OX / "results" / "learned_parameters.json", "w", encoding="utf-8"), indent=1)
    print("==", name, "n", r["n"], "slow share", round(r["slow_share"], 3))
    print("  recall", {k: round(v, 4) for k, v in r["recall@10"].items()})
    for part in ("primary", "secondary"):
        for k, v in r[part].items():
            print(f"  {k}: {v['diff']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]")
    print("  weights", {k: round(v["mean"], 3) for k, v in r["weights"].items()}, "l2", r["l2_chosen"])
    if "learning_curve" in r:
        print("  curve", {k: round(v["median"], 4) for k, v in r["learning_curve"].items()})
    sys.stdout.flush()


def main():
    t0 = time.time()
    res = {}
    tasks = longmemeval_tasks()
    print("LongMemEval tasks", len(tasks), round(time.time() - t0), "s", flush=True)
    perm = np.random.default_rng(10).permutation(len(tasks))
    res["longmemeval"] = summarise(tasks, np.array_split(perm, 5), None)
    res["longmemeval"]["learning_curve"] = LN.learning_curve(tasks, perm[:100], perm[100:], (10, 25, 50, 100, 200, 370))
    report("longmemeval", res["longmemeval"], res)
    print("LongMemEval done", round(time.time() - t0), "s", flush=True)

    tasks = locomo_tasks()
    groups = np.array([t["group"] for t in tasks])
    print("LoCoMo tasks", len(tasks), round(time.time() - t0), "s", flush=True)
    res["locomo"] = summarise(tasks, [np.flatnonzero(groups == g) for g in np.unique(groups)], groups)
    res["runtime_s"] = round(time.time() - t0, 1)
    report("locomo", res["locomo"], res)
    print("saved", res["runtime_s"], "s")


if __name__ == "__main__":
    main()
