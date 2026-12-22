"""
Replicates the learned-router result (see REPLICATION_PROTOCOL.md).

Confirmatory: router frozen on the original 50 tuning questions, scored on the 320 answerable questions that
were never in the first subset. Exploratory: many tune/test splits on LongMemEval and LoCoMo.

Run (TogAI env) after embed_replication.py:  python Oxford/datasets/longmemeval/replicate_router.py
"""

from __future__ import annotations

import glob
import importlib.util
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OX = HERE.parents[1]
sys.path.insert(0, str(OX / "shared"))
sys.path.insert(0, str(HERE))
import denselib as DL  # noqa: E402
import memlib as M  # noqa: E402
from embed_subset import session_chunks  # noqa: E402

PROC = HERE / "processed"
SHARES = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]  # as in denselib.learned_router


def rec10(it, name):
    return M.recall_at_k(it[2][name][0], it[0]["gold"], it[1], 10)


def day(s):
    from datetime import datetime
    return float(datetime(int(s[:4]), int(s[5:7]), int(s[8:10])).toordinal())


# ----------------------------------------------------------------------------- records
def longmemeval_items():
    data = json.load(open(HERE / "raw" / "longmemeval_s_cleaned.json", encoding="utf-8"))
    sel = json.load(open(PROC / "subset_selection.json"))
    params = M.Params(**json.load(open(HERE / "results" / "longmemeval_results.json", encoding="utf-8"))["tuned_params"])
    w = json.load(open(HERE / "results" / "longmemeval_dense_results.json", encoding="utf-8"))["info"]["hybrid_weight"]
    vec = {}
    for f in sorted(glob.glob(str(PROC / "lme_shard_*.npz"))) + sorted(glob.glob(str(PROC / "lme_rep_shard_*.npz"))):
        z = np.load(f)
        V, start = z["vecs"], 0
        for sid, c in zip(z["ids"], z["counts"]):
            vec[str(sid)] = V[start:start + c]
            start += c
    qvec = {}
    for name in ("lme_queries.npz", "lme_rep_queries.npz"):
        z = np.load(PROC / name)
        V, ms = z["vecs"], z["enc_ms"]
        for k, i in enumerate(z["idx"]):
            qvec[int(i)] = (V[k], float(ms[k]))
    new = [int(i) for i in np.load(PROC / "lme_rep_queries.npz")["idx"]]
    first_run = [int(i) for i in np.load(PROC / "lme_queries.npz")["idx"]]  # same order as run_dense.py
    wanted = first_run + new

    toks, times, items = {}, {}, {}
    for i in wanted:
        q = data[i]
        sids = []
        for sid, s, d in zip(q["haystack_session_ids"], q["haystack_sessions"], q["haystack_dates"]):
            if sid not in toks:
                toks[sid] = M.tokens(" ".join(session_chunks(s)))
                times[sid] = day(d)
            if sid in vec and len(vec[sid]):
                sids.append(sid)
        corpus = M.Corpus(sids, [""] * len(sids), np.array([times[s] for s in sids], dtype=np.float32),
                          [toks[s] for s in sids]).with_vad()
        ix = M.Index(corpus)
        V = np.concatenate([vec[s] for s in sids])
        starts = np.concatenate([[0], np.cumsum([len(vec[s]) for s in sids])[:-1]]).astype(np.int64)
        query = {"text": q["question"], "gold": set(q["answer_session_ids"]), "now": day(q["question_date"]),
                 "qvad": M.text_vad(M.tokens(q["question"]))[:3], "cat": q["question_type"]}
        qv, ms = qvec[i]
        rec = DL.query_record(M.Retriever(ix, params), DL.DenseMem(V, starts, len(sids)), q["question"], qv, ms,
                              query["now"], query["qvad"], w)
        items[i] = (query, ix.c.ids, rec)
    return sel, new, items


def locomo_items():
    d = OX / "datasets" / "locomo"
    spec = importlib.util.spec_from_file_location("locomo_lex", d / "run_experiment.py")
    LX = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(LX)
    lex = json.load(open(d / "results" / "locomo_results.json", encoding="utf-8"))
    params = M.Params(**lex["tuned_params"])
    w = json.load(open(d / "results" / "locomo_dense_results.json", encoding="utf-8"))["info"]["hybrid_weight"]
    z = np.load(d / "processed" / "locomo_bge_small.npz", allow_pickle=True)  # written by our own run_dense.py
    convs = []
    for ci, conv in enumerate(json.load(open(LX.RAW, encoding="utf-8"))):
        ix, qs = LX.build_task(conv)
        ix.neighbours("x")
        V = np.asarray(z["vecs"][ci], dtype=np.float32)
        qv = np.asarray(z["qvecs"][ci], dtype=np.float32)
        ret, dm = M.Retriever(ix, params), DL.DenseMem(V, None, ix.N)
        convs.append([(q, ix.c.ids, DL.query_record(ret, dm, q["text"], qv[k], float(z["enc_ms"][ci][k]), q["now"], q["qvad"], w))
                      for k, q in enumerate(qs) if q["answerable"]])
    return convs


# ----------------------------------------------------------------------------- routing on precomputed arrays
class Arrays:
    def __init__(self, items):
        self.X = DL.feat_matrix([r for _, _, r in items])
        self.fast = np.array([rec10(it, "fast") for it in items])
        self.hyb = np.array([rec10(it, "hybrid") for it in items])


def route_fold(A: Arrays, tr, te, tol=0.01):
    """Fit on tr, pick the threshold on tr, apply to te. Same rule as denselib.learned_router."""
    ytr = (A.hyb[tr] > A.fast[tr]).astype(float)
    model = DL.fit_logreg(A.X[tr], ytr)
    ptr, pte = DL.predict_logreg(model, A.X[tr]), DL.predict_logreg(model, A.X[te])
    for share in SHARES:
        thr = np.quantile(ptr, 1 - share) if 0 < share < 1 else (np.inf if share == 0 else -np.inf)
        s = ptr >= thr if share > 0 else np.zeros(len(ptr), bool)
        if np.where(s, A.hyb[tr], A.fast[tr]).mean() >= A.hyb[tr].mean() - tol:
            break
    slow = pte >= thr
    router = np.where(slow, A.hyb[te], A.fast[te])
    random_exp = A.fast[te] + slow.mean() * (A.hyb[te] - A.fast[te])
    yte = A.hyb[te] > A.fast[te]
    return {"router": router, "random": random_exp, "hybrid": A.hyb[te], "share": float(slow.mean()),
            "auroc": M.auroc(pte[yte], pte[~yte])}


def spread(runs):
    out = {"splits": len(runs)}
    for key, fn in (("router_minus_random", lambda r: r["router"].mean() - r["random"].mean()),
                    ("router_minus_hybrid", lambda r: r["router"].mean() - r["hybrid"].mean()),
                    ("encoder_share", lambda r: r["share"]), ("auroc", lambda r: r["auroc"])):
        v = np.array([fn(r) for r in runs], float)
        v = v[~np.isnan(v)]
        out[key] = {"median": float(np.median(v)), "p5": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
                    "share_above_zero": float((v > 0).mean()), "values": [round(float(x), 5) for x in v]}
    return out


def main() -> None:
    t0 = time.time()
    sel, new, items = longmemeval_items()
    print("LongMemEval records:", len(items), "new:", len(new), round(time.time() - t0), "s", flush=True)
    tune = [items[i] for i in sel["tune_answerable"]]
    old_test = [items[i] for i in sel["test_answerable"]]
    new_test = [items[i] for i in new]

    check = DL.learned_router(tune, old_test, rec10)  # must reproduce the first run
    conf = DL.learned_router(tune, new_test, rec10)
    res = {"reproduction_of_first_run": {**check["chosen_test"], "auroc": check["auroc_test_learned"]},
           "confirmatory": {"n": len(new_test), "auroc": conf["auroc_test_learned"],
                            "share_needing_hybrid": conf["share_needing_slow_test"], **conf["chosen_test"],
                            "p_threshold": conf["chosen_on_tune"]["p_threshold"], "pareto": conf["pareto_test"]}}
    res["confirmatory"]["systems_recall@10"] = {n: M.boot_ci([rec10(it, n) for it in new_test])
                                                for n in ("lex", "fast", "dense", "hybrid")}
    hand = DL.routed_rows(new_test, 0.4)
    h_rec = np.array([x["recall@10"] for x in hand])
    h_share = float(np.mean([x["slow"] for x in hand]))
    fast = np.array([rec10(it, "fast") for it in new_test])
    hyb = np.array([rec10(it, "hybrid") for it in new_test])
    res["confirmatory"]["hand_rule"] = {"recall@10": float(h_rec.mean()), "slow_share": h_share,
                                        "minus_random": M.paired_boot(h_rec, fast + h_share * (hyb - fast), n_boot=10000)}
    res["confirmatory"]["replicated"] = bool(res["confirmatory"]["minus_random"]["ci"][0] > 0)
    c = res["confirmatory"]
    print("reproduction", res["reproduction_of_first_run"]["recall@10"], res["reproduction_of_first_run"]["minus_random"]["diff"])
    print("CONFIRMATORY n", c["n"], "share", round(c["slow_share"], 3), "recall", round(c["recall@10"], 4),
          "minus random", c["minus_random"], "minus hybrid", c["minus_hybrid"], "auroc", round(c["auroc"], 3),
          "replicated", c["replicated"], flush=True)

    # exploratory: random splits and tuning-set size
    pool = [items[i] for i in sel["tune_answerable"] + sel["test_answerable"] + new]
    A = Arrays(pool)
    n = len(pool)
    rng = np.random.default_rng(10)
    res["lme_splits"] = {}
    for size in (25, 50, 100, 200, 300):
        runs = []
        for _ in range(200):
            p = rng.permutation(n)
            runs.append(route_fold(A, p[:size], p[size:]))
        res["lme_splits"][str(size)] = spread(runs)
        s = res["lme_splits"][str(size)]
        print("LME tune", size, "router-random median", round(s["router_minus_random"]["median"], 4),
              "above zero", s["router_minus_random"]["share_above_zero"], "share", round(s["encoder_share"]["median"], 2), flush=True)

    convs = locomo_items()
    flat = [it for c_ in convs for it in c_]
    A = Arrays(flat)
    bounds = np.cumsum([0] + [len(c_) for c_ in convs])
    cid = [np.arange(bounds[i], bounds[i + 1]) for i in range(len(convs))]
    runs = []
    for tr_c in itertools.combinations(range(len(convs)), 3):
        tr = np.concatenate([cid[i] for i in tr_c])
        te = np.concatenate([cid[i] for i in range(len(convs)) if i not in tr_c])
        runs.append(route_fold(A, tr, te))
    res["locomo_splits"] = spread(runs)
    folds = [route_fold(A, np.concatenate([cid[j] for j in range(len(convs)) if j != i]), cid[i]) for i in range(len(convs))]
    diff = [f["router"] - f["random"] for f in folds]
    brng = np.random.default_rng(0)
    bs = []
    for _ in range(10000):
        pick = brng.integers(0, len(diff), len(diff))
        bs.append(np.concatenate([diff[k] for k in pick]).mean())
    res["locomo_leave_one_conversation_out"] = {
        "n": int(sum(map(len, diff))), "recall@10": float(np.concatenate([f["router"] for f in folds]).mean()),
        "hybrid_recall@10": float(np.concatenate([f["hybrid"] for f in folds]).mean()),
        "slow_share": float(np.average([f["share"] for f in folds], weights=[len(d) for d in diff])),
        "minus_random": {"diff": float(np.concatenate(diff).mean()),
                         "ci_cluster_bootstrap": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}}
    s = res["locomo_splits"]
    print("LoCoMo 120 splits router-random median", round(s["router_minus_random"]["median"], 4), "above zero",
          s["router_minus_random"]["share_above_zero"], "share", round(s["encoder_share"]["median"], 2))
    print("LoCoMo leave-one-out", res["locomo_leave_one_conversation_out"])
    res["runtime_s"] = round(time.time() - t0, 1)
    json.dump(res, open(HERE / "results" / "router_replication.json", "w", encoding="utf-8"), indent=1)
    print("saved", res["runtime_s"], "s")


if __name__ == "__main__":
    main()
