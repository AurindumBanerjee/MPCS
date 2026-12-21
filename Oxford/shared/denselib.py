"""
Dense and hybrid retrieval on top of memlib, plus routing between the lexical fast path and the
dense slow path. Run with the TogAI conda environment (faiss is used for the HNSW baseline).

Cost model. A dense query needs the query encoder (about 35 ms for bge-small on this CPU, measured per
query and added to every dense system). The lexical concept-graph path needs no model at all. That is
where a router can save time: it decides whether to pay for the encoder.

Per query we compute, once, the result of every candidate system (with its own measured latency).
Routing rules, random routing and the oracle router are then evaluated over those stored results, so
sweeps are cheap and every rule sees exactly the same candidates.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

import memlib as M


@dataclass
class DenseMem:
    V: np.ndarray                 # (n_chunks, d) float32, L2-normalised
    starts: np.ndarray | None     # first chunk row of each memory (None when memories are single chunks)
    n_mem: int
    hnsw: object | None = None
    chunk_owner: np.ndarray | None = None

    def mem_scores(self, qv: np.ndarray) -> np.ndarray:
        s = self.V @ qv
        return s if self.starts is None else np.maximum.reduceat(s, self.starts)


def build_hnsw(V: np.ndarray, m: int = 32, ef_construction: int = 80, ef_search: int = 64):
    import faiss
    ix = faiss.IndexHNSWFlat(V.shape[1], m, faiss.METRIC_INNER_PRODUCT)
    ix.hnsw.efConstruction = ef_construction
    t0 = time.perf_counter()
    ix.add(V)
    ix.hnsw.efSearch = ef_search
    return ix, time.perf_counter() - t0


def topk(s: np.ndarray, k: int) -> np.ndarray:
    k = min(k, len(s))
    part = np.argpartition(-s, k - 1)[:k]
    return part[np.argsort(-s[part], kind="stable")]


def z(s: np.ndarray) -> np.ndarray:
    sd = s.std()
    return (s - s.mean()) / (sd if sd > 1e-9 else 1.0)


def query_record(ret: M.Retriever, dm: DenseMem, qtext: str, qv: np.ndarray, enc_ms: float, now, qvad,
                 w_hybrid: float, k: int = 10, hnsw_k: int = 50) -> dict:
    """Run every candidate system once for one query. Latencies in ms; dense ones include enc_ms."""
    rec: dict = {}
    # lexical exact
    r = ret.exact(qtext, now, qvad)
    rec["lex"] = (r.top[:k], r.latency_ms)
    # lexical concept-graph fast path (no encoder)
    f = ret.reflex(qtext, now, qvad)
    rec["fast"] = (f.top[:k], f.latency_ms)
    qt = M.tokens(qtext)
    margin = ((f.scores[0] - f.scores[1]) / (abs(f.scores[0]) + 1e-9)) if len(f.scores) > 1 else 1.0
    rec["feat"] = {"margin": float(margin), "novelty": f.novelty, "coverage": f.coverage,
                   "cands": int(f.trace.get("candidates", 0)), "n_terms": len(set(qt)),
                   "lex_top_score": float(r.scores[0]) if len(r.scores) else 0.0}
    # dense exact
    t0 = time.perf_counter()
    sd = dm.mem_scores(qv)
    top = topk(sd, k)
    rec["dense"] = (top, (time.perf_counter() - t0) * 1e3 + enc_ms)
    rec["feat"]["dense_top"] = float(sd[top[0]])
    rec["feat"]["dense_margin"] = float(sd[top[0]] - sd[top[1]]) if len(top) > 1 else 0.0
    # hybrid exact: fuse z-scores of BM25 and cosine
    t0 = time.perf_counter()
    sl = ret.ix.score_terms({w_: 1.0 for w_ in set(qt)})
    sh = dm.mem_scores(qv)
    fused = w_hybrid * z(sh) + (1 - w_hybrid) * z(sl)
    th = topk(fused, k)
    rec["hybrid"] = (th, (time.perf_counter() - t0) * 1e3 + enc_ms)
    rec["feat"]["hybrid_top"] = float(fused[th[0]])
    # HNSW over chunks
    if dm.hnsw is not None:
        t0 = time.perf_counter()
        D, I = dm.hnsw.search(qv[None, :], hnsw_k)
        ids = I[0][I[0] >= 0]
        if dm.starts is not None:
            own = np.searchsorted(dm.starts, ids, side="right") - 1
            seen, out = set(), []
            for o in own:
                if o not in seen:
                    seen.add(o); out.append(o)
            ids = np.array(out[:k], dtype=np.int64)
        else:
            ids = ids[:k]
        rec["hnsw"] = (ids, (time.perf_counter() - t0) * 1e3 + enc_ms)
    rec["enc_ms"] = enc_ms
    return rec


def route(rec: dict, margin_thr: float, novelty_thr: float, cands_min: int = 10, cov_thr: float = 0.0):
    """MPCS routing: take the lexical fast path (no encoder) unless it is unsure; then pay for the hybrid slow path."""
    f = rec["feat"]
    slow = f["margin"] < margin_thr or f["novelty"] > novelty_thr or f["cands"] < cands_min or f["coverage"] < cov_thr
    return ("hybrid" if slow else "fast"), slow


def routed_result(rec: dict, margin_thr: float, novelty_thr: float = 0.35, cands_min: int = 10, cov_thr: float = 0.0):
    name, slow = route(rec, margin_thr, novelty_thr, cands_min, cov_thr)
    top, ms = rec[name]
    if slow:  # the fast path ran first and was discarded: its time is spent too
        ms = ms + rec["fast"][1]
    return top, ms, slow


# ----------------------------------------------------------------------------- learned router
FEATS = ["margin", "novelty", "coverage", "log_candidates", "n_terms", "log_lex_top_score"]


def feat_matrix(recs) -> np.ndarray:
    """Cheap lexical features available before the encoder is called."""
    rows = []
    for r in recs:
        f = r["feat"]
        rows.append([min(max(f["margin"], 0.0), 1.0), f["novelty"], f["coverage"], np.log1p(f["cands"]),
                     f["n_terms"], np.log1p(max(f["lex_top_score"], 0.0))])
    return np.array(rows, dtype=np.float64)


def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 50):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    w = np.zeros(Z.shape[1])
    R = np.eye(Z.shape[1]) * l2
    R[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (p - y) + R @ w
        H = (Z * (p * (1 - p))[:, None]).T @ Z + R
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w, mu, sd


def predict_logreg(model, X):
    w, mu, sd = model
    return 1 / (1 + np.exp(-(np.c_[np.ones(len(X)), (X - mu) / sd] @ w)))


def learned_router(tune_recs, test_recs, rec10, tol: float = 0.01) -> dict:
    """Can cheap lexical features predict when the dense path is needed?
    `rec10(item, name)` returns recall@10 of system `name` ('fast' or 'hybrid') for a (q, ids, rec) item."""
    ytr = np.array([rec10(it, "hybrid") > rec10(it, "fast") for it in tune_recs], dtype=float)
    yte = np.array([rec10(it, "hybrid") > rec10(it, "fast") for it in test_recs], dtype=float)
    Xtr, Xte = feat_matrix([r for _, _, r in tune_recs]), feat_matrix([r for _, _, r in test_recs])
    model = fit_logreg(Xtr, ytr)
    ptr, pte = predict_logreg(model, Xtr), predict_logreg(model, Xte)
    out = {"share_needing_slow_tune": float(ytr.mean()), "share_needing_slow_test": float(yte.mean()),
           "coefficients_standardised": dict(zip(["intercept"] + FEATS, [float(x) for x in model[0]])),
           "auroc_test_learned": M.auroc(pte[yte == 1], pte[yte == 0]),
           "auroc_test_single_feature": {}}
    for j, name in enumerate(FEATS):
        a = M.auroc(Xte[yte == 1, j], Xte[yte == 0, j])
        out["auroc_test_single_feature"][name] = a  # below 0.5 means a higher value predicts "fast is enough"
    hyb_tr = np.mean([rec10(it, "hybrid") for it in tune_recs])
    fast_te = np.array([rec10(it, "fast") for it in test_recs])
    hyb_te = np.array([rec10(it, "hybrid") for it in test_recs])
    fast_ms = np.array([r["fast"][1] for _, _, r in test_recs])
    hyb_ms = np.array([r["hybrid"][1] for _, _, r in test_recs])
    fast_tr = np.array([rec10(it, "fast") for it in tune_recs])
    hyb_tr_a = np.array([rec10(it, "hybrid") for it in tune_recs])
    pareto, chosen = [], None
    for share in [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        thr_tr = np.quantile(ptr, 1 - share) if 0 < share < 1 else (np.inf if share == 0 else -np.inf)
        s_tr = ptr >= thr_tr if share > 0 else np.zeros(len(ptr), bool)
        rc_tr = float(np.where(s_tr, hyb_tr_a, fast_tr).mean())
        if chosen is None and rc_tr >= hyb_tr - tol:
            chosen = {"slow_share_on_tune": share, "p_threshold": float(thr_tr)}
        s_te = pte >= thr_tr
        rc = float(np.where(s_te, hyb_te, fast_te).mean())
        ms = float(np.where(s_te, hyb_ms + np.array([r["fast"][1] for _, _, r in test_recs]), fast_ms).mean())
        rng = np.random.default_rng(1)
        rr = float(np.mean([np.where(rng.random(len(pte)) < s_te.mean(), hyb_te, fast_te).mean() for _ in range(20)]))
        pareto.append({"target_share": share, "slow_share_test": float(s_te.mean()), "recall@10": rc, "mean_ms": ms,
                       "random_same_share_recall@10": rr})
    out["pareto_test"] = pareto
    out["chosen_on_tune"] = chosen
    if chosen:
        s_te = pte >= chosen["p_threshold"]
        out["chosen_test"] = {"slow_share": float(s_te.mean()), "recall@10": float(np.where(s_te, hyb_te, fast_te).mean())}
        # per query: the router's recall minus what random routing gets on average at the same encoder share
        expected_random = fast_te + s_te.mean() * (hyb_te - fast_te)
        out["chosen_test"]["minus_random"] = M.paired_boot(np.where(s_te, hyb_te, fast_te), expected_random, n_boot=10000)
        out["chosen_test"]["minus_hybrid"] = M.paired_boot(np.where(s_te, hyb_te, fast_te), hyb_te, n_boot=10000)
    return out


# ----------------------------------------------------------------------------- shared evaluation
MARGINS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1e9]


def metrics(top, q, ids) -> dict:
    return {"recall@5": M.recall_at_k(top, q["gold"], ids, 5), "recall@10": M.recall_at_k(top, q["gold"], ids, 10),
            "mrr": M.mrr(top, q["gold"], ids)}


def summarize(rows) -> dict:
    lat = np.array([r["ms"] for r in rows])
    out = {"n": len(rows), "latency_ms_median": float(np.median(lat)), "latency_ms_mean": float(lat.mean()),
           "latency_ms_p95": float(np.percentile(lat, 95)),
           "encoder_share": float(np.mean([r.get("slow", False) for r in rows]))}
    for k in ("recall@5", "recall@10", "mrr"):
        out[k] = M.boot_ci([r[k] for r in rows])
    return out


def system_rows(items, name):
    return [{**metrics(r[name][0], q, ids), "ms": r[name][1], "slow": name in ("dense", "hybrid", "hnsw")} for q, ids, r in items]


def routed_rows(items, m, nov=0.35, cmin=10, cov=0.0):
    rows = []
    for q, ids, r in items:
        top, ms, slow = routed_result(r, m, nov, cmin, cov)
        rows.append({**metrics(top, q, ids), "ms": ms, "slow": slow})
    return rows


def pick_margin(tune, tol: float = 0.01):
    """Smallest encoder share whose tuning recall@10 is within `tol` of always using the hybrid."""
    target = np.mean([x["recall@10"] for x in system_rows(tune, "hybrid")]) - tol
    sweep = []
    for m in MARGINS:
        rows = routed_rows(tune, m)
        sweep.append((m, float(np.mean([x["recall@10"] for x in rows])), float(np.mean([x["slow"] for x in rows]))))
    for m, rc, _ in sorted(sweep, key=lambda x: x[2]):
        if rc >= target:
            return m, sweep
    return 1e9, sweep


def evaluate_routing(tune, test) -> dict:
    """All systems, routed vs random vs oracle, routing-signal ablations, Pareto sweep, paired tests."""
    res: dict = {"systems": {}, "routing_ablation": {}, "pareto_test": []}
    base = {n: system_rows(test, n) for n in ("lex", "fast", "dense", "hybrid", "hnsw")}
    for n, rows in base.items():
        res["systems"][n] = summarize(rows)
    chosen, sweep = pick_margin(tune)
    res["router_margin"], res["router_sweep_tune"] = chosen, sweep
    mp = routed_rows(test, chosen)
    res["systems"]["mpcs_routed"] = summarize(mp)
    share = res["systems"]["mpcs_routed"]["encoder_share"]
    fast = np.array([x["recall@10"] for x in base["fast"]])
    hyb = np.array([x["recall@10"] for x in base["hybrid"]])
    draws = [np.random.default_rng(s).random(len(test)) < share for s in range(20)]
    rand = np.mean([np.where(d, hyb, fast) for d in draws], axis=0)
    res["systems"]["random_routing_same_share"] = {
        "recall@10": M.boot_ci(rand), "recall@5": M.boot_ci(np.mean(
            [np.where(d, [x["recall@5"] for x in base["hybrid"]], [x["recall@5"] for x in base["fast"]]) for d in draws], axis=0)),
        "mrr": M.boot_ci(np.mean([np.where(d, [x["mrr"] for x in base["hybrid"]], [x["mrr"] for x in base["fast"]]) for d in draws], axis=0)),
        "encoder_share": share, "n": len(test),
        "latency_ms_median": float(np.median([(r["hybrid"][1] + r["fast"][1]) if d else r["fast"][1] for (_, _, r), d in zip(test, draws[0])])),
        "latency_ms_mean": float(np.mean([(r["hybrid"][1] + r["fast"][1]) if d else r["fast"][1] for (_, _, r), d in zip(test, draws[0])]))}
    oracle = []
    for (q, ids, r), a, b in zip(test, fast, hyb):
        slow = b > a
        top, ms = (r["hybrid"][0], r["hybrid"][1] + r["fast"][1]) if slow else r["fast"]
        oracle.append({**metrics(top, q, ids), "ms": ms, "slow": bool(slow)})
    res["systems"]["oracle_routing"] = summarize(oracle)
    # one routing signal at a time, each thresholded on the tuning set by the same rule
    target = np.mean(np.array([x["recall@10"] for x in system_rows(tune, "hybrid")])) - 0.01
    grids = {"margin": [(m, 9, 0, 0.0) for m in MARGINS], "novelty": [(-1, n, 0, 0.0) for n in (0.5, 0.35, 0.2, 0.1, 0.0, -1.0)],
             "coverage": [(-1, 9, 0, c) for c in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01)],
             "candidates": [(-1, 9, c, 0.0) for c in (1, 5, 10, 20, 40, 80, 10**9)]}
    for kind, grid in grids.items():
        cand = []
        for cfg in grid:
            rows = routed_rows(tune, *cfg)
            cand.append((cfg, np.mean([x["recall@10"] for x in rows]), np.mean([x["slow"] for x in rows])))
        ok = [c for c in sorted(cand, key=lambda x: x[2]) if c[1] >= target]
        cfg = ok[0][0] if ok else grid[-1]
        res["routing_ablation"][f"signal_{kind}_only"] = {"cfg": cfg, **summarize(routed_rows(test, *cfg))}
    for m in MARGINS:
        rows = routed_rows(test, m)
        sh = float(np.mean([x["slow"] for x in rows]))
        rr = np.mean([np.where(np.random.default_rng(100 + s).random(len(test)) < sh, hyb, fast).mean() for s in range(10)])
        res["pareto_test"].append({"margin": m, "slow_share": sh, "recall@10": float(np.mean([x["recall@10"] for x in rows])),
                                   "mean_ms": float(np.mean([x["ms"] for x in rows])), "random_same_share_recall@10": float(rr)})
    r10 = lambda rows: [x["recall@10"] for x in rows]  # noqa: E731
    res["paired"] = {"hybrid_minus_lex": M.paired_boot(r10(base["hybrid"]), r10(base["lex"])),
                     "dense_minus_lex": M.paired_boot(r10(base["dense"]), r10(base["lex"])),
                     "mpcs_routed_minus_hybrid": M.paired_boot(r10(mp), r10(base["hybrid"])),
                     "mpcs_routed_minus_random": M.paired_boot(r10(mp), rand),
                     "mpcs_routed_minus_fast": M.paired_boot(r10(mp), r10(base["fast"])),
                     "hnsw_minus_dense": M.paired_boot(r10(base["hnsw"]), r10(base["dense"]))}
    rec10 = lambda it, name: M.recall_at_k(it[2][name][0], it[0]["gold"], it[1], 10)  # noqa: E731
    res["learned_router"] = learned_router(tune, test, rec10)
    return res


ABSTENTION_SIGNALS = {"lexical_coverage": "coverage", "lexical_top_score": "lex_top_score",
                      "dense_top_cosine": "dense_top", "hybrid_top_score": "hybrid_top"}


def abstention(pos_items, neg_items) -> dict:
    out = {}
    for name, key in ABSTENTION_SIGNALS.items():
        pos = np.array([r["feat"][key] for _, _, r in pos_items])
        neg = np.array([r["feat"][key] for _, _, r in neg_items])
        out[name] = {"auroc": M.auroc(pos, neg), "n_pos": len(pos), "n_neg": len(neg)}
    return out
