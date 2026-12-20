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
    return out
