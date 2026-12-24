"""
Parameter learner for MPCS memory: learns slow-path ranking weights and the fast/slow router from labelled
queries, then scores held-out queries. NumPy and SciPy only; no torch (embeddings are cached).

A "task" is one query with its memories:
    {"X": (N, F) signal matrix, "gold": (N,) bool, "n_gold": int, "rec": denselib.query_record output, "group": int}
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

import denselib as DL
import memlib as M

SIGNALS = ["lexical", "dense", "graph", "recency", "affect"]
L2_GRID = [0.001, 0.01, 0.1, 1.0]


# ----------------------------------------------------------------------------- building tasks
def make_task(ix, dm, params, q: dict, qv, enc_ms: float, w_hybrid: float, group: int = 0) -> dict:
    ret = M.Retriever(ix, params)
    rec = DL.query_record(ret, dm, q["text"], qv, enc_ms, q["now"], q["qvad"], w_hybrid)
    cons = ret._concepts(M.tokens(q["text"]))
    w = {c: 1.0 for c in cons}
    for c in cons:  # concept-graph expansion, as in Retriever.deliberate
        for v, _ in ix.neighbours(c)[: max(params.expand, 1)]:
            w.setdefault(v, params.expand_w)
    lex = ix.score_terms({t: 1.0 for t in set(M.tokens(q["text"]))})
    X = np.zeros((ix.N, len(SIGNALS)))
    X[:, 0] = DL.z(lex)
    X[:, 1] = DL.z(dm.mem_scores(qv))
    X[:, 2] = DL.z(ix.score_terms(w))
    if ix.c.times is not None and q["now"] is not None:
        X[:, 3] = np.exp(-np.clip(q["now"] - ix.c.times, 0, None) / 30.0)
    if q["qvad"] is not None and ix.c.vad is not None:
        X[:, 4] = 1 - np.abs(ix.c.vad[:, :2] - np.asarray(q["qvad"])[:2]).mean(axis=1)
    gold = np.array([i in q["gold"] for i in ix.c.ids])
    return {"X": X, "gold": gold, "n_gold": len(q["gold"]), "ids": ix.c.ids, "goldset": q["gold"],
            "rec": rec, "group": group}


def recall(task: dict, top) -> float:
    return M.recall_at_k(top, task["goldset"], task["ids"], 10)


def ranked(task: dict, w: np.ndarray) -> np.ndarray:
    return DL.topk(task["X"] @ w, 10)


# ----------------------------------------------------------------------------- learning the ranking weights
def fit_ranker(tasks: list[dict], l2: float, mask: np.ndarray) -> np.ndarray:
    """Listwise softmax: make the evidence memories likely under softmax(X @ w). `mask` drops signals."""
    data = [(t["X"] * mask, t["gold"]) for t in tasks if t["gold"].any()]

    def loss(w):
        val, grad = 0.0, np.zeros_like(w)
        for X, g in data:
            s = X @ w
            p = np.exp(s - s.max())
            p /= p.sum()
            pg = p[g] / max(p[g].sum(), 1e-12)
            val -= np.log(max(p[g].sum(), 1e-12))
            grad -= pg @ X[g] - p @ X
        return val / len(data) + l2 * w @ w, grad / len(data) + 2 * l2 * w

    return minimize(loss, np.zeros(len(SIGNALS)), jac=True, method="L-BFGS-B").x * mask


def learn_weights(train: list[dict], rng, mask=None) -> tuple[np.ndarray, float]:
    """Choose the L2 penalty on a fifth of the training part, then refit on all of it."""
    mask = np.ones(len(SIGNALS)) if mask is None else mask
    p = rng.permutation(len(train))
    cut = max(1, len(train) // 5)
    val, fit = [train[i] for i in p[:cut]], [train[i] for i in p[cut:]]
    scores = {}
    for l2 in L2_GRID:
        w = fit_ranker(fit, l2, mask)  # once per penalty, not once per validation query
        scores[l2] = np.mean([recall(t, ranked(t, w)) for t in val])
    best = max(L2_GRID, key=lambda l2: (scores[l2], l2))  # ties: the stronger penalty
    return fit_ranker(train, best, mask), best


# ----------------------------------------------------------------------------- learning the router
def learn_router(train: list[dict], w: np.ndarray, tol: float = 0.01):
    fast = np.array([recall(t, t["rec"]["fast"][0]) for t in train])
    slow = np.array([recall(t, ranked(t, w)) for t in train])
    X = DL.feat_matrix([t["rec"] for t in train])
    model = DL.fit_logreg(X, (slow > fast).astype(float))
    p = DL.predict_logreg(model, X)
    for share in (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        thr = np.quantile(p, 1 - share) if 0 < share < 1 else (np.inf if share == 0 else -np.inf)
        use = p >= thr
        if np.where(use, slow, fast).mean() >= slow.mean() - tol:
            break
    return model, thr


# ----------------------------------------------------------------------------- cross-validation
def cross_validate(tasks: list[dict], folds: list[np.ndarray], seed: int = 10) -> dict:
    """`folds` are index arrays of test tasks; everything is fitted on the other tasks."""
    n = len(tasks)
    out = {k: np.full(n, np.nan) for k in ["fixed", "learned", "fast", "router", "random", "slow_used"]
           + [f"without_{s}" for s in SIGNALS]}
    weights, penalties = [], []
    for te in folds:
        tr = np.setdiff1d(np.arange(n), te)
        train = [tasks[i] for i in tr]
        w, l2 = learn_weights(train, np.random.default_rng(seed))
        weights.append(w)
        penalties.append(l2)
        model, thr = learn_router(train, w)
        use = DL.predict_logreg(model, DL.feat_matrix([tasks[i]["rec"] for i in te])) >= thr
        share = use.mean()
        for i, u in zip(te, use):
            t = tasks[i]
            out["fixed"][i] = recall(t, t["rec"]["hybrid"][0])
            out["learned"][i] = recall(t, ranked(t, w))
            out["fast"][i] = recall(t, t["rec"]["fast"][0])
            out["router"][i] = out["learned"][i] if u else out["fast"][i]
            out["random"][i] = out["fast"][i] + share * (out["learned"][i] - out["fast"][i])
            out["slow_used"][i] = float(u)
        for j, s in enumerate(SIGNALS):
            mask = np.ones(len(SIGNALS))
            mask[j] = 0
            wm, _ = learn_weights(train, np.random.default_rng(seed), mask)
            for i in te:
                out[f"without_{s}"][i] = recall(tasks[i], ranked(tasks[i], wm))
        print(f"  fold {len(weights)}/{len(folds)} done", flush=True)
    W = np.array(weights)
    return {"per_query": out,
            "weights": {s: {"mean": float(W[:, j].mean()), "min": float(W[:, j].min()), "max": float(W[:, j].max())}
                        for j, s in enumerate(SIGNALS)},
            "l2_chosen": penalties}


def diff_ci(a: np.ndarray, b: np.ndarray, groups: np.ndarray | None = None, n_boot: int = 10000) -> dict:
    """Mean paired difference with a bootstrap 95% CI over queries, or over groups if given."""
    d = a - b
    rng = np.random.default_rng(0)
    parts = [d] if groups is None else [d[groups == g] for g in np.unique(groups)]
    if groups is None:
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    else:
        bs = [np.concatenate([parts[k] for k in rng.integers(0, len(parts), len(parts))]).mean() for _ in range(n_boot)]
    return {"diff": float(d.mean()), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def learning_curve(tasks: list[dict], test: np.ndarray, pool: np.ndarray, sizes, repeats: int = 20) -> dict:
    rng = np.random.default_rng(3)
    out = {}
    for size in sizes:
        vals = []
        for _ in range(repeats):
            tr = rng.choice(pool, size=min(size, len(pool)), replace=False)
            w, _ = learn_weights([tasks[i] for i in tr], rng)
            vals.append(np.mean([recall(tasks[i], ranked(tasks[i], w)) for i in test]))
        out[str(size)] = {"median": float(np.median(vals)), "min": float(min(vals)), "max": float(max(vals))}
    return out
