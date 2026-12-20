"""
Evaluate the Support-KG + MPCS routing policy on the ESConv strategy benchmark (RQ1).

Protocol
  * KG, memory and every baseline are built from the TRAIN split only.
  * All tuning (memory size, blends, routing thresholds, classifier L2) uses the
    VALIDATION split only; the chosen values are written to the results file.
  * The TEST split is scored once, in the final pass, for MPCS, baselines, ablations
    and the learning curve. `--split val` runs the same pipeline on validation for
    debugging, so that test is not looked at while the code is being fixed.
  * Fixed seeds; bootstrap resamples whole conversations.

Run:  python CogSci_Assistance/esconv_bench/evaluate.py            (test, final)
      python CogSci_Assistance/esconv_bench/evaluate.py --split val (debug)
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import support_engine as S  # noqa: E402
import build_support_kg as K  # noqa: E402

SEED = 0
NS, NR = len(C.STRATEGIES), len(C.ROUTES)
SIX = {s: i for i, s in enumerate(C.STRATEGIES)}
RIX = {r: i for i, r in enumerate(C.ROUTES)}
ROUTE_OF_IX = np.array([RIX[C.ROUTE_OF[s]] for s in C.STRATEGIES])


# ----------------------------------------------------------------------------- metrics
def route_scores(score: np.ndarray) -> np.ndarray:
    out = np.zeros((len(score), NR))
    for j in range(NS):
        out[:, ROUTE_OF_IX[j]] += score[:, j]
    return out


def gain_sets(engine: S.SupportEngine, examples: list[dict], top: int = 3, min_n: int = 10) -> list[set | None]:
    """Per example: the `top` strategies with the highest mean outcome_gain over its
    Emotion / Problem / Phase context edges (edges seen at least `min_n` times)."""
    link = {}
    for l in engine.graph["links"]:
        if l["label"] == "SUPPORTS_STRATEGY":
            link[(l["source"], l["target"])] = l
    out = []
    for e in examples:
        ctx = [f"emotion:{C.slug(e['emotion'])}", f"problem:{C.slug(e['problem'])}", f"phase:{e['phase']}"]
        gains = np.full(NS, np.nan)
        for j, s in enumerate(C.STRATEGIES):
            vals = [link[(c, f"strategy:{C.slug(s)}")]["outcome_gain"] for c in ctx
                    if (c, f"strategy:{C.slug(s)}") in link and link[(c, f"strategy:{C.slug(s)}")]["count"] >= min_n]
            if vals:
                gains[j] = np.mean(vals)
        out.append(None if np.isnan(gains).all() else set(np.argsort(-np.nan_to_num(gains, nan=-9))[:top].tolist()))
    return out


class Truth:
    def __init__(self, examples: list[dict]):
        self.n = len(examples)
        self.y = np.array([SIX[e["strategy"]] for e in examples])
        self.yr = ROUTE_OF_IX[self.y]
        self.delta = np.array([np.nan if e["delta_intensity"] is None else e["delta_intensity"] for e in examples])
        convs = sorted({e["conv_id"] for e in examples})
        self.conv_ix = np.array([convs.index(e["conv_id"]) for e in examples]) if len(convs) < 5000 else None
        self.n_conv = len(convs)
        self.phase = np.array([e["phase"] for e in examples])


def per_conv_stats(truth: Truth, score: np.ndarray, path: np.ndarray | None, gsets: list | None) -> np.ndarray:
    """One row per conversation: flattened confusion matrices and scalar sums."""
    pred = score.argmax(1)
    top3 = np.argsort(-score, axis=1)[:, :3]
    hit3 = (top3 == truth.y[:, None]).any(1)
    rs = route_scores(score)
    prr = rs.argmax(1)
    correct = pred == truth.y
    pos = truth.delta > 0
    w = np.where(np.isnan(truth.delta), 0.0, np.maximum(truth.delta, 0.0))
    ingain = np.array([(-1 if g is None else int(p in g)) for p, g in zip(pred, gsets)]) if gsets is not None else -np.ones(truth.n, int)
    pth = path if path is not None else -np.ones(truth.n, int)
    width = NS * NS + NR * NR + 12
    M = np.zeros((truth.n_conv, width))
    for i in range(truth.n):
        c = truth.conv_ix[i]
        M[c, truth.y[i] * NS + pred[i]] += 1
        M[c, NS * NS + truth.yr[i] * NR + prr[i]] += 1
        o = NS * NS + NR * NR
        M[c, o + 0] += 1
        M[c, o + 1] += hit3[i]
        M[c, o + 2] += pos[i]
        M[c, o + 3] += pos[i] and correct[i]
        M[c, o + 4] += w[i] * correct[i]
        M[c, o + 5] += w[i]
        M[c, o + 6] += ingain[i] >= 0
        M[c, o + 7] += ingain[i] == 1
        M[c, o + 8] += pth[i] == 0
        M[c, o + 9] += (pth[i] == 0) and correct[i]
        M[c, o + 10] += pth[i] == 1
        M[c, o + 11] += (pth[i] == 1) and correct[i]
    return M


def macro_f1(conf: np.ndarray) -> float:
    tp = np.diag(conf); fp = conf.sum(0) - tp; fn = conf.sum(1) - tp
    f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12), 0.0)
    return float(f1.mean())


def metrics_from(tot: np.ndarray) -> dict:
    cs = tot[:NS * NS].reshape(NS, NS)
    cr = tot[NS * NS:NS * NS + NR * NR].reshape(NR, NR)
    n, h3, pn, pc, wn, wd, gn, gi, rn, rc, dn, dc = tot[NS * NS + NR * NR:]
    div = lambda a, b: float(a / b) if b else float("nan")
    # route macro-F1 over the three behavioural routes (excluding "others") as well
    cr3 = cr[:3, :3]
    return {
        "top1": div(np.trace(cs), n), "top3": div(h3, n), "macro_f1": macro_f1(cs),
        "route_acc": div(np.trace(cr), n), "route_macro_f1": macro_f1(cr),
        "route_macro_f1_excl_others": macro_f1(cr3),
        "acc_positive_delta": div(pc, pn), "acc_delta_weighted": div(wn, wd),
        "in_high_gain_set": div(gi, gn),
        "reflex_share": div(rn, rn + dn), "reflex_acc": div(rc, rn), "deliberative_acc": div(dc, dn),
        "n": int(n),
    }


def bootstrap(M: np.ndarray, reps: int = 1000, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    point = metrics_from(M.sum(0))
    draws = [metrics_from(M[rng.integers(0, len(M), len(M))].sum(0)) for _ in range(reps)]
    out = {}
    for k, v in point.items():
        arr = np.array([d[k] for d in draws], dtype=float)
        arr = arr[~np.isnan(arr)]
        out[k] = {"value": v, "ci": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))] if len(arr) else [None, None]}
    return out


def paired(Ma: np.ndarray, Mb: np.ndarray, key: str = "top1", reps: int = 2000, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    d0 = metrics_from(Ma.sum(0))[key] - metrics_from(Mb.sum(0))[key]
    ds = []
    for _ in range(reps):
        ix = rng.integers(0, len(Ma), len(Ma))
        ds.append(metrics_from(Ma[ix].sum(0))[key] - metrics_from(Mb[ix].sum(0))[key])
    ds = np.array(ds)
    p = 2 * min((ds <= 0).mean(), (ds >= 0).mean())
    return {"metric": key, "diff": float(d0), "ci": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))],
            "p_two_sided": float(min(1.0, max(p, 1 / reps)))}


# ----------------------------------------------------------------------------- MPCS (vectorised decide)
def arrays_from(comps: list[dict], prior: np.ndarray | None = None) -> dict:
    return {"prior": prior if prior is not None else np.full(NS, 1 / NS),"conf": np.stack([c["kg_conf"] for c in comps]), "expl": np.stack([c["kg_expl"] for c in comps]),
            "mem": np.stack([c["mem"] for c in comps]), "sal": np.array([c["salience"] for c in comps]),
            "nov": np.array([c["novelty"] for c in comps])}


def decide_all(A: dict, p: S.Params) -> tuple[np.ndarray, np.ndarray]:
    conf = A["conf"]
    srt = np.sort(conf, axis=1)
    top, second = srt[:, -1], srt[:, -2]
    margin = np.where(top > 0, (top - second) / np.maximum(top, 1e-12), 0.0)
    hes = margin < p.margin_thr * (1 - p.kappa * A["sal"])
    delib = (hes | (A["nov"] > p.novelty_thr))
    if p.routing == "always_deliberate":
        delib = np.ones(len(conf), bool)
    elif p.routing == "always_reflex":
        delib = np.zeros(len(conf), bool)
    mb = p.mem_blend if p.use_memory else 0.0
    score = np.where(delib[:, None], (1 - mb) * A["expl"] + mb * A["mem"], conf)
    score = score / score.sum(1, keepdims=True)
    if p.prior_power:
        score = score / A["prior"] ** p.prior_power
        score = score / score.sum(1, keepdims=True)
    return score, delib.astype(int)       # path: 0 reflex, 1 deliberative


def comps_for(engine: S.SupportEngine, examples: list[dict]) -> list[dict]:
    return [engine.components(e) for e in examples]


def refresh_memory(engine: S.SupportEngine, comps: list[dict], examples: list[dict]) -> None:
    for c, e in zip(comps, examples):
        c.update(engine._memory_part(e))


# ----------------------------------------------------------------------------- baselines
def baseline_scores(train: list[dict], ex: list[dict]) -> dict[str, np.ndarray]:
    n = len(ex)
    ytr = np.array([SIX[e["strategy"]] for e in train])
    onehot = lambda ix: np.eye(NS)[ix]
    out = {}
    maj = np.bincount(ytr, minlength=NS).argmax()
    out["majority"] = np.tile(onehot(maj), (n, 1)) + 1e-6 * np.bincount(ytr, minlength=NS) / len(ytr)
    cnt_phase = defaultdict(lambda: np.zeros(NS))
    for e in train:
        cnt_phase[e["phase"]][SIX[e["strategy"]]] += 1
    out["phase_prior"] = np.stack([cnt_phase[e["phase"]] / cnt_phase[e["phase"]].sum() for e in ex])
    cnt_ep = defaultdict(lambda: np.zeros(NS)); cnt_e = defaultdict(lambda: np.zeros(NS))
    for e in train:
        cnt_ep[(e["emotion"], e["problem"])][SIX[e["strategy"]]] += 1
        cnt_e[e["emotion"]][SIX[e["strategy"]]] += 1
    g = np.bincount(ytr, minlength=NS).astype(float)
    rows = []
    for e in ex:
        v = cnt_ep.get((e["emotion"], e["problem"]))
        if v is None or v.sum() < 5:
            v = cnt_e.get(e["emotion"], g)
        rows.append(v / v.sum())
    out["p_strategy_given_emotion_problem"] = np.stack(rows)
    return out


class TfidfLR:
    """TF-IDF + multinomial logistic regression in NumPy (sklearn is not installed)."""

    def __init__(self, with_context: bool, n_feat: int = 3000):
        self.with_context, self.n_feat = with_context, n_feat

    @staticmethod
    def _text(e: dict) -> tuple[str, str]:
        recent = " ".join(c for _, c in e["history"][-6:])
        return e["last_seeker_text"], recent

    def _grams(self, text: str) -> list[str]:
        t = C.tokens(text)
        return t + [a + "_" + b for a, b in zip(t, t[1:])]

    def fit_vocab(self, train: list[dict]) -> None:
        self.vocab = []
        self.idf = []
        for blk in (0, 1):
            df = Counter()
            for e in train:
                df.update(set(self._grams(self._text(e)[blk])))
            keep = [t for t, c in df.most_common(self.n_feat // 2) if c >= 5]
            self.vocab.append({t: i for i, t in enumerate(keep)})
            self.idf.append(np.array([math.log((1 + len(train)) / (1 + df[t])) + 1 for t in keep], dtype=np.float32))
        self.emos = sorted({e["emotion"] for e in train}); self.probs = sorted({e["problem"] for e in train})

    def featurize(self, ex: list[dict]) -> np.ndarray:
        width = sum(len(v) for v in self.vocab) + (len(self.emos) + len(self.probs) + 3 + 2 if self.with_context else 0)
        X = np.zeros((len(ex), width), dtype=np.float32)
        for r, e in enumerate(ex):
            off = 0
            for blk in (0, 1):
                tf = Counter(t for t in self._grams(self._text(e)[blk]) if t in self.vocab[blk])
                if tf:
                    cols = np.array([self.vocab[blk][t] for t in tf]); vals = np.array(list(tf.values()), dtype=np.float32)
                    v = (1 + np.log(vals)) * self.idf[blk][cols]
                    X[r, off + cols] = v / np.linalg.norm(v)
                off += len(self.vocab[blk])
            if self.with_context:
                if e["emotion"] in self.emos: X[r, off + self.emos.index(e["emotion"])] = 1
                off += len(self.emos)
                if e["problem"] in self.probs: X[r, off + self.probs.index(e["problem"])] = 1
                off += len(self.probs)
                X[r, off + ["early", "mid", "late"].index(e["phase"])] = 1; off += 3
                X[r, off] = min(e["turn_index"], 60) / 60; X[r, off + 1] = ((e["initial_intensity"] or 3) - 1) / 4
        return X

    def fit(self, X: np.ndarray, y: np.ndarray, l2: float, epochs: int = 150, lr: float = 0.05) -> None:
        n, d = X.shape
        rng = np.random.default_rng(SEED)
        self.W = np.zeros((d, NS), dtype=np.float32); self.b = np.zeros(NS, dtype=np.float32)
        Y = np.eye(NS, dtype=np.float32)[y]
        m1 = [np.zeros_like(self.W), np.zeros_like(self.b)]; m2 = [np.zeros_like(self.W), np.zeros_like(self.b)]
        for t in range(1, epochs + 1):
            P = self.proba(X)
            gW = X.T @ (P - Y) / n + l2 * self.W; gb = (P - Y).mean(0)
            for i, (par, g) in enumerate(((self.W, gW), (self.b, gb))):
                m1[i] = 0.9 * m1[i] + 0.1 * g; m2[i] = 0.999 * m2[i] + 0.001 * g * g
                par -= lr * (m1[i] / (1 - 0.9 ** t)) / (np.sqrt(m2[i] / (1 - 0.999 ** t)) + 1e-8)

    def proba(self, X: np.ndarray) -> np.ndarray:
        z = X @ self.W + self.b
        z -= z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)


def fit_lr(train: list[dict], val: list[dict], with_context: bool, log: list | None = None) -> tuple[TfidfLR, float]:
    m = TfidfLR(with_context)
    m.fit_vocab(train)
    Xtr, Xva = m.featurize(train), m.featurize(val)
    ytr = np.array([SIX[e["strategy"]] for e in train]); yva = np.array([SIX[e["strategy"]] for e in val])
    best = (-1, None)
    for l2 in (1e-4, 1e-3, 1e-2):
        m.fit(Xtr, ytr, l2)
        acc = float((m.proba(Xva).argmax(1) == yva).mean())
        if log is not None:
            log.append({"model": "tfidf_lr_ctx" if with_context else "tfidf_lr_text", "l2": l2, "val_top1": acc})
        if acc > best[0]:
            best = (acc, l2)
    m.fit(Xtr, ytr, best[1])
    return m, best[1]



# ----------------------------------------------------------------------------- abstention and calibration
COVERAGES = (0.10, 0.14, 0.25, 0.50, 0.75, 1.00)


def selective(conf: np.ndarray, correct: np.ndarray) -> dict:
    """Risk-coverage: accuracy among the most confident share c of cases; AURC = mean selective risk."""
    order = np.argsort(-conf, kind="stable")
    cum = np.cumsum(correct[order]) / np.arange(1, len(conf) + 1)
    out = {"aurc": float((1 - cum).mean())}
    for c in COVERAGES:
        out[f"acc@{int(round(100 * c))}"] = float(cum[max(0, int(math.ceil(c * len(conf))) - 1)])
    return out


def selective_boot(conf, correct, conv_ix, n_conv, reps=1000, seed=SEED, cov_extra: float | None = None) -> dict:
    rng = np.random.default_rng(seed)
    members = [np.where(conv_ix == c)[0] for c in range(n_conv)]
    pt = selective(conf, correct)
    draws = []
    for _ in range(reps):
        ix = np.concatenate([members[c] for c in rng.integers(0, n_conv, n_conv)])
        draws.append(selective(conf[ix], correct[ix]))
    return {k: {"value": v, "ci": [float(np.percentile([d[k] for d in draws], 2.5)), float(np.percentile([d[k] for d in draws], 97.5))]}
            for k, v in pt.items()}


def selective_paired(conf_a, conf_b, correct_a, correct_b, conv_ix, n_conv, cov: float, reps=1000, seed=SEED) -> dict:
    """Accuracy of A minus B among each system's own top-`cov` most confident cases."""
    rng = np.random.default_rng(seed)
    members = [np.where(conv_ix == c)[0] for c in range(n_conv)]
    def acc_at(conf, correct):
        k = max(1, int(math.ceil(cov * len(conf))))
        return float(correct[np.argsort(-conf, kind="stable")[:k]].mean())
    d0 = acc_at(conf_a, correct_a) - acc_at(conf_b, correct_b)
    ds = []
    for _ in range(reps):
        ix = np.concatenate([members[c] for c in rng.integers(0, n_conv, n_conv)])
        ds.append(acc_at(conf_a[ix], correct_a[ix]) - acc_at(conf_b[ix], correct_b[ix]))
    ds = np.array(ds)
    return {"coverage": cov, "diff": float(d0), "ci": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))],
            "p_two_sided": float(min(1.0, max(2 * min((ds <= 0).mean(), (ds >= 0).mean()), 1 / reps)))}


def ece(prob: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf = prob.max(1); corr = (prob.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            tot += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return float(tot)


def nll(prob: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.maximum(prob[np.arange(len(y)), y], 1e-12)).mean())


def temper(prob: np.ndarray, T: float) -> np.ndarray:
    z = np.log(np.maximum(prob, 1e-12)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(prob_val: np.ndarray, y_val: np.ndarray) -> float:
    grid = np.exp(np.linspace(np.log(0.1), np.log(10), 80))
    return float(grid[int(np.argmin([nll(temper(prob_val, t), y_val) for t in grid]))])


# ----------------------------------------------------------------------------- tuning (validation only)
def tune(train, val, log: list) -> tuple[S.Params, float]:
    base = S.Params()
    truth_y = np.array([SIX[e["strategy"]] for e in val])
    acc = lambda score: float((score.argmax(1) == truth_y).mean())

    eng = S.load_engine(base)
    comps = comps_for(eng, val)
    # Stage 1: memory settings, evaluated on the always-deliberative path.
    best = (-1, None)
    for k, vw in itertools.product((10, 25, 50, 100), (0.0, 0.2, 0.4)):
        eng.p = replace(base, mem_k=k, mem_vad_weight=vw)
        refresh_memory(eng, comps, val)
        A = arrays_from(comps, eng.prior)
        for mb in (0.0, 0.25, 0.5, 0.75, 1.0):
            p = replace(eng.p, mem_blend=mb, routing="always_deliberate")
            a = acc(decide_all(A, p)[0])
            log.append({"stage": "memory", "mem_k": k, "mem_vad_weight": vw, "mem_blend": mb, "val_top1": a})
            if a > best[0]:
                best = (a, (k, vw, mb))
    k, vw, mb = best[1]
    cur = replace(base, mem_k=k, mem_vad_weight=vw, mem_blend=mb)
    # Stage 2: outcome blend in the KG edge weights (KG rebuilt from train each time).
    bo = (-1, None)
    for ob in (0.0, 0.15, 0.3, 0.5):
        e2 = S.load_engine(replace(cur, routing="always_deliberate"), outcome_blend=ob)
        c2 = comps_for(e2, val)
        a = acc(decide_all(arrays_from(c2, e2.prior), e2.p)[0])
        log.append({"stage": "outcome_blend", "outcome_blend": ob, "val_top1": a})
        if a > bo[0]:
            bo = (a, ob)
    ob = bo[1]
    eng = S.load_engine(cur, outcome_blend=ob)
    comps = comps_for(eng, val)
    A = arrays_from(comps, eng.prior)
    # Stage 3: routing thresholds.
    # Prior power first (always-deliberate), objective = mean of top-1 and macro-F1 so that the
    # tool is not rewarded for suggesting only the three most common strategies.
    def objective(score):
        pred = score.argmax(1)
        cm = np.zeros((NS, NS))
        np.add.at(cm, (truth_y, pred), 1)
        return 0.5 * (float((pred == truth_y).mean()) + macro_f1(cm)), float((pred == truth_y).mean())
    bg = (-1, None)
    for g in (0.0, 0.25, 0.5, 0.75, 1.0):
        p = replace(cur, prior_power=g, routing="always_deliberate")
        o, a = objective(decide_all(A, p)[0])
        log.append({"stage": "prior_power", "prior_power": g, "val_objective": o, "val_top1": a})
        if o > bg[0]:
            bg = (o, g)
    cur = replace(cur, prior_power=bg[1])
    br = (-1, None)
    for mt, nt, ka in itertools.product((0.0, 0.02, 0.05, 0.1, 0.15, 0.25, 0.4, 1e9), (0.3, 0.5, 0.7, 1.01), (0.0, 0.5, 1.0)):
        p = replace(cur, margin_thr=mt, novelty_thr=nt, kappa=ka)
        sc, pa = decide_all(A, p)
        o, a = objective(sc)
        log.append({"stage": "routing", "margin_thr": mt, "novelty_thr": nt, "kappa": ka,
                    "val_objective": o, "val_top1": a, "reflex_share": float(1 - pa.mean())})
        if o > br[0]:
            br = (o, (mt, nt, ka))
    mt, nt, ka = br[1]
    final = replace(cur, margin_thr=mt, novelty_thr=nt, kappa=ka)
    return final, ob


# ----------------------------------------------------------------------------- main
def make_system(train, graph_outcome_blend, params):
    return S.load_engine(params, outcome_blend=graph_outcome_blend)


def run_mpcs(engine, truth, ex, params, comps=None, gsets=None):
    comps = comps or comps_for(engine, ex)
    A = arrays_from(comps, engine.prior)
    score, path = decide_all(A, params)
    return score, path, per_conv_stats(truth, score, path, gsets)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("test", "val"), default="test")
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--no-curve", action="store_true")
    args = ap.parse_args()
    t_start = time.time()
    train, val = C.load_bench("train"), C.load_bench("val")
    ev = C.load_bench(args.split)
    truth = Truth(ev)
    results: dict = {"split": args.split, "seed": SEED, "n_train": len(train), "n_val": len(val), "n_eval": len(ev),
                     "n_eval_conversations": truth.n_conv}
    tlog: list = []

    # ---- tune on validation ----
    params, ob = tune(train, val, tlog)
    results["tuned"] = {"params": asdict(params), "outcome_blend": ob,
                        "val_objective_best": max(r["val_objective"] for r in tlog if r["stage"] == "routing")}
    results["tuning_log"] = tlog
    engine = S.load_engine(params, outcome_blend=ob)
    gs = gain_sets(engine, ev)
    comps = comps_for(engine, ev)

    systems: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    mpcs_score, mpcs_path, M_mpcs = run_mpcs(engine, truth, ev, params, comps, gs)
    systems["mpcs"] = (M_mpcs, mpcs_score)

    # ---- fixed single-path policies (same tuned settings, routing forced) ----
    for name, mode in (("fixed_exploratory_always", "always_deliberate"), ("fixed_confident_always", "always_reflex")):
        sc, pa, M = run_mpcs(engine, truth, ev, replace(params, routing=mode), comps, gs)
        systems[name] = (M, sc)

    # ---- simple baselines ----
    for name, sc in baseline_scores(train, ev).items():
        systems[name] = (per_conv_stats(truth, sc, None, gs), sc)

    # ---- supervised text classifiers ----
    lr_log: list = []
    val_scores: dict[str, np.ndarray] = {}
    vcomps = comps_for(engine, val)
    val_scores["mpcs"], _ = decide_all(arrays_from(vcomps, engine.prior), params)
    for name, ctx in (("tfidf_lr_text", False), ("tfidf_lr_text_context", True)):
        m, l2 = fit_lr(train, val, ctx, lr_log)
        sc = m.proba(m.featurize(ev))
        systems[name] = (per_conv_stats(truth, sc, None, gs), sc)
        val_scores[name] = m.proba(m.featurize(val))
        results.setdefault("lr_l2", {})[name] = l2
    results["lr_tuning_log"] = lr_log

    # ---- zero-shot LLM: only with a key in the environment; never hard-coded ----
    import os
    results["zero_shot_llm"] = "skipped: no ANTHROPIC_API_KEY / OPENAI_API_KEY in the environment" \
        if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY")) else "key found but not run (not implemented)"

    # ---- ablations (tuned values kept; not re-tuned) ----
    abl: dict[str, tuple] = {}
    for name, p2, ob2 in (
        ("no_memory", replace(params, use_memory=False, mem_blend=0.0), ob),
        ("no_kg_memory_only", replace(params, use_kg=False, routing="always_deliberate", mem_blend=1.0), ob),
        ("no_routing_always_deliberate", replace(params, routing="always_deliberate"), ob),
        ("no_outcome_gain_in_edges", params, 0.0),
        ("no_vad", replace(params, use_vad=False, mem_vad_weight=0.0), ob),
        ("no_phase", replace(params, w_phase=0.0), ob),
        ("no_prior_correction", replace(params, prior_power=0.0), ob),
    ):
        e2 = S.load_engine(p2, outcome_blend=ob2)
        sc, pa, M = run_mpcs(e2, truth, ev, p2, None, gs)
        abl[name] = (M, sc)
    systems_abl = abl

    # ---- metrics with bootstrap CIs ----
    results["systems"] = {k: bootstrap(v[0], args.reps) for k, v in systems.items()}
    results["ablations"] = {k: bootstrap(v[0], args.reps) for k, v in systems_abl.items()}
    results["chance_in_high_gain_set"] = 3 / NS
    # Share of human choices that fall in the high-gain set (reference for the MPCS value above).
    hum = np.eye(NS)[truth.y]
    results["human_in_high_gain_set"] = metrics_from(per_conv_stats(truth, hum, None, gs).sum(0))["in_high_gain_set"]

    # ---- paired test: MPCS vs the strongest non-MPCS system by top-1 ----
    others = {k: v for k, v in systems.items() if k not in ("mpcs",) and not k.startswith("fixed_")}
    best_other = max(others, key=lambda k: results["systems"][k]["top1"]["value"])
    results["main_comparison"] = {
        "best_baseline_by_top1": best_other,
        "mpcs_vs_best_baseline": paired(M_mpcs, systems[best_other][0], "top1"),
        "mpcs_vs_majority": paired(M_mpcs, systems["majority"][0], "top1"),
        "mpcs_vs_confident_always": paired(M_mpcs, systems["fixed_confident_always"][0], "top1"),
        "mpcs_vs_exploratory_always": paired(M_mpcs, systems["fixed_exploratory_always"][0], "top1"),
        "mpcs_vs_best_baseline_acc_delta_weighted": paired(M_mpcs, systems[best_other][0], "acc_delta_weighted"),
    }


    # ---- abstention and calibration: should the tool speak? ----
    correct = {k: (v[1].argmax(1) == truth.y).astype(float) for k, v in systems.items() if k in ("mpcs", "tfidf_lr_text", "tfidf_lr_text_context")}
    Ac = arrays_from(comps, engine.prior)
    srt = np.sort(Ac["conf"], axis=1)
    margin = np.where(srt[:, -1] > 0, (srt[:, -1] - srt[:, -2]) / np.maximum(srt[:, -1], 1e-12), 0.0)
    conf_sets = {"mpcs_score": mpcs_score.max(1), "mpcs_kg_margin": margin,
                 "tfidf_lr_text": systems["tfidf_lr_text"][1].max(1), "tfidf_lr_text_context": systems["tfidf_lr_text_context"][1].max(1)}
    corr_of = {"mpcs_score": correct["mpcs"], "mpcs_kg_margin": correct["mpcs"], "tfidf_lr_text": correct["tfidf_lr_text"],
               "tfidf_lr_text_context": correct["tfidf_lr_text_context"]}
    rng_conf = np.random.default_rng(SEED).random(truth.n)
    conf_sets["random_abstention"] = rng_conf; corr_of["random_abstention"] = correct["mpcs"]
    results["abstention"] = {k: selective_boot(conf_sets[k], corr_of[k], truth.conv_ix, truth.n_conv, args.reps) for k in conf_sets}
    cov = results["systems"]["mpcs"]["reflex_share"]["value"]
    results["abstention_paired"] = {
        "coverage_used": cov,
        "mpcs_kg_margin_vs_lr_ctx": selective_paired(conf_sets["mpcs_kg_margin"], conf_sets["tfidf_lr_text_context"], corr_of["mpcs_kg_margin"],
                                                     corr_of["tfidf_lr_text_context"], truth.conv_ix, truth.n_conv, cov, args.reps),
        "mpcs_score_vs_lr_ctx": selective_paired(conf_sets["mpcs_score"], conf_sets["tfidf_lr_text_context"], corr_of["mpcs_score"],
                                                 corr_of["tfidf_lr_text_context"], truth.conv_ix, truth.n_conv, 0.5, args.reps),
        "lr_ctx_vs_random_at_25": selective_paired(conf_sets["tfidf_lr_text_context"], conf_sets["random_abstention"], corr_of["tfidf_lr_text_context"],
                                                   corr_of["random_abstention"], truth.conv_ix, truth.n_conv, 0.25, args.reps),
        "mpcs_score_vs_random_at_25": selective_paired(conf_sets["mpcs_score"], conf_sets["random_abstention"], corr_of["mpcs_score"],
                                                       corr_of["random_abstention"], truth.conv_ix, truth.n_conv, 0.25, args.reps),
    }
    yval = np.array([SIX[e["strategy"]] for e in val])
    calib = {}
    for k, sc_test in (("mpcs", mpcs_score), ("tfidf_lr_text", systems["tfidf_lr_text"][1]), ("tfidf_lr_text_context", systems["tfidf_lr_text_context"][1])):
        T = fit_temperature(val_scores[k], yval)
        calib[k] = {"ece_raw": ece(sc_test, truth.y), "nll_raw": nll(sc_test, truth.y), "temperature_fit_on_val": T,
                    "ece_temperature_scaled": ece(temper(sc_test, T), truth.y), "nll_temperature_scaled": nll(temper(sc_test, T), truth.y),
                    "mean_confidence": float(sc_test.max(1).mean()), "accuracy": float((sc_test.argmax(1) == truth.y).mean())}
    results["calibration"] = calib
    results["_curves"] = {k: [float(selective(conf_sets[k], corr_of[k])[f"acc@{int(round(100 * c))}"]) for c in COVERAGES] for k in conf_sets}
    # full curve for the figure
    full = {}
    for k in conf_sets:
        order = np.argsort(-conf_sets[k], kind="stable")
        full[k] = (np.cumsum(corr_of[k][order]) / np.arange(1, truth.n + 1)).tolist()
    results["_risk_coverage_full"] = {k: v[::5] for k, v in full.items()}

    # ---- by phase, by path ----
    by_phase = {}
    for name in ("mpcs", "majority", "tfidf_lr_text_context"):
        sc = systems[name][1]
        by_phase[name] = {ph: float((sc[truth.phase == ph].argmax(1) == truth.y[truth.phase == ph]).mean()) for ph in ("early", "mid", "late")}
    results["accuracy_by_phase"] = by_phase
    results["by_path"] = {"reflex_share": results["systems"]["mpcs"]["reflex_share"], "reflex_acc": results["systems"]["mpcs"]["reflex_acc"],
                          "deliberative_acc": results["systems"]["mpcs"]["deliberative_acc"]}
    results["per_strategy_support"] = {s: int((truth.y == i).sum()) for i, s in enumerate(C.STRATEGIES)}
    pred = mpcs_score.argmax(1)
    cm = np.zeros((NS, NS), int)
    for a, b in zip(truth.y, pred):
        cm[a, b] += 1
    results["confusion_mpcs"] = {"labels": list(C.STRATEGIES), "matrix": cm.tolist()}
    cm_lr = np.zeros((NS, NS), int)
    for a, b in zip(truth.y, systems["tfidf_lr_text_context"][1].argmax(1)):
        cm_lr[a, b] += 1
    results["confusion_lr"] = {"labels": list(C.STRATEGIES), "matrix": cm_lr.tolist()}

    # ---- latency per query (final configuration, single process, with trace off) ----
    lat = {"reflex": [], "deliberative": [], "all": []}
    for e in ev:
        r = engine.predict(e, with_trace=False)
        lat[r["path"]].append(r["latency_ms"]); lat["all"].append(r["latency_ms"])
    results["latency_ms"] = {k: ({"n": len(v), "mean": float(np.mean(v)), "median": float(np.median(v)), "p95": float(np.percentile(v, 95))} if v else None)
                             for k, v in lat.items()}
    results["red_flag_activations"] = int(sum(engine.predict(e, with_trace=False)["red_flag"] for e in ev))

    # ---- learning curve: rebuild KG + memory + LR from a fraction of train conversations ----
    if not args.no_curve:
        convs = sorted({e["conv_id"] for e in train})
        curve = {}
        for frac in (0.10, 0.25, 0.50, 1.00):
            runs = []
            seeds = (0, 1, 2) if frac < 1 else (0,)
            for sd in seeds:
                rng = np.random.default_rng(100 + sd)
                keep = set(rng.choice(convs, size=max(1, int(frac * len(convs))), replace=False)) if frac < 1 else set(convs)
                sub = [e for e in train if e["conv_id"] in keep]
                graph, info = K.build(sub, {**json.loads((C.KG_DIR / "support_kg_stats.json").read_text(encoding="utf-8"))["params"], "outcome_blend": ob,
                                            "min_df": 10 if frac >= 0.5 else max(3, int(10 * frac * 2))})
                eng = S.SupportEngine(sub, graph, info["concept_vocab"], params)
                sc, pa, M = run_mpcs(eng, truth, ev, params, None, None)
                m = metrics_from(M.sum(0))
                lr, _ = None, None
                lrm = TfidfLR(True); lrm.fit_vocab(sub)
                Xs = lrm.featurize(sub); ys = np.array([SIX[e["strategy"]] for e in sub])
                lrm.fit(Xs, ys, results["lr_l2"]["tfidf_lr_text_context"])
                lacc = float((lrm.proba(lrm.featurize(ev)).argmax(1) == truth.y).mean())
                maj = np.bincount(ys, minlength=NS).argmax()
                runs.append({"mpcs_top1": m["top1"], "mpcs_macro_f1": m["macro_f1"], "lr_top1": lacc, "majority_top1": float((truth.y == maj).mean()),
                             "train_examples": len(sub)})
            curve[f"{int(frac * 100)}%"] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]} | {"draws": len(runs)}
        results["learning_curve"] = curve

    results["runtime_seconds"] = round(time.time() - t_start, 1)
    out = C.REPORTS / ("esconv_results.json" if args.split == "test" else "esconv_results_val_debug.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    import report_esconv as R
    R.write_all(results, args.split)
    print(json.dumps({k: results[k] for k in ("tuned", "main_comparison", "by_path", "latency_ms")}, indent=1)[:3500])


if __name__ == "__main__":
    main()
