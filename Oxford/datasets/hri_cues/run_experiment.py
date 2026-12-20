"""
HRI CUES (Zenodo 12588810, CC BY 4.0): 25 older adults talking with a companion robot in
Swedish; 590 exchanges, each scored 1-5 for conversational enjoyment by three annotators.

Why it is here: it is real human-AI companion interaction with an outcome signal that
includes low scores, which the earlier corpora lacked. So it can finally test the
over-reliance question (does sustained good feedback push the threshold down?) and give a
noise ceiling for how predictable a person's engagement is.

A. Rater reliability and noise ceiling.
B. Next-exchange enjoyment from the person's own history (leave-one-participant-out).
   global mean, running mean, persistence, Rescorla-Wagner, and an MPCS-style memory model
   (similar earlier situations, with decay) blended with Rescorla-Wagner.
C. Threshold replay through the unmodified MPCS engine, with the experiment-1 conditions
   (static / adaptive / adaptive without the reflex gate) on real, mixed enjoyment rewards.

The text is Swedish and some accented letters are already corrupted in the released file;
NRC VAD (English) is not applied. Affect inputs come from the previous exchange's score only.

Run:  python Oxford/datasets/hri_cues/run_experiment.py
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parents[1] / "shared"))
sys.path.insert(0, str(ROOT / "CogSci_Assistance" / "experiments"))
sys.path.insert(0, str(ROOT / "CogSci_Assistance"))
import memlib as M  # noqa: E402

RAW = HERE / "raw" / "HRICUES_Dataset_Exchanges.csv"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)


def load() -> dict[str, dict]:
    rows = list(csv.reader(open(RAW, encoding="utf-8-sig"), delimiter=";"))[1:]
    by: dict[str, list] = defaultdict(list)
    for r in rows:
        by[r[0]].append((int(r[1]), r[4], [float(x) for x in r[5:8]]))
    out = {}
    for p, v in by.items():
        v.sort(key=lambda x: x[0])
        sc = np.array([x[2] for x in v])  # (T, 3)
        out[p] = {"text": [x[1] for x in v], "ann": sc, "y": sc.mean(axis=1)}
    return out


def rank(x):
    x = np.asarray(x, float)
    o = x.argsort(kind="mergesort")
    r = np.empty(len(x))
    sx = x[o]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a, b) -> float:
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def qwk(a, b, lo=1, hi=5) -> float:
    a, b = np.rint(a).astype(int), np.rint(b).astype(int)
    k = hi - lo + 1
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[x - lo, y - lo] += 1
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    return float(1 - (W * O).sum() / (W * E).sum())


# ----------------------------------------------------------------------------- B: predictors
def tfidf_vecs(texts: list[str], idf: dict[str, float]):
    vs = []
    for t in texts:
        c = Counter(M.tokens(t))
        v = {w: idf.get(w, 1.0) for w in c}
        n = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vs.append({w: x / n for w, x in v.items()})
    return vs


def cos(a: dict, b: dict) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(x * b.get(w, 0.0) for w, x in a.items())


def predict_seq(y, vecs, g, alpha, beta=0.0, lam=0.98, k=5, use_text=True):
    """Predictions for y[1:], using only y[:t] and the text of exchanges before t.
    Returns arrays (rw, mem, final) aligned with y[1:]."""
    T = len(y)
    p = g
    rw_pred, mem_pred, final = [], [], []
    for t in range(1, T):
        p = p + alpha * (y[t - 1] - p)               # Rescorla-Wagner state after seeing y[t-1]
        m = None
        if beta > 0 and t >= 3:
            q = t - 1                                  # what just happened
            cand = []
            for i in range(0, t - 2):                  # earlier situations whose follow-up y[i+1] is known
                s = cos(vecs[q], vecs[i]) if use_text else 1.0
                cand.append((s * (lam ** (q - i)), y[i + 1]))
            cand.sort(key=lambda x: -x[0])
            top = cand[:k]
            wsum = sum(w for w, _ in top)
            if wsum > 1e-9:
                m = sum(w * v for w, v in top) / wsum
        rw_pred.append(p)
        mem_pred.append(m if m is not None else p)
        final.append((1 - beta) * p + beta * (m if m is not None else p))
    return np.array(rw_pred), np.array(mem_pred), np.array(final)


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def fit_grid(train: list[str], D, idfs, grid, use_text=True):
    best, best_e = None, 1e9
    for alpha, beta, lam in grid:
        err, n = 0.0, 0
        g = np.mean(np.concatenate([D[p]["y"] for p in train]))
        for p in train:
            y = D[p]["y"]
            _, _, f = predict_seq(y, D[p]["vecs"], g, alpha, beta, lam, use_text=use_text)
            err += float(np.sum((f - y[1:]) ** 2))
            n += len(f)
        if err / n < best_e:
            best, best_e = (alpha, beta, lam), err / n
    return best


def exp_B(D) -> dict:
    parts = sorted(D)
    idf_n = Counter()
    docs = [t for p in parts for t in D[p]["text"]]
    for t in docs:
        idf_n.update(set(M.tokens(t)))
    idf = {w: math.log(1 + len(docs) / c) for w, c in idf_n.items()}
    for p in parts:
        D[p]["vecs"] = tfidf_vecs(D[p]["text"], idf)
    alphas = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    full_grid = [(a, b, l) for a in alphas for b in (0.0, 0.25, 0.5, 0.75) for l in (1.0, 0.98, 0.9)]
    rw_grid = [(a, 0.0, 1.0) for a in alphas]
    per = defaultdict(list)
    chosen = []
    names = ["global_mean", "running_mean", "persistence", "rescorla_wagner", "mpcs_memory", "mpcs_memory_no_decay",
             "mpcs_memory_recency_only", "mpcs_memory_k1", "mpcs_memory_k10"]
    for held in parts:
        train = [p for p in parts if p != held]
        g = float(np.mean(np.concatenate([D[p]["y"] for p in train])))
        y = D[held]["y"]
        vecs = D[held]["vecs"]
        tgt = y[1:]
        a_rw = fit_grid(train, D, None, rw_grid)[0]
        a, b, l = fit_grid(train, D, None, full_grid)
        a_nd, b_nd, _ = fit_grid(train, D, None, [(a_, b_, 1.0) for a_ in alphas for b_ in (0.0, 0.25, 0.5, 0.75)])
        a_ro, b_ro, l_ro = fit_grid(train, D, None, full_grid, use_text=False)
        chosen.append({"held_out": held, "alpha_rw": a_rw, "alpha": a, "beta": b, "lambda": l})
        preds = {
            "global_mean": np.full(len(tgt), g),
            "running_mean": np.array([y[:t].mean() if t > 0 else g for t in range(1, len(y))]),
            "persistence": y[:-1],
            "rescorla_wagner": predict_seq(y, vecs, g, a_rw)[2],
            "mpcs_memory": predict_seq(y, vecs, g, a, b, l)[2],
            "mpcs_memory_no_decay": predict_seq(y, vecs, g, a_nd, b_nd, 1.0)[2],
            "mpcs_memory_recency_only": predict_seq(y, vecs, g, a_ro, b_ro, l_ro, use_text=False)[2],
            "mpcs_memory_k1": predict_seq(y, vecs, g, a, b, l, k=1)[2],
            "mpcs_memory_k10": predict_seq(y, vecs, g, a, b, l, k=10)[2],
        }
        for n_, pr in preds.items():
            per[n_].append({"rmse": rmse(pr, tgt), "mae": float(np.mean(np.abs(pr - tgt))),
                            "spearman": spearman(pr, tgt), "n": len(tgt)})
    res = {"models": {}, "paired_vs_rescorla_wagner": {}, "fitted": chosen}
    for n_ in names:
        r = [x["rmse"] for x in per[n_]]
        sp = [x["spearman"] for x in per[n_] if x["spearman"] == x["spearman"]]
        res["models"][n_] = {"rmse_mean_over_participants": M.boot_ci(r), "mae_mean": M.boot_ci([x["mae"] for x in per[n_]]),
                             "spearman_mean": M.boot_ci(sp), "participants": len(r)}
    for n_ in names:
        if n_ != "rescorla_wagner":
            res["paired_vs_rescorla_wagner"][n_] = M.paired_boot([x["rmse"] for x in per[n_]],
                                                                 [x["rmse"] for x in per["rescorla_wagner"]])
    return res


# ----------------------------------------------------------------------------- C: engine replay
def make_events(p: str, d: dict) -> list[dict]:
    y = d["y"]
    T = len(y)
    ev = []
    for t in range(T):
        prev = y[t - 1] if t else 3.0
        jump = abs(y[t - 1] - y[t - 2]) if t >= 2 else 0.0
        val = "high" if prev >= 4 else "low" if prev <= 2 else "medium"
        aro = "high" if jump >= 1.5 else "medium" if jump >= 0.5 else "low"
        emo = "positive" if prev >= 4 else "distress" if prev <= 2 else "neutral"
        phase = "early" if t < T / 3 else "mid" if t < 2 * T / 3 else "late"
        ev.append({"event_id": f"{p}_{t}", "user_id": p, "session_id": p, "source_dataset": "HRI-CUES",
                   "percept": {"text_affect": {"emotion_label": emo, "valence_bin": val, "arousal_bin": aro},
                               "context": {"domain": "companion_robot", "problem_type": "open_domain_chat"},
                               "interaction": {"turn_phase": phase, "intensity_bin": val}},
                   "reward": float((y[t] - 1) / 4), "action": "observe"})
    return ev


def exp_C(D, seeds=3) -> dict:
    import exp1_threshold as X
    out = {"participants": {}, "conditions": X.CONDITIONS}
    for p in sorted(D):
        events = make_events(p, D[p])
        entry = {"turns": len(events), "mean_reward": float(np.mean([e["reward"] for e in events])),
                 "share_reward_below_0.5": float(np.mean([e["reward"] < 0.5 for e in events])), "conditions": {}}
        for cond in X.CONDITIONS:
            runs = [X.run_stream(events, cond, s) for s in range(seeds)]
            th = runs[0]["thresholds"]
            entry["conditions"][cond] = {
                "final_threshold": float(th[-1]), "drift": float(th[-1] - X.START_THRESHOLD),
                "thresholds": [round(x, 4) for x in th],
                "hesitation_rate": float(np.mean([np.mean(r["hesitated"]) for r in runs])),
                "reflex_activations": int(sum(runs[0]["reflex"])),
                "same_across_seeds": all(r["thresholds"] == runs[0]["thresholds"] for r in runs)}
        out["participants"][p] = entry
    P = out["participants"]
    mr = [P[p]["mean_reward"] for p in P]
    drift = [P[p]["conditions"]["adaptive"]["drift"] for p in P]
    out["summary"] = {
        "participants": len(P),
        "share_rewards_below_0.5": float(np.mean([P[p]["share_reward_below_0.5"] for p in P])),
        "drift_adaptive": M.boot_ci(drift), "drift_static": M.boot_ci([P[p]["conditions"]["static"]["drift"] for p in P]),
        "participants_threshold_up": int(sum(d > 0 for d in drift)), "participants_threshold_down": int(sum(d < 0 for d in drift)),
        "hesitation_static": M.boot_ci([P[p]["conditions"]["static"]["hesitation_rate"] for p in P]),
        "hesitation_adaptive": M.boot_ci([P[p]["conditions"]["adaptive"]["hesitation_rate"] for p in P]),
        "hesitation_nogate": M.boot_ci([P[p]["conditions"]["adaptive_nogate"]["hesitation_rate"] for p in P]),
        "reflex_activations_adaptive_total": int(sum(P[p]["conditions"]["adaptive"]["reflex_activations"] for p in P)),
        "reflex_activations_nogate_total": int(sum(P[p]["conditions"]["adaptive_nogate"]["reflex_activations"] for p in P)),
        "spearman_mean_reward_vs_drift": spearman(mr, drift),
    }
    # bootstrap CI over participants for the rank correlation
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(mr), size=(2000, len(mr)))
    bs = [spearman(np.array(mr)[i], np.array(drift)[i]) for i in idx]
    bs = [x for x in bs if x == x]
    out["summary"]["spearman_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    # per-step response of the threshold to the reward just received (adaptive condition)
    dth, rew = [], []
    for p in P:
        th = np.array([X.START_THRESHOLD] + P[p]["conditions"]["adaptive"]["thresholds"])
        r = np.array([e["reward"] for e in make_events(p, D[p])])
        dth.extend(np.diff(th).tolist())
        rew.extend(r.tolist())
    dth, rew = np.array(dth), np.array(rew)
    bins = [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)]
    out["summary"]["threshold_step_by_reward_bin"] = [
        {"reward": f"[{lo}, {min(hi, 1.0)}{']' if hi > 1 else ')'}", "n": int(((rew >= lo) & (rew < hi)).sum()),
         "mean_threshold_change": float(dth[(rew >= lo) & (rew < hi)].mean()) if ((rew >= lo) & (rew < hi)).any() else None}
        for lo, hi in bins]
    return out


def main() -> None:
    D = load()
    n_ex = sum(len(d["y"]) for d in D.values())
    allann = np.concatenate([d["ann"] for d in D.values()])
    pair_r = [float(np.corrcoef(allann[:, i], allann[:, j])[0, 1]) for i, j in ((0, 1), (0, 2), (1, 2))]
    pair_k = [qwk(allann[:, i], allann[:, j]) for i, j in ((0, 1), (0, 2), (1, 2))]
    rbar = float(np.mean(pair_r))
    rel3 = 3 * rbar / (1 + 2 * rbar)
    vs_rest = [rmse(allann[:, i], np.delete(allann, i, axis=1).mean(axis=1)) for i in range(3)]
    A = {"participants": len(D), "exchanges": n_ex, "exchanges_per_participant": [len(d["y"]) for d in D.values()],
         "score_distribution": {str(int(k)): int(v) for k, v in sorted(Counter(allann.ravel()).items())},
         "mean_score_distribution_share_le_2": float(np.mean(np.concatenate([d["y"] for d in D.values()]) <= 2.0)),
         "pairwise_pearson": pair_r, "pairwise_quadratic_kappa": pair_k,
         "reliability_of_mean_of_3_spearman_brown": rel3, "ceiling_correlation": math.sqrt(rel3),
         "rmse_single_annotator_vs_mean_of_other_two": float(np.mean(vs_rest))}
    print("A", A)
    B_ = exp_B(D)
    for n_, v in B_["models"].items():
        print("B", n_, [round(x, 3) for x in v["rmse_mean_over_participants"]])
    C = exp_C(D)
    print("C", json.dumps(C["summary"], indent=0)[:1500])
    json.dump({"data": {"source": "Zenodo 12588810", "license": "CC BY 4.0", "language": "Swedish"},
               "A_reliability": A, "B_prediction": B_, "C_engine_replay": C},
              open(OUT / "hri_cues_results.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
