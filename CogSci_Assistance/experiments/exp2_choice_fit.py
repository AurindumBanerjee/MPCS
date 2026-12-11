"""
Experiment 2: next-choice prediction on Psych-101, fitted per participant.

Models
  random      every observed option equally likely (0 parameters)
  wsls        win-stay-lose-shift (p_stay_after_win, p_shift_after_loss)
  q           Rescorla-Wagner / Q-learning, no stimulus (alpha, beta)
  q_stim      Q-learning with one table per exact stimulus string (alpha, beta)
  mpcs        MPCS memory-based action values over all stored episodes
              (alpha = learning rate, gamma = decay, beta = inverse temperature)
  mpcs_top5   the same, retrieving as the engine does: the 5 most similar
              episodes per action, ties going to the oldest

MPCS action value for option a at trial t, over stored episodes i < t that chose a:
    w_i  = similarity(stimulus_t, stimulus_i) * gamma ** (t - i)
    mean = sum(w_i r_i) / sum(w_i)
    V(a) = 0.5 + (1 - exp(-alpha * sum(w_i))) * (mean - 0.5)
    P(a) = softmax(beta * V)
Similarity is the Jaccard overlap of the words shown before the choice. It never
sees the outcome of the trial being predicted.

Parameters are fitted by maximum likelihood on the first 75% of each
participant's trials. The last 25% are held out: negative log-likelihood (NLL)
and accuracy are reported on them, while AIC and BIC use the training trials.

Run:  python CogSci_Assistance/experiments/exp2_choice_fit.py
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = ROOT / "datasets" / "processed" / "mpcs_cogsci_sample.jsonl"
RESULTS_PATH = HERE.parent / "reports" / "results" / "exp2_results.json"

MODELS = ("random", "wsls", "q", "q_stim", "mpcs", "mpcs_top5")
N_PARAMS = {"random": 0, "wsls": 2, "q": 2, "q_stim": 2, "mpcs": 3, "mpcs_top5": 3}
TRAIN_FRACTION = 0.75
MIN_TRIALS = 20
MAX_OPTIONS = 10
TOP_K = 5

sigmoid = lambda x: 1.0 / (1.0 + math.exp(-x))
logit = lambda p: math.log(p / (1.0 - p))


def softmax_rows(v: np.ndarray) -> np.ndarray:
    v = v - v.max(axis=1, keepdims=True)
    p = np.exp(v)
    return p / p.sum(axis=1, keepdims=True)


class Participant:
    def __init__(self, trials: list[dict]):
        stimuli = [t["stimulus"] for t in trials]
        tokens = [frozenset(re.findall(r"[a-z0-9]+", s.lower())) for s in stimuli]
        choices = [t["raw_strategy"].split(":", 1)[1] for t in trials]
        self.options = sorted(set(choices))
        self.k = len(self.options)
        self.c = np.array([self.options.index(c) for c in choices])
        self.r = np.array([t["reward"] for t in trials], dtype=float)
        self.n = len(trials)
        self.n_train = int(math.floor(self.n * TRAIN_FRACTION))
        keys: dict[str, int] = {}
        self.stim = [keys.setdefault(s, len(keys)) for s in stimuli]
        self.n_stim = len(keys)

        n = self.n
        sim = np.zeros((n, n))
        for t in range(n):
            for i in range(t):
                union = len(tokens[t] | tokens[i])
                sim[t, i] = len(tokens[t] & tokens[i]) / union if union else 1.0
        idx = np.arange(n)
        self.age = np.maximum(idx[:, None] - idx[None, :], 0).astype(float)
        past = (idx[None, :] < idx[:, None])
        # mem[a][t, i]: similarity of episode i to trial t, if i is past and chose a.
        self.mem = np.stack([sim * (past & (self.c[None, :] == a)) for a in range(self.k)])
        self.mem_top = np.zeros_like(self.mem)
        for a in range(self.k):
            for t in range(n):
                cand = np.nonzero(self.c[:t] == a)[0]
                keep = cand[np.argsort(-sim[t, cand], kind="stable")][:TOP_K]
                self.mem_top[a, t, keep] = sim[t, keep]


def probs_mpcs(p: Participant, theta, mem: np.ndarray) -> np.ndarray:
    alpha, gamma, beta = math.exp(theta[0]), sigmoid(theta[1]), math.exp(theta[2])
    w = mem * np.power(gamma, p.age)[None, :, :]
    total = w.sum(axis=2)
    mean = np.divide(w @ p.r, total, out=np.full_like(total, 0.5), where=total > 0)
    v = 0.5 + (1.0 - np.exp(-alpha * total)) * (mean - 0.5)
    return softmax_rows(beta * v.T)


def probs_q(p: Participant, theta, by_stimulus: bool) -> np.ndarray:
    alpha, beta = sigmoid(theta[0]), math.exp(theta[1])
    q = np.full((p.n_stim if by_stimulus else 1, p.k), 0.5)
    v = np.empty((p.n, p.k))
    for t in range(p.n):
        s = p.stim[t] if by_stimulus else 0
        v[t] = q[s]
        q[s, p.c[t]] += alpha * (p.r[t] - q[s, p.c[t]])
    return softmax_rows(beta * v)


def probs_wsls(p: Participant, theta) -> np.ndarray:
    stay_win, shift_loss = theta
    out = np.full((p.n, p.k), 1.0 / p.k)
    for t in range(1, p.n):
        prev = p.c[t - 1]
        stay = stay_win if p.r[t - 1] >= 0.5 else 1.0 - shift_loss
        out[t] = (1.0 - stay) / (p.k - 1)
        out[t, prev] = stay
    return out


def nll(probs: np.ndarray, p: Participant, lo: int, hi: int) -> float:
    chosen = probs[np.arange(lo, hi), p.c[lo:hi]]
    return float(-np.log(np.clip(chosen, 1e-12, 1.0)).sum())


def nelder_mead(f, x0, step=0.8, iters=150, tol=1e-6):
    x0 = np.asarray(x0, dtype=float)
    simplex = [x0] + [x0 + step * np.eye(len(x0))[i] for i in range(len(x0))]
    vals = [f(x) for x in simplex]
    for _ in range(iters):
        order = np.argsort(vals)
        simplex, vals = [simplex[i] for i in order], [vals[i] for i in order]
        if vals[-1] - vals[0] < tol:
            break
        centre = np.mean(simplex[:-1], axis=0)
        refl = centre + (centre - simplex[-1])
        fr = f(refl)
        if fr < vals[0]:
            exp = centre + 2.0 * (centre - simplex[-1])
            fe = f(exp)
            simplex[-1], vals[-1] = (exp, fe) if fe < fr else (refl, fr)
        elif fr < vals[-2]:
            simplex[-1], vals[-1] = refl, fr
        else:
            con = centre + 0.5 * (simplex[-1] - centre)
            fc = f(con)
            if fc < vals[-1]:
                simplex[-1], vals[-1] = con, fc
            else:
                simplex = [simplex[0]] + [simplex[0] + 0.5 * (x - simplex[0]) for x in simplex[1:]]
                vals = [vals[0]] + [f(x) for x in simplex[1:]]
    best = int(np.argmin(vals))
    return simplex[best], vals[best]


def fit(f, grid: list[list[float]], bounds: list[tuple[float, float]]):
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    clipped = lambda x: f(np.clip(x, lo, hi))
    points = np.array(np.meshgrid(*grid)).reshape(len(grid), -1).T
    starts = sorted(points, key=clipped)[:2]
    results = [nelder_mead(clipped, s) for s in starts]
    x, _ = min(results, key=lambda r: r[1])
    return np.clip(x, lo, hi)


def fit_participant(p: Participant) -> dict:
    n_tr = p.n_train
    probs, params = {}, {}
    probs["random"] = np.full((p.n, p.k), 1.0 / p.k)

    stays = p.c[1:n_tr] == p.c[: n_tr - 1]
    wins = p.r[: n_tr - 1] >= 0.5
    # Smoothed proportions are the maximum-likelihood estimates (add-half).
    ws = (stays[wins].sum() + 0.5) / (wins.sum() + 1.0)
    ls = ((~stays)[~wins].sum() + 0.5) / ((~wins).sum() + 1.0)
    probs["wsls"] = probs_wsls(p, (ws, ls))
    params["wsls"] = {"p_stay_after_win": ws, "p_shift_after_loss": ls}

    q_grid = [[logit(a) for a in (0.05, 0.2, 0.5, 0.9)], [math.log(b) for b in (0.5, 2, 6, 15)]]
    q_bounds = [(-7.0, 7.0), (math.log(0.01), math.log(100))]
    for name, by_stim in (("q", False), ("q_stim", True)):
        x = fit(lambda t: nll(probs_q(p, t, by_stim), p, 0, n_tr), q_grid, q_bounds)
        probs[name] = probs_q(p, x, by_stim)
        params[name] = {"alpha": sigmoid(x[0]), "beta": math.exp(x[1])}

    m_grid = [
        [math.log(a) for a in (0.1, 1.0, 10.0)],
        [logit(g) for g in (0.6, 0.9, 0.99)],
        [math.log(b) for b in (1, 4, 12)],
    ]
    m_bounds = [(math.log(1e-3), math.log(100)), (-7.0, 7.0), (math.log(0.01), math.log(100))]
    for name, mem in (("mpcs", p.mem), ("mpcs_top5", p.mem_top)):
        x = fit(lambda t: nll(probs_mpcs(p, t, mem), p, 0, n_tr), m_grid, m_bounds)
        probs[name] = probs_mpcs(p, x, mem)
        params[name] = {"alpha": math.exp(x[0]), "gamma": sigmoid(x[1]), "beta": math.exp(x[2])}

    out = {}
    n_test = p.n - n_tr
    for name in MODELS:
        train = nll(probs[name], p, 0, n_tr)
        held = probs[name][n_tr:]
        best = np.isclose(held, held.max(axis=1, keepdims=True), rtol=1e-9, atol=1e-12)
        acc = float((best[np.arange(n_test), p.c[n_tr:]] / best.sum(axis=1)).mean())
        k = N_PARAMS[name]
        out[name] = {
            "train_nll": train,
            "test_nll_per_trial": nll(probs[name], p, n_tr, p.n) / n_test,
            "test_accuracy": acc,
            "aic": 2 * k + 2 * train,
            "bic": k * math.log(n_tr) + 2 * train,
            "params": {key: round(float(v), 4) for key, v in params.get(name, {}).items()},
        }
    return out


def boot_ci(d: np.ndarray, n_boot: int = 10000) -> list[float]:
    rng = np.random.default_rng(0)
    draws = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return [round(float(v), 4) for v in np.percentile(draws, [2.5, 97.5])]


def aggregate(rows: list[dict]) -> dict:
    out = {"participants": len(rows), "trials": sum(r["trials"] for r in rows), "models": {}}
    for name in MODELS:
        m = [r["fits"][name] for r in rows]
        out["models"][name] = {
            "test_nll_per_trial": round(float(np.mean([x["test_nll_per_trial"] for x in m])), 4),
            "test_accuracy": round(float(np.mean([x["test_accuracy"] for x in m])), 4),
            "aic_sum": round(float(sum(x["aic"] for x in m)), 1),
            "bic_sum": round(float(sum(x["bic"] for x in m)), 1),
            "best_by_aic": sum(1 for r in rows if min(MODELS, key=lambda k: r["fits"][k]["aic"]) == name),
            "best_by_bic": sum(1 for r in rows if min(MODELS, key=lambda k: r["fits"][k]["bic"]) == name),
        }
    return out


def experiment_table(by_experiment: dict) -> str:
    """Held-out NLL per trial / accuracy for every experiment and model."""
    lines = [
        "# Experiment 2: held-out NLL per trial / accuracy, by experiment",
        "",
        "Written by `exp2_choice_fit.py`. Lower NLL is better.",
        "",
        "| Experiment | n | " + " | ".join(MODELS) + " |",
        "| :--- | ---: | " + " | ".join("---:" for _ in MODELS) + " |",
    ]
    for name, block in by_experiment.items():
        cells = [
            f"{block['models'][m]['test_nll_per_trial']:.3f} / {block['models'][m]['test_accuracy']:.2f}"
            for m in MODELS
        ]
        lines.append(f"| {name} | {block['participants']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=RESULTS_PATH)
    ap.add_argument("--max-participants", type=int, default=None)
    args = ap.parse_args()

    streams: dict[str, list[dict]] = defaultdict(list)
    with args.data.open(encoding="utf-8") as fh:
        for line in fh:
            ev = json.loads(line)
            if ev["source_dataset"] == "Psych-101":
                streams[ev["user_id"]].append(ev)

    rows, skipped = [], defaultdict(int)
    for uid, trials in sorted(streams.items())[: args.max_participants]:
        trials.sort(key=lambda e: e["step"])
        k = len({t["raw_strategy"] for t in trials})
        if len(trials) < MIN_TRIALS:
            skipped["fewer_than_min_trials"] += 1
            continue
        if not 2 <= k <= MAX_OPTIONS:
            skipped["options_outside_2_to_10"] += 1
            continue
        p = Participant(trials)
        rows.append({
            "user_id": uid, "experiment": trials[0]["context"], "trials": p.n,
            "options": p.k, "unique_stimuli": p.n_stim, "fits": fit_participant(p),
        })
        if len(rows) % 20 == 0:
            print(f"{len(rows)} participants fitted", flush=True)

    by_exp: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_exp[r["experiment"]].append(r)

    overall = aggregate(rows)
    compare = {}
    for a, b in (("mpcs", "q"), ("mpcs", "q_stim"), ("mpcs", "wsls"), ("mpcs", "random"), ("mpcs_top5", "mpcs")):
        d = np.array([r["fits"][a]["test_nll_per_trial"] - r["fits"][b]["test_nll_per_trial"] for r in rows])
        sd = d.std(ddof=1)
        compare[f"{a}_minus_{b}"] = {
            "test_nll_per_trial_difference": round(float(d.mean()), 4),
            "ci95": boot_ci(d),
            "cohens_dz": round(float(d.mean() / sd), 3) if sd > 0 else None,
            "participants_favouring_first": int((d < 0).sum()),
        }

    payload = {
        "config": {"train_fraction": TRAIN_FRACTION, "min_trials": MIN_TRIALS,
                   "max_options": MAX_OPTIONS, "top_k": TOP_K, "data": args.data.name},
        "skipped": dict(skipped),
        "overall": overall,
        "comparisons": compare,
        "by_experiment": {e: aggregate(v) for e, v in sorted(by_exp.items())},
        "participants": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    args.out.with_name(args.out.stem.replace("_results", "") + "_by_experiment.md").write_text(
        experiment_table(payload["by_experiment"]), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("skipped", "overall", "comparisons")}, indent=2))


if __name__ == "__main__":
    main()
