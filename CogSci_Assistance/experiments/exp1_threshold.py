"""
Experiment 1: static vs adaptive action threshold, by replay of real user streams.

Conditions
  static           adaptation disabled (learning_rate = 0, threshold stays 0.5)
  adaptive         the engine as it is
  adaptive_nogate  adaptive, with every reflex rule removed

Every user stream is replayed with each of the seeds. The logged reward is fed
back as `manual_reward`, so the engine learns from the data and not from itself.

Two properties of this replay matter when reading the results:
  * the reward and the novelty of a turn do not depend on the action MPCS picks,
    so the threshold trajectory is the same for every seed, and the same with or
    without the reflex gate;
  * reflex routing depends only on the percept, so recall and precision against
    `reflex_target` do not depend on the threshold at all.

The dataset's `mode` column is never read. `reflex_target` is only a target.

Run:  python CogSci_Assistance/experiments/exp1_threshold.py --workers 4
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import cogsci_mpcs_runner as R  # noqa: E402
import exp1_figures  # noqa: E402

E = R.E
REPORTS = HERE.parent / "reports"
RESULTS_PATH = REPORTS / "results" / "exp1_results.json"
CONDITIONS = ("static", "adaptive", "adaptive_nogate")
SOURCES = ("ESConv", "WildChat-1M", "Psych-101")
LEARNING_RATE = 0.04  # the runner's default
START_THRESHOLD = 0.5


def run_stream(events: list[dict], condition: str, seed: int) -> dict:
    """Replay one user stream under one condition and one seed."""
    R.configure_mpcs_for_cogsci()
    if condition == "adaptive_nogate":
        E.REFLEX_RULES[:] = []
        E.REFLEX_RULE_LABELS[:] = []
    cfg = E.EngineConfig(
        top_k=5,
        time_decay=0.98,
        learning_rate=0.0 if condition == "static" else LEARNING_RATE,
    )
    state = E.init_state(cfg=cfg, profile="balanced")
    memory = E.MemorySystem()
    rng = random.Random(f"{seed}:{events[0]['user_id']}")

    thresholds, hesitated, reflex, matched = [], [], [], []
    for i, ev in enumerate(events):
        out = E.cognitive_step(
            ev["percept"], i, state, memory, cfg=cfg,
            manual_reward=ev["reward"], rng=rng,
        )
        thresholds.append(state["action_threshold"])
        hesitated.append(out["hesitated"])
        reflex.append(out["mode"] == "REFLEXIVE")
        matched.append(out["action"] == ev["action"])
    return {
        "thresholds": thresholds,
        "hesitated": hesitated,
        "reflex": reflex,
        "matched": matched,
    }


def run_user(job: tuple[list[dict], int]) -> dict:
    events, n_seeds = job
    out: dict = {
        "user_id": events[0]["user_id"],
        "source": events[0]["source_dataset"],
        "turns": len(events),
        "sessions": len({e["session_id"] for e in events}),
        "mean_data_reward": statistics.fmean(e["reward"] for e in events),
        "reflex_target": [e.get("reflex_target") for e in events],
        "conditions": {},
    }
    for cond in CONDITIONS:
        runs = [run_stream(events, cond, s) for s in range(n_seeds)]
        matched_rewards = [
            [e["reward"] for e, m in zip(events, r["matched"]) if m] for r in runs
        ]
        pooled = [x for xs in matched_rewards for x in xs]
        out["conditions"][cond] = {
            "thresholds": [round(t, 4) for t in runs[0]["thresholds"]],
            "threshold_same_across_seeds": all(
                r["thresholds"] == runs[0]["thresholds"] for r in runs
            ),
            "hesitation_rate": statistics.fmean(
                sum(r["hesitated"]) / len(events) for r in runs
            ),
            "reflex_flags": [int(x) for x in runs[0]["reflex"]],
            "reflex_activations": sum(runs[0]["reflex"]),
            "match_rate": statistics.fmean(
                sum(r["matched"]) / len(events) for r in runs
            ),
            "matched_reward_sum": sum(pooled),
            "matched_reward_n": len(pooled),
        }
    return out


def boot_ci(values, stat=np.mean, n_boot: int = 10000, seed: int = 0) -> list[float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    draws = stat(values[idx], axis=1)
    return [round(float(x), 4) for x in np.percentile(draws, [2.5, 97.5])]


def mean_ci(values) -> dict:
    return {"mean": round(float(np.mean(values)), 4), "ci95": boot_ci(values)}


def paired_effect(a, b) -> dict:
    """Effect of b relative to a, paired by user."""
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    sd = d.std(ddof=1) if len(d) > 1 else 0.0
    return {
        "mean_difference": round(float(d.mean()), 4),
        "ci95": boot_ci(d),
        "cohens_dz": round(float(d.mean() / sd), 3) if sd > 0 else None,
        "n_users": len(d),
    }


def ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    out = np.empty(len(x))
    out[order] = np.arange(len(x))
    for v in np.unique(x):
        tie = x == v
        out[tie] = out[tie].mean()
    return out


def spearman(x, y) -> dict:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)

    def rho(ix):
        a, b = ranks(x[ix]), ranks(y[ix])
        if a.std() == 0 or b.std() == 0:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    if len(x) < 3:
        return {"rho": None, "ci95": None, "n": len(x)}
    rng = np.random.default_rng(0)
    draws = [rho(rng.integers(0, len(x), len(x))) for _ in range(2000)]
    point = rho(np.arange(len(x)))
    if math.isnan(point):
        return {"rho": None, "ci95": None, "n": len(x)}
    return {
        "rho": round(point, 3),
        "ci95": [round(float(v), 3) for v in np.nanpercentile(draws, [2.5, 97.5])],
        "n": len(x),
    }


def routing_scores(users: list[dict], cond: str, n_boot: int = 10000) -> dict:
    """Recall and precision of reflex routing, bootstrapped over users."""
    counts = []
    for u in users:
        pairs = [
            (f, t) for f, t in zip(u["conditions"][cond]["reflex_flags"], u["reflex_target"])
            if t is not None
        ]
        counts.append((
            sum(1 for f, t in pairs if f and t),
            sum(1 for f, t in pairs if f and not t),
            sum(1 for f, t in pairs if t and not f),
            len(pairs),
        ))
    c = np.asarray(counts, dtype=float)
    tp, fp, fn, n = c.sum(axis=0)
    rng = np.random.default_rng(0)
    sums = c[rng.integers(0, len(c), size=(n_boot, len(c)))].sum(axis=1)

    def ratio(num, den):
        if den == 0:
            return {"value": None, "ci95": None, "numerator": int(num), "denominator": 0}
        return {"value": round(float(num / den), 4), "numerator": int(num), "denominator": int(den)}

    recall, precision = ratio(tp, tp + fn), ratio(tp, tp + fp)
    for out, col in ((recall, 2), (precision, 1)):
        if out["value"] is not None:
            den = sums[:, 0] + sums[:, col]
            draws = sums[den > 0, 0] / den[den > 0]
            out["ci95"] = [round(float(v), 4) for v in np.percentile(draws, [2.5, 97.5])]
    return {
        "labelled_turns": int(n),
        "positives": int(tp + fn),
        "activations": int(tp + fp),
        "base_rate": round(float((tp + fn) / n), 4) if n else None,
        "recall": recall,
        "precision": precision,
    }


def summarise(users: list[dict]) -> dict:
    out: dict = {}
    for source in (*SOURCES, "assistant_streams"):
        group = [
            u for u in users
            if (u["source"] == source) or (source == "assistant_streams" and u["source"] != "Psych-101")
        ]
        if not group:
            continue
        block: dict = {
            "users": len(group),
            "turns": sum(u["turns"] for u in group),
            "data_mean_reward": round(
                sum(u["mean_data_reward"] * u["turns"] for u in group) / sum(u["turns"] for u in group), 4
            ),
            "share_turns_reward_above_half": None,
            "conditions": {},
        }
        for cond in CONDITIONS:
            c = [u["conditions"][cond] for u in group]
            block["conditions"][cond] = {
                "hesitation_rate": mean_ci([x["hesitation_rate"] for x in c]),
                "match_rate": mean_ci([x["match_rate"] for x in c]),
                "reward_on_matched_turns": round(
                    sum(x["matched_reward_sum"] for x in c) / max(1, sum(x["matched_reward_n"] for x in c)), 4
                ),
                "reflex_activations": sum(x["reflex_activations"] for x in c),
                "final_threshold": mean_ci([x["thresholds"][-1] for x in c]),
            }
        get = lambda cond, key: [u["conditions"][cond][key] for u in group]
        block["effects"] = {
            "hesitation_adaptive_minus_static": paired_effect(
                get("static", "hesitation_rate"), get("adaptive", "hesitation_rate")),
            "hesitation_nogate_minus_adaptive": paired_effect(
                get("adaptive", "hesitation_rate"), get("adaptive_nogate", "hesitation_rate")),
            "match_rate_adaptive_minus_static": paired_effect(
                get("static", "match_rate"), get("adaptive", "match_rate")),
        }
        drift = [u["conditions"]["adaptive"]["thresholds"][-1] - START_THRESHOLD for u in group]
        block["drift"] = {
            "mean": mean_ci(drift),
            "users_drifting_down": sum(1 for d in drift if d < 0),
            "users_drifting_up": sum(1 for d in drift if d > 0),
            "users_at_ceiling": sum(1 for d in drift if d >= 1.0 - START_THRESHOLD - 1e-9),
            "spearman_with_sessions": spearman([u["sessions"] for u in group], drift),
            "spearman_with_turns": spearman([u["turns"] for u in group], drift),
            "spearman_with_mean_reward": spearman([u["mean_data_reward"] for u in group], drift),
        }
        if source != "Psych-101":
            block["reflex_routing"] = {c: routing_scores(group, c) for c in ("adaptive", "adaptive_nogate")} \
                if any(t is not None for u in group for t in u["reflex_target"]) else None
        out[source] = block
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--data", type=Path, default=R.DEFAULT_DATASET_PATH)
    ap.add_argument("--out", type=Path, default=RESULTS_PATH)
    ap.add_argument("--max-users", type=int, default=None, help="Per source, for a quick check.")
    args = ap.parse_args()

    events = R.load_events(args.data)
    streams: dict[str, list[dict]] = {}
    for ev in events:
        streams.setdefault(ev["user_id"], []).append(ev)
    for s in streams.values():
        s.sort(key=lambda e: e["step"])
    selected = list(streams.values())
    if args.max_users:
        selected = [
            s for src in SOURCES
            for s in [x for x in selected if x[0]["source_dataset"] == src][: args.max_users]
        ]
    # Longest first so the workers stay evenly loaded.
    jobs = [(s, args.seeds) for s in sorted(selected, key=len, reverse=True)]

    users = []
    with Pool(args.workers) as pool:
        for n, res in enumerate(pool.imap_unordered(run_user, jobs, chunksize=1), 1):
            users.append(res)
            if n % 50 == 0:
                print(f"{n}/{len(jobs)} streams", flush=True)
    users.sort(key=lambda u: (u["source"], u["user_id"]))

    summary = summarise(users)
    for src, block in summary.items():
        src_users = [u for u in users if src == u["source"] or (src == "assistant_streams" and u["source"] != "Psych-101")]
        rewards = [e["reward"] for u in src_users for e in streams[u["user_id"]]]
        block["share_turns_reward_above_half"] = round(sum(r > 0.5 for r in rewards) / len(rewards), 4)

    payload = {
        "config": {
            "seeds": args.seeds, "learning_rate": LEARNING_RATE, "start_threshold": START_THRESHOLD,
            "top_k": 5, "time_decay": 0.98, "profile": "balanced", "data": args.data.name,
        },
        "threshold_identical_across_seeds": all(
            c["threshold_same_across_seeds"] for u in users for c in u["conditions"].values()
        ),
        "threshold_identical_with_and_without_gate": all(
            u["conditions"]["adaptive"]["thresholds"] == u["conditions"]["adaptive_nogate"]["thresholds"]
            for u in users
        ),
        "summary": summary,
        "users": [
            {
                "user_id": u["user_id"], "source": u["source"], "turns": u["turns"],
                "sessions": u["sessions"], "mean_data_reward": round(u["mean_data_reward"], 4),
                "threshold_trajectory": u["conditions"]["adaptive"]["thresholds"],
                "hesitation_rate": {c: round(u["conditions"][c]["hesitation_rate"], 4) for c in CONDITIONS},
                "reflex_activations": u["conditions"]["adaptive"]["reflex_activations"],
            }
            for u in users
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in payload if k != "users"}, indent=2))
    if args.out == RESULTS_PATH:
        for path in exp1_figures.make():
            print(path)


if __name__ == "__main__":
    main()
