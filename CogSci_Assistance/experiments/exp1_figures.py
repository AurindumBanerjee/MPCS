"""
Figures for Experiment 1, drawn only from the results JSON.

Run:  python CogSci_Assistance/experiments/exp1_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPORTS = Path(__file__).resolve().parent.parent / "reports"
RESULTS_PATH = REPORTS / "results" / "exp1_results.json"
FIGURES = REPORTS / "figures"

# First three categorical slots of a colour-blind-safe order.
STATIC, ADAPTIVE, NOGATE = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SOURCES = ("ESConv", "WildChat-1M", "Psych-101")
MIN_USERS = 10  # a turn index is plotted while at least this many streams reach it

plt.rcParams.update({
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300,
})


def trajectory_figure(res: dict, out: Path) -> None:
    sources = [s for s in SOURCES if s in res["summary"]]
    fig, axes = plt.subplots(1, len(sources), figsize=(7.0, 2.7), sharey=True)
    for ax, source in zip(np.atleast_1d(axes), sources):
        trajs = [u["threshold_trajectory"] for u in res["users"] if u["source"] == source]
        length = sorted((len(t) for t in trajs), reverse=True)
        horizon = length[min(MIN_USERS, len(length)) - 1]
        x = np.arange(1, horizon + 1)
        stats = np.array([
            np.percentile([t[i] for t in trajs if len(t) > i], [25, 50, 75]) for i in range(horizon)
        ])
        ax.fill_between(x, stats[:, 0], stats[:, 2], color=ADAPTIVE, alpha=0.18, lw=0)
        ax.plot(x, stats[:, 1], color=ADAPTIVE, lw=2, label="Adaptive: median (band: middle 50%)")
        ax.axhline(res["config"]["start_threshold"], color=STATIC, lw=2, label="Static")
        ax.set_title(f"{source} (n = {len(trajs)} streams)", fontsize=9)
        ax.set_xlabel("Turn in stream")
        ax.set_ylim(0.4, 1.03)
    np.atleast_1d(axes)[0].set_ylabel("Action threshold")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Action threshold over turns (steps appear where shorter streams end)", fontsize=10)
    fig.tight_layout(rect=(0, 0.09, 1, 0.98))
    fig.savefig(out)
    plt.close(fig)


def hesitation_figure(res: dict, out: Path) -> None:
    sources = [s for s in SOURCES if s in res["summary"]]
    conditions = (
        ("static", "Static", STATIC),
        ("adaptive", "Adaptive", ADAPTIVE),
        ("adaptive_nogate", "Adaptive, no reflex gate", NOGATE),
    )
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    width = 0.26
    for j, (key, label, colour) in enumerate(conditions):
        means, lows, highs = [], [], []
        for s in sources:
            h = res["summary"][s]["conditions"][key]["hesitation_rate"]
            means.append(100 * h["mean"])
            lows.append(100 * (h["mean"] - h["ci95"][0]))
            highs.append(100 * (h["ci95"][1] - h["mean"]))
        x = np.arange(len(sources)) + (j - 1) * (width + 0.015)
        ax.bar(x, means, width, color=colour, label=label,
               yerr=[lows, highs], error_kw={"ecolor": INK, "elinewidth": 0.9, "capsize": 2})
        for xi, m, hi in zip(x, means, highs):
            ax.annotate(f"{m:.1f}", (xi, m + hi), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(np.arange(len(sources)), sources)
    ax.set_ylabel("Hesitation rate (% of turns)")
    ax.set_title("Hesitation by condition (mean over streams, 95% bootstrap CI)", fontsize=10)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(1.0, ax.get_ylim()[1] * 1.15))
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def drift_figure(res: dict, out: Path) -> None:
    users = [u for u in res["users"] if u["source"] == "WildChat-1M"]
    start = res["config"]["start_threshold"]
    drift = np.array([u["threshold_trajectory"][-1] - start for u in users])
    panels = (
        ("Conversations per user (log scale)", [u["sessions"] for u in users], True),
        ("Mean logged reward of the user", [u["mean_data_reward"] for u in users], False),
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    for ax, (label, x, log) in zip(axes, panels):
        ax.scatter(x, drift, s=18, color=ADAPTIVE, edgecolor="white", linewidth=0.5)
        ax.axhline(0.0, color=MUTED, lw=0.9)
        if log:
            ax.set_xscale("log")
        ax.set_xlabel(label)
    axes[0].set_ylabel("Final threshold minus 0.5")
    fig.suptitle(f"Threshold drift per WildChat user (n = {len(users)}, no logged reward below 0.5)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def make(results: Path = RESULTS_PATH, out_dir: Path = FIGURES) -> list[Path]:
    res = json.loads(results.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        out_dir / "exp1_threshold_trajectory.png",
        out_dir / "exp1_hesitation.png",
        out_dir / "exp1_drift.png",
    ]
    trajectory_figure(res, paths[0])
    hesitation_figure(res, paths[1])
    if any(u["source"] == "WildChat-1M" for u in res["users"]):
        drift_figure(res, paths[2])
    return paths


if __name__ == "__main__":
    for path in make():
        print(path)
