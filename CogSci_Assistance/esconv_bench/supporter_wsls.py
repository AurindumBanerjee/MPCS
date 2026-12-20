"""
Do human supporters behave like win-stay-lose-shift on the seeker's feedback? (CogSci avenue 4)

Unit: a triple in one ESConv conversation: supporter turn t (strategy s_t) -> the very next
turn is a seeker turn carrying `annotation.feedback` (1-5) -> the very next turn is a
supporter turn (strategy s_t+1). "Stay" = s_t+1 == s_t.

Questions
  1. Is P(stay) higher after good feedback than after poor feedback?
  2. Is that more than what the strategy itself explains? Some strategies simply repeat
     (e.g. Question), so the comparison is also made (a) as excess over each previous
     strategy's own stay rate, and (b) by a permutation test that shuffles feedback
     within previous strategy.
  3. Does knowing the feedback help predict the next strategy on held-out conversations
     (benchmark train/test split), beyond the previous strategy alone?

Descriptive statistics use all 1,300 conversations (nothing is tuned); the prediction
comparison fits on the train split and scores the test split.

Run:  python CogSci_Assistance/esconv_bench/supporter_wsls.py
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

RAW = C.ROOT / "datasets" / "raw" / "ESConv.json"
SEED = 0
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
S_IX = {s: i for i, s in enumerate(C.STRATEGIES)}


def triples():
    convs = json.loads(RAW.read_text(encoding="utf-8"))
    split = json.loads((C.PROCESSED / "esconv_split.json").read_text(encoding="utf-8"))
    where = {c: s for s in ("train", "val", "test") for c in split[s]}
    rows = []
    for ci, conv in enumerate(convs):
        cid = f"esconv_{ci:04d}"
        d = conv["dialog"]
        for i in range(len(d) - 2):
            a, b, c = d[i], d[i + 1], d[i + 2]
            if a["speaker"] != "supporter" or b["speaker"] != "seeker" or c["speaker"] != "supporter":
                continue
            fb = (b.get("annotation") or {}).get("feedback")
            if fb is None:
                continue
            s0, s1 = a["annotation"]["strategy"], c["annotation"]["strategy"]
            rows.append({"conv": cid, "split": where[cid], "prev": s0, "next": s1, "fb": int(fb), "stay": int(s0 == s1),
                         "turn": i, "route_prev": C.ROUTE_OF[s0], "route_next": C.ROUTE_OF[s1]})
    return rows


def boot_conv(rows, stat, reps=2000):
    rng = np.random.default_rng(SEED)
    by = defaultdict(list)
    for r in rows:
        by[r["conv"]].append(r)
    ids = list(by)
    pt = stat(rows)
    ds = []
    for _ in range(reps):
        samp = [r for c in rng.integers(0, len(ids), len(ids)) for r in by[ids[c]]]
        ds.append(stat(samp))
    ds = np.array(ds, dtype=float)
    return {"value": pt, "ci": [float(np.nanpercentile(ds, 2.5)), float(np.nanpercentile(ds, 97.5))]}


def stay_rate(rows, pred):
    sel = [r["stay"] for r in rows if pred(r)]
    return float(np.mean(sel)) if sel else float("nan")


def make_stats(win_pred, lose_pred):
    def diff(rows):
        return stay_rate(rows, win_pred) - stay_rate(rows, lose_pred)

    def excess_diff(rows):
        base = defaultdict(list)
        for r in rows:
            base[r["prev"]].append(r["stay"])
        rate = {k: np.mean(v) for k, v in base.items()}
        ex = lambda p: np.mean([r["stay"] - rate[r["prev"]] for r in rows if p(r)])
        return float(ex(win_pred) - ex(lose_pred))
    return diff, excess_diff


def permutation(rows, win_pred, lose_pred, reps=5000):
    rng = np.random.default_rng(SEED)
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["prev"]].append(i)
    fb = np.array([r["fb"] for r in rows]); stay = np.array([r["stay"] for r in rows])
    def d(fbv):
        w = np.array([win_pred({"fb": f}) for f in fbv]); l = np.array([lose_pred({"fb": f}) for f in fbv])
        return stay[w].mean() - stay[l].mean()
    obs = d(fb)
    null = []
    for _ in range(reps):
        sh = fb.copy()
        for ix in groups.values():
            ix = np.array(ix); sh[ix] = fb[rng.permutation(ix)]
        null.append(d(sh))
    null = np.array(null)
    return {"observed_diff": float(obs), "null_mean": float(null.mean()), "p_two_sided": float(max((np.abs(null) >= abs(obs)).mean(), 1 / reps))}


def predict_next(train, test):
    """Held-out next-strategy models: previous strategy only vs previous strategy + win/lose."""
    def fit(key):
        tab = defaultdict(lambda: np.ones(8) * 0.5)           # add-0.5 smoothing
        for r in train:
            tab[key(r)][S_IX[r["next"]]] += 1
        return tab
    out = {}
    glob = np.ones(8) * 0.5
    for r in train:
        glob[S_IX[r["next"]]] += 1
    models = {"global_prior": lambda r: None,
              "previous_strategy": lambda r: r["prev"],
              "previous_strategy_and_feedback_win_lose": lambda r: (r["prev"], r["fb"] >= 4),
              "previous_strategy_and_feedback_5_levels": lambda r: (r["prev"], r["fb"])}
    for name, key in models.items():
        tab = fit(key)
        nll, acc, per = [], [], []
        for r in test:
            v = tab[key(r)] if name != "global_prior" else glob
            p = v / v.sum()
            ll = -math.log(p[S_IX[r["next"]]])
            nll.append(ll); acc.append(int(p.argmax() == S_IX[r["next"]])); per.append((r["conv"], ll, acc[-1]))
        out[name] = {"nll": float(np.mean(nll)), "top1": float(np.mean(acc)), "n": len(test), "_per": per}
    return out


def main():
    rows = triples()
    n_conv = len({r["conv"] for r in rows})
    res = {"n_triples": len(rows), "n_conversations": n_conv, "feedback_counts": dict(sorted(Counter(r["fb"] for r in rows).items())),
           "overall_stay_rate": float(np.mean([r["stay"] for r in rows]))}
    res["stay_by_previous_strategy"] = {s: {"stay_rate": stay_rate(rows, lambda r, s=s: r["prev"] == s),
                                            "n": sum(r["prev"] == s for r in rows)} for s in C.STRATEGIES}
    res["stay_by_feedback"] = {str(f): {"n": sum(r["fb"] == f for r in rows),
                                        "stay": boot_conv(rows, lambda rs, f=f: stay_rate(rs, lambda r: r["fb"] == f), 1000)}
                               for f in range(1, 6)}
    defs = {"win_4plus_vs_lose_3minus": (lambda r: r["fb"] >= 4, lambda r: r["fb"] <= 3),
            "win_5_vs_lose_3minus": (lambda r: r["fb"] == 5, lambda r: r["fb"] <= 3),
            "win_4plus_vs_lose_2minus": (lambda r: r["fb"] >= 4, lambda r: r["fb"] <= 2)}
    res["win_lose"] = {}
    for name, (w, l) in defs.items():
        diff, exdiff = make_stats(w, l)
        res["win_lose"][name] = {
            "n_win": sum(w(r) for r in rows), "n_lose": sum(l(r) for r in rows),
            "stay_after_win": stay_rate(rows, w), "stay_after_lose": stay_rate(rows, l),
            "stay_difference": boot_conv(rows, diff), "excess_over_strategy_rate_difference": boot_conv(rows, exdiff),
            "permutation_within_previous_strategy": permutation(rows, w, l),
        }
    # where do supporters go after poor feedback? (route of next strategy)
    tab = {}
    for grp, p in (("win_4plus", lambda r: r["fb"] >= 4), ("lose_3minus", lambda r: r["fb"] <= 3)):
        sel = [r for r in rows if p(r) and not r["stay"]]
        tab[grp] = {"n_switches": len(sel), **{k: float(np.mean([r["route_next"] == k for r in sel])) for k in C.ROUTES}}
    res["route_of_next_strategy_given_switch"] = tab
    # Held-out prediction
    train = [r for r in rows if r["split"] == "train"]; test = [r for r in rows if r["split"] == "test"]
    pr = predict_next(train, test)
    res["held_out"] = {"n_train": len(train), "n_test": len(test)}
    base = {c: (l, a) for c, l, a in pr["previous_strategy"]["_per"]}
    by_conv_test = defaultdict(list)
    for name, v in pr.items():
        res["held_out"][name] = {k: x for k, x in v.items() if k != "_per"}
    rng = np.random.default_rng(SEED)
    convs = sorted({r["conv"] for r in test})
    idx = defaultdict(list)
    for j, (c, l, a) in enumerate(pr["previous_strategy"]["_per"]):
        idx[c].append(j)
    def paired(name_a, name_b, k):
        A = np.array([x[k] for x in pr[name_a]["_per"] and [(c, l, a) for c, l, a in pr[name_a]["_per"]]] if False else [t[1 if k == "nll" else 2] for t in pr[name_a]["_per"]])
        B = np.array([t[1 if k == "nll" else 2] for t in pr[name_b]["_per"]])
        d0 = float(A.mean() - B.mean()); ds = []
        for _ in range(2000):
            ix = np.concatenate([idx[convs[c]] for c in rng.integers(0, len(convs), len(convs))])
            ds.append(A[ix].mean() - B[ix].mean())
        return {"diff": d0, "ci": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]}
    res["held_out"]["nll_with_feedback_minus_prev_only"] = paired("previous_strategy_and_feedback_win_lose", "previous_strategy", "nll")
    res["held_out"]["top1_with_feedback_minus_prev_only"] = paired("previous_strategy_and_feedback_win_lose", "previous_strategy", "acc")
    res["held_out"]["nll_prev_only_minus_global"] = paired("previous_strategy", "global_prior", "nll")
    out = C.REPORTS / "esconv_supporter_wsls.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    figure(res)
    write_md(res)
    print(json.dumps({k: res[k] for k in ("n_triples", "overall_stay_rate", "win_lose", "held_out")}, indent=1)[:4500])


def figure(res):
    fig, ax = plt.subplots(figsize=(5.8, 4.0), dpi=150)
    for f in range(1, 6):
        e = res["stay_by_feedback"][str(f)]
        v, (lo, hi) = e["stay"]["value"], e["stay"]["ci"]
        ax.bar(f, 100 * v, color=BLUE, width=0.6)
        ax.errorbar(f, 100 * v, yerr=[[100 * (v - lo)], [100 * (hi - v)]], color=INK, capsize=4, lw=1)
        ax.text(f, 100 * hi + 1.2, f"n={e['n']}", ha="center", fontsize=8, color=MUTED)
    ax.axhline(100 * res["overall_stay_rate"], color=ORANGE, lw=1.5, ls="--")
    ax.text(5.45, 100 * res["overall_stay_rate"] + 1, "all feedback", color=ORANGE, fontsize=8, ha="right")
    ax.set_xlabel("Seeker feedback on the supporter's last message (1 = low, 5 = high)", color=INK)
    ax.set_ylabel("Supporter repeats the same strategy (%)", color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_title("Stay probability by seeker feedback (95% CI over conversations)", fontsize=10, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(C.REPORTS / "figures" / "esconv_supporter_wsls.png"); plt.close(fig)


def write_md(res):
    pc = lambda x: f"{100 * x:.1f}"
    ci = lambda d, s=100: f"{s * d['value']:+.1f} [{s * d['ci'][0]:+.1f}, {s * d['ci'][1]:+.1f}]"
    L = ["# Do supporters win-stay-lose-shift on seeker feedback? (ESConv)\n",
         "Numbers come from `CogSci_Assistance/esconv_bench/supporter_wsls.py` and `esconv_supporter_wsls.json`. Unit: supporter turn, then a seeker turn that carries a feedback score, then the next supporter turn. "
         "'Stay' means the next supporter strategy equals the previous one. Descriptive statistics use all conversations; intervals are 95% bootstrap CIs over conversations.\n",
         f"{res['n_triples']} such triples from {res['n_conversations']} conversations; overall stay rate {pc(res['overall_stay_rate'])}%. Feedback counts: {res['feedback_counts']}.\n",
         "## Stay rate by feedback\n", "| Feedback | n | Stay (%) |", "|---|---|---|"]
    for f, e in res["stay_by_feedback"].items():
        L.append(f"| {f} | {e['n']} | {pc(e['stay']['value'])} [{pc(e['stay']['ci'][0])}, {pc(e['stay']['ci'][1])}] |")
    L += ["\n## Win versus lose\n", "| Definition | n win / lose | Stay after win (%) | Stay after lose (%) | Difference (points) | Excess over the strategy's own stay rate, difference (points) | Permutation p (within previous strategy) |", "|---|---|---|---|---|---|---|"]
    for k, v in res["win_lose"].items():
        L.append(f"| {k} | {v['n_win']} / {v['n_lose']} | {pc(v['stay_after_win'])} | {pc(v['stay_after_lose'])} | {ci(v['stay_difference'])} | {ci(v['excess_over_strategy_rate_difference'])} | {v['permutation_within_previous_strategy']['p_two_sided']:.4f} |")
    L += ["\n## Stay rate by previous strategy (why the control matters)\n", "| Previous strategy | n | Stay (%) |", "|---|---|---|"]
    for s, v in res["stay_by_previous_strategy"].items():
        L.append(f"| {s} | {v['n']} | {pc(v['stay_rate'])} |")
    L += ["\n## Where supporters go when they switch (route of the next strategy)\n", "| After | switches | reflect | deliberate | intervene | others |", "|---|---|---|---|---|---|"]
    for g, v in res["route_of_next_strategy_given_switch"].items():
        L.append(f"| {g} | {v['n_switches']} | " + " | ".join(pc(v[r]) for r in C.ROUTES) + " |")
    h = res["held_out"]
    L += [f"\n## Held-out prediction of the next strategy (fit on {h['n_train']} train triples, scored on {h['n_test']} test triples)\n", "| Model | NLL per triple | Top-1 (%) |", "|---|---|---|"]
    for k in ("global_prior", "previous_strategy", "previous_strategy_and_feedback_win_lose", "previous_strategy_and_feedback_5_levels"):
        L.append(f"| {k} | {h[k]['nll']:.3f} | {pc(h[k]['top1'])} |")
    d = h["nll_with_feedback_minus_prev_only"]; a = h["top1_with_feedback_minus_prev_only"]; g = h["nll_prev_only_minus_global"]
    L.append(f"\nAdding win/lose feedback to the previous strategy changes NLL by {d['diff']:+.4f} [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}] (negative is better) and top-1 by {100 * a['diff']:+.2f} points [{100 * a['ci'][0]:+.2f}, {100 * a['ci'][1]:+.2f}]. "
             f"Previous strategy alone against the global prior: NLL {g['diff']:+.4f} [{g['ci'][0]:+.4f}, {g['ci'][1]:+.4f}].\n")
    L.append("Caveats: feedback is given on about 38% of seeker turns and is skewed to 4 and 5, so poor-feedback cells are small; supporters were crowd workers following a helping-skills guide, not experienced counsellors; a supporter may stay because the seeker is still on the same topic, not because of the feedback. The figure is `figures/esconv_supporter_wsls.png`.")
    (C.REPORTS / "ESCONV_SUPPORTER_WSLS.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
