"""Write ESCONV_RESULTS.md and the figures from the results dict produced by evaluate.py."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
FIG = C.REPORTS / "figures"

NAMES = {
    "mpcs": "MPCS (Support KG + routing)",
    "fixed_exploratory_always": "Fixed: exploratory path always",
    "fixed_confident_always": "Fixed: confident path always",
    "majority": "Majority strategy",
    "phase_prior": "Phase prior",
    "p_strategy_given_emotion_problem": "p(strategy given emotion, problem)",
    "tfidf_lr_text": "TF-IDF + LR (text only)",
    "tfidf_lr_text_context": "TF-IDF + LR (text + context)",
    "no_memory": "MPCS without memory",
    "no_kg_memory_only": "MPCS without KG (memory only)",
    "no_routing_always_deliberate": "MPCS without routing (always deliberate)",
    "no_outcome_gain_in_edges": "MPCS without outcome gain in edge weights",
    "no_vad": "MPCS without VAD",
    "no_phase": "MPCS without turn-position phase",
    "no_prior_correction": "MPCS without prior correction",
}


def fmt(m: dict, key: str, pct: bool = True) -> str:
    v = m[key]["value"]; lo, hi = m[key]["ci"]
    if v is None or v != v:
        return "n/a"
    f = (lambda x: f"{100 * x:.1f}") if pct else (lambda x: f"{x:.3f}")
    return f"{f(v)} [{f(lo)}, {f(hi)}]"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)


def figures(res: dict, tag: str) -> list[str]:
    FIG.mkdir(parents=True, exist_ok=True)
    files = []
    # 1. confusion matrix (row-normalised) for MPCS
    cm = np.array(res["confusion_mpcs"]["matrix"], float)
    labels = [l.replace(" and ", " &\n").replace("Restatement or ", "Restatement/\n").replace("Providing ", "Providing\n").replace("Reflection of ", "Reflection\nof ") for l in res["confusion_mpcs"]["labels"]]
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=150)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=max(0.5, norm.max()))
    ax.set_xticks(range(8)); ax.set_yticks(range(8)); ax.set_xticklabels(labels, fontsize=7, rotation=45, ha="right"); ax.set_yticklabels(labels, fontsize=7)
    for i in range(8):
        for j in range(8):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if norm[i, j] > 0.3 else INK)
    ax.set_xlabel("MPCS top-1 strategy", color=INK); ax.set_ylabel("Human supporter strategy", color=INK)
    ax.set_title(f"Strategy confusion, ESConv {res['split']} split (row-normalised, n={res['n_eval']})", fontsize=10, color=INK, loc="left")
    fig.tight_layout(); p = FIG / f"esconv_confusion{tag}.png"; fig.savefig(p); plt.close(fig); files.append(p.name)

    # 2. accuracy by path
    s = res["systems"]["mpcs"]
    fig, ax = plt.subplots(figsize=(5.6, 4.0), dpi=150)
    vals = [("Reflex path", s["reflex_acc"], BLUE), ("Deliberative path", s["deliberative_acc"], ORANGE), ("All cases", s["top1"], AQUA)]
    for i, (name, m, col) in enumerate(vals):
        v, (lo, hi) = m["value"], m["ci"]
        ax.bar(i, 100 * v, color=col, width=0.55)
        if lo is not None:
            ax.errorbar(i, 100 * v, yerr=[[100 * (v - lo)], [100 * (hi - v)]], color=INK, capsize=4, lw=1)
        ax.text(i, 100 * (hi if hi else v) + 1, f"{100 * v:.1f}%", ha="center", fontsize=9, color=INK)
    share = s["reflex_share"]["value"]
    ax.set_xticks(range(3)); ax.set_xticklabels([f"Reflex path\n({100 * share:.0f}% of cases)", f"Deliberative path\n({100 * (1 - share):.0f}% of cases)", "All cases"], fontsize=9)
    ax.set_ylabel("Top-1 strategy accuracy (%)", color=INK); style(ax)
    ax.set_title(f"MPCS accuracy by route, {res['split']} split (95% CI over conversations)", fontsize=10, color=INK, loc="left")
    fig.tight_layout(); p = FIG / f"esconv_accuracy_by_path{tag}.png"; fig.savefig(p); plt.close(fig); files.append(p.name)

    # 3. accuracy by turn phase
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    series = [("mpcs", "MPCS", BLUE), ("tfidf_lr_text_context", "TF-IDF + LR (text + context)", ORANGE), ("majority", "Majority strategy", AQUA)]
    x = np.arange(3); w = 0.26
    for k, (key, name, col) in enumerate(series):
        v = [100 * res["accuracy_by_phase"][key][ph] for ph in ("early", "mid", "late")]
        ax.bar(x + (k - 1) * w, v, w * 0.92, color=col, label=name)
    ax.set_xticks(x); ax.set_xticklabels(["Early third", "Middle third", "Late third"])
    ax.set_ylabel("Top-1 strategy accuracy (%)", color=INK); style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.12), ncol=3)
    ax.set_title(f"Strategy accuracy by position in the conversation, {res['split']} split", fontsize=10, color=INK, loc="left")
    fig.tight_layout(); p = FIG / f"esconv_accuracy_by_phase{tag}.png"; fig.savefig(p); plt.close(fig); files.append(p.name)
    # 4. risk-coverage
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    n = len(res["_risk_coverage_full"]["mpcs_score"])
    xs = np.linspace(0, 1, n + 1)[1:]
    spec = [("mpcs_kg_margin", "MPCS, KG margin (its routing signal)", BLUE, "-"), ("mpcs_score", "MPCS, top score", BLUE, "--"),
            ("tfidf_lr_text_context", "TF-IDF + LR (text + context), max prob", ORANGE, "-"), ("tfidf_lr_text", "TF-IDF + LR (text only), max prob", AQUA, "-"),
            ("random_abstention", "Random abstention", MUTED, ":")]
    for key, name, col, ls in spec:
        ax.plot(xs[2:], 100 * np.array(res["_risk_coverage_full"][key])[2:], color=col, ls=ls, lw=1.8, label=name)
    ax.set_xlabel("Coverage: share of turns on which the tool speaks (most confident first)", color=INK)
    ax.set_ylabel("Top-1 accuracy on those turns (%)", color=INK); style(ax)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.set_title(f"Accuracy against coverage, {res['split']} split", fontsize=10, color=INK, loc="left")
    fig.tight_layout(); p = FIG / f"esconv_risk_coverage{tag}.png"; fig.savefig(p); plt.close(fig); files.append(p.name)
    return files


def write_all(res: dict, split: str) -> None:
    tag = "" if split == "test" else "_val_debug"
    files = figures(res, tag)
    L = []
    L.append(f"# ESConv strategy benchmark: results ({split} split)\n")
    L.append("Task: predict the human supporter's next helping-skills strategy from the dialogue so far. All numbers come from "
             "`CogSci_Assistance/esconv_bench/evaluate.py` and `esconv_results.json`. KG, memory and baselines use the train split only; "
             "hyperparameters were tuned on validation; the test split is scored once. Intervals are 95% bootstrap CIs over conversations.\n")
    L.append(f"Examples evaluated: {res['n_eval']} from {res['n_eval_conversations']} conversations (train {res['n_train']} examples, validation {res['n_val']}).\n")
    t = res["tuned"]["params"]
    L.append("Tuned on validation: "
             f"memory top-K {t['mem_k']}, memory VAD weight {t['mem_vad_weight']}, memory blend {t['mem_blend']}, outcome blend in edges {res['tuned']['outcome_blend']}, "
             f"margin threshold {t['margin_thr']:g}, novelty threshold {t['novelty_thr']:g}, kappa {t['kappa']:g}.\n")
    L.append("## Main table\n")
    L.append("| System | Top-1 (%) | Top-3 (%) | Macro-F1 (%) | Route acc (%) | Route macro-F1 (%) | Acc, positive Δintensity (%) | Acc, weighted by Δ (%) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k in ("mpcs", "fixed_exploratory_always", "fixed_confident_always", "majority", "phase_prior", "p_strategy_given_emotion_problem", "tfidf_lr_text", "tfidf_lr_text_context"):
        m = res["systems"][k]
        L.append(f"| {NAMES[k]} | " + " | ".join(fmt(m, c) for c in ("top1", "top3", "macro_f1", "route_acc", "route_macro_f1", "acc_positive_delta", "acc_delta_weighted")) + " |")
    L.append("\nRoute labels: reflect, deliberate, intervene, and `Others` as its own class (route macro-F1 is over all four). "
             "Route macro-F1 over the three behavioural routes only (excluding `Others`): "
             + ", ".join(f"{NAMES[k]} {100 * res['systems'][k]['route_macro_f1_excl_others']['value']:.1f}" for k in ("mpcs", "majority", "tfidf_lr_text_context")) + ".\n")
    L.append("The zero-shot LLM baseline: " + res["zero_shot_llm"] + ".\n")
    mc = res["main_comparison"]
    L.append("## Paired comparisons (top-1 accuracy difference, MPCS minus other)\n")
    L.append("| Comparison | Difference (points) | 95% CI | p (two-sided) |"); L.append("|---|---|---|---|")
    for key, label in (("mpcs_vs_best_baseline", f"best baseline ({NAMES[mc['best_baseline_by_top1']]})"), ("mpcs_vs_majority", "majority"),
                       ("mpcs_vs_confident_always", "confident path always"), ("mpcs_vs_exploratory_always", "exploratory path always")):
        c = mc[key]; L.append(f"| vs {label} | {100 * c['diff']:+.2f} | [{100 * c['ci'][0]:+.2f}, {100 * c['ci'][1]:+.2f}] | {c['p_two_sided']:.3f} |")
    c = mc["mpcs_vs_best_baseline_acc_delta_weighted"]
    L.append(f"| Δ-weighted accuracy vs best baseline | {100 * c['diff']:+.2f} | [{100 * c['ci'][0]:+.2f}, {100 * c['ci'][1]:+.2f}] | {c['p_two_sided']:.3f} |\n")
    ident = mc["mpcs_vs_exploratory_always"]
    if ident["diff"] == 0 and ident["ci"] == [0.0, 0.0]:
        L.append("MPCS and the exploratory-path-always policy give identical top-1 predictions on this split: the cases routed to the reflex path "
                 "are those where memory would not change the top strategy, so routing changes the cost of a query, not its top-1 accuracy.\n")
    s = res["systems"]
    L.append("## Outcome, routing and cost\n")
    L.append("| System | In high-gain strategy set (%) | Reflex share (%) | Reflex acc (%) | Deliberative acc (%) |"); L.append("|---|---|---|---|---|")
    for k in ("mpcs", "majority", "tfidf_lr_text_context"):
        L.append(f"| {NAMES[k]} | {fmt(s[k], 'in_high_gain_set')} | " + (" | ".join(fmt(s[k], c) for c in ("reflex_share", "reflex_acc", "deliberative_acc")) if k == "mpcs" else "n/a | n/a | n/a") + " |")
    L.append(f"\nHigh-gain set = the 3 strategies with the highest mean `outcome_gain` over the case's emotion, problem and phase edges (train KG). "
             f"Chance is {100 * res['chance_in_high_gain_set']:.1f}%; the human supporter's own choice falls in it {100 * res['human_in_high_gain_set']:.1f}% of the time. "
             "The gains are small conversation-level differences, so read this metric with care.\n")
    lat = res["latency_ms"]
    L.append("Latency per query (single process, NumPy, trace off): " + "; ".join(
        f"{k} median {v['median']:.2f} ms, mean {v['mean']:.2f} ms, p95 {v['p95']:.2f} ms (n={v['n']})" for k, v in lat.items() if v) + ".\n")
    L.append(f"Self-harm keyword gate activations on this split: {res['red_flag_activations']} (logged only; scores unchanged).\n")
    L.append("## Ablations (tuned values kept, not re-tuned)\n")
    L.append("| Variant | Top-1 (%) | Macro-F1 (%) | Acc, positive Δintensity (%) | In high-gain set (%) |"); L.append("|---|---|---|---|---|")
    L.append(f"| {NAMES['mpcs']} | " + " | ".join(fmt(s['mpcs'], c) for c in ("top1", "macro_f1", "acc_positive_delta", "in_high_gain_set")) + " |")
    for k, m in res["ablations"].items():
        L.append(f"| {NAMES[k]} | " + " | ".join(fmt(m, c) for c in ("top1", "macro_f1", "acc_positive_delta", "in_high_gain_set")) + " |")
    L.append("\n## Abstention: accuracy when the tool speaks only on its most confident turns\n")
    L.append("| Confidence signal | Acc at 14% coverage (%) | at 25% (%) | at 50% (%) | at 100% (%) | AURC (lower is better) |"); L.append("|---|---|---|---|---|---|")
    ab = res["abstention"]
    labs = {"mpcs_kg_margin": "MPCS, KG margin (routing signal)", "mpcs_score": "MPCS, top score", "tfidf_lr_text_context": "TF-IDF + LR (text + context), max prob",
            "tfidf_lr_text": "TF-IDF + LR (text only), max prob", "random_abstention": "Random abstention"}
    for k, lab in labs.items():
        L.append(f"| {lab} | " + " | ".join(fmt(ab[k], c) for c in ("acc@14", "acc@25", "acc@50", "acc@100")) + f" | {fmt(ab[k], 'aurc', pct=False)} |")
    ap_ = res["abstention_paired"]
    L.append("\nPaired differences in accuracy at equal coverage (conversation bootstrap):\n")
    L.append("| Comparison | Coverage | Difference (points) | 95% CI | p |"); L.append("|---|---|---|---|---|")
    for k, lab in (("mpcs_kg_margin_vs_lr_ctx", "MPCS KG margin minus LR (text + context)"), ("mpcs_score_vs_lr_ctx", "MPCS top score minus LR (text + context)"),
                   ("lr_ctx_vs_random_at_25", "LR (text + context) minus random abstention"), ("mpcs_score_vs_random_at_25", "MPCS top score minus random abstention")):
        c = ap_[k]; L.append(f"| {lab} | {100 * c['coverage']:.0f}% | {100 * c['diff']:+.2f} | [{100 * c['ci'][0]:+.2f}, {100 * c['ci'][1]:+.2f}] | {c['p_two_sided']:.3f} |")
    L.append("\n## Calibration of the confidence scores\n")
    L.append("| System | Mean confidence (%) | Accuracy (%) | ECE raw | ECE after temperature (fit on val) | NLL raw | NLL after temperature | T |"); L.append("|---|---|---|---|---|---|---|---|")
    for k, lab in (("mpcs", "MPCS"), ("tfidf_lr_text_context", "TF-IDF + LR (text + context)"), ("tfidf_lr_text", "TF-IDF + LR (text only)")):
        c = res["calibration"][k]
        L.append(f"| {lab} | {100 * c['mean_confidence']:.1f} | {100 * c['accuracy']:.1f} | {c['ece_raw']:.3f} | {c['ece_temperature_scaled']:.3f} | {c['nll_raw']:.3f} | {c['nll_temperature_scaled']:.3f} | {c['temperature_fit_on_val']:.2f} |")
    L.append("\nECE: 10 equal-width bins on the top score. Temperature scaling is fit on validation scores only.\n")
    if "learning_curve" in res:
        L.append("\n## Learning curve (" + res["split"] + " top-1 accuracy, % ; mean of 3 random subsets of train conversations below 100%)\n")
        L.append("| Share of train | Train examples | MPCS | TF-IDF + LR (text + context) | Majority |"); L.append("|---|---|---|---|---|")
        for k, v in res["learning_curve"].items():
            L.append(f"| {k} | {v['train_examples']:.0f} | {100 * v['mpcs_top1']:.1f} | {100 * v['lr_top1']:.1f} | {100 * v['majority_top1']:.1f} |")
    L.append("\n## Per-strategy support in this split\n")
    L.append(", ".join(f"{k} {v}" for k, v in res["per_strategy_support"].items()) + ".\n")
    L.append("## Figures\n")
    for f in files:
        L.append(f"- `figures/{f}`")
    L.append("\n## Caveats\n")
    L.append("- The label is the strategy a human supporter chose, not a measure of what helped; ESConv has one outcome per conversation, so outcome-weighted numbers mix many turns that share a single rating.\n"
             "- Version 2. An earlier run derived `phase` from the conversation's total length, which a live tool cannot know, and MPCS's accuracy depended on it (30.0% fell to 21.3% without it). Phase is now computed from the absolute turn index (cut points from train terciles) everywhere: KG, memory, phase prior and classifier. That finding came from the first test run's ablation, so the test split is no longer untouched; the version-1 numbers are in git history. All tuning was redone on validation.\n"
             "- A prior correction (divide scores by the train strategy prior to a tuned power) was added after the first run showed MPCS suggesting only three strategies.\n"
             "- Ablations keep the tuned values and are not re-tuned. The no-routing ablation equals the fixed exploratory-path baseline by construction.\n"
             "- ESConv is licensed CC BY-NC 4.0 and NRC VAD is non-commercial research only.\n")
    name = "ESCONV_RESULTS.md" if split == "test" else "ESCONV_RESULTS_val_debug.md"
    (C.REPORTS / name).write_text("\n".join(L), encoding="utf-8")
