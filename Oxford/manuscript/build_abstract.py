"""
Fills the Oxford abstract template from the result files, so no number is typed by hand.
Writes Oxford/manuscript/abstract.md and prints the word count (the call allows 500).

Run:  python Oxford/manuscript/build_abstract.py
"""

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
J = lambda p: json.load(open(p, encoding="utf-8"))  # noqa: E731

es = J(ROOT / "CogSci_Assistance/reports/esconv_results.json")
ef = J(ROOT / "CogSci_Assistance/reports/esconv_efficiency.json")
ws = J(ROOT / "CogSci_Assistance/reports/esconv_supporter_wsls.json")
lm = J(ROOT / "Oxford/datasets/longmemeval/results/longmemeval_results.json")
hc = J(ROOT / "Oxford/datasets/hri_cues/results/hri_cues_results.json")
it = J(ROOT / "Oxford/datasets/intima/results/intima_results.json")
ld = J(ROOT / "Oxford/datasets/locomo/results/locomo_dense_results.json")
md = J(ROOT / "Oxford/datasets/longmemeval/results/longmemeval_dense_results.json")
rp = J(ROOT / "Oxford/datasets/longmemeval/results/router_replication.json")
idn = J(ROOT / "Oxford/datasets/intima/results/intima_dense_results.json")

big = lm["scaling"]["sizes"][max(lm["scaling"]["sizes"], key=int)]
ex, rf = big["systems"]["bm25_exact"], big["systems"]["kg_reflex"]
wl = ws["win_lose"]["win_4plus_vs_lose_3minus"]
rm = hc["B_prediction"]["models"]
C = hc["C_engine_replay"]["summary"]
bins = {b["reward"]: b["mean_threshold_change"] for b in C["threshold_step_by_reward_bin"]}
low_bin = [v for k, v in bins.items() if k.startswith("[0.0")][0]
high_bin = [v for k, v in bins.items() if k.startswith("[0.75")][0]

V = {
    "es_acc": f"{100 * es['systems']['mpcs']['top1']['value']:.1f}",
    "es_lo": f"{100 * es['systems']['mpcs']['top1']['ci'][0]:.1f}",
    "es_hi": f"{100 * es['systems']['mpcs']['top1']['ci'][1]:.1f}",
    "es_maj": f"{100 * es['systems']['majority']['top1']['value']:.1f}",
    "es_phase": f"{100 * es['systems']['phase_prior']['top1']['value']:.1f}",
    "es_turns": f"{es['n_eval']:,}", "es_convs": es["n_eval_conversations"],
    "dense_flat": f"{ef['retrieval_full_memory']['flat']['median_ms']:.2f}",
    "dense_kg": f"{ef['retrieval_full_memory']['kg_index']['median_ms']:.2f}",
    "dense_recall": f"{100 * ef['retrieval_full_memory']['kg_index']['recall_at_k']:.0f}",
    "n_big": f"{big['memories']:,}",
    "lex_exact_ms": f"{ex['latency_ms_median']:.2f}", "lex_fast_ms": f"{rf['latency_ms_median']:.2f}",
    "lex_exact_rec": f"{ex['recall@10'][0]:.3f}", "lex_fast_rec": f"{rf['recall@10'][0]:.3f}",
    "wsls_n": f"{ws['n_triples']:,}", "stay_win": f"{100 * wl['stay_after_win']:.1f}", "stay_lose": f"{100 * wl['stay_after_lose']:.1f}",
    "hri_p": hc["A_reliability"]["participants"], "hri_x": hc["A_reliability"]["exchanges"],
    "hri_low": f"{100 * C['share_rewards_below_0.5']:.0f}",
    "rw": f"{rm['rescorla_wagner']['rmse_mean_over_participants'][0]:.2f}",
    "mem": f"{rm['mpcs_memory']['rmse_mean_over_participants'][0]:.2f}",
    "drift": f"{C['drift_adaptive'][0]:+.3f}",
    "step_low": f"{low_bin:+.4f}", "step_high": f"{high_bin:+.4f}",
    "lc_lex": f"{ld['systems']['lex']['recall@10'][0]:.3f}", "lc_hyb": f"{ld['systems']['hybrid']['recall@10'][0]:.3f}",
    "lm_lex": f"{md['systems']['lex']['recall@10'][0]:.3f}", "lm_hyb": f"{md['systems']['hybrid']['recall@10'][0]:.3f}",
    "enc_lo": f"{ld['info']['median_query_encode_ms']:.0f}", "enc_hi": f"{md['info']['median_query_encode_ms']:.0f}",
    "rep_n": rp["confirmatory"]["n"], "rep_diff": f"{rp['confirmatory']['minus_random']['diff']:.3f}",
    "rep_lo": f"{rp['confirmatory']['minus_random']['ci'][0]:.3f}", "rep_hi": f"{rp['confirmatory']['minus_random']['ci'][1]:.3f}",
    "rep_share": f"{100 * rp['confirmatory']['slow_share']:.0f}",
    "intima_dense": f"{idn['tests']['distress_k25']['auroc']:.2f}",
    "intima_auc": f"{it['tests']['auroc_vulnerability_vs_rest_attention']['auroc']:.2f}",
}

TEMPLATE = """# Relational Restraint: An Auditable Memory Mechanism for When AI Support Should Speak, Recall or Hold Back

Human relationships with AI companions and supporters are built from repeated exchanges, and whether they help or harm often turns on timing: when the system answers at once, when it draws on what it knows of a person, and when it holds back. Current systems make that allocation implicitly, and many adapt to signs of approval, which raises a wellbeing concern: sustained positive feedback may erode the caution that a supporter, or a user, should keep. We ask how to make that allocation explicit and auditable.

We present MPCS, a dual-process memory mechanism for a support tool that assists a human supporter, who keeps every decision. A fast path answers when the evidence is clear; a slow path consults past episodes and a knowledge graph; it can hold back, and suggestions carry the evidence behind them. We test it on five open corpora: ESConv emotional-support conversations ({es_turns} held-out turns), LoCoMo and LongMemEval long-term conversational memory, HRI CUES (enjoyment ratings of {hri_p} older adults talking with a companion robot) and INTIMA companionship prompts.

The results are mixed. On ESConv the tool chose the strategy the supporter used {es_acc}% of the time ({es_lo} to {es_hi}), above the {es_maj}% of always suggesting the commonest strategy but not above a conversation-phase prior ({es_phase}%). For memory, adding dense embeddings to lexical search raised recall of the right memories (recall@10 from {lc_lex} to {lc_hyb} on LoCoMo and from {lm_lex} to {lm_hyb} on a LongMemEval subset), but the query encoder then dominates response time ({enc_lo} to {enc_hi} ms against under 1 ms). A fast/slow router should decide when to pay that cost. Our hand-set margin and novelty rule did no better than random routing. A router learned from the same cheap signals, then tested unchanged on {rep_n} new LongMemEval questions, beat random routing by {rep_diff} in recall ({rep_lo} to {rep_hi}) while encoding {rep_share}% of queries; on LoCoMo its gain was negligible.

Two findings bear on wellbeing. Human supporters did not appear to adapt to approval: across {wsls_n} supporter turns they repeated a strategy {stay_win}% of the time after high seeker ratings and {stay_lose}% after low ones; we cannot confirm what supporters saw, so this is a hypothesis. And in {hri_x} robot-companion exchanges, where {hri_low}% of rewards were low, the engine's action threshold moved against the over-reliance worry, rising after good feedback ({step_high} per step) and falling after poor feedback ({step_low}), by small amounts, so it would act more readily after bad experiences. Word-level affect and novelty signals did not single out vulnerability prompts (AUROC {intima_auc}; 0.5 is chance). Similarity to real distressed seekers did better (AUROC {intima_dense}), on machine-written prompts, so it is a lead and not yet a safety mechanism.

Our contribution is an auditable design pattern for relational restraint, with its limits stated. We do not claim that the tool helps people; that needs a study with supporters, which we outline, and we draw implications for design and regulation.
"""

text = TEMPLATE.format(**V)
(HERE / "abstract.md").write_text(text, encoding="utf-8")
body = re.sub(r"^# .*\n", "", text, count=1)
title = text.splitlines()[0][2:]
print("body words:", len(body.split()), "| with title:", len((title + ' ' + body).split()))
print(V)
