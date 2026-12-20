# ESConv strategy benchmark: results (test split)

Task: predict the human supporter's next helping-skills strategy from the dialogue so far. All numbers come from `CogSci_Assistance/esconv_bench/evaluate.py` and `esconv_results.json`. KG, memory and baselines use the train split only; hyperparameters were tuned on validation; the test split is scored once. Intervals are 95% bootstrap CIs over conversations.

Examples evaluated: 2645 from 195 conversations (train 12374 examples, validation 2626).

Tuned on validation: memory top-K 100, memory VAD weight 0.4, memory blend 0.25, outcome blend in edges 0.0, margin threshold 0.1, novelty threshold 0.3, kappa 0.

## Main table

| System | Top-1 (%) | Top-3 (%) | Macro-F1 (%) | Route acc (%) | Route macro-F1 (%) | Acc, positive Δintensity (%) | Acc, weighted by Δ (%) |
|---|---|---|---|---|---|---|---|
| MPCS (Support KG + routing) | 28.9 [26.9, 30.9] | 58.4 [56.3, 60.3] | 17.2 [15.8, 18.5] | 41.6 [39.4, 44.0] | 14.7 [14.1, 15.3] | 29.0 [26.8, 31.2] | 28.8 [26.4, 31.4] |
| Fixed: exploratory path always | 28.9 [26.9, 31.0] | 58.4 [56.3, 60.5] | 17.3 [16.0, 18.7] | 41.6 [39.4, 44.0] | 14.7 [14.1, 15.3] | 28.9 [26.7, 31.1] | 28.6 [26.2, 31.3] |
| Fixed: confident path always | 24.9 [23.0, 26.8] | 59.4 [57.2, 61.4] | 15.2 [14.0, 16.4] | 41.6 [39.4, 44.0] | 14.7 [14.1, 15.3] | 25.1 [23.2, 27.2] | 25.2 [22.9, 27.9] |
| Majority strategy | 19.1 [17.5, 20.7] | 53.2 [51.1, 55.5] | 4.0 [3.7, 4.3] | 26.0 [24.1, 27.8] | 10.3 [9.7, 10.9] | 19.1 [17.3, 20.7] | 19.1 [16.9, 21.0] |
| Phase prior | 30.1 [28.1, 32.1] | 60.2 [58.1, 62.3] | 14.7 [13.9, 15.6] | 45.4 [43.3, 47.4] | 25.9 [24.9, 26.9] | 30.4 [28.1, 32.6] | 30.2 [27.5, 32.9] |
| p(strategy given emotion, problem) | 17.4 [15.9, 19.1] | 52.7 [50.5, 54.8] | 8.8 [7.9, 9.7] | 41.1 [38.9, 43.4] | 16.0 [14.8, 17.4] | 17.8 [16.3, 19.7] | 17.0 [15.3, 19.0] |
| TF-IDF + LR (text only) | 29.5 [27.5, 31.6] | 60.8 [58.9, 62.6] | 16.2 [15.0, 17.3] | 48.7 [46.6, 50.9] | 30.7 [29.0, 32.4] | 29.8 [27.5, 32.0] | 30.9 [28.3, 33.5] |
| TF-IDF + LR (text + context) | 31.0 [28.8, 33.1] | 61.4 [59.2, 63.3] | 16.4 [15.3, 17.4] | 48.7 [46.7, 51.0] | 34.2 [32.5, 36.0] | 31.3 [29.0, 33.6] | 31.7 [29.1, 34.5] |

Route labels: reflect, deliberate, intervene, and `Others` as its own class (route macro-F1 is over all four). Route macro-F1 over the three behavioural routes only (excluding `Others`): MPCS (Support KG + routing) 22.5, Majority strategy 16.1, TF-IDF + LR (text + context) 38.1.

The zero-shot LLM baseline: skipped: no ANTHROPIC_API_KEY / OPENAI_API_KEY in the environment.

## Paired comparisons (top-1 accuracy difference, MPCS minus other)

| Comparison | Difference (points) | 95% CI | p (two-sided) |
|---|---|---|---|
| vs best baseline (TF-IDF + LR (text + context)) | -2.08 | [-3.15, -1.08] | 0.001 |
| vs majority | +9.79 | [+7.52, +12.00] | 0.001 |
| vs confident path always | +4.01 | [+2.56, +5.45] | 0.001 |
| vs exploratory path always | +0.00 | [-0.31, +0.29] | 1.000 |
| Δ-weighted accuracy vs best baseline | -2.93 | [-4.33, -1.58] | 0.001 |

## Outcome, routing and cost

| System | In high-gain strategy set (%) | Reflex share (%) | Reflex acc (%) | Deliberative acc (%) |
|---|---|---|---|---|
| MPCS (Support KG + routing) | 27.9 [23.8, 31.8] | 24.4 [22.1, 26.9] | 34.5 [30.6, 38.6] | 27.1 [24.9, 29.2] |
| Majority strategy | 23.6 [18.0, 29.6] | n/a | n/a | n/a |
| TF-IDF + LR (text + context) | 23.0 [19.2, 26.8] | n/a | n/a | n/a |

High-gain set = the 3 strategies with the highest mean `outcome_gain` over the case's emotion, problem and phase edges (train KG). Chance is 37.5%; the human supporter's own choice falls in it 37.1% of the time. The gains are small conversation-level differences, so read this metric with care.

Latency per query (single process, NumPy, trace off): reflex median 0.35 ms, mean 0.39 ms, p95 0.67 ms (n=646); deliberative median 2.23 ms, mean 2.41 ms, p95 3.56 ms (n=1999); all median 2.05 ms, mean 1.92 ms, p95 3.38 ms (n=2645).

Self-harm keyword gate activations on this split: 2 (logged only; scores unchanged).

## Ablations (tuned values kept, not re-tuned)

| Variant | Top-1 (%) | Macro-F1 (%) | Acc, positive Δintensity (%) | In high-gain set (%) |
|---|---|---|---|---|
| MPCS (Support KG + routing) | 28.9 [26.9, 30.9] | 17.2 [15.8, 18.5] | 29.0 [26.8, 31.2] | 27.9 [23.8, 31.8] |
| MPCS without memory | 25.5 [23.6, 27.5] | 15.3 [14.2, 16.4] | 25.6 [23.7, 27.8] | 32.7 [28.1, 37.3] |
| MPCS without KG (memory only) | 26.0 [24.1, 28.0] | 19.0 [17.6, 20.5] | 25.9 [23.9, 28.2] | 30.7 [26.6, 34.5] |
| MPCS without routing (always deliberate) | 28.9 [26.9, 31.0] | 17.3 [16.0, 18.7] | 28.9 [26.7, 31.1] | 27.8 [23.8, 31.8] |
| MPCS without outcome gain in edge weights | 28.9 [26.9, 30.9] | 17.2 [15.8, 18.5] | 29.0 [26.8, 31.2] | 27.9 [23.8, 31.8] |
| MPCS without VAD | 28.4 [26.4, 30.4] | 15.9 [14.7, 17.2] | 28.6 [26.4, 30.8] | 26.8 [22.6, 30.9] |
| MPCS without turn-position phase | 19.7 [18.1, 21.5] | 13.1 [11.8, 14.3] | 19.8 [18.0, 21.7] | 32.9 [28.2, 37.5] |
| MPCS without prior correction | 29.2 [27.1, 31.3] | 15.0 [14.0, 15.9] | 29.2 [27.1, 31.4] | 22.8 [19.2, 26.5] |

## Abstention: accuracy when the tool speaks only on its most confident turns

| Confidence signal | Acc at 14% coverage (%) | at 25% (%) | at 50% (%) | at 100% (%) | AURC (lower is better) |
|---|---|---|---|---|---|
| MPCS, KG margin (routing signal) | 39.9 [34.7, 45.8] | 34.0 [30.4, 38.6] | 31.2 [28.2, 33.8] | 28.9 [26.9, 30.9] | 0.664 [0.633, 0.694] |
| MPCS, top score | 38.5 [32.8, 44.5] | 35.2 [31.0, 39.1] | 31.4 [28.6, 34.3] | 28.9 [26.9, 30.9] | 0.661 [0.628, 0.693] |
| TF-IDF + LR (text + context), max prob | 59.3 [54.1, 65.2] | 51.8 [47.8, 56.2] | 40.0 [37.2, 42.9] | 31.0 [28.8, 33.1] | 0.568 [0.540, 0.597] |
| TF-IDF + LR (text only), max prob | 52.6 [47.5, 58.3] | 50.0 [46.3, 54.1] | 37.9 [34.8, 40.6] | 29.5 [27.5, 31.6] | 0.587 [0.558, 0.618] |
| Random abstention | 25.1 [20.6, 30.3] | 26.3 [23.0, 30.0] | 27.6 [25.0, 30.1] | 28.9 [26.9, 30.9] | 0.730 [0.705, 0.753] |

Paired differences in accuracy at equal coverage (conversation bootstrap):

| Comparison | Coverage | Difference (points) | 95% CI | p |
|---|---|---|---|---|
| MPCS KG margin minus LR (text + context) | 24% | -17.80 | [-21.52, -13.93] | 0.001 |
| MPCS top score minus LR (text + context) | 50% | -8.54 | [-11.08, -6.20] | 0.001 |
| LR (text + context) minus random abstention | 25% | +25.53 | [+21.31, +30.09] | 0.001 |
| MPCS top score minus random abstention | 25% | +8.91 | [+4.23, +13.03] | 0.001 |

## Calibration of the confidence scores

| System | Mean confidence (%) | Accuracy (%) | ECE raw | ECE after temperature (fit on val) | NLL raw | NLL after temperature | T |
|---|---|---|---|---|---|---|---|
| MPCS | 15.8 | 28.9 | 0.131 | 0.029 | 2.009 | 1.940 | 0.29 |
| TF-IDF + LR (text + context) | 30.8 | 31.0 | 0.033 | 0.032 | 1.868 | 1.868 | 0.97 |
| TF-IDF + LR (text only) | 25.2 | 29.5 | 0.045 | 0.040 | 1.894 | 1.889 | 0.82 |

ECE: 10 equal-width bins on the top score. Temperature scaling is fit on validation scores only.


## Learning curve (test top-1 accuracy, % ; mean of 3 random subsets of train conversations below 100%)

| Share of train | Train examples | MPCS | TF-IDF + LR (text + context) | Majority |
|---|---|---|---|---|
| 10% | 1202 | 23.8 | 27.5 | 18.2 |
| 25% | 3103 | 25.9 | 29.4 | 18.8 |
| 50% | 6148 | 28.1 | 29.7 | 18.8 |
| 100% | 12374 | 28.9 | 31.0 | 19.1 |

## Per-strategy support in this split

Question 506, Restatement or Paraphrasing 155, Reflection of feelings 218, Self-disclosure 254, Affirmation and Reassurance 427, Providing Suggestions 420, Information 183, Others 482.

## Figures

- `figures/esconv_confusion.png`
- `figures/esconv_accuracy_by_path.png`
- `figures/esconv_accuracy_by_phase.png`
- `figures/esconv_risk_coverage.png`

## Caveats

- The label is the strategy a human supporter chose, not a measure of what helped; ESConv has one outcome per conversation, so outcome-weighted numbers mix many turns that share a single rating.
- Version 2. An earlier run derived `phase` from the conversation's total length, which a live tool cannot know, and MPCS's accuracy depended on it (30.0% fell to 21.3% without it). Phase is now computed from the absolute turn index (cut points from train terciles) everywhere: KG, memory, phase prior and classifier. That finding came from the first test run's ablation, so the test split is no longer untouched; the version-1 numbers are in git history. All tuning was redone on validation.
- A prior correction (divide scores by the train strategy prior to a tuned power) was added after the first run showed MPCS suggesting only three strategies.
- Ablations keep the tuned values and are not re-tuned. The no-routing ablation equals the fixed exploratory-path baseline by construction.
- ESConv is licensed CC BY-NC 4.0 and NRC VAD is non-commercial research only.
