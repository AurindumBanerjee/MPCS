# ESConv strategy benchmark: results (test split)

Task: predict the human supporter's next helping-skills strategy from the dialogue so far. All numbers come from `CogSci_Assistance/esconv_bench/evaluate.py` and `esconv_results.json`. KG, memory and baselines use the train split only; hyperparameters were tuned on validation; the test split is scored once. Intervals are 95% bootstrap CIs over conversations.

Examples evaluated: 2645 from 195 conversations (train 12374 examples, validation 2626).

Tuned on validation: memory top-K 100, memory VAD weight 0.4, memory blend 0.25, outcome blend in edges 0.15, margin threshold 0.1, novelty threshold 0.3, kappa 0.

## Main table

| System | Top-1 (%) | Top-3 (%) | Macro-F1 (%) | Route acc (%) | Route macro-F1 (%) | Acc, positive Δintensity (%) | Acc, weighted by Δ (%) |
|---|---|---|---|---|---|---|---|
| MPCS (Support KG + routing) | 30.0 [28.1, 31.9] | 60.0 [58.2, 61.9] | 15.6 [14.7, 16.6] | 41.6 [39.4, 44.0] | 14.7 [14.1, 15.3] | 30.2 [28.2, 32.2] | 30.8 [28.3, 33.4] |
| Fixed: exploratory path always | 30.0 [28.0, 31.9] | 60.1 [58.2, 61.9] | 15.6 [14.6, 16.5] | 41.6 [39.4, 44.0] | 14.7 [14.1, 15.3] | 30.2 [28.1, 32.2] | 30.7 [28.3, 33.3] |
| Fixed: confident path always | 28.4 [26.4, 30.3] | 58.8 [57.0, 60.7] | 14.8 [13.8, 15.7] | 41.6 [39.4, 44.0] | 14.7 [14.1, 15.3] | 28.7 [26.5, 30.7] | 28.8 [26.3, 31.2] |
| Majority strategy | 19.1 [17.5, 20.7] | 53.2 [51.1, 55.5] | 4.0 [3.7, 4.3] | 26.0 [24.1, 27.8] | 10.3 [9.7, 10.9] | 19.1 [17.3, 20.7] | 19.1 [16.9, 21.0] |
| Phase prior | 31.0 [29.1, 33.0] | 62.0 [59.9, 64.1] | 15.2 [14.3, 16.0] | 45.8 [44.0, 47.7] | 26.2 [25.2, 27.1] | 31.4 [29.1, 33.4] | 31.5 [28.8, 34.0] |
| p(strategy given emotion, problem) | 17.4 [15.9, 19.1] | 52.7 [50.5, 54.8] | 8.8 [7.9, 9.7] | 41.1 [38.9, 43.4] | 16.0 [14.8, 17.4] | 17.8 [16.3, 19.7] | 17.0 [15.3, 19.0] |
| TF-IDF + LR (text only) | 29.5 [27.5, 31.6] | 60.8 [58.9, 62.6] | 16.2 [15.0, 17.3] | 48.7 [46.6, 50.9] | 30.7 [29.0, 32.4] | 29.8 [27.5, 32.0] | 30.9 [28.3, 33.5] |
| TF-IDF + LR (text + context) | 31.0 [29.1, 32.9] | 62.6 [60.4, 64.6] | 16.4 [15.3, 17.4] | 50.4 [48.6, 52.4] | 36.6 [34.9, 38.3] | 31.2 [29.0, 33.2] | 31.4 [28.8, 34.0] |

Route labels: reflect, deliberate, intervene, and `Others` as its own class (route macro-F1 is over all four). Route macro-F1 over the three behavioural routes only (excluding `Others`): MPCS (Support KG + routing) 22.5, Majority strategy 16.1, TF-IDF + LR (text + context) 39.3.

The zero-shot LLM baseline: skipped: no ANTHROPIC_API_KEY / OPENAI_API_KEY in the environment.

## Paired comparisons (top-1 accuracy difference, MPCS minus other)

| Comparison | Difference (points) | 95% CI | p (two-sided) |
|---|---|---|---|
| vs best baseline (Phase prior) | -1.02 | [-1.99, -0.08] | 0.037 |
| vs majority | +10.89 | [+8.72, +13.08] | 0.001 |
| vs confident path always | +1.66 | [+0.44, +2.85] | 0.010 |
| vs exploratory path always | +0.04 | [-0.08, +0.19] | 0.787 |
| Δ-weighted accuracy vs best baseline | -0.66 | [-1.80, +0.46] | 0.263 |

## Outcome, routing and cost

| System | In high-gain strategy set (%) | Reflex share (%) | Reflex acc (%) | Deliberative acc (%) |
|---|---|---|---|---|
| MPCS (Support KG + routing) | 24.2 [20.4, 28.0] | 13.9 [11.9, 16.2] | 42.2 [36.9, 47.4] | 28.1 [26.0, 29.9] |
| Majority strategy | 22.2 [17.5, 27.3] | n/a | n/a | n/a |
| TF-IDF + LR (text + context) | 23.8 [20.2, 27.4] | n/a | n/a | n/a |

High-gain set = the 3 strategies with the highest mean `outcome_gain` over the case's emotion, problem and phase edges (train KG). Chance is 37.5%; the human supporter's own choice falls in it 37.3% of the time. The gains are small conversation-level differences, so read this metric with care.

Latency per query (single process, NumPy, trace off): reflex median 0.51 ms, mean 0.81 ms, p95 1.35 ms (n=367); deliberative median 2.58 ms, mean 6.54 ms, p95 7.83 ms (n=2278); all median 2.50 ms, mean 5.75 ms, p95 7.31 ms (n=2645).

Self-harm keyword gate activations on this split: 2 (logged only; scores unchanged).

## Ablations (tuned values kept, not re-tuned)

| Variant | Top-1 (%) | Macro-F1 (%) | Acc, positive Δintensity (%) | In high-gain set (%) |
|---|---|---|---|---|
| MPCS (Support KG + routing) | 30.0 [28.1, 31.9] | 15.6 [14.7, 16.6] | 30.2 [28.2, 32.2] | 24.2 [20.4, 28.0] |
| MPCS without memory | 28.2 [26.2, 30.1] | 14.5 [13.5, 15.4] | 28.6 [26.4, 30.7] | 24.8 [20.7, 29.0] |
| MPCS without KG (memory only) | 29.6 [27.7, 31.4] | 15.7 [14.7, 16.7] | 29.7 [27.6, 31.7] | 24.8 [21.4, 28.4] |
| MPCS without routing (always deliberate) | 30.0 [28.0, 31.9] | 15.6 [14.6, 16.5] | 30.2 [28.1, 32.2] | 24.2 [20.5, 28.0] |
| MPCS without outcome gain in edge weights | 30.1 [28.1, 31.9] | 15.4 [14.5, 16.3] | 30.2 [28.3, 32.2] | 22.9 [19.4, 26.4] |
| MPCS without VAD | 29.9 [28.0, 31.9] | 15.2 [14.2, 16.2] | 30.1 [28.0, 32.2] | 23.9 [20.1, 27.7] |
| MPCS without phase (no use of conversation length) | 21.3 [19.7, 22.9] | 11.7 [10.8, 12.5] | 21.3 [19.6, 23.1] | 26.6 [22.3, 31.3] |

## Learning curve (test top-1 accuracy, % ; mean of 3 random subsets of train conversations below 100%)

| Share of train | Train examples | MPCS | TF-IDF + LR (text + context) | Majority |
|---|---|---|---|---|
| 10% | 1202 | 26.0 | 28.6 | 18.2 |
| 25% | 3103 | 27.8 | 30.2 | 18.8 |
| 50% | 6148 | 29.9 | 30.3 | 18.8 |
| 100% | 12374 | 30.0 | 31.0 | 19.1 |

## Per-strategy support in this split

Question 506, Restatement or Paraphrasing 155, Reflection of feelings 218, Self-disclosure 254, Affirmation and Reassurance 427, Providing Suggestions 420, Information 183, Others 482.

## Figures

- `figures/esconv_confusion.png`
- `figures/esconv_accuracy_by_path.png`
- `figures/esconv_accuracy_by_phase.png`

## Caveats

- The label is the strategy a human supporter chose, not a measure of what helped; ESConv has one outcome per conversation, so outcome-weighted numbers mix many turns that share a single rating.
- The phase prior is a strong baseline here because phase is derived from the conversation's total length, which a live tool would not know. The `no_phase` ablation removes it from MPCS; the text-only classifier never sees it.
- `position` and phase use the conversation's total length, which a live tool would not know; the same applies to the benchmark's phase seed in the KG.
- Ablations keep the tuned values and are not re-tuned. The no-routing ablation equals the fixed exploratory-path baseline by construction.
- ESConv is licensed CC BY-NC 4.0 and NRC VAD is non-commercial research only.
