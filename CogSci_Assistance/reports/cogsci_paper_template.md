# CogSci 2027 Paper Template (6 Pages + References)

> **Venue**: Annual Meeting of the Cognitive Science Society (CogSci 2027, Bilbao, 28–31 July 2027)  
> **Format Note**: Standard CogSci full papers are **6 pages** (two-column) excluding references. Keep the abstract concise (typically $\le 150$ words).

---

## Title
**Supporting the Supporter: A Memory-Grounded Cognitive Support Tool for Affect-Adaptive Assistance**

## Authors
*Author 1 (Affiliation)* · *Author 2 (Affiliation)* · *Corresponding Email*

---

## Abstract (~150 words)

People who give emotional support must recall comparable past moments, judge which responses helped, and notice when to hold back. We study the **Malleable Perceptual-Cognitive System (MPCS)** as a support tool for them: it retrieves similar episodes, offers evidence-backed response stances, flags warning signs and withholds suggestions below an adaptive threshold, while the person decides. We examine its behaviour on emotional-support dialogues (ESConv), returning-user chat logs (WildChat-1M) and human choices (Psych-101). Over 703 histories, the adaptive threshold rose in 626 and fell in 0; on WildChat, withheld suggestions went from 0.0% to 7.3% of turns. The feared drift toward over-suggesting did not occur, and could not with these data. For 99 participants, its memory predicted next choices worse than win-stay-lose-shift (held-out NLL 0.915 vs. 0.759). Helpfulness to supporters remains untested.

**Keywords**: decision support; cognitive modeling; dual-process theory; episodic memory; human–AI interaction; affective computing

---

## 1. Introduction (approx. 0.75–1 page)

- **Motivation**: Emotional support and care unfold over repeated interactions. Much AI work builds agents that respond on their own; here the human keeps the decision.
- **Problem statement**: Given a new moment in an ongoing support relationship, help the supporter (peer supporter, counsellor, carer) by (a) retrieving comparable past episodes and how they turned out, (b) offering candidate response stances with the evidence behind each, (c) flagging warning signs, and (d) saying nothing definite when the evidence is weak. The tool does not act on the person being supported.
- **Cognitive Framing**: An external episodic memory modelled on dual-process cognition (fast flag vs. slow memory-grounded comparison) and the affective circumplex (valence–arousal–dominance).
- **Contributions**:
  1. Formulate affect-adaptive assistance as decision support: inspectable precedents, evidence-backed suggestions and explicit withholding, built on MPCS with partial-modality Z-number percepts.
  2. Assemble **ESConv**, **WildChat-1M** and **Psych-101** into an event-stream evidence base whose inputs contain only information available at the time of each turn.
  3. Report where the tool falls short: the direction of its threshold update, its safety rules on real text, and how well its memory anticipates a person's choices.

---

## 2. Background & Related Work (approx. 0.75 page)

- **Dual-Process & Cognitive Architectures**: ACT-R, Soar, and fast/slow routing in computational cognition.
- **Memory-Based Decision & Reward Learning**: Episodic control, Ebbinghaus forgetting curves, and human choice benchmarks (`Psych-101`).
- **Affect-Adaptive Human–AI Interaction**: Emotional support (`ESConv`), longitudinal LLM usage (`WildChat-1M`), and trust/over-reliance dynamics.

---

## 3. Model Architecture: MPCS & Dynamic Memory (approx. 1.5 pages)

### 3.1 Malleable Multimodal Perception
- Percept representation across `text_affect`, `context`, and `interaction` modalities, with per-modality Z-number confidence (`AfferentObject`).
- Partial-modality matching via `normalized_similarity_z` when channels are missing.

### 3.2 Dual-Process Routing: Reflex vs. Deliberation
- **Fast Path (`reflexive_decision`)**: Rule-based safety gates (e.g., low-valence, high-arousal text) raising an `alert` or `withdraw` flag for the supporter.
- **Slow Path (`deliberate`)**: Top-$K$ similarity-weighted retrieval with exponential `time_decay`, candidate action scoring (`ignore`, `observe`, `approach`, `alert`, `withdraw`), and hesitation (suggest only `observe`, i.e. listen) when the best score falls below `action_threshold`. Each score comes with the past episodes that produced it. The five action labels are suggested response stances; the supporter chooses.

### 3.3 Outcome-Driven Threshold Adaptation
- `update_state`: Novelty-modulated threshold update $\Delta\theta = \eta \cdot (0.5 + \text{novelty}) \cdot (r - 0.5)$.
- Because $\eta, 0.5 + \text{novelty} > 0$, the threshold rises after any outcome above 0.5 and falls only after one below it.
- When a logged reward is supplied, as in replay, the engine's memory-derived reward and off-recommendation penalty are not used.

### 3.4 Memory Structure
- The experiments use the engine's flat store with per-action top-5 retrieval and time decay.
- A dynamic (batched insert/delete) MST index in the spirit of Dwivedi & Banerjee is **future work**. The current runner only recomputes a static MST for visualisation.

---

## 4. Datasets & Experimental Setup (approx. 1 page)

The corpora form the tool's evidence base and its test bed. ESConv gives supported conversations with the seeker's own ratings, WildChat-1M gives returning-person histories, and Psych-101 tests whether memory of a person's past anticipates their next choice. The experiments measure the engine's behaviour; no supporter used the tool.

| Corpus | Contents used | Events | Reward |
| :--- | :--- | ---: | :--- |
| ESConv | 500 emotional-support conversations | 7,793 | Survey: change in emotion intensity, empathy, relevance (one value per conversation) |
| WildChat-1M | 203 returning users (190 with 3+ conversations) | 13,499 | Proxy: did the user send another turn |
| Psych-101 | 107 participants, 24 experiments | 7,559 | Trial feedback, min-max normalised per participant |

- **Affect**: NRC VAD Lexicon v2.1, rescaled to [0, 1], mean over matched words.
- **Percepts** use only information available when the turn arrives.
- **Experiment 1**: static threshold (0.5, no adaptation), adaptive (learning rate 0.04), and adaptive without reflex rules; every user stream, 10 seeds; the logged reward is fed back to the engine. Hesitation, match rate and thresholds are means over streams with 95% bootstrap intervals.
- **Experiment 2**: maximum-likelihood fit per participant on the first 75% of trials, evaluation on the last 25%. 99 participants qualify (at least 20 trials, 2–10 options).

---

## 5. Results (approx. 1.25 pages)

### Experiment 1: how adaptation changes what the tool suggests

**Table 1.** Hesitation (share of turns on which the tool withheld a confident suggestion and fell back to `observe`), 95% intervals in brackets. *d_z* compares adaptive with static, paired by stream.

| Corpus | Streams | Turns | Hesitation, static (%) | Hesitation, adaptive (%) | Adaptive, no gate (%) | Paired *d_z* | Final threshold | Up / down |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ESConv | 500 | 7,793 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.04 | 0.600 [0.594, 0.606] | 437 / 0 |
| WildChat-1M | 203 | 13,499 | 0.0 [0.0, 0.0] | 7.3 [5.5, 9.4] | 7.3 [5.5, 9.4] | 0.53 | 0.629 [0.609, 0.651] | 189 / 0 |
| Psych-101 | 107 | 7,559 | 15.0 [11.5, 18.6] | 8.3 [6.8, 10.0] | 8.3 [6.8, 10.0] | -0.45 | 0.500 [0.462, 0.540] | 48 / 59 |

![Threshold trajectories](figures/exp1_threshold_trajectory.png)

Further figures: [hesitation by condition](figures/exp1_hesitation.png), [drift per returning user](figures/exp1_drift.png).

- **No downward drift.** On the two assistance corpora the threshold ended higher in 626 of 703 streams and lower in 0. Neither corpus contains a reward below 0.5, so under the update rule it could not fall. The over-reliance hypothesis is not supported and, with these rewards, was not testable.
- **WildChat**: hesitation rose by 7.3 points [5.5, 9.4]. Drift grew with the number of turns (Spearman ρ = 0.93 [0.89, 0.95]) and with conversations (ρ = 0.70 [0.61, 0.77]), which largely reflects the same exposure. 15 users reached the ceiling of 1.0.
- **ESConv** streams are short, so the threshold rose little against high logged rewards and hesitation stayed near zero.
- **Psych-101**, where rewards fall on both sides of 0.5, showed drift in both directions (48 up, 59 down) that tracked each participant's mean reward (ρ = 0.96 [0.92, 0.98]), and adaptation *reduced* hesitation.
- **Reflex gate.** It fired 538 times on ESConv and 3 times in 13,499 WildChat turns. Recall is undefined because the public WildChat release contains no moderation-flagged turn, so routing safety was not evaluated. Removing the gate left thresholds unchanged.

**Table 2.** Off-policy replay check. The logged reward is only informative for the logged action, and the logging policy was not randomised, so these are descriptive.

| Corpus | Match with logged action, static / adaptive / no gate (%) | Logged reward on matched turns, static / adaptive / no gate | All turns |
| :--- | ---: | ---: | ---: |
| ESConv | 24.9 / 24.9 / 25.3 | 0.764 / 0.764 / 0.765 | 0.769 |
| WildChat-1M | 21.9 / 22.6 / 22.7 | 0.623 / 0.630 / 0.629 | 0.623 |
| Psych-101 | 33.5 / 27.0 / 27.0 | 0.410 / 0.427 / 0.427 | 0.507 |

### Experiment 2: does the memory anticipate a person's choices?

**Table 3.** Next-choice prediction, 99 participants. Lower NLL, AIC and BIC are better.

| Model | Parameters | Held-out NLL / trial | Held-out accuracy (%) | ΣAIC | ΣBIC | Best by AIC | Best by BIC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 0 | 0.937 | 42.4 | 10,044 | 10,044 | 15 | 30 |
| Win-stay-lose-shift | 2 | 0.759 | 65.7 | 8,200 | 8,583 | 55 | 49 |
| Q-learning (no stimulus) | 2 | 0.960 | 49.7 | 9,286 | 9,669 | 10 | 11 |
| Q-learning (per stimulus) | 2 | 0.858 | 47.2 | 8,990 | 9,372 | 11 | 8 |
| MPCS memory (all episodes) | 3 | 0.915 | 50.1 | 9,181 | 9,755 | 4 | 0 |
| MPCS memory (engine top-5) | 3 | 0.909 | 47.1 | 9,291 | 9,865 | 4 | 1 |

- MPCS memory vs. win-stay-lose-shift: +0.156 nats per trial, 95% CI [+0.103, +0.214], *d_z* = +0.54.
- MPCS memory vs. per-stimulus Q-learning: +0.058 nats per trial, 95% CI [+0.004, +0.112], *d_z* = +0.21.
- MPCS memory vs. Q-learning without stimulus: -0.044 nats per trial, 95% CI [-0.095, +0.000], *d_z* = -0.18.
- MPCS memory vs. random: -0.021 nats per trial, 95% CI [-0.093, +0.045], *d_z* = -0.06.
- Per-experiment results are in [`results/exp2_by_experiment.md`](results/exp2_by_experiment.md). One experiment (`peterson2021using`) supplies most participants.
- Mean reward from the first to the last third of trials was 0.500 → 0.500 over all participants and 0.527 → 0.882 for the 4 with right/wrong feedback, so the sample offers little learning for a memory model to capture.

---

## 6. Discussion & Conclusion (approx. 0.75 page)

- **Not evaluated.** Whether retrieved precedents and suggestions help a supporter decide, and how much they come to rely on them, needs a user study.
- **Direction of adaptation.** Rewarding feedback makes the tool withhold more, not suggest more. Whether that protects a user depends on what counts as feedback; engagement logs carry no signal that the assistant intervened too much.
- **Human fit.** Win-stay-lose-shift's lead suggests choice repetition, which the value models lack, is a large part of behaviour here. A perseveration term is the obvious next test.
- **Limitations**:
  - Replay credits the logged reward to whatever action MPCS picked, so action values do not measure the effect of those actions.
  - Among equally similar memories the engine retrieves the oldest first, so with coarse percepts the five episodes consulted can stop changing.
  - Rewards are weak proxies; ESConv repeats one value per conversation.
  - Lexicon affect (single words only) rarely reaches the reflex rules' thresholds on chat text.
  - No moderation positives in public WildChat-1M.
- **Future work**: negative feedback signals, a labelled safety corpus, recency-aware retrieval, and the dynamic-MST memory index.

---

## References (Excluded from 6-page limit)

- Binz, M., et al. (2024). *Psych-101*...
- Dwivedi, A., & Banerjee, D. S. (2024/2025). *MST in Incremental Graphs Through Tree Contractions* / *ContraMST*...
- Liu, S., et al. (2021). *Towards Emotional Support Dialog Systems (ESConv)*...
- Zhao, W., et al. (2024). *WildChat: 1M ChatGPT Interaction Logs in the Wild*...
