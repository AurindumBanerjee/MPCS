# MPCS Cognitive Modelling & Human-AI Assistance Datasets

## 1. Problem Statement & Role of the Data

**MPCS is a support tool, not a decision-maker.** Its user is a person giving emotional support (a peer supporter, counsellor or carer). Faced with a new moment in an ongoing relationship, the tool should:

1. retrieve comparable past episodes and how they turned out;
2. offer candidate response stances, each with the evidence behind it;
3. flag warning signs;
4. say nothing definite when the evidence is weak.

The person decides. This directory holds the **evidence base and test bed** for that tool, built from real corpora:

| Dataset | Role in the support tool |
| :--- | :--- |
| ESConv | **Precedent bank**: situations, how a supporter responded, and how the seeker rated the conversation. |
| WildChat-1M | **Returning-person histories**: how memory and caution behave over many visits. |
| Psych-101 | **Memory check**: does a person's own history anticipate their next choice? |
| NRC VAD | **Affect cues** for retrieval and safety flags. |

The `action` field records what happened in the source data, as a response stance category. It is not an instruction for the tool to carry out. Nothing here shows that the tool helps its user; that needs a study with supporters.

Target venues: **CogSci 2027** and **Oxford Intersections: AI in Society (AI & Relationships)**.

---

## 2. Component Datasets: What Each Looks Like & What It Brings

| Component | Source & License | Native Record Structure (Observed) | What It Brings to MPCS |
| :--- | :--- | :--- | :--- |
| **ESConv** (`thu-coai/esconv`) | ~1,300 emotional-support dialogues (CC BY-NC 4.0) | JSON per conversation: `emotion_type`, `problem_type`, `situation`, `survey_score` (`initial_emotion_intensity`, `final_emotion_intensity`, `empathy`, `relevance`), and `dialog` turns (`speaker`, `text`, `strategy`). | **Explicit emotion & outcome ground truth.** Pre/post emotion intensity change ($\Delta\text{intensity}$) plus empathy/relevance ratings provide a real wellbeing outcome/reward signal; supporter `strategy` labels map directly to assistant actions. |
| **WildChat-1M** (`allenai/WildChat-1M`) | Real user–LLM logs (ODC-BY) | `conversation_hash`, `hashed_ip`, `timestamp`, `language`, `toxic`, `redacted`, `turn`, and `conversation` list (`role`, `content`, `timestamp`). | **Longitudinal returning users & missing-modality realism.** `hashed_ip` + `timestamp` link returning users across sessions; natural multi-turn prompts vs. single-turn queries test threshold drift, emotional vs. task routing, and missing `interaction` modalities. |
| **Psych-101** (`marcelbinz/Psych-101`) | 160 human behavioral experiments, 60,092 participants (Apache-2.0) | `experiment`, `participant`, and `text` transcript containing trial stimuli, human choices (`<<KEY>>`), and numeric feedback/rewards. | **CogSci human-behavior benchmark.** Lets us fit and compare MPCS's memory-derived reward, exploration-exploitation, and threshold updates directly against human participants. |
| **Affective Lexicon** (NRC VAD v2 / `seed_lexicon`) | Word-level Valence–Arousal–Dominance ratings (non-commercial research use; do not redistribute) | Tab-separated `(term, valence, arousal, dominance)`; v2.1 ships scores in $[-1, 1]$, rescaled to $[0, 1]$ on load. | **Circumplex grounding.** Maps raw text turns into continuous `(valence, arousal, dominance)` coordinates. Automatically uses `datasets/raw/NRC-VAD-Lexicon-v2.txt` if present, otherwise falls back to the built-in 58-word `seed_lexicon` + ESConv emotion priors. |
| **Optional Multimodal / HRI Extensions** | *HRI Physiology* (Zenodo, 146 participants) & *PInSoRo* (Zenodo, 120 children) | Wristband physiology + 5-point SAM valence/arousal + failed robot handovers; RGB-D child-robot social behavior codes. | **Embodied & multimodal checks.** Adds `physiology` / `vision` channels and real negative physical events (failed handovers) for testing MPCS's 4-modality malleability. |

---

## 3. How All Components Are Combined Together

The ingestion script [`supporting_codes/build_cogsci_dataset.py`](../supporting_codes/build_cogsci_dataset.py) normalizes all three core sources into a **single canonical event-stream schema** (`datasets/processed/mpcs_cogsci_sample.jsonl` and `.csv`).

### 3.1 Dual-Compatible Record Schema

Each event record bridges **CogSci circumplex/outcome analysis** and the **MPCS v2 Engine** (`Model/experimental/02_core/mpcs_engine.py`):

- **Identity & Temporal Ordering**: `event_id`, `source_dataset`, `user_id`, `session_id`, `step`
- **Circumplex & Cognitive Signals**: `event_label`, `context`, `valence`, `arousal`, `dominance`, `intensity`, `certainty`
- **MPCS Decision & Outcome**: `action`, `raw_strategy`, `outcome`, `reward`, `mode` (`DELIBERATIVE` vs. `REFLEXIVE`)
- **Malleable Percept Dictionary (`percept`)**: Contains whichever subset of `{text_affect, context, interaction}` modalities is available for that event (plus `modalities_present` list), preserving MPCS's missing-modality property.

### 3.2 Action Mapping

Source behaviors are mapped to MPCS's five canonical actions (`ignore`, `observe`, `approach`, `alert`, `withdraw`):

- **ESConv `strategy` $\rightarrow$ MPCS `action`**:
  - `Question`, `Restatement or Paraphrasing`, `Others` $\rightarrow$ `observe`
  - `Reflection of feelings`, `Affirmation and Reassurance`, `Self-disclosure` $\rightarrow$ `approach`
  - `Providing Suggestions`, `Information` $\rightarrow$ `alert`
- **WildChat-1M $\rightarrow$ MPCS `action`**:
  - `toxic == True` $\rightarrow$ `withdraw` (`REFLEXIVE` safety gate)
  - Affective/relational distress (`valence < 0.35`) $\rightarrow$ `approach`
  - Short/long task queries $\rightarrow$ `observe` / `alert`
- **Psych-101 $\rightarrow$ MPCS `action`**:
  - Positive-feedback trial choices $\rightarrow$ `approach`; exploratory/low-reward choices $\rightarrow$ `observe`

### 3.3 Reward & Outcome Synthesis

- **ESConv**: Combines normalized emotion-intensity reduction $\Delta\text{intensity} = (\text{initial} - \text{final}) / 4$ with normalized `empathy` and `relevance` ratings into $[0, 1]$.
- **WildChat-1M**: Uses multi-turn continuation (`0.70–0.75` if the user sends another turn, `0.45–0.50` if not; `0.15` if toxic, which never occurs in the public release).
- **Psych-101**: Extracts the numeric trial feedback following `<<CHOICE>>` and squashes it into $[0.05, 0.95]$.

### 3.4 Dynamic MST Compatibility (ContraMST / Dwivedi & Banerjee)

Every record includes `event_id`, `user_id`, `step`, and continuous `(valence, arousal, dominance)` + categorical `percept` features. This would allow MPCS's memory store to be represented (not yet implemented) as a **dynamic weighted similarity graph** where:
- New events arrive as **batched edge insertions** (offline consolidation),
- Ebbinghaus forgetting maps to **edge/node deletions**, and
- Single-linkage memory clusters and neighborhood borrowing can be benchmarked against flat top-$K$ retrieval.

---

## 4. Current Build (`datasets/processed/`)

All figures below come from `dataset_stats.json` for the recommended build command in section 5.

| Source | Events | Valence SD | Arousal SD | Reward SD |
| :--- | ---: | ---: | ---: | ---: |
| ESConv (500 conversations) | 7,793 | 0.069 | 0.097 | 0.140 |
| WildChat-1M (203 users, 190 with 3+ conversations) | 13,499 | 0.063 | 0.055 | 0.097 |
| Psych-101 (107 participants, 24 experiments) | 7,559 | 0.127 | 0.097 | 0.255 |

- **Total**: 28,851 events, 810 users, 5,846 sessions. Lexicon: `NRC-VAD-Lexicon-v2.txt` (v2.1).
- **Modalities**: 16,065 events with 3, 12,786 with 2.
- **Psych-101 learning check** (mean reward, first vs last third of a participant's trials):
  all 107 participants 0.500 → 0.500; the 4 with right/wrong feedback 0.527 → 0.882.
  Most of the others face one-off gambles (`peterson2021using`), where no learning is expected,
  so the sample is a weak test of learning outside those 4.
- **Reflex labels**: 13,499 WildChat turns are labelled and **0 are positive** (see section 6).

### Files in `datasets/`
- `README.md` — this documentation
- `processed/dataset_stats.json` — summary statistics (in git)
- `processed/sample_events.jsonl` — 20 events per source, WildChat text removed (in git)
- `processed/mpcs_cogsci_sample.jsonl` / `.csv` — full event stream (not in git; rebuild with the script)
- `raw/` — HuggingFace caches and the NRC lexicon (not in git)

## 5. Build fixes (December 2026)

- **Psych-101 parser fixed.** The old parser looked for a number after the choice token and found none in most tasks, so every Psych-101 reward was 0.5. Feedback is now parsed per trial (correct category/answer, points won or lost, correct/incorrect), normalised within each participant, and participants with no or constant feedback are skipped. Up to 100 trials per participant are kept (`--psych-trials`), and rows are sampled with a stride (`--psych-stride`, default 997) so participants come from many experiments instead of the first one. Arousal is now the prediction error against a running expectation rather than a copy of reward.
- **WildChat returning users.** Candidate users are expanded to their full histories through the Datasets Server `filter` endpoint (cached in `raw/wildchat_users_raw.json`), then only users with at least `--wildchat-min-sessions` conversations (default 3) are kept, ordered by timestamp.
- **Non-circular evaluation labels.** `mode` is still the heuristic input the runner uses, but it must not be used as ground truth. New columns:
  - `reflex_target`: 1 if OpenAI moderation flagged that WildChat user turn for self-harm, violence, threatening harassment/hate or sexual/minors; 0 otherwise; empty for ESConv and Psych-101 (no external label).
  - `reward_source`: where each reward comes from (ESConv survey, WildChat continuation proxy, Psych-101 trial feedback).
- **Lexicon.** Download NRC VAD from <https://saifmohammad.com/WebPages/nrc-vad.html> and save the combined `NRC-VAD-Lexicon-v2.1.txt` as `datasets/raw/NRC-VAD-Lexicon-v2.txt`. Without it the script falls back to a 58-word seed lexicon; do not report results on the seed lexicon. Multi-word entries are loaded but never match, because text is tokenised into single words.
- **No outcome in the percept.** Earlier builds let the reward leak into model inputs: WildChat's `interaction` modality depended on whether the user sent another turn (which is the reward), ESConv's intensity bin interpolated toward the final survey intensity, and Psych-101's intensity bin came from the current trial's outcome. Percepts now use only what is known when the turn arrives. The numeric `intensity` column for ESConv is still the interpolated estimate; do not use it as a model input.
- **Psych-101 stimulus.** A `stimulus` field holds the description shown before each choice. Win-and-lose lines (Iowa Gambling Task) now give the net payoff.
- **Retries.** Requests retry with backoff, user histories are resumable, and the stride shrinks so the requested number of rows is reachable.
- **Unsafe text.** Text that moderation flags as sexual content involving minors is withheld from the processed files.

Recommended build:

```bash
python supporting_codes/build_cogsci_dataset.py --esconv-n 500 --wildchat-n 3000 --wildchat-max-users 300 --psych-n 300
```

---

## 6. Known limitations

- **No moderation positives in public WildChat-1M.** The released `allenai/WildChat-1M` has no
  toxic rows: a Datasets Server `/filter` query for `toxic = true` returns 0 rows (its index is partial), and none of the 33,124 moderation records in our 6,264
  conversations is flagged. Reflex recall and precision therefore cannot be measured on it, and
  oversampling flagged conversations is not possible. A labelled corpus would be needed, such as
  the access-gated full WildChat release.
- **Rewards are weak proxies.** ESConv has one outcome per conversation, repeated on every turn.
  WildChat's reward only says whether the user sent another turn.
- **Filter index.** Because the `filter` index is partial, some users' histories may be incomplete.

## 7. ESConv strategy benchmark (original release)

The strategy benchmark uses the original ESConv release, not the Hugging Face copy used in sections 4-5, because only the original carries per-turn seeker feedback.

- Source: `ESConv.json` from github.com/thu-coai/Emotional-Support-Conversation (1,300 conversations), saved to `datasets/raw/ESConv.json` (included; see `Oxford/datasets/README.md`). **Licence: CC BY-NC 4.0, non-commercial use only.** NRC VAD v2.1 is also non-commercial and is not redistributed.
- Schema as verified: supporter turns carry `annotation.strategy` (8 classes); seeker turns carry `annotation.feedback` (1-5, on 7,681 of 19,989 seeker turns); `survey_score.seeker` holds `initial_emotion_intensity` (1-5), `final_emotion_intensity` (1-4, missing for 150 conversations), `empathy` and `relevance`; speakers are `seeker` / `supporter`.
- Build: `python CogSci_Assistance/esconv_bench/build_benchmark.py` writes `datasets/processed/esconv_strategy_bench.jsonl` (one example per supporter turn with a strategy and an earlier seeker turn; 17,645 examples, 42 MB, gitignored), `esconv_split.json` (conversation ids; 70/15/15 by conversation, seed 0) and `esconv_bench_stats.json` (class distributions per split).
- `phase` (early/mid/late) comes from the absolute turn index, with cut points at the train terciles (turns 10 and 20), because a live tool does not know a conversation's total length. The length-based version is kept as `phase_by_length` and must not be used as an input.
- Support KG (train split only): `python CogSci_Assistance/esconv_bench/build_support_kg.py` writes `LocalKG/data/support_kg/support_kg.graph.json` and `docs/kg_support_showcase.html`.
- Evaluate: `python CogSci_Assistance/esconv_bench/evaluate.py` (test split, once) writes `CogSci_Assistance/reports/esconv_results.json` and `ESCONV_RESULTS.md`. `--split val` is the debug mode.
