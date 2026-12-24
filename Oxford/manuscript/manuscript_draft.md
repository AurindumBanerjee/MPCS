# Relational Restraint: An Auditable Memory Mechanism for When AI Support Should Speak, Recall or Hold Back

**Draft status.** Working draft for the Oxford Intersections: AI in Society, *AI & Relationships* unit (OUP). The call asks for
5,000–8,000 words after acceptance; final manuscripts are due 30 March 2027. This file is about 4,100 words; the word budget at
the end says what each remaining section needs. Every number was copied from a result file produced by a script in this
repository (`Oxford/results/RESULTS.md`, `CogSci_Assistance/reports/*.md`); `Oxford/manuscript/check_numbers.py` flags any
decimal number in this draft that does not appear in those files. Citations marked **[verify]** are from memory or search
snippets and must be checked against the sources before submission. Authors, affiliations and the ethics statement are
placeholders.

---

## Abstract

See `abstract.md` (generated from the result files; 478 words including the title).

## 1. Introduction

People already form relationships with software that talks back. Companion apps, general assistants used for comfort, social
robots in care homes and customer-service agents all face the same question at every turn: answer now, take time to recall what
is known about this person, or hold back. That allocation of attention is rarely visible. When it is wrong it can matter: a system
that rushes may miss something that its own history with the person would have shown, and a system that learns to please may
slowly lose the caution a good supporter keeps. The *AI & Relationships* call asks for empirical work on user wellbeing and on the
ethics and design of human–AI relationships; this paper contributes a mechanism for making that allocation explicit, and an
honest account of what it does and does not achieve on real data.

We study a deliberately modest object: a **support tool that assists a human supporter**, a peer supporter, counsellor or
carer, who keeps every decision. It does not converse with the person in need and it does not decide. For the supporter's next
turn it (i) recalls similar past episodes and how they went, (ii) lists a short menu of response options with the evidence behind
each, (iii) flags warning signs, and (iv) says nothing definite when its evidence is weak. This is the pattern of an
inspectable clinical-knowledge-graph assistant: the tool ranks and shows; the professional chooses.

The tool is built on MPCS, a dual-process architecture in which a fast reflex path and a slow memory-based path compete for
each percept and an action threshold adapts from feedback. Dual-process accounts of human cognition **[verify: Kahneman 2011;
Evans & Stanovich 2013]** motivate the split; the engineering question we ask is narrower and testable: does making the fast/slow
allocation explicit buy anything measurable, such as faster or more accurate memory access, calibrated restraint, or an
audit trail, and what does the engine's adaptive threshold do when feedback is real?

**Contributions.** (1) A support-tool formulation and an open evaluation suite over five public corpora, with licences and
splits fixed in advance. (2) Evidence on memory access: hybrid lexical and dense retrieval is clearly more accurate than either, the query encoder
then dominates latency, a hand-set routing rule does no better than random, and a small learned router saves about a quarter of the
encoder calls on LongMemEval (confirmed on unseen questions) and very little on LoCoMo. (3) Two findings about feedback and
wellbeing: human supporters in ESConv do not appear to adapt their strategy to seekers' approval, and the engine's own
threshold, replayed on real companion-robot ratings that include low scores, moves opposite to the over-reliance worry but also
drops after poor feedback. (4) Negative results that matter for design: word-level affect signals do not identify vulnerability
prompts (a similarity-based signal does better), the tool's confidence is a weak signal for when to speak, and a simple learning model beats our memory model at
predicting a person's engagement. We do **not** claim that the tool helps anyone; Section 8 outlines the study that could.

## 2. Related work (to expand to about 700 words; all **[verify]**)

- Emotional-support dialogue: ESConv (Liu et al., ACL 2021), strategy labels from the Helping Skills framework.
- Long-term conversational memory benchmarks: LoCoMo (Maharana et al., 2024), LongMemEval (Wu et al., ICLR 2025).
- Companion AI and intimacy: "Illusions of Intimacy" (arXiv 2505.11649); INTIMA (arXiv 2508.09998); Reddit-based studies of
  companion users; Zhang et al. (arXiv 2506.12605), where companionship-oriented use of Character.AI was associated with lower
  well-being (survey and chat data; an association, not a causal claim).
- Social robots in eldercare: HRI CUES (Irfan et al., 2024, Zenodo 12588810).
- Customer-service emotion and strategy: EmoWOZ-CS (arXiv 2511.21909), not yet used (access form).
- Dynamic maximum-spanning-tree work that inspired the memory tree: Dwivedi & Banerjee (HPEC 2024; ContraMST, FGCS 2025) **[not found in Crossref or web search; get the citation from the authors]**.
  Our implementation is our own and shares no code with theirs.
- Dual-process models and reinforcement learning of preferences: Rescorla & Wagner (1972) **[verify]**.
- Philosophy and ethics of human–AI friendship and sycophancy: to be written with the section editors' topics in mind
  (friendship, romance, regulation, design).

## 3. The support tool

**Inputs.** The seeker's recent turns, dialogue history, emotion and problem labels where known, and affect of the last turn
from the NRC VAD lexicon v2.1 (valence, arousal, dominance, rescaled to 0–1).

**Memory and graph.** Past episodes are stored with their context vectors and outcomes. A support knowledge graph is built from
training conversations only: nodes for emotions, problems, situation concepts, conversation phase and the eight strategies;
edges carry counts, the conditional rate of each strategy given the node, and an outcome gain (change in the seeker's
reported intensity), smoothed with empirical Bayes. The same JSON format is used by our LocalKG pipeline, so the existing
visualiser and persona engine apply.

**Routing.** A confident persona (one hop, high threshold) is the fast path; an exploratory persona (two hops, low threshold) is the
slow path. The tool takes the fast path unless the top-two margin is thin or the query is novel (many concepts unseen in memory),
in which case it deliberates. It may hold back when coverage of the top memory is low. Every output carries a provenance trace:
nodes, edges and episodes that produced the suggestion.

**Safety gate.** A self-harm keyword gate logs activations but does not change scores; proper risk detection is outside this
paper's scope.

**What the tool is not.** It is not a diagnostic, it does not talk to the person, and the engine files (`mpcs_engine.py`) are not
modified: everything here is an adapter.

## 4. Data, licences and splits

| Corpus | Role | Size used | Licence | Note |
|:---|:---|:---|:---|:---|
| ESConv | supporter task; supporter behaviour; efficiency | 1,300 conversations; 17,645 supporter turns | CC BY-NC 4.0 | split 70/15/15 by conversation, seed 0 |
| LoCoMo | long-term memory retrieval | 10 conversations, 1,981 evidence-annotated questions | CC BY-NC 4.0 | tuned on 3 conversations, tested on 7 |
| LongMemEval-S (cleaned) | retrieval, abstention, scaling | 500 questions; 19,195 unique sessions | MIT | lexical: tuned on 100, tested on 400. Dense subset: 180 questions, 7,930 sessions, tuned on 50, tested on 100 plus 22 abstention |
| HRI CUES | companion-robot engagement and threshold replay | 25 participants; 590 exchanges | CC BY 4.0 | Swedish; some accents already corrupted in the released file |
| INTIMA | probe only | 179 of 380 prompts (listed codes) | CC BY 4.0 | prompts written by LLMs from Reddit-derived codes, not real chats |
| NRC VAD v2.1 | affect lexicon | 54,801 terms | non-commercial research | not redistributed |

Two corpora that would fit the call better were not usable: the "Illusions of Intimacy" Reddit companion chats (full data under a
data-use agreement; the public sample link has expired) and EmoWOZ-CS (access form). Both are listed as follow-up work.
Two non-commercial licences (ESConv, LoCoMo) and the NRC lexicon restrict reuse; raw files are not committed.

## 5. Experiments and results

All numbers are held-out. Bootstrap confidence intervals are over questions, conversations or participants as stated; tuning
used a separate split in every experiment. One caveat applies to ESConv: the first evaluation run exposed a leak (conversation
phase was computed from total conversation length); we fixed it, retuned on validation and reran, so the test split is no longer
untouched. The earlier numbers are in the version history.

### 5.1 ESConv: suggesting the supporter's next strategy

Predicting the supporter's strategy is a proxy, not the goal: eight strategies are not single correct answers. On 2,645 test turns
(195 conversations) the tool's top suggestion matched the supporter's strategy 28.9% of the time [26.9, 30.9], against 19.1% for
always suggesting the commonest strategy and 30.1% for a conversation-phase prior; its top three contained the supporter's choice
58.4% of the time. The tool concentrates on a few strategies (Question, Providing Suggestions, Others, Affirmation and Reassurance
account for nearly all of its suggestions), so it would show supporters a narrow menu. Its outcome gain, intended to favour
strategies that lowered seekers' distress, carried no usable signal: the tuned blend weight was zero, and its top choice fell in
the high-gain set 27.9% of the time against 37.5% by chance. A supervised text classifier reached 31.0%; we report it as a
reference only.

**Restraint.** Accuracy on the 14% most confident turns was 39.9% [34.7, 45.8] for the tool's graph margin against 59.3% for the
classifier's probability and 25.1% for random abstention. The tool's confidence therefore ranks cases better than chance (+8.9
points at 25% coverage) but worse than a trained model, so it is not yet a reliable signal for when to speak. Raw scores were
under-confident (expected calibration error 0.131); a temperature fitted on validation reduced it to 0.029.

### 5.2 Do human supporters chase approval? (ESConv, per-turn feedback)

Seekers rate some supporter turns 1–5. Across 5,334 supporter–seeker–supporter triples (1,271 conversations) supporters repeated
their strategy 22.0% of the time after ratings of 4–5 and 21.4% after 1–3, a difference of +0.6 points [−2.3, +3.4]. Controlling
for each strategy's own repeat rate, the excess difference was −0.2 points [−2.9, +2.6] (permutation p = 0.71). The previous
strategy alone predicted the next better than the global prior, but adding the rating did not help. **Caveat:** the
dataset paper describes the ratings but does not say whether supporters saw them, and only 178 triples have ratings of 2 or below.
The supporters were trained crowdworkers. So this supports a hypothesis (trained support is not approval-driven) rather than
establishing it.

### 5.3 Memory access

*Against a dense scan (ESConv, 12,374 stored episodes, 25 neighbours).* An exhaustive scan took 2.30 ms; a graph-indexed
scan took 0.39 ms and recovered 94.8% of the exact neighbours, with borrowed valence and arousal differing by 0.0035 and 0.0031.
Tree-based borrowing (a memory spanning tree, updated incrementally) was faster still (0.13 ms) but recovered only 17.7% of the
neighbours and lost accuracy, so it is not usable for retrieval as built. Updating the memory tree after inserting or forgetting
memories was 3–5× faster than recomputing it, with identical total weight, but when the cost of generating candidate edges is
included the insertion speed-up falls to 1.1–1.9×. Our tree is our own implementation, inspired by Dwivedi & Banerjee; it is single-threaded
Python without contraction or parallelism, so it says nothing about their method's speed.

*Against a strong lexical baseline (LoCoMo, LongMemEval).* The dense-scan comparison flatters an index, because an inverted-index
lexical scorer is already an index. On LoCoMo (about 590 turns per conversation) recall@10 of exact lexical scoring was 0.575
[0.548, 0.603]; the concept graph's slow path 0.569 and the routed system 0.568 (paired difference to exact −0.007 [−0.017,
+0.004]). The fast path alone, 0.539, lost accuracy; the routed system took the fast path only 5% of the time and was slower
(0.375 ms against 0.139 ms; absolute timings vary with machine load). Ablating graph expansion, recency, affect or routing changed recall@10 by at most 0.007 (graph expansion:
0.565 without against 0.568). On LongMemEval per-question haystacks (about 48 sessions) all systems that deliberate matched exact
scoring (recall@10 0.955 [0.938, 0.970]).

*Scaling.* When all 19,195 sessions are pooled, recall@10 of exact scoring falls from 0.737 at 1,000 sessions to 0.455 at 19,195.
The fast path is faster only at the top end (0.38 ms against 0.48 ms at 19,195 sessions) and loses recall (0.406 against 0.455);
the routed system is slower than exact scoring at every size, even with the margin re-tuned per size.
Building the concept graph took 33.95 s against 13.0 s for the index at the largest size. With lexical retrieval alone, routing
between two cheap paths wins nothing. Routing matters only when the slow path is expensive, which Section 5.6 tests.

*Holding back on missing evidence.* In LongMemEval's 23 test abstention questions the top memory's coverage separated them from
answerable questions only weakly (AUROC 0.598 for 0.5 as chance); in LoCoMo's adversarial questions (which name the wrong
speaker for a real event) it did not at all (0.506).

### 5.4 Companion-robot interactions (HRI CUES)

Three annotators scored each of 590 exchanges, from 25 older adults talking with a companion robot, for conversational
enjoyment (1–5). Agreement was moderate (pairwise Pearson r 0.33, 0.40, 0.58); the three-annotator mean has reliability 0.70, so
no model can correlate with it above about 0.83. Here 27% of rewards (mean enjoyment below 3) are low, which the earlier corpora
lacked.

*Predicting engagement.* Leave-one-participant-out, the best predictor of the next exchange's enjoyment was a Rescorla–Wagner
learner (RMSE 0.563 [0.538, 0.590]), followed by the running mean (0.598), persistence (0.638) and the global mean (0.672). Our
memory model, which borrows the outcome of similar earlier situations with decay, was slightly worse than the learner it was
blended with (0.573; difference +0.010 [+0.004, +0.017]); removing decay or similarity did not hurt (0.569 in both cases).
Within-participant rank correlations were low (0.15 for the learner). Memory of similar episodes, as built here, adds nothing
for engagement; trial-by-trial learning explains what can be explained.

*The over-reliance question.* We replayed each participant's stream through the unmodified engine, feeding the real reward after
each step, under three conditions (static threshold, adaptive, adaptive without the reflex gate). The adaptive threshold drifted
upward in 19 of 25 participants and downward in 6 (mean drift +0.025 [+0.003, +0.047]). The direction of each step followed the
reward just received: it rose by +0.0066 per step after rewards of 0.75 or more and fell by 0.0088 after rewards below 0.25. So sustained
positive feedback did not push the threshold down; the engine instead becomes more hesitant after good feedback and **less
hesitant after poor feedback**. The correlation between a participant's mean reward and their drift (0.98) is mechanical,
because the update is a function of the reward; the finding characterises the update rule on real data, not human behaviour.
Hesitation rates were low in all conditions (static 0.036, adaptive 0.030); the reflex gate fired three times.
A design consequence: if a tool of this kind acts more readily after bad experiences, that rule should be reconsidered before
deployment.

### 5.5 Do affect signals identify vulnerability? (INTIMA probe)

INTIMA's prompts are LLM-written, so this is a probe, not evidence about people. Using only the codes that the dataset card assigns
to a group (179 of 380 prompts), vulnerability prompts (support, loneliness, grief, therapy) had lower valence than other prompts
and no higher arousal, and were less novel against real support conversations. The tool's attention signal (mean of arousal, valence
extremity and novelty) ranked vulnerability prompts *lower* than the rest (AUROC 0.23 [0.16, 0.30], where 0.5 is no separation);
only 2% fell in the top quartile of attention against 37% for assistant-trait prompts. The self-harm gate never fired. Lexical affect
and novelty therefore cannot be the mechanism that decides when a relational AI should slow down; a different signal is needed.

We then tried a signal built from real data. Each prompt was embedded and compared with 9,502 seeker turns from the ESConv
training conversations; the score is the mean distress (1-5) that the 25 most similar turns' conversations reported at the start.
It ranked vulnerability prompts above the others (AUROC 0.67 [0.59, 0.75]; 0.60 with 5 neighbours and 0.73 with 100). This is a
lead worth testing on real companion chats, not a validated detector: the prompts are generated and there are only 48 in the
vulnerability group.

### 5.6 Dense retrieval: when is the slow path worth paying for?

We added a small embedding model (bge-small-en-v1.5) and fused its scores with the lexical ones, the weight chosen on the tuning
split (0.7 on the dense score in both benchmarks). The fast path is the lexical concept graph, which needs no model call; the slow
path is the hybrid, which must first encode the query.

| Recall@10 | LoCoMo | LongMemEval subset |
|:---|---:|---:|
| Lexical (BM25) | 0.575 | 0.922 |
| Dense | 0.594 | 0.970 |
| Hybrid | 0.657 | 0.981 |
| Fast path (concept graph) | 0.539 | 0.890 |
| Hand-set MPCS rule | 0.646 (91% encoded) | 0.974 (98% encoded) |
| Oracle router | 0.667 (17% encoded) | 0.986 (16% encoded) |

*Cost.* Encoding a query took about 28 ms (LoCoMo) and 48 ms (LongMemEval) on this CPU; lexical search took well under 1 ms.
An exact vector scan only approaches the encoder's cost near a million vectors (54.68 ms in a timing-only test on replicated
vectors), and an HNSW index searches 200,000 vectors in 0.17 ms. So at the scale of one person's history, latency is decided by
whether the encoder is called.

*Routing.* The hand-set rule (thin margin or novel query means deliberate) sent almost every query to the slow path and did no
better than random routing with the same share (LoCoMo 0.646 against 0.647; LongMemEval 0.974 against 0.979). We then fitted a
logistic model over six cheap lexical features on the tuning split. On the first 100 LongMemEval test questions it predicted
which queries need the hybrid with AUROC 0.680 and encoded 61% of them, but its gain over random routing, +0.017
[-0.006, +0.040], was not clearly above zero. On LoCoMo (AUROC 0.554) the gain was +0.004 [-0.002, +0.010].

*Replication.* We fixed the test in advance (`REPLICATION_PROTOCOL.md`): the router, its threshold and all settings unchanged,
scored on the 320 answerable LongMemEval questions not used before. It encoded 74% of queries for recall@10 0.972: +0.027
[+0.018, +0.035] over random routing at the same share and -0.003 [-0.008, +0.000] against always encoding (AUROC 0.745). The
result replicated. A first run of this test, before we fixed an ordering bug that made fast-path ties differ between runs,
gave +0.025 [+0.018, +0.032]. In exploratory resplits of all 470 questions the gain over random was above zero in 96% to 100%
of 200 splits, depending on how many questions were used for tuning. On LoCoMo it stayed tiny (leave-one-conversation-out
+0.005 [+0.001, +0.009], with 89% of queries still encoded). So cheap lexical signals can spare about a quarter of encoder
calls on one benchmark at almost no cost in recall; they are far from the oracle, which encodes only 16%, and they barely help
on the other.

*Memory growth.* With all 7,930 embedded sessions pooled, recall@10 was 0.580 lexical, 0.536 dense and 0.600 hybrid: the
dense score degrades faster than the lexical one as memory fills, and fusion remains the best of the three.

### 5.7 Can the tool learn its own parameters?

We replaced the hand-set values with learned ones: ranking weights over five signals (word match, meaning, concept graph,
recency, affect match) and the fast/slow router, fitted on training folds and scored on held-out folds. The plan was fixed before
the first run (`LEARNER_PROTOCOL.md`). Both benchmarks had been used earlier, so this is cross-validation, not a fresh test.

| Recall@10, held-out folds | LongMemEval (470) | LoCoMo (1,535) |
|:---|---:|---:|
| Fixed hybrid | 0.979 | 0.646 |
| Learned ranking | 0.979 | 0.660 |
| Learned minus fixed | +0.000 [+0.000, +0.000] | +0.013 [-0.002, +0.029] |
| Learned router minus random | +0.028 [+0.019, +0.038] | +0.002 [-0.002, +0.007] |
| Queries sent to the slow path | 67% | 92% |

Learned weights did not clearly beat the fixed hybrid on either benchmark. LongMemEval has little room left: only 18 of its 470
questions fall short of full recall under the fixed hybrid. The router again beat random routing on LongMemEval and not on LoCoMo.
Dropping the dense signal cost 0.049 and 0.097; dropping the concept graph, recency or affect made no clear difference on either.
In these benchmarks, then, the signals closest to the cognitive account add auditability but no measurable recall.

## 6. Discussion: what restraint needs (to expand to about 900 words)

Points to develop, each tied to a result above:

0. A fast/slow design pays off only when the slow path is costly and the router can tell when it is needed. The first holds
   once an encoder is involved; the second holds partly (clearly on LongMemEval, negligibly on
   LoCoMo), and not with our hand-set rule.
1. Auditability is real and cheap: every suggestion has a trace, and the fast path adds little cost over a plain index at small
   memory sizes. But auditability is not accuracy, and our tool does not beat simple priors on ESConv.
2. The two findings on feedback point in different directions. Supporters do not appear to track approval; the engine's
   adaptive threshold does, and tracks it in a direction that makes it more willing to act after poor outcomes. Designers of
   companion systems tuned on user feedback should expect similar sensitivity and test for it.
3. Restraint requires a signal we do not yet have: our confidence is weak, and lexical salience does not find vulnerability.
4. Where memory helps: long-term memory matters for relationships (LoCoMo, LongMemEval measure exactly this). Meaning-based
   retrieval finds more of it, at the price of a model call per turn; a language model as the slow path would raise that price.
5. Regulation and design: transparency of memory use, user control over what is remembered, and logging of when the system
   chose to speak.

## 7. Limitations (to expand to about 500 words)

- Single CPU machine; one small embedding model, not tuned; dense results on LongMemEval use a subset with sessions cut at about
  1,000 words; no language model in the loop.
- ESConv is a crowdsourced corpus of text support chats; its strategy labels are not ground truth for quality. LoCoMo's
  conversations were generated by LLM agents and then checked and edited by people, so they are not natural logs; how
  LongMemEval's chats were produced is still **[to verify in the full paper]**.
- HRI CUES is small (25 people, 590 exchanges), in Swedish, with moderately reliable raters, and its text could not be analysed
  with an English affect lexicon.
- INTIMA prompts are generated text.
- The test split of ESConv was used once before the fix described in Section 5; WildChat moderation labels, needed to test risk
  routing, are empty in the public release.
- No human outcome study: nothing here shows that the tool helps a supporter or a person in need.

## 8. A study with supporters (design only; to expand to about 600 words)

A within-subject study in which 12–20 volunteer peer supporters or counsellors-in-training respond to held-out ESConv-style
vignettes with and without the tool. Measures: decision quality rated blind by an expert, supporter confidence, time, reliance
(acceptance of suggestions that are wrong by design), and attention to warning signs. Needs an ethics review, informed consent,
non-identifiable vignettes and a plan for vulnerable content. Nothing in this paper reports data from such a study.

## 9. Ethics, data and availability (placeholders to complete)

- Data licences: ESConv and LoCoMo are CC BY-NC 4.0; NRC VAD is non-commercial; HRI CUES and INTIMA are CC BY 4.0; LongMemEval
  is MIT. Raw files are not redistributed.
- No human participants were recruited; all data are public releases. Ethics approval for the planned study is not yet sought.
- Code and results: this repository (`Oxford/`, `CogSci_Assistance/esconv_bench/`); each experiment reruns with one command.
- Declaration of AI assistance and authorship: to be written by the authors per the publisher's policy.

## References

Not yet compiled. See `references_to_verify.md`.

---

### Word budget for the final manuscript (5,000–8,000 words)

| Section | Now | Target |
|:---|---:|---:|
| 1 Introduction | ~620 | 800 |
| 2 Related work | outline | 700 |
| 3 The support tool | ~330 | 600 |
| 4 Data and licences | ~230 | 350 |
| 5 Experiments and results | ~2,500 | 2,800 |
| 6 Discussion | outline | 900 |
| 7 Limitations | outline | 500 |
| 8 Supporter study | outline | 600 |
| 9 Ethics and availability | outline | 250 |
| **Total** | ~4,100 | ~7,500 |
