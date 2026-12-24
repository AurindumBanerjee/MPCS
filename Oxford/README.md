# Oxford: AI & Relationships submission (main candidate)

Target: *Oxford Intersections: AI in Society*, **AI & Relationships** unit (OUP). 500-word abstract plus CV due **31 Dec 2026**
to airelationshipscfp@gmail.com; accepted articles 5,000-8,000 words, final manuscript due 30 Mar 2027.

Working title: **Relational Restraint: An Auditable Memory Mechanism for When AI Support Should Speak, Recall or Hold Back.**
MPCS is framed as a *support tool* that assists a human supporter, who keeps every decision.

## Layout

| Path | What it holds |
|:---|:---|
| `shared/memlib.py`, `shared/bench.py` | lexical memory library: exact BM25, concept-graph fast and slow paths, MPCS routing and hold-back, metrics |
| `datasets/esconv/` | ESConv (main supporter task); the code lives in `CogSci_Assistance/esconv_bench/` |
| `datasets/locomo/` | LoCoMo long-term conversational memory (CC BY-NC 4.0) |
| `datasets/longmemeval/` | LongMemEval-S cleaned: retrieval, abstention, scaling to 19,195 sessions (MIT) |
| `datasets/hri_cues/` | companion-robot enjoyment ratings, Swedish (CC BY 4.0): engagement prediction and threshold replay |
| `datasets/intima/` | INTIMA companionship prompts (CC BY 4.0), probe only |
| `datasets/emowoz_cs/`, `datasets/reddit_companion/` | **not available**: need a form / data-use agreement; READMEs say what to do |
| `results/RESULTS.md`, `results/figures/` | generated tables and six figures |
| `manuscript/` | `abstract.md` (generated), `manuscript_draft.md`, `requirements_checklist.md`, `cv_notes.md`, `references_to_verify.md` |

`datasets/*/raw/` is git-ignored (licences differ; LongMemEval is 290 MB).

## Reproduce (repository root, Windows or Linux; NumPy and matplotlib; dense runs also need torch, transformers, faiss)

```
python Oxford/datasets/locomo/run_experiment.py        # ~10 s
python Oxford/datasets/longmemeval/run_experiment.py   # ~3 min
python Oxford/datasets/hri_cues/run_experiment.py      # ~4 min
python Oxford/datasets/intima/run_experiment.py        # seconds
# dense experiments (TogAI env: C:/Users/aurin/anaconda3/envs/TogAI/python.exe)
python Oxford/datasets/locomo/run_dense.py
python Oxford/datasets/longmemeval/embed_subset.py     # ~50 min once, cached
python Oxford/datasets/longmemeval/embed_queries.py
python Oxford/datasets/longmemeval/run_dense.py        # ~2 min
python Oxford/datasets/intima/run_dense.py
python Oxford/datasets/longmemeval/embed_replication.py   # ~55 min once, cached
python Oxford/datasets/longmemeval/replicate_router.py    # ~2 min
python Oxford/learn_parameters.py                      # ~5 min; learned weights and router, cross-validated
python Oxford/build_report.py                          # tables and figures
python Oxford/manuscript/build_abstract.py             # abstract from the result files
python Oxford/manuscript/check_numbers.py              # flag numbers not found in results
```

Raw data: see each dataset's README for the source URL, licence and file names. The NRC VAD lexicon is expected at
`datasets/raw/NRC-VAD-Lexicon-v2.txt` (non-commercial; download from saifmohammad.com).

## Headline results (all from the scripts above)

- **Memory access.** Hybrid lexical + dense retrieval beats either alone (LoCoMo 0.575 -> 0.657 recall@10; LongMemEval subset
  0.922 -> 0.981). The query encoder then dominates latency (28-48 ms vs under 1 ms). The hand-set MPCS routing rule does no
  better than random; a learned router, frozen and tested on 320 new LongMemEval questions, beats random by +0.027 [0.018, 0.035] (74% of queries
  encoded, recall 0.972); on LoCoMo the gain is negligible.
- **Learned parameters** (cross-validated). Learned ranking weights do not clearly beat the fixed hybrid (LongMemEval +0.000;
  LoCoMo +0.013 [-0.002, +0.029]). Only the dense signal clearly matters. The learned router beats random on LongMemEval only.
- **Feedback.** ESConv supporters do not appear to adapt to approval (22.0% vs 21.4% strategy repeats). On real companion-robot
  ratings the engine's threshold rises after good feedback and falls after poor feedback, the opposite of the over-reliance
  worry, but with a "more willing to act after bad outcomes" side effect.
- **Prediction.** A Rescorla-Wagner learner predicts next-exchange enjoyment better than the MPCS memory model.
- **Restraint.** The tool's confidence is a weak signal for when to speak; word-level affect does not identify vulnerability prompts
  (AUROC 0.23); similarity to distressed ESConv seekers does better (0.67).

## Honest limits

One small untuned embedding model, single CPU machine, small human-companion corpus, no outcome study with
supporters. Two datasets that fit the call best need access you must arrange (see their READMEs).
