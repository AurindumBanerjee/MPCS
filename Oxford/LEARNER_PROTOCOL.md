# Parameter learner: test plan (written before the first run)

**Component** (`shared/learner.py`): takes queries labelled with their evidence memories, split into train and test, and
learns (1) ranking weights over five signals for the slow path (lexical, dense, concept-graph, recency, affect match),
and (2) the router that decides when the slow path is needed. Test data is only scored, never fitted.

**Splits.** LongMemEval: 5 folds over all 470 answerable questions (seed 10). LoCoMo: leave one conversation out (10 folds).
The L2 penalty is chosen on a fifth of each training part; the router threshold on the training part
(smallest slow share within 0.01 recall of always taking the slow path).

**Primary comparisons** (mean per-question recall@10, paired bootstrap 95% CI; LoCoMo resamples conversations):
1. learned ranking minus the fixed hybrid (0.7 dense, 0.3 lexical);
2. learned router minus random routing at the same slow share.

**Secondary:** drop-one-signal ablation; learned router minus always slow; learned weights; training-size curve.

**Not untouched data.** Both benchmarks have been used in earlier experiments, and the fixed baseline and fast-path
settings were tuned on parts of them. This is cross-validation, not a fresh held-out test. Results are reported either way.
