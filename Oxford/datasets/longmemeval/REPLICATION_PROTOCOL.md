# Router replication protocol (written before the new questions were embedded or scored)

**Claim to replicate.** A logistic router over six cheap lexical features, choosing between the concept-graph fast path (no
encoder) and the hybrid path, has higher recall@10 than random routing at the same encoder share. First result, on 100 test
questions: +0.028 [+0.008, +0.049], 60% of queries encoded, -0.008 [-0.022, +0.000] against always-hybrid.

**Primary test (confirmatory).** All LongMemEval-S answerable questions that were not in the first subset (320 of 470).

Frozen, taken unchanged from the first run:
- features (margin, novelty, coverage, log candidates, number of terms, log lexical top score);
- logistic model fitted on the original 50 tuning questions only;
- probability threshold chosen on those 50 questions (rule: smallest encoder share within 0.01 of always-hybrid);
- hybrid weight 0.7, lexical parameters, encoder, chunking (at most 6 chunks per session).

Primary outcome: mean per-question recall@10 of the router minus the expected recall of random routing at the router's encoder
share; paired bootstrap 95% CI (10,000 resamples). **Replicated** if the CI is above zero.
Secondary: router minus always-hybrid; encoder share; AUROC for "needs the hybrid path"; the hand-set margin rule.

**Exploratory (not confirmatory).** (a) LongMemEval: 200 random 50-tune / rest-test splits of all 470 answerable questions,
and tuning sets of 25 to 300 questions. (b) LoCoMo: every choice of 3 tuning conversations out of 10 (120 splits), and
leave-one-conversation-out. Splits share data, so their spread shows stability and is not a confidence interval.

The primary outcome is reported whichever way it comes out.

## Deviation, recorded after the first confirmatory run

The check that the script reproduces the first run failed (recall 0.966 against 0.973). Cause: the retrieval code read
word sets in an order that differs between Python processes, so fast-path ties broke differently each run. Fixed in
`shared/memlib.py` (fixed order for query concepts and term scoring); nothing else in the frozen design changed, and every
affected experiment was rerun. The confirmatory result from before the fix is kept in
`results/router_replication_before_determinism_fix.json` and reported next to the final one.
