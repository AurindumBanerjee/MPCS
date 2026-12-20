# Do supporters win-stay-lose-shift on seeker feedback? (ESConv)

Numbers come from `CogSci_Assistance/esconv_bench/supporter_wsls.py` and `esconv_supporter_wsls.json`. Unit: supporter turn, then a seeker turn that carries a feedback score, then the next supporter turn. 'Stay' means the next supporter strategy equals the previous one. Descriptive statistics use all conversations; intervals are 95% bootstrap CIs over conversations.

5334 such triples from 1271 conversations; overall stay rate 21.9%. Feedback counts: {1: 46, 2: 132, 3: 795, 4: 1649, 5: 2712}.

## Stay rate by feedback

| Feedback | n | Stay (%) |
|---|---|---|
| 1 | 46 | 23.9 [11.1, 38.1] |
| 2 | 132 | 20.5 [14.2, 27.3] |
| 3 | 795 | 21.4 [18.5, 24.3] |
| 4 | 1649 | 21.8 [19.8, 23.6] |
| 5 | 2712 | 22.2 [20.6, 23.7] |

## Win versus lose

| Definition | n win / lose | Stay after win (%) | Stay after lose (%) | Difference (points) | Excess over the strategy's own stay rate, difference (points) | Permutation p (within previous strategy) |
|---|---|---|---|---|---|---|
| win_4plus_vs_lose_3minus | 4361 / 973 | 22.0 | 21.4 | +0.6 [-2.3, +3.4] | -0.2 [-2.9, +2.6] | 0.7098 |
| win_5_vs_lose_3minus | 2712 / 973 | 22.2 | 21.4 | +0.8 [-2.2, +3.7] | -0.3 [-3.3, +2.6] | 0.6868 |
| win_4plus_vs_lose_2minus | 4361 / 178 | 22.0 | 21.3 | +0.7 [-5.5, +6.5] | +0.5 [-5.7, +6.4] | 0.8342 |

## Stay rate by previous strategy (why the control matters)

| Previous strategy | n | Stay (%) |
|---|---|---|
| Question | 1279 | 20.3 |
| Restatement or Paraphrasing | 371 | 7.8 |
| Reflection of feelings | 410 | 8.3 |
| Self-disclosure | 501 | 12.6 |
| Affirmation and Reassurance | 762 | 18.8 |
| Providing Suggestions | 900 | 29.6 |
| Information | 370 | 17.3 |
| Others | 741 | 41.8 |

## Where supporters go when they switch (route of the next strategy)

| After | switches | reflect | deliberate | intervene | others |
|---|---|---|---|---|---|
| win_4plus | 3401 | 17.2 | 19.1 | 48.2 | 15.6 |
| lose_3minus | 765 | 19.9 | 20.5 | 47.8 | 11.8 |

## Held-out prediction of the next strategy (fit on 3773 train triples, scored on 798 test triples)

| Model | NLL per triple | Top-1 (%) |
|---|---|---|
| global_prior | 2.007 | 15.7 |
| previous_strategy | 1.923 | 26.4 |
| previous_strategy_and_feedback_win_lose | 1.933 | 25.9 |
| previous_strategy_and_feedback_5_levels | 1.944 | 26.4 |

Adding win/lose feedback to the previous strategy changes NLL by +0.0107 [-0.0021, +0.0248] (negative is better) and top-1 by -0.50 points [-2.19, +1.29]. Previous strategy alone against the global prior: NLL -0.0841 [-0.1173, -0.0536].

Caveats: feedback is given on about 38% of seeker turns and is skewed to 4 and 5, so poor-feedback cells are small; supporters were crowd workers following a helping-skills guide, not experienced counsellors; a supporter may stay because the seeker is still on the same topic, not because of the feedback. The figure is `figures/esconv_supporter_wsls.png`.

Open question for interpretation: I could not confirm from the data whether supporters saw the seekers' feedback scores while chatting. If they did not, a null result here says nothing about supporters' learning and only shows that these strategy sequences are not driven by the logged ratings; check the ESConv paper's collection protocol before citing this either way.
