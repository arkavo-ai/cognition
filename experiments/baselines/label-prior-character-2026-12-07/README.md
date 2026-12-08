# Label-prior baseline, character role, 2026-12-07

**What ran.** The E2B-S1 development set (500 situations) went through [`datasets/e2b_s1_convert.py`](../../../datasets/e2b_s1_convert.py),
then [`evaluation/decision_eval/label_prior.py`](../../../evaluation/decision_eval/label_prior.py). Each question is
answered with its key's average distribution over the eligible stage-2 **training** targets (2,910 questions), and
reads nothing about the situation. Scoring uses [`score.py`](../../../evaluation/decision_eval/score.py) against Kimi's
unanimous development labels. The 503 split-vote questions are skipped.

| Metric | n | This baseline | E2B-S1 S0 label prior |
| --- | --- | --- | --- |
| Choice, top-1 in the acceptable set | 720 | 0.771 | 0.765 |
| Noul accuracy | 442 | 0.778 | 0.749 |
| Noul Brier | 442 | 0.179 | 0.227 two-class, so 0.114 one-sided |
| Score MAE, median level | 266 | 0.586 | 0.620 |
| Score MAE, expected level | 266 | 0.589 | 0.597 |

E2B-S1's prior uses each key's label frequencies in the *other development* situations. This one uses training
targets, so the two differ slightly. Both say the same thing: about 77% of Choice and Noul answers can be had without
reading the situation.

**The bar for System One (plan §8.2), proposed.** These targets add E2B-S1's margins to *this* prior, not to E2B-S1's own; confirm before they become a gate. To beat this prior by E2B-S1's prior margins (`s1-plan.json`: +0.05 Choice, +0.05 Noul, −0.15 Score MAE), System One needs:

| Metric | Target |
| --- | --- |
| Choice top-1 | ≥ 0.82 |
| Noul accuracy | ≥ 0.83 |
| Score MAE, median level | ≤ 0.44 |

Each needs a 95% interval that clears zero. The non-inferiority bounds against E2B-S1 apply as well.

Full metrics, split by group, are in [`metrics.json`](metrics.json).
