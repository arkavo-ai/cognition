# E2B-S1 development predictions, rescored with decision_eval, 2026-12-07

**What ran.** E2B-S1's per-item development predictions (`stage2-v4-20261013/development-evaluation/predictions.jsonl`,
1,931 questions) went through [`import_e2b_s1.py`](../../../evaluation/decision_eval/import_e2b_s1.py) and were scored by
[`score.py`](../../../evaluation/decision_eval/score.py) against Kimi's unanimous labels. These are the same questions
every System One arm is scored on. Scoring uses argmax and probabilities. E2B-S1's pack cutoffs, fitted on development
predictions for `should_speak`, `should_update_goals` and `ambient_topic`, are not applied.

| Metric | n | E2B-S1, this scorer | 95% interval | E2B-S1's own report | Label prior, per key |
| --- | --- | --- | --- | --- | --- |
| Choice, top-1 in the acceptable set | 720 | **0.835** | 0.808–0.862 | 0.836 | 0.771 |
| Noul accuracy | 442 | **0.799** | 0.761–0.836 | 0.798 | 0.778 |
| Noul Brier, one-sided | 442 | **0.144** | | 0.289 (two-class) | 0.179 |
| Score MAE, median level | 266 | **0.459** | 0.399–0.521 | 0.455 | 0.586 |
| Top-1 ECE, Choice and Noul | | 0.084 | | | 0.258 |

The intervals come from a bootstrap over situations.

**Brier convention.** E2B-S1's per-item Noul Brier equals 2 × (p(yes) − y)², which sums over both classes. `score.py`
reports the one-sided (p(yes) − y)². Halve E2B-S1's published Noul Brier values before comparing them with anything here.

**This is the comparison row for System One** (plan §8.2). The non-inferiority bounds and the "reads the situation"
margins over the prior are both measured against these numbers.
