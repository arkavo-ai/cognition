# datasets

Schemas, provenance and licence records. Training data is synthetic or authored, plus the team's own staged sensor recordings, which are research data; there is no user data (plan §5). Raw
media, copied run data and evaluation answer keys are gitignored.

| Path | What it is |
| --- | --- |
| [`schema/`](schema/) | The shared decision request and decision record (plan §9), with worked examples and a validator |
| [`eval-new-roles-v0/`](eval-new-roles-v0/) | 30 evaluation-only scenarios each for companion, business, guardian and guide. Answer keys are gitignored |
| [`licences.md`](licences.md) | Licence and provenance records for third-party models, starting with the text-encoder candidates |
| [`e2b_s1_convert.py`](e2b_s1_convert.py) | Converts E2B-S1's development set (the character role) and its stage-2 training and held-out splits into decision requests, answer keys and teacher targets. Output goes to the gitignored `e2b-s1/`, with `provenance.json` |

**E2B-S1 holdout.** E2B-S1's stage-2 partition holds out situations, not characters. Its training and held-out splits
share 22 characters, and only 4 characters (`len`, `oz`, `pell`, `zara_rally`) are excluded from both. The
development set uses the same Game of Mods cast. Character-level generalisation can therefore only be measured on
the new-role sets this week, where principals and worlds are disjoint.
