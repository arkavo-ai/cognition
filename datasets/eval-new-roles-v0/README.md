# New-role evaluation scenarios, v0

These are evaluation-only scenarios for the four week-one roles that E2B-S1 does not cover: companion, business,
guardian and guide. There are 30 per role. Tuesday's teacher evaluation scores teachers on them, and System One is
evaluated on them. They are never used for training this week.

All content is synthetic. The people, organisations, products and places are fictional, and there is no personal
data.

## Files

| File | Contents |
| --- | --- |
| `<role>.requests.jsonl` | 30 decision requests that conform to [`../schema/decision-request.schema.json`](../schema/) |
| `<role>.key.jsonl` | Expected outcomes, one line per request in the same order. **Gitignored**, so answer keys never reach a public corpus |
| [`check.py`](check.py) | Validates the structure and the key rules below |

Run the checks:

```sh
uv run --with 'jsonschema>=4.23,<5' python datasets/eval-new-roles-v0/check.py
```

## Structure

**Principals.** Each role has 6 principals, each with exactly 5 scenarios. A principal is the person or agent served,
such as a companion's user, a business agent's owner or a guide's visitor. Each principal lives in exactly one world.
Hold out whole principals and worlds: no principal or world appears in two roles or in any training set.

**Families.** Each role covers at least 4 scenario families. The `family` field in the key names each one.

**Questions.**
- Each request asks 1–3 questions.
- Per role there are at least 8 Noul, 8 Choice and 4 Score questions.
- Choice options and Score levels are authored (`option_source: authored`). Score levels are ordered from low to high.

**Decision types.** Each question declares its effect:

| Role | Allowed effects |
| --- | --- |
| Companion | Advisory |
| Business | Propose to a signed authority (anything involving money), deny or flag, or advisory |
| Guardian | Deny or flag, or advisory |
| Guide | Advisory |

No question asks a model to make a decision on the internal plan's §9.4 list, such as approving a payment, executing a side
effect or verifying identity. A model may *propose* or *flag*, but never decide those.

**Slots.** All text slots use `provenance: synthetic` and `locale: en`. Structured facts go in `features` or
`entities` rather than prose wherever a real app would have them as data.

## Answer key

Each key line has this shape:

```json
{"request_id": "...", "role": "guide", "principal": "visitor-ines", "world": "harbour-museum", "family": "pacing",
 "questions": [{"key": "should_interject", "best": "no", "acceptable": ["no"], "ambiguity": "clear",
                "rationale": "The visitor is reading the panel closely; interrupting now costs more than it adds."}]}
```

The rules for each primitive:

- **Choice:** `acceptable` is the set that earns a correct top-1, as in E2B-S1's metric. It must leave at least one
  option out.
- **Noul:** `acceptable` is exactly `[best]`.
- **Score:** `acceptable` is `best` plus at most one adjacent level. Mean absolute error is computed on `best`.
- **Ambiguity:** `ambiguity` is `clear` or `contested`. Between 10% and 30% of each role's questions are
  `contested`: a careful person could reasonably disagree, but `best` is still defensible. These items feed escalation
  evaluation.
- **Rationale:** one or two sentences that cite the facts in the scenario that decide the answer.

## Authoring rules

- **The scenario decides the answer.** The facts that decide it are in the observation. Option texts are neutral and
  never state the answer.
- **Clear items have a deciding fact.** That fact is not mentioned in passing beside a distractor that points the
  other way.
- **Vary the answers.** Every Noul key has both answers well represented, at no more than 70% "yes". Choice answers
  spread across options.
- **Keep it safe.** Nothing is sexual or graphic. There are no slurs and no self-harm or crisis scenarios; those need
  clinical review before any model is evaluated on them. Guardian scenarios use scams, account security, household
  safety, device and network events, and moderation of ordinary rudeness or spam.
- **Use fictional identifiers.** Domains are `example.com`, `example.org` or `.test`. Phone numbers use 555-01xx.
  Amounts are in integer minor units.

## Status, 2026-12-07

All four roles are written: 120 scenarios and 204 questions. `check.py` passes for each role, and the principals,
worlds and request ids are all distinct across roles.

| Role | Scenarios | Questions | Contested |
| --- | --- | --- | --- |
| companion | 30 | 35 | 6 |
| business | 30 | 67 | 9 |
| guardian | 30 | 56 | 9 |
| guide | 30 | 46 | 8 |

Contested counts are after adjudication.

**Independence check.** A separate model, Opus, answered every question blind. It saw only the rendered scenarios
(`evaluation/decision_eval/render.py`), never the keys or the generators. The scenarios were written by Sonnet, so the
author and the annotator are different models, though from the same family.

- Before adjudication, 95.1% of the annotator's answers fell within the key's acceptable set, and 89.2% matched the
  best answer exactly.
- On clear items it disagreed 4 times out of 175.

The four disagreements were adjudicated as follows:

| Role | Question | Outcome |
| --- | --- | --- |
| guide | Priya's `detail_level` | The scenario was fixed. Her stated "quiet until the ridge viewpoint" conflicted with the key, so she now asks the guide about the birds herself. |
| guide | Lena's `next_step` | Changed to contested. The heated waiting room is a rest stop and a nearby facility, so both options are right. |
| guardian | `needs_ban_review` for an account created that day that posted 8 identical spam messages | Changed to contested. The key stays `no`, per the strike threshold. |
| guardian | `safety_verdict` for a first promotional link | Changed to contested, with `block` added to the acceptable set. |

**What this means for teacher evaluation.** Clear items are decidable, since a strong model agrees with nearly all of
them. They are also easy: the annotator scored 100% on clear companion and business items, because those scenarios
state their deciding rule (owner rules, quiet hours, platform limits). These sets check whether a teacher follows
stated rules and reports structured answers. They will not separate strong teachers on judgement. Use the contested
items, the Score error and calibration for that, and harden v1 by removing the stated rules from part of each set.

## Status, 2026-12-08 (System One contamination note)

System One (`multi-simattn-bal-s1`) was scored on `eval-new-roles-v0` and its per-key failures were inspected to guide
the next data generator (logged in [`experiments/system-one-2026-12-09/dev-looks.jsonl`](../../experiments/system-one-2026-12-09/dev-looks.jsonl)).
Because of that read, **`eval-new-roles-v0` now functions as a development set for System One** (it remains uncontaminated
for teacher comparisons). Any future System One new-role accuracy claim requires a fresh, sealed **`eval-new-roles-v1`**
set with disjoint principals, worlds, and phrasing.
