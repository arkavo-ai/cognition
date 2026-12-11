# Week Three Priority 1 Diagnostics — Zero-Dev-Look Falsification Suite (`N2–N6`)

> **Zero-dev-look discipline (2026-12-11):** Every diagnostic in this directory ran strictly on `stage2-train`, `stage2-heldout`, `eval-new-roles-v0`, `eval-new-roles-v1`, and frozen 5-role validation (`n = 1,889`). **Zero** new reads of `datasets/e2b-s1/character.key.jsonl` (`dev-looks.jsonl` stays frozen at `95`) and **zero** access to sealed `datasets/e2b-s1/e2b-s1-data/acceptance.jsonl` (R11). Total cloud spend for this suite: **`$0.66`** (`$0.6598`, Wafer Ergo 300-item split-vote + logprobs retest; cumulative project spend **`$16.98 / $250`**).

## Executive Falsification Table

| Diagnostic | Evaluation Criterion | Measured Result (Zero Dev Reads) | Verdict |
| --- | --- | --- | --- |
| **`N2` Dev Freeze** | Make val-only / no dev prediction the default across training & sweep runners | `train_nli.py` disables `character.requests.jsonl` prediction unless `--predict-dev` is passed; `run_encoder_scale.py` defaults to val-only (`--eval-dev` opt-in); legacy Week-2 dev-scoring scripts (`run_h256_ergospeak.py`, `run_h256_control.py`) now refuse to run unless `--eval-dev` is explicitly passed | **DONE** |
| **`N6` Truncation** ([`truncation_diagnostic.json`](truncation_diagnostic.json)) | Measure premise truncation and lexical evidence-line loss at `320` vs `512` (pairwise layout) | `98.6%` of pairwise `stage2-heldout` is truncated at `320` (`p50 = 470`, `p90 = 630`), cutting `95.3%` of `memory`, `99.7%` of `world`, and `61.3%` of `persona`. **However, overall lexical evidence-line loss is `< 10%`:** **`5.8%`** (heldout) / **`9.0%`** (train), with `commit_flag` at `0.0%` (Q-only focus misses options; `focus_hit_rate = 0.0%`). Only `goal_status` (`n = 44`) exceeds `10%` (`18.8%` heldout / `21.5%` train), and on `goal_status` lost-evidence items actually scored `0.905` (`n = 14`) vs `0.711` (`n = 30`). Overall accuracy across scene-length buckets `321–512` vs `>512` (both truncated at `320`) is flat (`0.6796` vs `0.6820` on `H=256`). | **MIXED / WEAK for context length alone** *(confirmed by N1 sweep where `T=320/448/512` are within `~1σ`; N1's value is listwise single-pass + option-aware `Focus:` + speed, not `T=512` alone)* |
| **`N5` Split-Vote Reliability** ([`split_vote_ceiling.json`](split_vote_ceiling.json)) | Test cross-teacher & same-teacher `K=3` split-vote stability (`κ < 0.3` trigger) | **Cross-teacher** Qwen vs Ergo split agreement is near-chance: `κ = +0.088` (train, `n = 1,844`) and **`+0.121`** (heldout, `n = 891`) — triggers `κ < 0.3`. **Same-teacher** Wafer Ergo test-retest (`$0.66`, `n = 238` strict `K=3` single-question re-prompts): **`κ = +0.429`** *(does NOT trigger `< 0.3`; moderate reliability with no CI computed on `n = 238`)*, `P(split2 \| split1) = 0.648`, `P(split2 \| unam1) = 0.204`, `top1 = 86.1%`. A 2-state heuristic (flag all run-1 splits, then random) requires flagging `91.7%` (`2.73×` its `0.336` base rate), whereas continuous `dat_xdistil384-s2` `combo` (`AUROC 0.692`) hits `95%` recall flagging **`72.8%`** (`2.84×` its `0.256` base rate). | **RETIRE `≤ 1.3×` `@95%` on binary `K=3` splits** *(noisy, cross-teacher `κ ≈ 0.1`, base-rate-dependent; replace with selective accuracy + continuous 6-vote `AUROC ≥ 0.70`)* |
| **`N3` Learning Curve** ([`learning_curve.json`](learning_curve.json)) | Check whether `50% → 100%` drops frozen-val NLL `≥ 0.01` | `H=256` 3-seed mean (`ddof = 1`, single subset draw `seed=2026`, fixed 6 epochs): 5-role raw `select` NLL `0.9877 → 0.8466 → 0.7431` (`-0.1035`); **character-only NLL** `0.9472 → 0.8852 → 0.8382` (**`-0.0470`**, `>4×` threshold) and character acc `0.6031 → 0.6481 → 0.6788`. *Confounders:* fixed 6 epochs couples fraction to optimizer steps, and 5-role select is synthetic-dominated. | **PROVISIONAL PASS** *(character-only `-0.047` clears `0.01`; run a step-matched character-only curve on N1 before Priority 3 `$45–55` spend)* |
| **`N3` Logprobs Probe** ([`split_vote_ceiling.json`](split_vote_ceiling.json)) | Check whether Wafer Ergo returns non-trivial answer-token soft logprobs | Wafer returns logprobs on `297/300` rows (`291` matched first answer tokens): `p50 top-1 = 0.991`, `p10 = 0.881`, `23.0% < 0.95`. *Caveat:* renormalizing over top-k and matching only the first answer token can overstate sharpness on options with shared prefixes. | **Mostly sharp** *(keep `K=3` empirical votes as primary soft signal)* |
| **`N4` Weight Soup Basin & Calibration** ([`soup_basin_check.json`](soup_basin_check.json)) | Check whether independent seeds share a linear low-loss basin (`barrier ≤ 0`) | **Positive raw-NLL barriers on `6/6` pairwise midpoints:** `H=256` `+0.187` to `+0.405` (uniform soup `1.1380` raw / `0.9863` `cvT` hitting the `0.4` temp-grid floor); `H=384` `+0.016` to `+0.106` (uniform soup `0.8721` raw / `0.7136` `cvT` vs seed mean `0.6810` `cvT`). 3-seed probability ensemble drops 5-role raw select NLL to `0.6871` (`H=256`) / `0.6528` (`H=384`). 5-fold CV per-primitive temperature scaling (`T_score = 1.35–1.96`) flips `dat_xdistil384-s0` from last (`0.7482`) to 1st (`0.6735`) strictly on frozen val. | **DROP cross-seed uniform soup; ADOPT per-primitive CV temperature calibration** |

---

## 1. `N6` Truncation & Dropped-Slot Diagnostic (`truncation_diagnostic.json`)

Evaluated on the **pairwise** prompt layout (`microsoft/xtremedistil-l6-h256-uncased` WordPiece tokenizer, `train_nli.build_premise_str` + `encode_option_hypothesis`; note single-pass `N1` spends additional segment-A budget on options — see [`../week3-n1-singlepass-2026-12-12/n1_token_lengths.json`](../week3-n1-singlepass-2026-12-12/n1_token_lengths.json)):

### Slot Cumulative Token Cutoffs (Pairwise Layout; `stage2-heldout` `n = 382`, `stage2-train` `n = 818`)

At `max_tokens = 320` (`~270` premise tokens after `[CLS]/[SEP]` + option hypothesis), `slot_order = (context, observation, journey, facts, persona, memory, world)` clips the trailing slots:

| Slot | `stage2-train` Mean / p90 Tok | `stage2-train` Cum End p50 / `>270` / `>460` | `stage2-heldout` Mean / p90 Tok | `stage2-heldout` Cum End p50 / `>270` / `>460` | What Gets Dropped |
| --- | ---: | ---: | ---: | ---: | --- |
| `context` | `101.2` / `178` | `76` / `0.2%` / `0.0%` | `104.2` / `183` | `95` / `0.5%` / `0.0%` | Activity, player speech, mood, trust, affinity |
| `journey` | `53.0` / `78` | `143` / `4.4%` / `0.0%` | `48.8` / `80` | `140` / `5.0%` / `0.0%` | Active flags, player goals |
| `persona` | `155.6` / `228` | `302` / `64.2%` / `6.0%` | `151.9` / `220` | `289` / `61.3%` / `9.2%` | Character goals & `Knows:` secrets |
| `memory` | `96.3` / `143` | `395` / `94.6%` / `25.9%` | `99.2` / `148` | `389` / `95.3%` / `23.0%` | `Biography:` & `Witnessed` events |
| `world` | `43.0` / `47` | `439` / `99.8%` / `42.2%` | `41.8` / `47` | `433` / `99.7%` / `38.2%` | Arc/phase/location context |

### Per-Key Truncation, Evidence Loss, and Scene-Length Breakdown (`stage2-heldout`, `n = 1,459` / `1,458` eligible)

> **Important methodological caveat:** Both `321–512` and `>512` buckets were truncated at `320` tokens in the pairwise models, so comparing `321–512` vs `>512` measures **scene-length differences** rather than a clean truncation ablation. Overall 3-seed accuracy across the two buckets is flat on `H=256` (**`0.6796`** vs **`0.6820`**) and actually higher on `>512` for `H=384` (`0.6859` vs `0.7227`, driven by `next_action`). Overall lexical evidence-line loss is **`5.8%`** (heldout) / **`9.0%`** (train), below `10%`.

| Key | `n` | p50 / p90 Tok | Trunc `@320` / `@512` | Focus Hit | Ev Lost `@320` / `@512` | `H=256` Acc `321–512` → `>512` | `H=384` Acc `321–512` → `>512` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `goal_status` | `44` | `524 / 700` | `100.0% / 56.8%` | `100.0%` | `18.8%` / `2.4%` | `0.825` → `0.733` *(note: lost-ev `n=14` scored `0.905` vs kept `n=30` `0.711`)* | `0.860` → `0.787` *(lost-ev `0.929` vs kept `0.767`)* |
| `commit_flag` | `189` | `493 / 672` | `100.0% / 41.3%` | `0.0%` | `0.0% / 0.0%` *(Q-only lexical)* | `0.769` → `0.744` | `0.772` → `0.727` |
| `dialogue_intent` | `199` | `472 / 642` | `99.0% / 28.1%` | `0.0%` | `0.0% / 0.0%` | `0.512` → `0.316` | `0.538` → `0.393` |
| `ambient_topic` | `131` | `421 / 544` | `95.4% / 16.0%` | `0.0%` | `0.0% / 0.0%` | `0.551` → `0.444` | `0.529` → `0.556` |
| `should_speak` | `184` | `411 / 518` | `95.1% / 12.0%` | `0.0%` | `0.0% / 0.0%` | `0.660` → `0.530` | `0.743` → `0.788` |
| `trust_shift` | `263` | `476 / 631` | `99.2% / 33.1%` | `0.4%` | `0.0% / 0.0%` | `0.592` → `0.517` | `0.559` → `0.575` |
| `next_action` | `251` | `468 / 636` | `99.2% / 29.1%` | `0.0%` | `0.0% / 0.0%` | `0.691` → `0.877` *(longer scenes skew `keep_talking`)* | `0.674` → `0.881` |
| **Overall** (`1,459` / `1,458`) | `1,459` | `470 / 630` | `98.6% / 29.8%` | `3.1%` | **`5.8%` / `0.7%`** | **`0.6796` → `0.6820`** | `0.6859` → `0.7227` |

*Diagnostic takeaway:* Pairwise truncation cuts late slots heavily, and `extract_focus_lines` ignored option IDs/texts (`0.0%` focus hits on `commit_flag`), which motivated option-aware `Focus:` in `N1`. However, truncation alone did **not** cleanly explain overall accuracy — a finding later reinforced by the `N1` sweep (`T=320`, `T=448`, `T=512` all land within `~1σ` on frozen validation `cvT`).

---

## 2. `N5` Escalation Split-Vote Reliability & Logprobs Probe (`split_vote_ceiling.json`)

- **Cross-teacher Qwen vs Ergo split-vote agreement:**
  - `stage2-train` (`n = 1,844`): Qwen split `33.5%`, Ergo split `29.2%`, exact agree `60.7%`, **Cohen's `κ = +0.088`** (`should_speak -0.028`, `trust_shift +0.008`, `dialogue_intent +0.033`, `ambient_topic +0.123`, `commit_flag +0.137`).
  - `stage2-heldout` (`n = 891`): Qwen split `35.4%`, Ergo split `30.5%`, exact agree `61.1%`, **Cohen's `κ = +0.121`**.
  - Cross-teacher top-1 answer agreement jumps from `48.8%` when either teacher splits to **`74.5%`** when both teachers are unanimous (`commit_flag 88.3%`, `dialogue_intent 73.0%`, `ambient_topic 72.9%`, `trust_shift 71.6%`, `should_speak ~64%`). *Caveat for `dev-2`:* filtering to both-unanimous items improves label reliability but biases toward easier items — `dev-2` must report per-key yield, recompute statistical power on kept counts, and retain a disagreement stratum with continuous 6-vote disagreement fractions.
- **Same-teacher Wafer Ergo test-retest (`$0.66`, `238` strict `K=3` vs `K=3` matched items across 4 keys):**
  - *Prompting caveat:* the retest uses single-question re-prompts (`run_p1_diagnostics.py`), which may differ slightly from multi-question prompts if any original labels were collected multi-question.
  - Overall (`n = 238`, no CI reported): `run1` split `29.8%`, `run2` split `33.6%`, exact agree `75.2%`, **`κ = +0.429`** *(moderate agreement — above the `0.3` threshold, unlike cross-teacher `κ ≈ 0.1`)*, `P(split2 | split1) = 0.648`, `P(split2 | unam1) = 0.204`, same-teacher top-1 answer agreement **`86.1%`** (`should_speak 94.5%`, `trust_shift 89.8%`, `dialogue_intent 80.0%`, `ambient_topic 76.5%`).
  - **2-state binary baseline vs continuous student:** Using the binary run-1 split indicator alone (flag all run-1 splits, then flag randomly among run-1 unanimous items) requires flagging `91.7%` of items (`2.73×` the `0.336` base rate, where flagging 100% is `2.98×`). **This is a 2-state heuristic, NOT an oracle ceiling:** on `stage2-heldout-ergo-dat` (`base_rate = 0.2565`), `dat_xdistil384-s2`'s continuous `combo` score (`AUROC 0.692`) reaches `95%` recall flagging **`72.8%`** of items (`2.84×` base rate; `dat_h256-s0` flags `78.7%` = `3.07×`).
  - **Why we retire `≤ 1.3×` `@95%` recall on binary `K=3` splits:** (1) binary `K=3` split labels disagree across teachers (`κ ≈ 0.1`) and flip on `24.8%` of same-teacher retests (`20.4%` of run-1 unanimous items split on run 2), and (2) `× base rate` is sensitive to base-rate shifts across splits. Replacing it with selective accuracy `@50% / @65%` coverage and continuous ambiguity `AUROC ≥ 0.70` (e.g., 6-vote disagreement fractions on `dev-2`) measures escalation usefulness cleanly.
- **Wafer Ergo answer-token logprobs probe (`291` matched first answer tokens):**
  - `p50 top-1 = 0.991`, `p10 = 0.881`, `23.0% < 0.95`, `47.1% < 0.99` *(note: top-k renormalization and first-token matching can overstate sharpness on options sharing prefixes; keep `K=3` empirical votes as the primary soft target)*.

---

## 3. `N4` 3-Seed Weight Soup Basin Check & Temperature Calibration (`soup_basin_check.json`)

- **Linear mode connectivity (frozen 5-role val, `n = 1,889`):**
  - `dat_h256_ergo_da`: pairwise midpoint **raw-NLL** barriers `+0.4048`, `+0.2410`, `+0.1873` → 3-seed uniform soup `1.1380` raw (`+0.3951` worse than seed mean `0.7429`) and `0.9863` `cvT` (note: soup temperatures hit the `0.4` grid floor; still `+0.264` worse than seed mean `0.7222` `cvT`); 3-seed probability ensemble `0.6871` raw (`-0.0558` better).
  - `dat_xdistil384_lr1e4`: pairwise midpoint **raw-NLL** barriers `+0.0315`, `+0.0160`, `+0.1064` → 3-seed uniform soup `0.8721` raw / `0.7136` `cvT` (`+0.0326` worse than seed mean `0.6810` `cvT`); 3-seed probability ensemble `0.6528` raw (`-0.0604` better, character Choice `0.6691`, character Noul `0.9005`).
  - *Note:* Midpoint barriers were evaluated on raw NLL (mixing logit-scale shift with representation mismatch), but even after 5-fold CV temperature scaling, both uniform soups underperform single seeds (`0.9863` vs `0.7222`; `0.7136` vs `0.6810`). Drop independent-seed uniform soup.
- **5-fold CV per-primitive temperature calibration (situation-grouped by `request_id`, zero dev reads):**
  - Every seed shows systematic Score overconfidence (`T_score = 1.35–1.96` vs `T_noul = 1.07–1.36`, `T_choice = 1.04–1.41`).
  - On `dat_xdistil384_lr1e4`, raw `select` NLL ranked `s2 (0.6943) < s1 (0.6971) < s0 (0.7482)` purely because epoch-2 `s0` had sharper Score logits (`T_score = 1.956`). After 5-fold CV temperature scaling strictly on frozen val, `s0` flips from last to 1st (`0.6735`) ahead of `s2` (`0.6788`) and `s1` (`0.6908`), matching `s0`'s stronger frozen character Choice (`0.6679` vs `0.6421`) and Noul (`0.8953` vs `0.8429`).

---

## 4. `N3` Frozen-Validation Learning Curve (`learning_curve.json`)

Situation-grouped stratified `25% / 50% / 100%` subsets of the 5-role `ergo-dat` training split (`H=256`, 3 seeds `0, 1, 2`, `ddof = 1`, identical `--balance-roles` role multipliers, `0` dev reads):

| Train Frac | Post-Balance Rows *(Unique Rows)* | Val 5-Role Raw `select` NLL | Val 5-Role Macro Acc | Val Choice | Val Noul | Val Score MAE | Val Character Acc (`n=1,458`) | Val Character NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `25%` | `2,305` *(~`1,472`)* | `0.9877 ± 0.0145` | `0.5794 ± 0.0721` | `0.5835` | `0.7013` | `0.8146` | `0.6031 ± 0.0103` | `0.9472 ± 0.0267` |
| `50%` | `4,615` *(~`2,944`)* | `0.8466 ± 0.0038` | `0.7791 ± 0.0215` | `0.6600` | `0.8084` | `0.6426` | `0.6481 ± 0.0369` | `0.8852 ± 0.0177` |
| `100%` | `9,203` *(`5,887`)* | **`0.7431 ± 0.0086`** | **`0.8431 ± 0.0022`** | **`0.6852`** | **`0.8617`** | **`0.5072`** | **`0.6788 ± 0.0117`** | **`0.8382 ± 0.0085`** |

- **Primary evidence (`character`-only NLL):** Drops **`-0.0470`** from `50% → 100%` (`0.8852 → 0.8382`, `>4×` the `0.01` threshold), with character accuracy rising `+4.5 pp` (`25%→50%`) and `+3.1 pp` (`50%→100%`; `commit_flag 0.721 → 0.730 → 0.758`, `should_speak 0.518 → 0.569 → 0.641`, `trust_shift 0.432 → 0.507 → 0.567`).
- **Confounders to resolve before Priority 3 `$45–55` spend:** (1) Fixed `6` epochs couples data fraction to optimizer step count (`25%` runs peaked at epoch 0–1); (2) single subset draw (`seed = 2026`); (3) `9,203` counts post-`--balance-roles` duplicated rows (`5,887` unique: `3,817` character + `2,070` across 4 synthetic roles); (4) 5-role select (`-0.1035`) is synthetic-dominated. Before spending `$45–55` on Priority 3 data scaling, run a **step-matched, character-only learning curve on `N1`** validated on held-out characters/worlds.

---

## 5. Gate Amendments & `dev-2` Spec (Recorded in-session; landed in PR #18 alongside `N1`)

1. **`dev-2` benchmark (`~$10–15`):** `~900` stage-2-like character situations with held-out characters/worlds, keyed by two training-permitted teachers (`Amazon-FMR/Ergo:wafer` `K=3` + `Qwen/Qwen4-35B-A3B:akashml` `K=3`), scored once with local `E2B-S1`. Report per-key unanimous yield and recompute power on kept counts; keep a disagreement stratum with 6-vote fractions as the continuous target for escalation AUROC.
2. **Plan §8.2 Gate Amendments (applied to local gitignored `architecture/plan.md` §8.2):**
   - **Retire `≤ 1.3×` `@95%` recall on binary `K=3` split labels** (noisy across teachers `κ ≈ 0.1`, moderate same-teacher `κ = 0.429`, base-rate-dependent); replace with selective accuracy `@50%` / `@65%` coverage (`≥ 0.90` / `≥ 0.85`) and `AUROC ≥ 0.70` on continuous ambiguity / 6-vote disagreement targets.
   - **Clarify latency gate:** `≤ 20 ms p95` per whole decision (`batch=5` covering all `1–5` Q decisions) on ANE as the **`N1` single-pass target** on M4 Max and A18 Pro; `≤ 20 ms p95` per single question and `≤ 100 ms p95` whole-decision under realistic Game of Mods cadence (`≤ 4/min`) on M4 Max, A18 Pro, and M1.
   - **Standardize Score MAE & decoding order:** ratify **CDF-median MAE** on **raw** Score logits across Python and Swift (chosen for simplicity: `cvT` effect on CDF-median MAE is mixed and `≤ 0.03` levels vs the `0.10` margin — improving 9/15 seeds including all three `T=320` seeds, tying 2, worsening 4); apply per-primitive temperature scaling (`temps_by_prim`) for NLL / ECE / confidence reporting.
   - **Adopt 5-fold CV per-primitive temperature-calibrated frozen validation `select` NLL** for checkpoint/seed selection, and export per-primitive temperatures (`temps_by_prim`) with the shipped Core ML pack so deployed probabilities match calibrated metrics.
   - **Per-key / per-device ship matrix:** allow System One to ship per key where it already beats the alternative (Noul / `should_speak` everywhere; all keys on iPhone / Macs without E2B-S1) while E2B-S1 retains `goal_status` / `commit_flag` where loaded unless `N1` + `N3` closes parity on `dev-2`.
