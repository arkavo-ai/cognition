# Week Three Priority 1 Diagnostics — Zero-Dev-Look Falsification Suite (`N2–N6`)

> **Zero-dev-look discipline (2026-12-11):** Every diagnostic in this directory ran strictly on `stage2-train`, `stage2-heldout`, `eval-new-roles-v0`, `eval-new-roles-v1`, and frozen 5-role validation (`n = 1,889`). **Zero** new reads of `datasets/e2b-s1/character.key.jsonl` (`dev-looks.jsonl` stays frozen at `95`) and **zero** access to sealed `datasets/e2b-s1/e2b-s1-data/acceptance.jsonl` (R11). Total cloud spend for this suite: **`$0.66`** (`$0.6598`, Wafer Ergo 300-item split-vote + logprobs retest; cumulative project spend **`$16.98 / $250`**).

## Executive Falsification Table

| Diagnostic | Pre-Registered Kill / Decision Criterion | Measured Result (Zero Dev Reads) | Verdict |
| --- | --- | --- | --- |
| **`N2` Dev Freeze** | Make `--val-only` / no dev prediction the default in `train_nli.py` | `train_nli.py` now disables `character.requests.jsonl` prediction unless `--predict-dev` is passed; `run_encoder_scale.py --val-only` skips dev predictions | **DONE** |
| **`N6` Truncation** ([`truncation_diagnostic.json`](truncation_diagnostic.json)) | If truncation loses `<10%` of evidence lines on `goal_status` / `commit_flag`, the 512-token case is weak | **`98.6%` of `stage2-heldout` truncated at `320`** (`p50 = 470`, `p90 = 630`): drops **`95.3%` of `memory`**, **`99.7%` of `world`**, and **`61.3%` of `persona`**. `goal_status` loses **`18.8%` (heldout) / `21.5%` (train)** of overlapping evidence lines at `320` (vs `2.4% / 4.8%` at `512`). Heldout `>512` vs `321–512` accuracy drops on `dialogue_intent` (`-19.6 pp` H256 / `-14.5 pp` H384), `goal_status` (`-9.2 / -7.3 pp`), and `commit_flag` (`-2.5 / -4.5 pp`). `focus_hit_rate = 0.0%` on `commit_flag` / `dialogue_intent` / `ambient_topic` | **PASS — 512-token single-pass (`N1`) strongly justified** |
| **`N5` Split-Vote Ceiling** ([`split_vote_ceiling.json`](split_vote_ceiling.json)) | If split-vote agreement `κ < 0.3` (or oracle cannot approach `1.3×`), retire the `≤ 1.3×` `@95%` recall gate | Cross-teacher Qwen vs Ergo split `κ = +0.088` (`stage2-train`, `n=1,844`) and **`+0.121`** (`stage2-heldout`, `n=891`). Same-teacher Ergo-vs-Ergo retest (`$0.66`, `n=238` strict `K=3`): `κ = +0.429`, `P(split2 \| split1) = 0.648`, `P(split2 \| unam1) = 0.204` → **even Ergo predicting its own next `K=3` draw requires `2.73×` base rate (`3.69×` on `should_speak`) to hit `95%` recall** | **RETIRE `≤ 1.3×` `@95%` gate** *(empirically impossible on `K=3` binary split labels)* |
| **`N3` Learning Curve** ([`learning_curve.json`](learning_curve.json)) | If `50% → 100%` drops frozen-val select NLL `< 0.01`, do not buy more training data | `H=256` 3-seed mean (`ddof=1`): `25%` `0.9877 ± 0.0145` → `50%` `0.8466 ± 0.0038` (`-0.1411`) → **`100%` `0.7431 ± 0.0086` (`-0.1035`, `>10×` threshold!)**; character-only NLL `0.9472 → 0.8852 → 0.8382` (`-0.0470`) and acc `0.603 → 0.648 → 0.679` (`+3.1 pp` per doubling) | **PASS — data scaling (`N3` P3) strongly justified** |
| **`N3` Logprobs Probe** ([`split_vote_ceiling.json`](split_vote_ceiling.json)) | Check whether Wafer Ergo returns non-trivial answer-token soft logprobs | Wafer returns logprobs on `297/300` rows (`291` matched answer tokens): **`p50 top-1 = 0.991`**, `p10 = 0.881`, `23.0% < 0.95`, `47.1% < 0.99` | **Mostly sharp** *(near one-hot on >75% of rows; use `K=3` empirical votes + optional logprobs only as a secondary tie-breaker)* |
| **`N4` Weight Soup Basin & Calibration** ([`soup_basin_check.json`](soup_basin_check.json)) | Uniform soup requires midpoint barrier `≤ 0.0` (same loss basin) | **Different basins (`6/6` pairwise midpoints have positive barriers):** `H=256` barriers `+0.187` to `+0.405` (soup `+0.395` worse); `H=384` barriers `+0.016` to `+0.106` (soup `+0.159` worse). **However**, 3-seed probability ensemble drops 5-role select NLL to `0.6871` (`H=256`) / `0.6528` (`H=384`), and **5-fold CV per-primitive temperature scaling (`T_score = 1.35–1.96`) flips `dat_xdistil384-s0` from last (`0.7482`) to 1st (`0.6735`) ahead of `s2` (`0.6788`) strictly on frozen val** | **DROP cross-seed soup; ADOPT per-primitive CV temperature for selection** |

---

## 1. `N6` Truncation & Dropped-Slot Diagnostic (`truncation_diagnostic.json`)

Evaluated with `microsoft/xtremedistil-l6-h256-uncased` WordPiece tokenizer and exact `train_nli.build_premise_str` + `encode_option_hypothesis` formatting:

### Slot Cumulative Token Cutoffs (`stage2-heldout`, `n = 382` situations; `stage2-train`, `n = 818`)

At `max_tokens = 320` (where premise budget is `~270` tokens after `[CLS]/[SEP]` + option hypothesis), the fixed `slot_order = (context, observation, journey, facts, persona, memory, world)` silently truncates the last three slots:

| Slot | `stage2-train` Mean / p90 Tok | `stage2-train` Cum End p50 / `>270` / `>460` | `stage2-heldout` Mean / p90 Tok | `stage2-heldout` Cum End p50 / `>270` / `>460` | What Gets Dropped |
| --- | ---: | ---: | ---: | ---: | --- |
| `context` | `101.2` / `178` | `76` / `0.2%` / `0.0%` | `104.2` / `183` | `95` / `0.5%` / `0.0%` | Activity, player speech, mood, trust, affinity |
| `journey` | `53.0` / `78` | `143` / `4.4%` / `0.0%` | `48.8` / `80` | `140` / `5.0%` / `0.0%` | Active flags, player goals |
| `persona` | `155.6` / `228` | `302` / **`64.2%`** / `6.0%` | `151.9` / `220` | `289` / **`61.3%`** / `9.2%` | Character goals & `Knows:` secrets (`commit_flag` evidence) |
| `memory` | `96.3` / `143` | `395` / **`94.6%`** / `25.9%` | `99.2` / `148` | `389` / **`95.3%`** / `23.0%` | `Biography:` & `Witnessed` events |
| `world` | `43.0` / `47` | `439` / **`99.8%`** / `42.2%` | `41.8` / `47` | `433` / **`99.7%`** / `38.2%` | Arc/phase/location context |

By contrast, `eval_v1` has `p50 = 262` tokens (`19.5%` truncated at `320`, `0.0%` at `512`), explaining why `H=384` jumped to `0.85` on `eval_v1` while `stage2` / `character` remained constrained.

### Per-Key Truncation & Held-Out Accuracy (`stage2-heldout`, `n = 1,459` / `1,458` eligible)

| Key | `n` | p50 / p90 Tok | Trunc `@320` / `@512` | Focus Hit | Ev Lost `@320` / `@512` | `H=256` Acc `321–512` → `>512` | `H=384` Acc `321–512` → `>512` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `goal_status` | `44` | `524 / 700` | `100.0% / 56.8%` | `100.0%` | **`18.8%` / `2.4%`** | `0.825` → **`0.733`** (`-9.2 pp`) | `0.860` → **`0.787`** (`-7.3 pp`) |
| `commit_flag` | `189` | `493 / 672` | `100.0% / 41.3%` | **`0.0%`** | `0.0% / 0.0%` *(lexical Q-only)* | `0.769` → **`0.744`** (`-2.5 pp`) | `0.772` → **`0.727`** (`-4.5 pp`) |
| `dialogue_intent` | `199` | `472 / 642` | `99.0% / 28.1%` | `0.0%` | `0.0% / 0.0%` | `0.512` → **`0.316`** (`-19.6 pp`) | `0.538` → **`0.393`** (`-14.5 pp`) |
| `ambient_topic` | `131` | `421 / 544` | `95.4% / 16.0%` | `0.0%` | `0.0% / 0.0%` | `0.551` → **`0.444`** (`-10.7 pp`) | `0.529` → `0.556` (`+2.7 pp`) |
| `should_speak` | `184` | `411 / 518` | `95.1% / 12.0%` | `0.0%` | `0.0% / 0.0%` | `0.660` → **`0.530`** (`-13.0 pp`) | `0.743` → `0.788` (`+4.5 pp`) |
| `trust_shift` | `263` | `476 / 631` | `99.2% / 33.1%` | `0.4%` | `0.0% / 0.0%` | `0.592` → **`0.517`** (`-7.5 pp`) | `0.559` → `0.575` (`+1.5 pp`) |
| `next_action` | `251` | `468 / 636` | `99.2% / 29.1%` | `0.0%` | `0.0% / 0.0%` | `0.691` → `0.877` *(longer scenes skew `keep_talking`)* | `0.674` → `0.881` |

*Diagnostic takeaway:* Raising context to `512` tokens via single-pass `N1` cuts `memory` truncation from `95.3% → 23.0%`, `persona` from `61.3% → 9.2%`, and `goal_status` evidence-line loss from `18.8% → 2.4%` (`21.5% → 4.8%` on train). Also note `extract_focus_lines` currently ignores option IDs/texts, leaving `commit_flag` at `0.0%` focus hits.

---

## 2. `N5` Escalation Split-Vote Ceiling & Logprobs Probe (`split_vote_ceiling.json`)

- **Cross-teacher Qwen vs Ergo split-vote agreement:**
  - `stage2-train` (`n = 1,844`): Qwen split `33.5%`, Ergo split `29.2%`, exact agree `60.7%`, **Cohen's `κ = +0.088`** (`should_speak -0.028`, `trust_shift +0.008`, `dialogue_intent +0.033`, `ambient_topic +0.123`, `commit_flag +0.137`).
  - `stage2-heldout` (`n = 891`): Qwen split `35.4%`, Ergo split `30.5%`, exact agree `61.1%`, **Cohen's `κ = +0.121`**.
  - Cross-teacher top-1 answer agreement jumps from **`48.8%`** when either teacher splits to **`74.5%`** when both teachers are unanimous (`commit_flag 88.3%`, `dialogue_intent 73.0%`, `ambient_topic 72.9%`, `trust_shift 71.6%`), validating unanimous multi-teacher consensus keying for `dev-2`.
- **Same-teacher Wafer Ergo test-retest (`$0.66`, `238` strict `K=3` vs `K=3` matched items across 4 keys):**
  - Overall: `run1` split `29.8%`, `run2` split `33.6%`, exact agree `75.2%`, **`κ = +0.429`**, `P(split2 | split1) = 0.648`, `P(split2 | unam1) = 0.204`, same-teacher top-1 answer agreement **`86.1%`** (`should_speak 94.5%`, `trust_shift 89.8%`, `dialogue_intent 80.0%`, `ambient_topic 76.5%`).
  - **Empirical `@95%` recall floor:** Even using Ergo's own prior `K=3` run to predict its next `K=3` draw requires flagging `91.7%` of items = **`2.73×` base rate** (`ambient_topic 2.20×`, `trust_shift 2.31×`, `dialogue_intent 2.89×`, `should_speak 3.69×`). On `stage2-heldout-ergo-dat`, `dat_xdistil384-s2` `combo` (`AUROC 0.692`) is already at **`2.84×`** (`2.73×` same-teacher floor). **The `≤ 1.3×` `@95%` recall gate on binary `K=3` split labels must be retired.**
- **Wafer Ergo answer-token logprobs probe (`291` matched answer tokens):**
  - `p50 top-1 = 0.991`, `p10 = 0.881`, `23.0% < 0.95`, `47.1% < 0.99` (post-reasoning tokens are mostly sharp; `K=3` empirical votes remain the primary soft signal).

---

## 3. `N4` 3-Seed Weight Soup Basin Check & Temperature Calibration (`soup_basin_check.json`)

- **Linear mode connectivity (frozen 5-role val, `n = 1,889`):**
  - `dat_h256_ergo_da`: pairwise midpoint barriers **`+0.4048`**, **`+0.2410`**, **`+0.1873`** → 3-seed uniform soup **`1.1380`** (`+0.3951` worse than seed mean `0.7429`); 3-seed probability ensemble **`0.6871`** (`-0.0558` better).
  - `dat_xdistil384_lr1e4`: pairwise midpoint barriers **`+0.0315`**, **`+0.0160`**, **`+0.1064`** → 3-seed uniform soup **`0.8721`** (`+0.1589` worse than seed mean `0.7132`); 3-seed probability ensemble **`0.6528`** (`-0.0604` better, character Choice `0.6691`, character Noul `0.9005`).
  - *Conclusion:* Independently seeded random-head fine-tunes land in different basins; do not average weights across independent seeds. (Within-trajectory SWA / EMA remains valid.)
- **5-fold CV per-primitive temperature calibration explains the `s0` vs `s2` mis-selection (zero dev reads):**
  - Every seed shows systematic Score overconfidence (`T_score = 1.35–1.96` vs `T_noul = 1.07–1.36`, `T_choice = 1.04–1.41`).
  - On `dat_xdistil384_lr1e4`, raw `select` NLL ranked `s2 (0.6943) < s1 (0.6971) < s0 (0.7482)` purely because epoch-2 `s0` had sharper Score logits (`T_score = 1.956`). After 5-fold CV temperature scaling strictly on frozen val, **`s0` flips from last to 1st (`0.6735`)** ahead of `s2` (`0.6788`) and `s1` (`0.6908`), matching `s0`'s stronger frozen character Choice (`0.6679` vs `0.6421`) and Noul (`0.8953` vs `0.8429`).

---

## 4. `N3` Frozen-Validation Learning Curve (`learning_curve.json`)

Situation-grouped stratified `25% / 50% / 100%` subsets of the 5-role `ergo-dat` training split (`H=256`, 3 seeds `0, 1, 2`, identical `--balance-roles` role multipliers, `0` dev reads):

| Train Frac | Train Rows | Val 5-Role `select` NLL | Val 5-Role Macro Acc | Val Choice | Val Noul | Val Score MAE | Val Character Acc (`n=1,458`) | Val Character NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `25%` | `2,305` | `0.9877 ± 0.0145` | `0.5794 ± 0.0721` | `0.5835` | `0.7013` | `0.8146` | `0.6031 ± 0.0103` | `0.9472 ± 0.0267` |
| `50%` | `4,615` | `0.8466 ± 0.0038` | `0.7791 ± 0.0215` | `0.6600` | `0.8084` | `0.6426` | `0.6481 ± 0.0369` | `0.8852 ± 0.0177` |
| `100%` | `9,203` | **`0.7431 ± 0.0086`** | **`0.8431 ± 0.0022`** | **`0.6852`** | **`0.8617`** | **`0.5072`** | **`0.6788 ± 0.0117`** | **`0.8382 ± 0.0085`** |

- **Kill criterion (`50% → 100%` drop `≥ 0.01`):** **`-0.1035`** on 5-role select NLL (`>10×` threshold) and **`-0.0470`** on character-only NLL (`+3.1 pp` character acc per doubling; `commit_flag 0.721 → 0.730 → 0.758`, `should_speak 0.518 → 0.569 → 0.641`, `trust_shift 0.432 → 0.507 → 0.567`). The model is unambiguously data-starved.

---

## 5. Ratified Plan §8.2 Gate Amendments & `dev-2` Spec (Ratified 2026-12-11, Frozen Prior to `dev-2` & `N1`)

1. **`dev-2` benchmark (`~$10–15`):** `~900` stage-2-like character situations with held-out characters/worlds, keyed by **unanimous consensus of two training-permitted teachers** (`Amazon-FMR/Ergo:wafer` `K=3` `∩` `Qwen/Qwen4-35B-A3B:akashml` `K=3`), scored once with local `E2B-S1` for `80%` non-inferiority power. (Explicitly note `dev-2` measures Ergo∩Qwen4 consensus rather than retired Kimi.)
2. **Ratified Plan §8.2 Gate Amendments (applied to `architecture/plan.md` §8.2 prior to `N1` & `dev-2`):**
   - **Retire `≤ 1.3×` `@95%` recall on `K=3` binary split labels** (empirically impossible: same-teacher ceiling is `2.73×`); replace with selective accuracy `@50%` / `@65%` coverage (`≥ 0.90` / `≥ 0.85`) and `AUROC ≥ 0.70` on continuous ambiguity / teacher-disagreement targets.
   - **Clarify latency gate:** `≤ 20 ms p95` per whole decision on ANE as the **`N1` single-pass target**; `≤ 20 ms p95` per question and `≤ 100 ms p95` whole-decision under realistic Game of Mods cadence (`≤ 4/min`) on M4 Max, A18 Pro, and M1.
   - **Standardize Score MAE:** ratify **CDF-median MAE** across Python and Swift (implementing CDF-median decision rule in `CoreMLSystemOneEngine`), eliminating the argmax/median split.
   - **Adopt temperature-calibrated frozen character-val `select` NLL** (5-fold CV per-primitive temperature) as the pre-registered checkpoint/seed selection rule.
   - **Per-key / per-device ship matrix:** allow System One to ship per key where it already beats the alternative (Noul / `should_speak` everywhere; all keys on iPhone / Macs without E2B-S1) while E2B-S1 retains `goal_status` / `commit_flag` where loaded unless `N1` + `N3` closes parity on `dev-2`.
