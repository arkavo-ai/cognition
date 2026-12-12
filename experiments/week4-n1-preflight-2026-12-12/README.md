# Week Four — `N1` Pre-Flight, Clean-MIT `MiniLM-L6-H384`, and Differential Swift/Python PolicyGate Red-Team (`$0` Local Sprint)

> **Date:** 2026-12-12 (branch `feat/n1-preflight-minilm-redteam`, base `main` @ `b99539f`)
> **Cloud spend:** `$0.00` (`$16.98 / $250` cumulative unchanged; `$49.92` HF Router credit balance untouched)
> **Dev reads:** **`0` new reads** (`experiments/system-one-2026-12-09/dev-looks.jsonl` stays frozen at `95`; sealed `datasets/e2b-s1/e2b-s1-data/acceptance.jsonl` untouched per R11)
> **Pre-registration:** [`PREREGISTRATION.md`](PREREGISTRATION.md)

> **Correction, 2026-12-12:** the `shuf` and `shuf_distill` results below were recorded before a review change to the
> shuffle random stream (`6d93b15`) and do not reproduce from `main`. Three seeds also understated the spread: over 18
> runs, plain `sp_h256_t320_shuf` averages `0.776` character `cvT_select`, not `0.789`. Use the
> [Steps 4–6 report](../week4-n1-steps4-6-2026-12-11/README.md) instead.

---

## Executive Summary

All four `$0` local pre-flight steps completed cleanly with pre-registered verdicts and explicit methodological caveats:

1. **Step 1 — Order-Sensitivity Audit & Option-Shuffle Mitigation (TRIGGERED → MITIGATED):**
   - Existing unshuffled `N1` (`SinglePassSystemOne`) models had severe positional memorization in segment A (`21.73%` reversed / `19.01%` random-3-perm combined Choice+Noul top-1 flip rate on `T=320`; `31.41%` reversed flip on `T=448`, where Noul collapsed `0.8883 → 0.5323` and `should_update_goals` flipped up to `78.8%`). Reversed options dropped `T=320` character Choice accuracy **`0.6490 → 0.5793` (`-7.0 pp`)**.
   - Pre-registered kill rule (`> 2.0%` flip) triggered at ~10× threshold. Adding zero-overhead `--shuffle-options` in `system-one/train_single_pass.py` (permuting Choice & Noul token slices and targets in segment A while keeping Score strictly ordinal) cut combined flips in half (`21.73% → 10.35%` rev, `19.01% → 9.08%` rand3; Noul `8.38% → 2.44%`) and restored reversed Choice accuracy (`0.5793 → 0.6335`, `+5.42 pp`). Residual Choice-only reversed flip after shuffle + distillation remains **`10.70%` (`H=256`) / `10.21%` (`MiniLM-H384`)**, so order-sensitivity is substantially mitigated rather than fully eliminated.
2. **Step 2 — Strictly Out-of-Fold Error Analysis + Fixed-`T=2.5` Self-Distillation (PASSED PRE-REGISTERED THRESHOLD):**
   - Strictly out-of-fold 3-seed raw-probability `N1` ensembles (`T=320`) showed substantial Choice headroom (`cvT_select` `0.6930 → 0.6515`, `-0.0415`; `char cvT_select` `0.7809 → 0.7437`, `-0.0372`; `char Choice` `0.6490 → 0.6777`, `+2.87 pp`; `dialogue_intent` `+3.20 pp`; `trust_shift` `+3.30 pp`).
   - **Validation-selected in-sample self-distillation (`alpha=0.5`, constant teacher temperature `T=2.5`, provenance-manifested cache)** cleared both pre-registered thresholds (`≥ 0.02` `cvT` gain or `≥ 1.0 pp` char Choice gain):
     - **`sp_h256_t320_shuf_distill` (`13.38 MiB` MLX INT8):** `5-role cvT_select` **`0.6700 ± 0.0053`** (`-0.0295` vs `shuf`), `char cvT_select` **`0.7583 ± 0.0032`** (`-0.0302`), `5-role Choice` **`0.7037`** (`+1.54 pp`), **`char Choice` `0.6642`** (`+2.05 pp`, `0.6616` rand3), `5-role Noul` **`0.9229`** (`+2.72 pp`), `raw_select` **`0.6781`** (`-0.1482` lower raw NLL), and combined flips dropped to **`7.64%` rev / `6.77%` rand3** (`10.70% / 9.42%` Choice-only, `1.13%` Noul).
3. **Step 3 — Clean-MIT Backbone `nreimers/MiniLM-L6-H384-uncased` (`22.71M`, MIT, ZERO MNLI transfer) (MEETS `1σ` ADOPTION CRITERION FOR MAC/IPAD, PROVISIONAL PENDING STEPS 5–6):**
   - **Exact vocab parity:** `vocab.txt` SHA-256 (`07eced375cec144d...`) is byte-for-byte identical to `XtremeDistil-H256` (zero Swift tokenizer changes).
   - **3-device random-weight Core ML architecture probes (`fixed_batch=5, T=320`, `21.92 MiB` INT8, predict-only):**
     - **Mac M4 Max:** `14.38 / 14.52 ms` (`CPU_AND_NE`), `14.14 / 14.39 ms` (`ALL`) — clears `≤ 20 ms p95` (macOS probe does not record thermal state).
     - **iPad Pro M1 (`iPad13,10`, thermal `nominal → nominal`):** `17.30 / 17.43 ms` (`CPU_AND_NE`, `90.5 MiB`) — clears `≤ 20 ms p95`.
     - **iPhone 16 Pro Max (`A18 Pro`, thermal `nominal → nominal`):** `19.36 p50 / 20.48 p95 ms` (`CPU_AND_NE`, `62.8 MiB`) — misses `≤ 20 ms p95` by `+0.48 ms` predict-only → **excluded on iPhone at `T=320`**; Mac/iPad readiness remains provisional until trained Core ML exports and E2E Swift timings complete in Step 6.
   - **3-seed accuracy (`sp_minilm384_t320_shuf_distill`, MIT backbone & teacher architecture; task-label teachers licensed separately per `datasets/licences.md`):**
     - **`char cvT_select = 0.7575 ± 0.0083`** vs `sp_h256_t320_shuf_distill` **`0.7583 ± 0.0032`** (`-0.0008` difference — **meets the pre-registered `1σ` adoption criterion**, though 3 seeds do not establish statistical superiority and canonical character Choice trails distilled `H=256` by `-1.47 pp`: `0.6495` vs `0.6642`).
     - Strongest on `5-role Score MAE` (`0.4563 ± 0.0136`), `char Score MAE` (`0.4981 ± 0.0076`), `dialogue_intent` (`49.83%`), `trust_shift` (`62.87%`), and random-order Choice (`0.6660`, `0.6679` reversed).
4. **Parallel Security/Parity Fix — Swift & Python `DeterministicPolicyGate` Hardening + Shared Differential Corpus (100% PASS):**
   - Fixed three parity/hardening gaps in `apple/Sources/ArkavoCognitionCore/DeterministicPolicyGate.swift` and `runtime/policy_gate.py`: (a) `PurchaseProposal` / `SignedPurchaseAuthority` evaluation in Swift, (b) `abstain_legal`, `outcome_valid`, `key_matches`, negative-latency, zero-deadline, and `Int.max * 1000` overflow guards, and (c) Unicode `Cf`/non-whitespace `Cc` stripping and whitespace collapsing for heuristic defense-in-depth injection checks + case/whitespace normalization on `requestedAction`.
   - Reconciled predicate specifications (`PolicyGate.lean` = 10 formal predicates matching `runtime/policy_gate.py` 1:1; Swift adds 2 runtime context guards `key_matches` and `quiet_hours_ok`, total 12) and added explicit Z3 solver assertions (`sat` / `unsat`) in `runtime/friday_demos.py`.
   - Verified 100% Python/Swift agreement on the **38-case shared differential corpus** (`16` adversarial + `8` benign + `14` edge cases in `policy_gate_redteam_corpus.json`) PLUS **two independent 200-trial randomized invariant fuzz suites** (Python `random.Random(20261212)` and Swift LCG `0x2026_1212`, each 0 failures), plus `20/20` §9.2 JSON Schema + semantic validation on Python's original 16 adversarial + 4 benign cases (`swift test`: 11/11 pass; `redteam_policy_gate.py`: PASS; `friday_demos.py --ci-fixture`: PASS).

---

## Step 1 — Order-Sensitivity Audit & Option-Order Shuffle Augmentation

Evaluated on frozen `stage2-heldout-ergo-dat` (`n = 1,458`, SHA-256 `43d1eb7056...`; Choice & Noul options permuted in segment A, Score kept strictly ordinal; random permutations exclude identity, so binary Noul random trials equal reversals). Source: [`order_sensitivity.json`](order_sensitivity.json) and [`n1_preflight_3seed.json`](n1_preflight_3seed.json).

| Arm (3-seed mean, INT8) | Rev Flip (All) | Rev Flip (Choice) | Rev Flip (Noul) | Rand 3-Perm Flip (All) | Rand 3-Perm Flip (Choice) | Orig Char Choice | Rev Char Choice | Rand 3-Perm Char Choice |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sp_h256_t320_lr2e4` (unshuffled, Week 3) | `21.73%` | `28.01%` | `8.38%` | `19.01%` | `24.00%` | `0.6490` | `0.5793` (`-7.0 pp`) | `0.6002` (`-4.9 pp`) |
| `sp_h256_t448_lr2e4` (unshuffled, Week 3) | `31.41%` | `26.32%` | `42.23%` | `31.29%` | `26.15%` | `0.6507` | `0.5834` (`-6.7 pp`) | `0.5853` (`-6.5 pp`) |
| `sp_h256_t320_shuf` (`--shuffle-options`) | `10.35%` | `14.07%` | `2.44%` | `9.08%` | `12.20%` | `0.6437` | `0.6335` (`-1.0 pp`) | `0.6414` (`-0.2 pp`) |
| **`sp_h256_t320_shuf_distill`** (`shuf` + fixed `T=2.5`) | **`7.64%`** | **`10.70%`** | **`1.13%`** | **`6.77%`** | **`9.42%`** | **`0.6642`** | **`0.6556`** (`-0.9 pp`) | **`0.6616`** (`-0.3 pp`) |
| `sp_minilm384_t320_shuf_lr1e4` (clean MIT) | `9.76%` | `11.77%` | `5.50%` | `8.83%` | `10.40%` | `0.6449` | `0.6437` (`-0.1 pp`) | `0.6547` (`+1.0 pp`) |
| **`sp_minilm384_t320_shuf_distill`** (clean MIT, fixed `T=2.5`) | **`7.53%`** | **`10.21%`** | **`1.83%`** | **`6.98%`** | **`9.40%`** | `0.6495` | **`0.6679`** (`+1.8 pp`) | **`0.6660`** (`+1.7 pp`) |

**Key takeaway:** Unshuffled `N1` memorized canonical option slots (`dialogue_intent` rand3 flip was `49.61%` at `T=320` and `50.95%` at `T=448`; `should_update_goals` flipped `56.90%` at `T=448`, collapsing Noul `0.8883 → 0.5323`). Option-shuffle + fixed-`T` self-distillation cut combined flips by ~3× (`21.73% → 7.53–7.64%`, Noul `1.13–1.83%`), though residual Choice-only reversed flip (`10.21–10.70%`) and MiniLM's canonical-vs-reversed Choice offset (`0.6495` canonical vs `0.6679` reversed across all 3 seeds: `+16 / +15 / +14` items out of `813`) warrant margin/position follow-up before shipping.

---

## Step 2 — Per-Key Error Analysis & 3-Seed Self-Distillation

### 2A. Strictly Out-of-Fold 3-Seed Ensemble & Per-Key Diagnostics (Unshuffled Week-3 `N1`)

Source: [`error_analysis_and_ensemble.json`](error_analysis_and_ensemble.json) (`n = 1,889` frozen 5-role val; character diagnostics on `stage2-heldout-ergo-dat`, `n = 1,458`; computed strictly via **raw-probability averaging followed by a single 5-fold situation-grouped CV temperature calibration**).

- **3-seed raw-prob ensemble (`sp_h256_t320_lr2e4`):** `cvT_select` `0.6930 → 0.6515` (`-0.0415`), `char cvT_select` `0.7809 → 0.7437` (`-0.0372`), `5-role Choice` `0.6905 → 0.7180` (`+2.75 pp`), **`char Choice` `0.6490 → 0.6777` (`+2.87 pp`)**.
- **3-seed raw-prob ensemble (`sp_h256_t448_lr2e4`):** `cvT_select` `0.6791 → 0.6466` (`-0.0325`), `char cvT_select` `0.7649 → 0.7307` (`-0.0342`), `char Choice` `0.6507 → 0.6617` (`+1.10 pp`).
- **Per-key diagnosis (`T=320` strictly OOF 3-seed ensemble):**
  - `dialogue_intent` (`n = 198`): single-seed `44.3%` → ensemble `47.5%` (`+3.20 pp`), `top-2 recall = 73.7%`, split-vote rate `37.9%` (`75/198`). Top confusions: `ask → inform` (20), `ask → warn` (17), `inform → ask` (15).
  - `trust_shift` (`n = 263`): single-seed `56.4%` → ensemble `59.7%` (`+3.30 pp`), `top-2 recall = 84.4%`, `unanimous = 63.5%` vs `split = 53.1%`. Top confusions: **`less → more` (29)** (`31` at `T=448`, so longer context improves overall unanimous accuracy `63.5% → 67.1%` without reducing the `less → more` polarity flip itself), `same → more` (22), `less → same` (14).
  - `commit_flag` (`n = 189`): single-seed `75.1%` → ensemble `77.8%` (`+2.65 pp`), **`87.1%` on unanimous** (`147/189`) vs `45.2%` on split (`42/189`); errors are mostly false negatives (`flag → none`).
  - `next_action` (`n = 251`): `74.6% → 78.9%` (`+4.25 pp`, `top-2 = 95.6%`, `87.3%` unanimous); #1 confusion `continue_routine → keep_talking` (30).

### 2B. Full 3-Seed Ablation: Shuffle, Fixed-`T=2.5` Self-Distillation, and Clean-MIT `MiniLM-L6-H384`

Source: [`n1_preflight_3seed.json`](n1_preflight_3seed.json) (all `N1` runs `INT8`, `ddof = 1`, `0` dev reads) and historical references in [`../week3-n1-singlepass-2026-12-12/n1_h256_sweep_3seed.json`](../week3-n1-singlepass-2026-12-12/n1_h256_sweep_3seed.json) and [`../week2-h256-2026-12-12/ergo_dat_encoder_scale_summary.json`](../week2-h256-2026-12-12/ergo_dat_encoder_scale_summary.json).

> **Methodological caveats (disclosed explicitly):**
> 1. **Validation-selected, in-sample distillation:** Teacher and student checkpoints select `best_epoch` by pre-quantization `cv_char_select` on the same frozen validation split reported below, and soft targets are generated in-sample on the `5,887` unique training rows using constant `T = 2.5` (`alpha = 0.5`, provenance-manifested cache; no heldout calibration scalars enter training, though teacher epoch selection used validation). Independent generalization will be measured on `dev-2`.
> 2. **Inherited Guardian train/val overlap (deduplicated sensitivity check):** `42/134` (`31.3%`) Guardian validation rows have identical tokenized inputs at `T=320` to Guardian training rows (`0` overlap on Character, Business, Companion, and Guide!). Deduplicating those 42 rows shifts 5-role Choice uniformly by `-0.67` to `-0.71 pp` across all four arms while preserving all rankings and distillation gains:
>    - `sp_h256_t320_shuf`: Choice `0.6883 → 0.6813`, Noul `0.8957 → 0.8954`
>    - `sp_h256_t320_shuf_distill`: Choice `0.7037 → 0.6970` (`+1.57 pp`), Noul `0.9229 → 0.9236` (`+2.82 pp`)
>    - `sp_minilm384_t320_shuf_lr1e4`: Choice `0.6841 → 0.6770`, Noul `0.8866 → 0.8854`
>    - `sp_minilm384_t320_shuf_distill`: Choice `0.6932 → 0.6863` (`+0.93 pp`), Noul `0.8872 → 0.8859`
> 3. **Pairwise comparison footnote:** Historical pairwise `cvT` columns were computed at FP32 from raw 5-role checkpoint selection (whereas `N1` columns are INT8 from `cv_char_select`); Step 5 will re-compare under a single unified selection protocol. Pairwise `H=384` `eval_v0` Choice (`0.5684`) still exceeds all `N1` arms shown (`0.48–0.53`).

| Arm (`3 seeds`) | Params / MLX INT8 | 5-role `raw_sel` | 5-role `cvT_sel` | **Char `cvT_sel` (Primary)** | 5-role `cvT_ch_nll` | 5-role Choice | Char Choice (orig / rand3) | 5-role Noul | 5-role / Char Score MAE | `eval_v0` / `eval_v1` Choice |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pairwise `H=256` (`dat_h256_ergo_da`)† | `12.8M / 13.00 MiB` | `0.7431` | `0.7222` | `0.8033` | `0.8755` | `0.6852` | `0.6453 / —` | `0.8617` | `0.5072 / 0.5652` | `0.4915 / 0.7413` |
| Pairwise `H=384` (`dat_xdistil384`, MNLI caveat)† | `22.7M / 23.14 MiB` | `0.7142` | `0.6810` | `0.7595` | `0.8452` | `0.6904` | `0.6531 / —` | `0.9054` | `0.5024 / 0.5754` | **`0.5684`** / `0.8308` |
| `sp_h256_t320_lr2e4` (Week 3 unshuf) | `12.9M / 13.38 MiB` | `0.7812 ± 0.0611` | `0.6930 ± 0.0120` | `0.7809 ± 0.0130` | `0.8656 ± 0.0176` | `0.6905 ± 0.0143` | `0.6490 / 0.6002` | `0.9076` | `0.5312 / 0.5919` | `0.5128 / 0.8358` |
| `sp_h256_t448_lr2e4` (Week 3 unshuf) | `12.9M / 13.38 MiB` | `0.7817 ± 0.0376` | `0.6791 ± 0.0107` | `0.7649 ± 0.0057` | `0.8385 ± 0.0174` | `0.6943 ± 0.0158` | `0.6507 / 0.5853` | `0.9161` | `0.4976 / 0.5564` | `0.5214 / 0.8309` |
| `sp_h256_t320_shuf` | `12.9M / 13.38 MiB` | `0.8263 ± 0.0431` | `0.6995 ± 0.0090` | `0.7885 ± 0.0022` | `0.8782 ± 0.0169` | `0.6883 ± 0.0089` | `0.6437 / 0.6414` | `0.8957` | `0.4736 / 0.5412` | `0.4786 / 0.8706` |
| **`sp_h256_t320_shuf_distill`** | `12.9M / 13.38 MiB` | **`0.6781 ± 0.0065`** | **`0.6700 ± 0.0053`** | **`0.7583 ± 0.0032`** | **`0.8383 ± 0.0074`** | **`0.7037 ± 0.0070`** | **`0.6642 / 0.6616`** | **`0.9229`** | `0.4765 / 0.5374` | `0.4829` / **`0.8905`** |
| `sp_minilm384_t320_shuf_lr1e4` (MIT backbone) | `22.9M / 23.71 MiB` | `0.8204 ± 0.0565` | `0.7111 ± 0.0113` | `0.7894 ± 0.0038` | `0.8621 ± 0.0068` | `0.6841 ± 0.0048` | `0.6449 / 0.6547` | `0.8866` | `0.5034 / 0.5399` | `0.5299 / 0.8209` |
| **`sp_minilm384_t320_shuf_distill`** (MIT backbone) | `22.9M / 23.71 MiB` | **`0.6763 ± 0.0107`** | **`0.6723 ± 0.0101`** | **`0.7575 ± 0.0083`** | **`0.8404 ± 0.0109`** | `0.6932 ± 0.0042` | `0.6495 / 0.6660` | `0.8872` | **`0.4563 / 0.4981`** | `0.4872 / 0.8358` |

Per-key character accuracy (`stage2-heldout-ergo-dat`, 3-seed mean):

| Arm | `dialogue_intent` | `trust_shift` | `ambient_topic` | `commit_flag` | `next_action` | `goal_status` | `should_speak` | `should_update_goals` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sp_h256_t320_lr2e4` (Week 3) | `0.4427` | `0.5640` | `0.5751` | `0.7513` | `0.7464` | `0.8030` | `0.7518` | `1.0000` |
| `sp_h256_t320_shuf` | `0.4327` | `0.5881` | `0.5471` | `0.7619` | `0.7424` | `0.8106` | `0.7192` | `1.0000` |
| **`sp_h256_t320_shuf_distill`** | `0.4444` | `0.5894` | **`0.5878`** | **`0.7760`** | **`0.7623`** | **`0.8409`** | **`0.7953`** | `1.0000` |
| `sp_minilm384_t320_shuf_lr1e4` | `0.4680` | `0.5818` | `0.5064` | `0.7566` | `0.7464` | `0.7955` | `0.6830` | `0.9983` |
| **`sp_minilm384_t320_shuf_distill`** | **`0.4983`** | **`0.6287`** | `0.4707` | `0.7725` | `0.7464` | `0.7803` | `0.6794` | `1.0000` |

---

## Step 3 — Clean-MIT `MiniLM-L6-H384` 3-Device Core ML Architecture Probes

Source: [`minilm_h384_hardware_bench.json`](minilm_h384_hardware_bench.json) vs `XtremeDistil-H256` in [`../week3-n1-singlepass-2026-12-12/coreml_n1_h256_mac.json`](../week3-n1-singlepass-2026-12-12/coreml_n1_h256_mac.json), [`../week3-n1-singlepass-2026-12-12/iphone16promax_n1_bench.json`](../week3-n1-singlepass-2026-12-12/iphone16promax_n1_bench.json), and [`../week3-n1-singlepass-2026-12-12/ipadpro_m1_n1_bench.json`](../week3-n1-singlepass-2026-12-12/ipadpro_m1_n1_bench.json). All runs: `fixed_batch=5`, INT8 weights, predict-only (excludes ~1–2 ms Swift tokenization/premise build). MiniLM numbers are **random-weight architecture probes** (iPad & iPhone thermal `nominal → nominal`; macOS probe does not record thermal state); H256 numbers come from the Week-3 `sp_h256_t512` Core ML export (`7.32 / 7.59 ms` for the T320-specific Mac export).

| Model (`fixed_batch=5`, INT8) | Core ML Size | Mac M4 Max (`CPU_AND_NE` p50 / p95) | iPad Pro M1 (`CPU_AND_NE` p50 / p95, RAM) | iPhone 16 Pro Max A18 Pro (`CPU_AND_NE` p50 / p95, RAM) | `≤ 20 ms` Tier Verdict |
| --- | :---: | :---: | :---: | :---: | --- |
| `XtremeDistil-H256` `T=320` (Week-3 export) | `12.40 MiB` | **`7.30 / 7.36 ms`** | `10.60 / 11.62 ms` (`94.0 MiB`) | **`8.33 / 8.70 ms`** (`68.5 MiB`) | All 3 devices (MNLI caveat) |
| **`MiniLM-L6-H384` `T=320` (MIT probe)** | **`21.92 MiB`** | **`14.38 / 14.52 ms`** | **`17.30 / 17.43 ms`** (`90.5 MiB`) | `19.36 / 20.48 ms` (`62.8 MiB`) | **Provisional Mac & iPad (`≤ 20 ms`); excluded on iPhone (`+0.48 ms`)** |
| `MiniLM-L6-H384` `T=384` (MIT probe) | `21.94 MiB` | `19.62 / 19.74 ms` (`ALL`: `8.79 / 9.41 ms`) | `24.06 / 24.11 ms` (`128.8 MiB`) | `28.27 / 28.86 ms` (`92.7 MiB`) | Provisional Mac only |
| `MiniLM-L6-H384` `T=448` (MIT probe) | `21.97 MiB` | `25.72 / 25.87 ms` | `31.89 / 32.01 ms` (`125.8 MiB`) | `38.36 / 38.61 ms` (`106.9 MiB`) | `> 20 ms` |

**Pre-registered Step 3 verdict:** `MiniLM-L6-H384` meets the `1σ` accuracy adoption criterion (`char cvT_select = 0.7575` vs `0.7583`) and clears `≤ 20 ms p95` predict-only on **Mac & iPad** (`14.52 / 17.43 ms p95`), provisionally retiring the MNLI backbone caveat on that tier pending Step 5 (5-seed CI) and Step 6 (trained Core ML export + full Swift E2E latency). On iPhone `A18 Pro`, `T=320` misses `≤ 20 ms p95` (`20.48 ms`), so `XtremeDistil-H256` (`8.70 ms p95`) remains the iPhone latency leader unless a shorter `MiniLM-H384` profile (`T=288` / `b=4`) is validated.

---

## Parallel Security Fix — Swift & Python `DeterministicPolicyGate` Differential Red-Team

Source: [`policy_gate_redteam_report.json`](policy_gate_redteam_report.json), [`../../apple/Tests/ArkavoCognitionCoreTests/Fixtures/policy_gate_redteam_corpus.json`](../../apple/Tests/ArkavoCognitionCoreTests/Fixtures/policy_gate_redteam_corpus.json), [`../../apple/Sources/ArkavoCognitionCore/DeterministicPolicyGate.swift`](../../apple/Sources/ArkavoCognitionCore/DeterministicPolicyGate.swift), [`../../runtime/policy_gate.py`](../../runtime/policy_gate.py), and [`../../runtime/formal/PolicyGate.lean`](../../runtime/formal/PolicyGate.lean).

- **Hardening & parity fixes:**
  1. Implemented `PurchaseProposal` / `SignedPurchaseAuthority` validation (`authority_valid`) in Swift (previously defined as structs but unevaluated in `evaluate(...)`).
  2. Added `abstain_legal`, `outcome_valid`, `key_matches`, negative-latency (`< 0`), zero/negative deadline (`<= 0`), and `multipliedReportingOverflow(by: 1000)` protection against `Int.max` traps.
  3. Added identical Unicode format (`Cf`) + non-whitespace control (`Cc`) stripping and whitespace collapsing for heuristic defense-in-depth untrusted-text injection checks (explicitly documented as non-formal behind structural option/authority isolation) plus case/whitespace normalization on `requestedAction`.
  4. Reconciled predicate specs: `PolicyGate.lean` (draft Lean 4 spec) and `runtime/policy_gate.py` both define the **10** core predicates (`effect_valid`, `outcome_valid`, `within_deadline`, `action_not_forbidden`, `choice_in_options`, `abstain_legal`, `ply_fresh`, `flag_allowed`, `no_untrusted_injection`, `authority_valid`); Swift `DeterministicPolicyGate.swift` implements all 10 plus 2 runtime context guards (`key_matches`, `quiet_hours_ok`, total **12**). Tightened `export_smtlib2` deadline invariant and added explicit Z3 `sat`/`unsat` assertions in `runtime/friday_demos.py`.
- **Verification scope (explicitly separated):**
  - **Cross-language differential corpus (`38` shared JSON cases: `16` adversarial, `8` benign, `14` edge):** **38/38** exact agreement on `allowed`, all 10 core predicates (plus `key_matches`/`quiet_hours_ok` in Swift), and required block-reason prefixes in both Python (`evaluation/redteam_policy_gate.py`) and Swift (`swift test`).
  - **§9.2 Decision-Record JSON Schema + semantic validation (`datasets/schema/validate.py`):** **20/20** PASS on Python's original 16 adversarial + 4 benign cases (Swift emits `GateVerdict` rather than full §9.2 JSON records).
  - **Independent randomized property-based invariant suites:** Python (`random.Random(20261212)`, 200 trials, **0 failures**) and Swift (LCG `0x2026_1212`, 200 trials, **0 failures**) each independently check safety invariants across randomized state combinations (separate RNG streams; not cross-language differential).
  - **SMT-LIB 2 / Z3 checks (`runtime/friday_demos.py --ci-fixture`):** **PASS** (asserts `sat` on allowed/blocked models and `unsat` on unsafe allow override; checks concrete predicate/arithmetic consistency of emitted verdicts).

---

## Readiness for Steps 4–6 (`$0`) Before `dev-2` (`$12–27`)

- **Step 4 (`$0`):** Step-matched, character-only learning curve (`25% / 50% / 100%`, `≥ 2` subset draws, exact `--eval-checkpoints` schedule) to test whether Priority 3 data scaling (`$45–55`) is worthwhile.
- **Step 5 (`$0`):** 5-seed CI (`seeds 0..4`) on distilled `N1` recipes vs pairwise baselines under one unified selection metric & precision.
- **Step 6 (`$0`):** Port `N1` (`SinglePassSystemOne`) into Swift `CoreMLSystemOneEngine` with Python→Swift golden vectors (`≥ 98%` top-1 parity) and trained Core ML E2E latency across iPhone/iPad/Mac before promoting `≤ 3` shipping artifacts to `dev-2` (`$2` pilot first).
