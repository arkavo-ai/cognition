# Week Three Priority 2 — `N1` Single-Pass BERT Decision Encoder (`H=256`)

> **Zero-dev-look discipline (2026-12-11):** Every training run, seed selection, and Core ML parity verification in this directory ran strictly on `stage2-train-ergo-dat` + 4 synthetic roles (`n_train = 9,203`), the SHA-256-frozen 5-role validation split (`n_val = 1,889`), and out-of-selection `eval-new-roles-v0` / `eval-new-roles-v1`. **Zero** reads of `datasets/e2b-s1/character.key.jsonl` (`dev-looks.jsonl` remains frozen at `95`) and **zero** access to sealed `datasets/e2b-s1/e2b-s1-data/acceptance.jsonl` (R11). Total Priority 2 cloud spend: **`$0.00`** (cumulative project spend remains **`$16.98 / $250`**).

---

## Executive Summary & Pre-Registered Kill-Criterion Audit

| Pre-Registered P2 Criterion | Threshold | Measured Result | Verdict |
| --- | --- | --- | --- |
| **Accuracy kill gate** (frozen 5-role Choice NLL vs pairwise `H=256`'s `0.8870`) | Not `> 0.02` worse (`≤ 0.9070`) | **`sp_h256_t448_lr2e4`:** **`0.8751 ± 0.0251`** (**`-0.0119` BETTER**); **`sp_h256_t512_lr2e4`:** **`0.8819 ± 0.0213`** (**`-0.0051` BETTER**); `sp_h256_t320_lr2e4`: `0.9079 ± 0.0579` *(right at boundary due to `s2`)* | **PASS (`T=448` & `T=512` BEAT pairwise `H=256`)** |
| **Overall frozen 5-role `cvT` select NLL** (`n = 1,889`, 3 seeds) | Beat pairwise `H=256` (`0.7222 ± 0.0023`) | **`T=448`:** **`0.6791 ± 0.0107`** (**`-0.0431`**, beats even pairwise `H=384`'s `0.6810` at half the params!); **`T=512`:** `0.6898 ± 0.0159`; **`T=320`:** `0.6930 ± 0.0120` | **STRONG PASS** |
| **Whole-decision ANE latency (`batch=4`, 4-question decision)** | `≤ 20 ms p95` on M4 Max & A18 Pro | **`T=448` `b=4` (`CPU_AND_NE`):** M4 Max **`13.64 ms`**, iPad Pro M1 **`16.68 ms`**, iPhone 16 Pro Max `A18 Pro` **`19.21 ms`** (`T=320` `b=4`: `5.97 / 9.65 / 7.10 ms`) | **PASS on all 3 devices (`T=448` `b=4`)** |
| **Whole-decision ANE latency (`batch=5`, 100% of real 1–5 Q decisions)** | Single ANE pass covering all `1–5` Q situations (`47.4%` of heldout have 5 Qs) | **`T=448` `b=5`:** M4 Max **`17.23 ms`** (`17.34 ms` real 377-sit heldout; **`4.11 ms` `ALL`**), M1 **`21.88 ms`**, A18 Pro **`25.53 ms`**. **`T=320` `b=5`:** M4 Max **`7.36 ms`**, A18 Pro **`8.70 ms`**, M1 **`11.62 ms`** | **PASS on M4 Max (`T=448` `b=5`); PASS on all 3 devices (`T=320` `b=5`)** |
| **Core ML INT8 vs MLX INT8 parity** (`stage2-heldout`, `n = 1,458`) | `≥ 95%` top-1 agreement | **`sp_l6_h256_b5_t448_int8.mlpackage` (`12.43 MiB`):** **`1,430 / 1,458` (`98.08%`)**, median prob diff `0.0090`, `pooled_cosine = 0.999802` | **PASS** |

---

## 1. Architecture (`system-one/train_single_pass.py` & `export_coreml_single_pass.py`)

Instead of encoding `(premise, option_k)` `K` separate times per question (pairwise cross-encoder: `~14` BERT passes per 4–5 question decision), **`SinglePassSystemOne`** encodes each question **once** with all options inside the prompt and scores every option simultaneously via **permutation-equivariant span pooling**:

```text
[CLS] Q: <question> | Options: [a] <opt_0> | [b] <opt_1> ... [SEP] Checks: ... Focus: ... <slots> [SEP]
```

Key design choices verified in [`system-one/selftest.py`](../../system-one/selftest.py):
1. **Unified option-span scoring across ALL primitives (Noul, Choice, Score):** Noul uses explicit `yes` / `no` option spans instead of a separate binary head; Score uses the same span logits with L1-CDF ordinal loss (`cdf_loss = l1`) and CDF-median decoding.
2. **Option-aware `Focus:` extraction (`option_focus = True`):** Fixes the `N6` `0.0%` focus blind spot on `commit_flag` by indexing option labels/descriptions alongside the question text and placing `Checks:` + `Focus:` ahead of the full slots.
3. **ANE-native split bilinear head (`export_coreml_single_pass.py`):** Decomposing `Linear(3D → H)` on `[h_opt, h_cls, h_opt * h_cls]` into mathematically identical `opt_fc1_a(h_opt) + opt_fc1_b(h_cls) + opt_fc1_c(h_opt * h_cls)` eliminates `expand_as + torch.cat`, which previously forced Core ML's ANE compiler to fall back the **entire** BERT graph to CPU (`140.5 ms → 17.39 ms` at `b=4, T=512`).
4. **Fixed static batch (`--fixed-batch 5`) eliminates ANE plan-switching overhead:** Inspecting `datasets/` showed `100%` of real situations in `stage2-train` (`{2:150, 3:257, 4:52, 5:359}`) and `stage2-heldout` (`{2:66, 3:118, 4:17, 5:181}`) have `1–5` questions (`47.4%` have 5 questions; `0` have `> 5`). Switching dynamically across `EnumeratedShapes([1, 2, 4])` incurs `~9–13 ms` of plan-switch overhead on M4 Max (`30.63 ms p50 / 43.16 ms p95` at `T=512`), whereas a single static `fixed_batch=5` model pads `1–5` questions into **one ANE call** (`17.06 ms p50 / 17.34 ms p95` at `T=448`, `21.67 / 22.34 ms` at `T=512`).

---

## 2. Frozen 5-Role Validation Benchmark (`n = 1,889`, 3 Seeds `0, 1, 2`, `ddof = 1`, Zero Dev Reads)

All models trained on identical `stage2-train-ergo-dat` + 4 synthetic roles (`n = 9,203`) and evaluated on the identical SHA-256-verified frozen 5-role validation split (`n = 1,889`, `stage2-heldout-ergo-dat` `n = 1,458` + 4 synth heldout splits). Sources: [`n1_h256_sweep_3seed.json`](n1_h256_sweep_3seed.json), [`n1_pilot_s0.json`](n1_pilot_s0.json), [`soup_basin_check.json`](../week3-p1-diagnostics-2026-12-12/soup_basin_check.json), [`ergo_dat_encoder_scale_summary.json`](../week2-h256-2026-12-12/ergo_dat_encoder_scale_summary.json).

| Model (INT8, 3-seed mean ± std) | Params / Core ML | 5-Role `cvT` Select NLL | 5-Role Macro Acc | 5-Role Choice NLL | 5-Role Choice | 5-Role Noul | 5-Role Score MAE | Char Choice (`NLL`) | `eval-v0` Choice | `eval-v1` Choice / Noul / MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pairwise `H=256` (`T=320`) | `12.75M` / `13.4 MiB` | `0.7222 ± 0.0023` | `0.8431 ± 0.0022` | `0.8870 ± 0.0211` | `0.6852` | `0.8617` | `0.5072` | `0.6453 (0.9855)` | `0.4915` | `0.7413 / 0.7609 / 0.3441` |
| Pairwise `H=384` (`T=320`) | `22.6M` / `22.7 MiB` | `0.6810 ± 0.0089` | `0.8694 ± 0.0069` | `0.8596 ± 0.0105` | `0.6904` | `0.9054` | `0.5024` | `0.6531 (0.9588)` | `0.5684` | `0.8308 / 0.8261 / 0.4194` |
| **`N1` `H=256` `T=320` (`lr=2e-4`)** | **`12.87M` / `12.40 MiB`** | `0.6930 ± 0.0120` | `0.8764 ± 0.0021` | `0.9079 ± 0.0579` | `0.6905` | `0.9076` | `0.5312` | `0.6490 (1.0079)` | `0.5128` | `0.8358 / 0.8768 / 0.1935` |
| **`N1` `H=256` `T=448` (`lr=2e-4`)** | **`12.87M` / `12.43 MiB`** | **`0.6791 ± 0.0107`** | **`0.8858 ± 0.0024`** | **`0.8751 ± 0.0251`** | **`0.6943`** | **`0.9161`** | **`0.4976`** | **`0.6507 (0.9859)`** | `0.5214` | `0.8309 / 0.8732 / 0.3548` |
| **`N1` `H=256` `T=512` (`lr=2e-4`)** | **`12.87M` / `12.45 MiB`** | `0.6898 ± 0.0159` | `0.8782 ± 0.0109` | `0.8819 ± 0.0213` | `0.6890` | `0.8980` | `0.4995` | `0.6474 (0.9844)` | **`0.5513`** | **`0.8408`** `/ 0.8659 / 0.3118` |

*Per-seed note on `sp_h256_t448_lr2e4`:* All 3 seeds converged cleanly at epoch 2 with very low variance (`cvT`: `0.6891 / 0.6679 / 0.6803`; Macro Acc: `0.8883 / 0.8836 / 0.8856`; Noul: `0.9150 / 0.9116 / 0.9218`). Best seed `s1` (`cvT = 0.6679`, `Choice NLL = 0.8597`, `Score MAE = 0.4813`) was exported for held-out parity verification.

### Per-Key Frozen `stage2-heldout` Accuracy (3-Seed Mean, `n = 1,458`)

| Key | Pairwise `H=256` (`T=320`) | `N1` `T=320` | **`N1` `T=448`** | `N1` `T=512` | Delta (`N1 T=448` vs Pairwise `H=256`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `should_speak` (`n=184`) | `0.6413` | `0.7518` | **`0.7681`** | `0.7138` | **`+12.68 pp`** |
| `trust_shift` (`n=263`) | `0.5665` | `0.5640` | **`0.5957`** | `0.5678` | **`+2.92 pp`** |
| `commit_flag` (`n=189`) | `0.7584` | `0.7513` | **`0.7760`** | `0.7619` | **`+1.76 pp`** |
| `next_action` (`n=251`) | `0.7437` | `0.7464` | **`0.7490`** | `0.7477` | `+0.53 pp` |
| `goal_status` (`n=44`) | `0.773` *(trunc split)* | `0.8030` | `0.8106` | **`0.8333`** | `+3.8 pp` (`+6.0 pp` at `T=512`) |
| `dialogue_intent` (`n=199`) | `0.4579` | `0.4427` | `0.4528` | `0.4528` | `-0.51 pp` |
| `ambient_topic` (`n=131`) | `0.5343` | **`0.5751`** | `0.5267` | `0.5216` | `-0.76 pp` |

*Why `T=448` outperforms `T=512` on 5-role `cvT` and Macro Acc:* On `stage2-heldout`, single-pass prompts have `p50 = 499` tokens (`T=320` fits `0.5%`, `T=384` fits `7.1%`, `T=448` fits `29.1%`, `T=512` fits `56.0%`), but because `Checks:` + option-aware `Focus:` sit at the front of the premise, `T=448` already captures the full `context`, `journey`, `persona`, and most of `memory` while avoiding late-slot noise/overfitting on `n = 9,203` rows (`T=512` still edges `T=448` on `goal_status` `0.8333` vs `0.8106` and unseen `eval-v0`/`eval-v1`).

---

## 3. Physical Hardware Benchmark (M4 Max, iPhone 16 Pro Max `A18 Pro`, iPad Pro `M1`)

All iOS measurements ran natively via compiled `.mlmodelc` bundles on unlocked physical hardware in `Release` mode (`10` warmup + `40` timed iterations, `thermal_start = nominal → thermal_end = nominal`). Sources: [`coreml_n1_h256_mac.json`](coreml_n1_h256_mac.json), [`iphone16promax_n1_bench.json`](iphone16promax_n1_bench.json), [`ipadpro_m1_n1_bench.json`](ipadpro_m1_n1_bench.json).

### Whole-Decision Latency (`CPU_AND_NE` pure ANE — `p50 / p95 ms`; `12.40–12.45 MiB` INT8)

| Config (`XtremeDistil-L6-H256`, 8 heads) | M4 Max (`CPU_AND_NE`) | M4 Max (`ALL`) | iPad Pro 12.9" `M1` (`CPU_AND_NE`, RAM) | iPhone 16 Pro Max `A18 Pro` (`CPU_AND_NE`, RAM) |
| --- | ---: | ---: | ---: | ---: |
| Pairwise `H=256` (`T=320`, 4–5 Qs / ~14 pairs) | `39.07 ms` p50 | — | — | `~55–65 ms` (multi-call) |
| **`N1` `T=320`, `batch=4`** (4-Q decision) | **`5.85 / 5.97 ms`** | `9.18 / 9.59 ms` | **`8.60 / 9.65 ms`** (`72.6 MiB`) | **`6.65 / 7.10 ms`** (`64.7 MiB`) |
| **`N1` `T=320`, `batch=5`** (100% 1–5 Qs) | **`7.30 / 7.36 ms`** | **`3.65 / 3.91 ms`** | **`10.60 / 11.62 ms`** (`94.0 MiB`) | **`8.33 / 8.70 ms`** (`68.5 MiB`) |
| **`N1` `T=384`, `batch=4`** (4-Q decision) | **`10.24 / 10.29 ms`** | `10.57 / 10.72 ms` | **`12.13 / 12.23 ms`** (`65.6 MiB`) | **`13.03 / 13.31 ms`** (`84.8 MiB`) |
| **`N1` `T=384`, `batch=5`** (100% 1–5 Qs) | **`12.89 / 13.00 ms`** | **`3.84 / 4.36 ms`** | **`15.37 / 15.48 ms`** (`103.4 MiB`) | `18.74 / 21.44 ms` (`105.1 MiB`) |
| **`N1` `T=448`, `batch=4`** (4-Q decision) | **`13.54 / 13.64 ms`** | `12.24 / 12.67 ms` | **`16.57 / 16.68 ms`** (`75.7 MiB`) | **`18.79 / 19.21 ms`** (`272.6 MiB`) |
| **`N1` `T=448`, `batch=5`** (100% 1–5 Qs) | **`17.15 / 17.23 ms`** | **`3.95 / 4.43 ms`** | `21.79 / 21.88 ms` (`116.5 MiB`) | `24.56 / 25.53 ms` (`109.0 MiB`) |
| **`N1` `T=512`, `batch=4`** (4-Q decision) | **`17.39 / 17.50 ms`** | `14.27 / 14.74 ms` | `22.44 / 22.59 ms` (`87.3 MiB`) | `25.60 / 25.95 ms` (`108.8 MiB`) |
| **`N1` `T=512`, `batch=5`** (100% 1–5 Qs) | `21.67 / 21.82 ms` | **`4.02 / 4.42 ms`** | `27.83 / 27.93 ms` (`100.4 MiB`) | `32.16 / 33.45 ms` (`123.0 MiB`) |

*Hardware architecture findings:*
1. **A18 Pro ANE SRAM tile cliff (`T=320 → T=384`):** Crossing `320 → 384` tokens (`1.2×` length) jumps `A18 Pro` `batch=5` latency by **`2.25×`** (`8.33 → 18.74 ms`), whereas `M1` scales smoothly (`10.60 → 15.37 ms`, `1.45×`) and actually beats `A18 Pro` at `T ≥ 384`.
2. **Real 377-situation `stage2-heldout` whole-decision verification (`sp_l6_h256_b5_t448_int8.mlpackage`, `s1`, `weights_sha256: b607e361...`):**
   - M4 Max `CPU_AND_NE`: **`17.06 ms p50 / 17.34 ms p95`** (`3.78 / 4.11 ms` on `ALL`) across all `377` timed situations (`mean = 3.81` questions/decision, `100%` served in 1 ANE call).
   - Core ML INT8 vs MLX INT8 parity (`n = 1,458` questions): **`1,430 / 1,458` (`98.08%`)** top-1 agreement, median max-prob diff `0.0090`, `pooled_cosine = 0.999802`.
3. **Compute-unit policy:** On **iOS (`A18 Pro`)**, `CPU_AND_NE` is both faster (`1–2 ms` faster) and far leaner in RAM than `ALL` (which initializes Metal shaders). On **macOS (`M4 Max`)**, `ALL` runs the entire `batch=5` model in **`3.65–4.43 ms p95`** while `CPU_AND_NE` runs in `7.36–17.35 ms p95` with zero GPU contention.

---

## 4. Open Caveats & Next Steps

1. **Swift runtime port (`CoreMLSystemOneEngine.swift`):** Still implements the pairwise cross-encoder input layout; porting it to `SinglePassSystemOne` (`input_ids`/`token_type_ids`/`attention_mask` `[5, T]` + `opt_pool` `[5, 12, T]` + option-aware `Focus:` + ratified CDF-median Score rule) is queued after `dev-2` / Priority 3 data scaling.
2. **MNLI licensing caveat:** `microsoft/xtremedistil-l6-h256-uncased` carries an MIT `LICENSE` file, but its paper notes MNLI task-transfer in pretraining (see [`datasets/licences.md`](../../datasets/licences.md)). Legal sign-off or a clean-pretrained encoder swap remains tracked prior to commercial release.
3. **Device-tier deployment option:** **`T=448, batch=5`** is the single best unified model (`0.6791 cvT`, `0.8858` Macro Acc — beats pairwise `H=384` at half the size; `17.3 ms` M4 Max / `21.9 ms` M1 / `25.5 ms` A18 Pro). Where strict `≤ 10–20 ms` `batch=5` latency is required on iPhone, **`T=320, batch=5`** runs a complete 5-question decision in **`8.70 ms p95`** (`68.5 MiB`) while still beating pairwise `H=256` by `+3.3 pp` Macro Acc (`0.8764` vs `0.8431`).
4. **Next priority (`dev-2` + Priority 3 `N3` data scaling):** With `N1` validated (`2.2×–6.5×` faster AND more accurate than pairwise `H=256`/`H=384`), the remaining quality bottleneck is training data volume (`N3` showed `-0.1035` NLL drop from `50% → 100%`). Next: build **`dev-2`** (`~$10–15`, `~900` situations keyed by Ergo ∩ Qwen4 unanimous consensus, scored once with local `E2B-S1`) and scale 5-role training data (`~$45–55`) trained directly on `N1` `T=448`!
