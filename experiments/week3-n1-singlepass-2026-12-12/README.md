# Week Three Priority 2 — `N1` Single-Pass BERT Decision Encoder (`H=256`)

> **Zero-dev-look discipline (2026-12-11):** Every training run, seed selection, and Core ML parity verification in this directory ran strictly on `stage2-train-ergo-dat` + 4 synthetic roles (`5,887` unique rows / `9,203` post-`--balance-roles` rows), the SHA-256-frozen 5-role validation split (`n_val = 1,889`), and out-of-selection `eval-new-roles-v0` / `eval-new-roles-v1`. **Zero** reads of `datasets/e2b-s1/character.key.jsonl` (`dev-looks.jsonl` remains frozen at `95`) and **zero** access to sealed `datasets/e2b-s1/e2b-s1-data/acceptance.jsonl` (R11). Total Priority 2 cloud spend: **`$0.00`** (cumulative project spend remains **`$16.98 / $250`**).

---

## Executive Summary & P2 Gate Audit

> **Honest top-line verdict:** `N1` single-pass `H=256` (`12.87M` / `12.40–12.45 MiB` INT8) **beats pairwise `H=256` strongly on calibrated validation NLL (`-0.029` to `-0.043` `cvT`), character `cvT` (`0.7649–0.7809` vs `0.8033`), Macro Acc (`+3.3` to `+4.3 pp`), and `should_speak` (`+7.3` to `+12.7 pp`) while cutting whole-decision latency `2.3×–5.3×`.** However:
> 1. **Under raw (uncalibrated) logits:** `N1` is **worse** than pairwise `H=256` on raw INT8 `select` NLL (`0.7760–0.7817` vs `0.7431`), and **no single config clears both strict `batch=5` A18 Pro `≤ 20 ms p95` AND raw Choice NLL `≤ 0.9070`** simultaneously (`T=448 b=5` fails A18 Pro at `25.53 ms`; `T=320 b=5` clears A18 Pro at `8.70 ms` and misses raw Choice NLL by `0.0009` at `0.9079`).
> 2. **With exported per-primitive temperatures (`temps_by_prim`, now emitted in `esc_head.json` & `manifest.json`):** **`T=320 batch=5`** clears `batch=5` whole-decision latency on ALL 3 devices (`7.59 / 8.70 / 11.62 ms p95`) and beats pairwise `H=256` on calibrated `cvT` Choice NLL (`0.8656 ± 0.0176` vs `0.8755 ± 0.0120`, post-hoc calibrated comparison), making `T=320 batch=5` + `temps_by_prim` the **best available A18 Pro candidate, pending a 5-seed CI** (while `T=448 batch=5` passes `≤ 20 ms p95` on M4 Max at `17.46 ms` heldout and clears the `≤ 100 ms` whole-decision deployment bar on M1/A18 Pro).

| P2 Evaluation Criterion | Target | Measured Result | Verdict |
| --- | --- | --- | --- |
| **Whole-decision ANE latency (`batch=5`, covers 100% of real 1–5 Q decisions)** *(in `plan.md` §8.2)* | `≤ 20 ms p95` on M4 Max **and** A18 Pro (`47.4%` of `stage2-heldout` have 5 Qs; [`n1_token_lengths.json`](n1_token_lengths.json)) | **`T=320 b=5`:** M4 Max **`7.59 ms`** native synthetic (`7.66 ms` real heldout), A18 Pro **`8.70 ms`**, M1 **`11.62 ms`**. **`T=448 b=5`:** M4 Max **`17.19 ms`** native synthetic (`17.46 ms` real heldout), M1 **`21.88 ms`**, A18 Pro **`25.53 ms`**. *(Note: `T=448 b=4` clears all 3 at `13.64 / 16.68 / 19.21 ms`, but only covers `≤ 4`-Q decisions, i.e., `52.6%` of `stage2-heldout`.)* | **`T=320 b=5`: PASS all 3 devices.** **`T=448 b=5`: PASS M4 Max, FAIL A18 Pro & M1** |
| **Frozen 5-role Choice NLL** *(P2 consultation criterion: not `> 0.02` worse than pairwise `H=256`)* | **Raw INT8:** `≤ 0.8870 + 0.02 = 0.9070`; **Post-hoc calibrated `cvT`:** `≤ 0.8755 + 0.02 = 0.8955` | **`T=320`:** raw `0.9079 ± 0.0579` (**FAIL** raw by `+0.0009`), **`cvT` `0.8656 ± 0.0176`** (**PASS** post-hoc `cvT`, `-0.0099` better). **`T=448`:** raw **`0.8751 ± 0.0251`** (**PASS**), **`cvT` `0.8385 ± 0.0174`** (**PASS**). **`T=512`:** raw **`0.8819 ± 0.0213`** (**PASS**), **`cvT` `0.8495 ± 0.0157`** (**PASS**). | **Raw: PASS (`T=448`, `T=512`), FAIL (`T=320`). Post-hoc `cvT`: PASS all 3** |
| **Frozen 5-role `select` NLL** (`n = 1,889`, 3 seeds) | Compare **both** Raw INT8 and `cvT` vs pairwise `H=256` (`0.7431` raw / `0.7222` FP32 `cvT`) | **Raw INT8:** `T=320` `0.7812`, `T=448` `0.7817`, `T=512` `0.7760` (**all worse than pairwise `0.7431`**). **Calibrated `cvT` (INT8):** `T=320` **`0.6930`**, `T=448` **`0.6791`**, `T=512` **`0.6898`** (**all beat pairwise `0.7222`**; requires exported `temps_by_prim`). | **Raw: WORSE; Calibrated `cvT`: PASS (ship `temps_by_prim`)** |
| **Core ML INT8 vs MLX INT8 parity** (`stage2-heldout`, `n = 1,458`, `CPU_AND_NE`) *(P2 criterion)* | `≥ 95%` top-1 agreement + escalation parity | **`T=448 b=5` (`s1`, `12.43 MiB`):** **`1,430 / 1,458` (`98.08%`)**, med prob diff `0.0090`, esc med diff **`0.0077`** (`1,458/1,458`). **`T=320 b=5` (`s0`, `12.40 MiB`):** **`1,439 / 1,458` (`98.70%`)**, med prob diff `0.0085`, esc med diff **`0.0067`** (`1,458/1,458`). | **PASS (`T=448` & `T=320`)** |

---

## 1. Architecture (`system-one/train_single_pass.py` & `export_coreml_single_pass.py`)

Instead of encoding `(premise, option_k)` `K` separate times per question (pairwise cross-encoder: `~14` BERT passes per 4–5 question decision), **`SinglePassSystemOne`** encodes each question **once** with all options inside segment A and pools each option's token span:

```text
[CLS] Question: <question> Options: - <label_0>: <opt_0> - <label_1>: <opt_1> ... [SEP] Checks: ... Focus: ... <slots> [SEP]
```
*(When an option's text matches its label, e.g. Noul `yes`/`no`, it renders as `- <opt>`.)*

Key design details and what is unit-tested in [`system-one/selftest.py`](../../system-one/selftest.py):
1. **Unified option-span scoring across ALL primitives (Noul, Choice, Score):** Noul uses explicit `yes` / `no` option spans instead of a separate binary head; Score uses the same span logits with L1-CDF ordinal loss (`cdf_loss = l1`) and CDF-median decoding. *Equivariance caveat:* the **option-span pooling head** is exactly permutation-equivariant given fixed encoder states (tested in `selftest.py`), whereas the **full BERT encoder is prompt-order-sensitive** because option order appears in segment A (order-sensitivity evaluation & option-shuffle augmentation are queued for Priority 3).
2. **Option-aware `Focus:` extraction (`option_focus = True`):** Indexes option labels/descriptions alongside question text to surface option-matched `persona`/`memory` lines on `commit_flag` (tested in `selftest.py`).
3. **ANE-native split bilinear head (`export_coreml_single_pass.py`):** Decomposing `Linear(3D → H)` on `[h_opt, h_cls, h_opt * h_cls]` into `opt_fc1_a(h_opt) + opt_fc1_b(h_cls) + opt_fc1_c(h_opt * h_cls)` eliminates `expand_as + torch.cat` (which forced Core ML CPU fallback: `140.5 ms → 17.39 ms` at `b=4, T=512`). The split-bilinear algebraic identity, fixed-batch padding invariance, and NumPy escalation-head formula parity (`< 1e-5`) are tested in MLX (`selftest.py`), and end-to-end Core ML INT8 option + escalation parity is verified on `stage2-heldout`.
4. **Shipped calibration & decoding contract (`esc_head.json` & `manifest.json`):** `export_coreml_single_pass.py` reads `add_cues`/`option_focus` from `summary.json`, enforces `seq_len == run_max_tokens` (and forbids combining `--allow-seq-len-mismatch` with `--verify-heldout`), refuses to ship silently uncalibrated temperatures unless `--allow-uncalibrated` is passed, and exports **`temps_by_prim`** (`{"noul", "choice", "score"}`), full escalation **`feature_spec`** (`[normalized_entropy, max_prob, top1_top2_margin, pooled_cls[0..255]]`), and the explicit **`decode_rule`**:
   - **Choice / Noul top-1:** argmax over valid logits (invariant to positive temperature).
   - **Score point estimate (CDF-median MAE):** compute CDF median on **raw** Score logits (chosen for simplicity: across all 15 pairwise + N1 seeds, `cvT` improves CDF-median MAE on 9 including all three `T=320` seeds, ties on 2, and worsens on 4, with deltas `≤ 0.03` levels vs the `0.10` gate margin; calibrated decoding remains an option for `T=320`).
   - **Calibrated probabilities (NLL / ECE / confidence):** `softmax(valid_logits / temps_by_prim[primitive])`.
   - **Escalation head input probabilities:** raw (uncalibrated) softmax over valid options, matching `SinglePassSystemOne.escalate_logit`.
5. **Fixed static `--fixed-batch 5`:** [`n1_token_lengths.json`](n1_token_lengths.json) shows `100%` of real situations in `stage2-train` (`{2:150, 3:257, 4:52, 5:359}`) and `stage2-heldout` (`{2:66, 3:118, 4:17, 5:181}`) have `1–5` questions (`47.4%` have 5 questions; `0` have `> 5`). Dynamic `EnumeratedShapes([1, 2, 4])` incurs `~9–13 ms` plan-switching overhead on M4 Max (`30.63 / 43.16 ms` at `T=512`), whereas static `fixed_batch=5` pads `1–5` questions into **one ANE call** (`7.45 / 7.66 ms` at `T=320`; `17.26 / 17.46 ms` at `T=448`; `21.67 / 22.34 ms` at `T=512`).

---

## 2. Frozen 5-Role Validation Benchmark (`n = 1,889`, 3 Seeds `0, 1, 2`, `ddof = 1`, Zero Dev Reads)

All models trained on identical `stage2-train-ergo-dat` + 4 synthetic roles (`5,887` unique / `9,203` post-balance rows) and evaluated on the identical SHA-256-verified frozen 5-role validation split (`n = 1,889`, `stage2-heldout-ergo-dat` `n = 1,458` + 4 synth heldout splits). Sources: [`n1_h256_sweep_3seed.json`](n1_h256_sweep_3seed.json), [`n1_pilot_s0.json`](n1_pilot_s0.json), [`soup_basin_check.json`](../week3-p1-diagnostics-2026-12-12/soup_basin_check.json), [`ergo_dat_encoder_scale_summary.json`](../week2-h256-2026-12-12/ergo_dat_encoder_scale_summary.json).

> **Methodological disclosures:**
> 1. **Epoch selection asymmetry:** Pairwise baselines selected `best_epoch` on 5-role **raw** `select` NLL (`train_nli.py`), whereas `N1` selected `best_epoch` on **character-only `cvT` `select` NLL** (`cv_char_select`, `train_single_pass.py`). Both are then evaluated on the same validation split (`eval-v0`/`eval-v1` are never used for selection).
> 2. **Precision note:** Pairwise `cvT` columns come from `soup_basin_check.json` (`fp32_temp_cal_5fold_cv`); `N1` `cvT` columns are INT8 (`bf16` vs `INT8` `cvT` differs by `≤ 0.0005`, e.g., `T=448-s1` `0.6674` bf16 vs `0.6679` INT8).
> 3. **Statistical noise across `N1` context lengths & vs `H=384`:** `T=320`, `T=448`, and `T=512` are within `~1σ` on 5-role `cvT` (`T=448` vs `T=512`: Welch `t ≈ 0.97`). `N1` `T=448` **matches** pairwise `H=384` (`22.6M`) within noise on 5-role `cvT` (`0.6791 ± 0.0107` vs `0.6810 ± 0.0089`, Welch `t ≈ 0.24`), while **losing** to `H=384` on raw Choice NLL (`0.8751` vs `0.8596`), Character Choice NLL (`0.9859` vs `0.9588`), Character `cvT` (`0.7649` vs `0.7595`), and `eval-v0` Choice (`0.5214` vs `0.5684`). What holds robustly is `N1`'s win over **pairwise `H=256`** on calibrated 5-role `cvT` (`-0.029` to `-0.043`), Character `cvT` (`0.7649–0.7809` vs `0.8033`), and Character Noul (`+3.5` to `+6.1 pp`).

| Model (3-seed mean ± std) | Params / Core ML | 5-Role **Raw INT8** Select | 5-Role **`cvT`** Select *(PW: FP32, N1: INT8)* | 5-Role Macro Acc | 5-Role Choice NLL **Raw / `cvT`** | 5-Role Choice / Noul | 5-Role Score MAE **Raw / `cvT`** | Char **`cvT`** Select *(Raw)* | `eval-v0` Choice | `eval-v1` Choice / Noul / MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pairwise `H=256` (`T=320`) | `12.75M` / `13.4 MiB` | `0.7431 ± 0.0086` | `0.7222 ± 0.0023` | `0.8431 ± 0.0022` | `0.8870 / 0.8755` | `0.6852 / 0.8617` | `0.5072 / 0.4937` | `0.8033 (0.8165)` | `0.4915` | `0.7413 / 0.7609 / 0.3441` |
| Pairwise `H=384` (`T=320`) | `22.6M` / `22.7 MiB` | **`0.7142 ± 0.0318`** | `0.6810 ± 0.0089` | `0.8694 ± 0.0069` | **`0.8596`** `/ 0.8452` | `0.6904 / 0.9054` | `0.5024 / 0.5063` | **`0.7595 (0.7807)`** | **`0.5684`** | `0.8308 / 0.8261 / 0.4194` |
| `N1` `H=256` `T=320` (`lr=2e-4`) | `12.87M` / `12.40 MiB` | `0.7812 ± 0.0611` | `0.6930 ± 0.0120` | `0.8764 ± 0.0021` | `0.9079 / 0.8656` | `0.6905 / 0.9076` | `0.5312 / 0.5139` | `0.7809 (0.8480)` | `0.5128` | `0.8358 / 0.8768 / 0.1935` |
| `N1` `H=256` `T=448` (`lr=2e-4`) | `12.87M` / `12.43 MiB` | `0.7817 ± 0.0376` | **`0.6791 ± 0.0107`** | **`0.8858 ± 0.0024`** | `0.8751 /` **`0.8385`** | **`0.6943 / 0.9161`** | **`0.4976`** `/ 0.5005` | `0.7649 (0.8400)` | `0.5214` | `0.8309 / 0.8732 / 0.3548` |
| `N1` `H=256` `T=512` (`lr=2e-4`) | `12.87M` / `12.45 MiB` | `0.7760 ± 0.0298` | `0.6898 ± 0.0159` | `0.8782 ± 0.0109` | `0.8819 / 0.8495` | `0.6890 / 0.8980` | `0.4995 / 0.4986` | `0.7760 (0.8447)` | `0.5513` | **`0.8408`** `/ 0.8659 / 0.3118` |

*Pilot reference (`n1_pilot_s0.json`, seed 0 at `lr=1e-4` matching pairwise's LR):* `sp_h256_t320_lr1e4` `cvT = 0.6873` (`macro 0.8670`), `sp_h256_t512_lr1e4` `cvT = 0.7064` (`macro 0.8605`), confirming `N1`'s calibrated win over pairwise `H=256` (`0.7222`) is not solely an LR effect.

### Per-Key Frozen `stage2-heldout` Accuracy (3-Seed Mean, `n = 1,458` total)

| Key (`n`) | Pairwise `H=256` (`T=320`) | `N1` `T=320` | `N1` `T=448` | `N1` `T=512` |
| --- | ---: | ---: | ---: | ---: |
| `should_speak` (`184`) | `0.6413` | `0.7518` | **`0.7681`** | `0.7138` |
| `should_update_goals` (`198`) | `1.0000` *(constant yes)* | `1.0000` | `1.0000` | `1.0000` |
| `trust_shift` (`263`) | `0.5665` | `0.5640` | **`0.5957`** | `0.5678` |
| `commit_flag` (`189`) | `0.7584` | `0.7513` | **`0.7760`** | `0.7619` |
| `next_action` (`251`) | `0.7437` | `0.7464` | **`0.7490`** | `0.7477` |
| `goal_status.*` (`44`) | `0.7727` *(from trunc split)* | `0.8030` | `0.8106` | **`0.8333`** |
| `dialogue_intent` (`198`) | **`0.4579`** | `0.4427` | `0.4528` | `0.4528` |
| `ambient_topic` (`131`) | `0.5343` | **`0.5751`** | `0.5267` | `0.5216` |

*(Single-pass token length distribution on `stage2-heldout` `n = 1,458` in [`n1_token_lengths.json`](n1_token_lengths.json): `p50 = 499`, `p75 = 566`, `p90 = 673`, `max = 897`; fit rates: `T=320` `0.5%`, `T=384` `7.1%`, `T=448` `29.1%`, `T=512` `56.0%`. Because `Checks:` and option-aware `Focus:` sit ahead of slots, `T=320` already captures most of `N1`'s gain.)*

---

## 3. Physical Hardware Benchmark (M4 Max, iPhone 16 Pro Max `A18 Pro`, iPad Pro `M1`)

All iOS measurements ran natively via compiled `.mlmodelc` bundles on unlocked physical devices in `Release` mode (`10` warmup + `n = 40` timed iterations, predict-only excluding Swift tokenization/preprocessing, `thermal_start = nominal → thermal_end = nominal`). *Benchmarking caveats:* (a) all `T ∈ {320, 384, 448, 512}` latency sweeps used the `sp_h256_t512_lr2e4-s2` weights with `pos_ids` truncated to `T` (identical compute graph/FLOPs to native `T` models); (b) at `n = 40`, `p95` is the 39th of 40 samples; (c) the `272.6 MiB` footprint on iPhone `T=448 batch=4` (vs `108.8–109.0 MiB` on `T=512 b=4` and `T=448 b=5`) is an unexplained Core ML/ANE transient peak during the sequential sweep. Sources: [`coreml_n1_h256_mac.json`](coreml_n1_h256_mac.json), [`iphone16promax_n1_bench.json`](iphone16promax_n1_bench.json), [`ipadpro_m1_n1_bench.json`](ipadpro_m1_n1_bench.json).

### Whole-Decision Latency (`CPU_AND_NE` pure ANE — `p50 / p95 ms`; `12.40–12.45 MiB` INT8)

| Config (`XtremeDistil-L6-H256`, 8 heads) | M4 Max `CPU_AND_NE` | M4 Max `ALL` *(synthetic)* | iPad Pro 12.9" `M1` `CPU_AND_NE` (RAM) | iPhone 16 Pro Max `A18 Pro` `CPU_AND_NE` (RAM) |
| --- | ---: | ---: | ---: | ---: |
| Pairwise `H=256` (`T=320`, 4–5 Qs, M4 Max prior PR) | `39.07 ms` p50 | — | *(not measured in this PR)* | *(not measured in this PR)* |
| `N1` `T=320`, `batch=4` *(4-Q only)* | `5.85 / 5.97 ms` | `9.18 / 9.59 ms` | `8.60 / 9.65 ms` (`72.6 MiB`) | `6.65 / 7.10 ms` (`64.7 MiB`) |
| **`N1` `T=320`, `batch=5` (100% 1–5 Qs)** | **`7.30 / 7.36 ms`** | **`3.65 / 3.91 ms`** | **`10.60 / 11.62 ms`** (`94.0 MiB`) | **`8.33 / 8.70 ms`** (`68.5 MiB`) |
| `N1` `T=384`, `batch=4` *(4-Q only)* | `10.24 / 10.29 ms` | `10.57 / 10.72 ms` | `12.13 / 12.23 ms` (`65.6 MiB`) | `13.03 / 13.31 ms` (`84.8 MiB`) |
| `N1` `T=384`, `batch=5` (100% 1–5 Qs) | `12.89 / 13.00 ms` | `3.84 / 4.36 ms` | `15.37 / 15.48 ms` (`103.4 MiB`) | `18.74 / 21.44 ms` (`105.1 MiB`) |
| `N1` `T=448`, `batch=4` *(4-Q only)* | `13.54 / 13.64 ms` | `12.24 / 12.67 ms` | `16.57 / 16.68 ms` (`75.7 MiB`) | `18.79 / 19.21 ms` (`272.6 MiB`*) |
| `N1` `T=448`, `batch=5` (100% 1–5 Qs) | `17.15 / 17.23 ms` | `3.95 / 4.43 ms` | `21.79 / 21.88 ms` (`116.5 MiB`) | `24.56 / 25.53 ms` (`109.0 MiB`) |
| `N1` `T=512`, `batch=4` *(4-Q only)* | `17.39 / 17.50 ms` | `14.27 / 14.74 ms` | `22.44 / 22.59 ms` (`87.3 MiB`) | `25.60 / 25.95 ms` (`108.8 MiB`) |
| `N1` `T=512`, `batch=5` (100% 1–5 Qs) | `21.67 / 21.82 ms` | `4.02 / 4.42 ms` | `27.83 / 27.93 ms` (`100.4 MiB`) | `32.16 / 33.45 ms` (`123.0 MiB`) |

### Native-Weight Held-Out Parity & Real Whole-Decision Latency (`stage2-heldout`, `n = 1,458` Qs / `377` timed situations, M4 Max `CPU_AND_NE`)

| Exported Pack (`fixed_batch=5`, INT8) | Size | `temps_by_prim` (`noul/choice/score`) | Synthetic Bench (`CPU_AND_NE` / `ALL`, `max_logit_diff`, `pooled_cos`) | Real `stage2-heldout` `CPU_AND_NE` (`p50 / p95`) | Option Top-1 Parity (`med_prob_diff`) | Escalation Parity (`1,458` Qs, `med / max diff`) |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| `sp_l6_h256_b5_t320_int8` (`s0`, `495db5d5...`) | `12.40 MiB` | `1.469 / 1.320 / 1.967` | `7.32/7.59 ms` / `3.70/3.96 ms`, `0.529`, `0.999574` | **`7.45 / 7.66 ms`** | **`1,439 / 1,458` (`98.70%`)** (`0.0085`) | **`0.0067 / 0.0980`** |
| `sp_l6_h256_b5_t448_int8` (`s1`, `b607e361...`) | `12.43 MiB` | `1.221 / 1.320 / 2.089` | `17.07/17.19 ms` / `3.87/4.07 ms`, `0.284`, `0.999802` | **`17.26 / 17.46 ms`** | **`1,430 / 1,458` (`98.08%`)** (`0.0090`) | **`0.0077 / 0.1048`** |

*Hardware takeaway:* Crossing `T=320 → T=384` hits an `A18 Pro` ANE SRAM cliff (`8.33 → 18.74 ms`, `2.25×` jump for `1.2×` tokens), whereas `M1` scales smoothly (`10.60 → 15.37 ms`). On `iOS` (`A18 Pro`), `CPU_AND_NE` is faster and leaner in RAM than `ALL`; on `macOS` (`M4 Max`), `ALL` runs synthetic `batch=5` in `3.65–4.43 ms p95`.

---

## 4. Open Caveats & Next Steps

1. **Recommended A18 Pro vs Mac/iPad candidate:** Because `T=320`, `T=448`, and `T=512` are within `~1σ` on calibrated validation `cvT` and **`T=320 batch=5` (`8.70 ms p95` A18 Pro, `7.66 ms` M4 Max, `11.62 ms` M1)** is the only config clearing `≤ 20 ms p95` on all 3 devices for 100% of real 1–5 question decisions, make **`T=320 batch=5` + exported `temps_by_prim`** the primary mobile candidate (re-verifying with 5+ seeds and confidence intervals rather than gating on a `0.0009` uncalibrated Choice NLL margin).
2. **Swift runtime port & golden vectors:** `CoreMLSystemOneEngine.swift` still implements the pairwise schema; before `dev-2` deployment, add Python → Swift golden vectors for prompt building, option-aware `Focus:`, `temps_by_prim` calibration, raw-logit Score CDF-median decoding, and `esc_head.json`.
3. **Order-sensitivity & option-shuffle augmentation:** Because `SinglePassSystemOne` is prompt-order-sensitive (only the pooling head is permutation-equivariant), add option-order shuffle augmentation and an explicit order-sensitivity eval in Priority 3.
4. **MNLI licensing caveat:** `microsoft/xtremedistil-l6-h256-uncased` ships under an MIT `LICENSE`, but its paper notes MNLI task-transfer in pretraining (see [`datasets/licences.md`](../../datasets/licences.md)); legal sign-off or clean-pretrained swap remains tracked before commercial release.
5. **Next (`dev-2` + step-matched N1 learning curve before Priority 3 `$45–55` spend):** Build `dev-2` (`~$10–15`, reporting per-key unanimous yield, power on kept counts, and retaining a disagreement stratum with 6-vote continuous escalation targets), then run a **step-matched, character-only learning curve on `N1`** before committing Priority 3 data spend.
