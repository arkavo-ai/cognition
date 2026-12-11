# Week Two — Clean-MIT `H=256` Same-Backbone Control, Reproducibility, & Contention

## Executive Verdict

1. **"NLI pretraining drives the gain" is falsified on `XtremeDistil-L6-H256` (`12.77M`, `13.00 MiB` INT8).** Across 3 seeds (`0, 1, 2`) on the exact same backbone, identical unmodified 5-role training data, and identical hyperparameters, plain MIT **`microsoft/xtremedistil-l6-h256-uncased`** (`h256_base`, **zero NLI pretraining**) **matches or slightly beats** the non-shipping 33-dataset NLI checkpoint (`MoritzLaurer/xtremedistil-l6-h256-zeroshot-v1.1-all-33`, ANLI + SNLI) on the **out-of-selection evaluation splits**: `character` dev Choice (`0.783 ± 0.006` vs `0.780 ± 0.013`), `eval-new-roles-v0` Choice (`0.445` vs `0.432`) and NLL (`1.429` vs `1.675`), `eval-new-roles-v1` Choice (`0.592` vs `0.582`), Noul (`0.754` vs `0.670`), and NLL (`0.833` vs `0.865`), and tiered 15%→`E2B-S1` (`0.802` Choice / `0.545` argmax Score MAE vs `0.802` / `0.553`). On seed-matched paired bootstrap 95% CIs across all 3 seeds (`paired_cis.json`), `h256_base` beats `h256_all33_diag` on seed 0 (`+2.9 pp [+0.7, +5.3]` Choice, `-0.071 [-0.128, -0.008]` median Score MAE) and every metric CI crosses 0 on seeds 1 and 2. On the 5-role validation / epoch-selection split (`n=1,816`, selection-biased because `best_epoch` is chosen on it for every arm), both arms are likewise tied (`0.738 ± 0.015` vs `0.741 ± 0.007` select NLL; `0.768 ± 0.013` vs `0.767 ± 0.006` macro acc).
2. **Narrow synthetic template NLI pretraining (`h256_synthnli`) hurt on every metric.** Pretraining `h256_base` for 4 epochs on 24,000 synthetic 6-family binary NLI pairs reached `99.3%` synthetic val accuracy by epoch 2, causing catastrophic forgetting of general BERT representations (`dev Choice 0.783 -> 0.751`, `dev argmax MAE 0.566 -> 0.649`, `v1 Choice 0.592 -> 0.433`).
3. **Standalone System One still does not pass the absolute character-dev gate (`Choice >= 0.821`, `Noul >= 0.828`, `Score MAE <= 0.436`),** and `h256_base` sits right at the `0.778` label prior on `character` dev Noul (`0.775 ± 0.001`) while trailing PR #4's `SimAttn` on 5-role held-out macro accuracy (`0.768 ± 0.013` vs `0.829`).
4. **Where `h256_base` is a real engineering step forward (if paired with tiered escalation):** 100% clean MIT licence (revision `8d58f0e6`, zero third-party NLI data), `13.70 MiB` total portable v2 INT8 pack (`41%` smaller than `SimAttn`'s `23.16 MiB`), `1385/1385` top-1 pack parity, bit-identical MLX GPU reproducibility (`SHA-256` exact match across two full 6-epoch runs), `13.35 ms` idle / `15.42 ms` contention p95 whole-decision latency on M4 Max MLX, and better out-of-domain NLL than `SimAttn` on both `eval-v0` (`1.429` vs `2.502`) and `eval-v1` (`0.833` vs `1.045`).
5. **Contention resolved via Core ML `CPU_AND_NE` (ANE isolation):** Running pairwise `H=256` continuously at 100% GPU duty cycle on MLX Metal alongside `arkavo-bench` E2B dialogue raised E2B TTFT p50 from `37.2 ms` to `58.0 ms` (`+20.8 ms`) and turn p50 from `119.3 ms` to `211.7 ms` (`+92.4 ms`). Moving the exact same continuous loop to Core ML `CPU_AND_NE` (`runtime_nli_coreml.py`) collapses E2B TTFT overhead to **`+0.5 ms`** (`37.9 → 38.4 ms`) and turn p50 to **`-3.5 ms`** (`125.2 → 121.7 ms`) while holding whole-decision p95 at **`56.31 ms`** (well inside Creator's `< 100 ms` bar). On physical **iPhone 16 Pro Max (`A18 Pro`)**, `h256_base_int8` (`CPU_AND_NE`) runs real single questions at **`14.37 ms p50 / 19.02 ms p95`** (clearing `≤ 20 ms p95`) and 4-question bundles at `61.49 / 72.88 ms` (~25× faster than E2B-S1); on **iPad Pro 12.9" (`M1`)**, `20.42 / 26.28 ms` (`17.27 / 22.11 ms` on `ALL`) single-question and `80.57 / 103.83 ms` (`77.47 / 88.81 ms` on `ALL`) per 4-question bundle. Both chips exhibit sharp ANE batch-4 tiling (§7 session p95: `batch=4` `6.72 ms` vs `batch=5` `13.84 ms` on A18 Pro; `9.52 ms` vs `19.67 ms` on M1).
6. **Amazon Ergo `should_speak` alignment clears the Plan §8.2 Noul gate & beats 2.3B `E2B-S1` on Noul — with an honest Choice trade-off:** Relabelling only the `should_speak` key on `stage2-train` (`407/407`, `10.6% → 45.0%` yes) and `stage2-heldout` (`184/184`, `10.9% → 50.0%` yes) via ToS-verified Amazon Ergo on HF Router `--provider wafer` (`$0.85`; `akashml` removed Ergo) lifted 3-seed `h256_ergospeak_lr1e4` `character` dev Noul from `0.779 ± 0.002 → 0.861 ± 0.037` (held-out-selected seed 0: **`0.882`**, `+10.2 pp [+6.6, +13.8]`, beating Plan §8.2's `≥ 0.828` gate, Label Prior by `+10.4 pp [+6.6, +14.5]`, and 2.3B `E2B-S1`'s `0.799` by `+8.4 pp [+4.5, +12.2]`), halved Noul Brier (`0.155 → 0.080`), lifted `should_speak` alone (`n=191`) from `0.503 → 0.738` acc and **`0.830` AUROC** (beating `E2B-S1`'s `0.783`), halved dev ECE (`0.125 → 0.060`), and jumped unseen-role `eval-v0`/`v1` Choice (`0.551` / `0.731`). However, `character` dev Choice dropped `-3.5 pp [-5.9, -1.1]` (`0.779 → 0.744`), concentrated in still-Qwen-labelled `dialogue_intent` (`0.663 → 0.581`, `-8.1 pp`) as `best_epoch` shifted from 1 → 2.
7. **Week Three surgical Choice alignment (`h256_ergo_da`) + ANE batch-4 tiling (`CoreMLSystemOneEngine`):** Extending single-question Wafer Ergo relabelling (`$4.00`; cumulative spend **`$14.72 / $250`**; verifiable stats in `ergo_choice3_merge_stats.json`) to `dialogue_intent` (matched `stage2-train` `deflect 30.6% → 10.9%`, `warn 5.3% → 15.6%`, plus `101` rescued previously-ineligible train items) and `ambient_topic` (matched `none 86.6% → 52.7%`) recovered `character` dev Choice significantly on **3/3 seeds** vs PR #14 (`h256_ergo_da-s0`: `0.793` vs `0.744`, `+4.9 pp [+2.0, +7.8]`; 3-seed mean `0.789 ± 0.006` sample std; Choice vs pre-Ergo PR #12 is `+1.4 pp [-1.4, +4.2]`, not significant). Noul cleared Plan §8.2 (`≥ 0.828`) on **2/3 seeds** (s0 `0.857` — borderline `-2.5 pp [-5.0, +0.0]` vs PR #14; s1 `0.855`; s2 `0.817` — regressed `-7.5 pp [-11.3, -3.8]` vs PR #14; s0/s2 Noul Brier also regressed vs PR #14 while still beating `SimAttn` and `E2B-S1`). Seed 0 reached `0.496` argmax / `0.511` median Score MAE (3-seed mean `0.648 ± 0.135` / `0.600 ± 0.081`; `h256_ergo_dac-s0` achieved the lowest dev NLL at `0.801`, vs `0.811` for `h256_ergo_da-s0`), `escalate_head` ambiguity AUROC rose to `0.665` (`AUPRC = 0.391`), and **deployed Core ML `tile=4` INT8 (`CPU_AND_NE`)** scored directly on `character` dev showed no statistically significant difference vs MLX INT8 (`0.790` Choice / `0.864` Noul / `0.481` argmax & `0.504` median MAE; all 4 paired 95% CIs cross zero). Implementing ANE batch-4 tiling (`decideBatch`, `aneTileSize=4`, auto-padding `batch=3 → 4` strictly under `.cpuAndNeuralEngine` + `tile=4`) cut real 4-question bundle latency under the **shipped default (`padPartialTiles=false`)** by **`-40.3%` p50 on iPhone 16 Pro Max (`64.68 / 70.09 → 38.60 / 43.00 ms`; 1-Q `11.24 / 13.99 ms`)** and **`-41.3%` p50 on iPad Pro M1 (`90.04 / 99.45 → 52.82 / 58.26 ms`; 1-Q `15.61 / 19.63 ms`)** (both measured on PR #15's initial engine with `h256-ergospeak-coreml`, same `12.30 MiB` graph/shapes), and **`-28.3%` p50 on Mac M4 Max (`44.41 / 53.46 → 31.86 / 39.07 ms`, `h256-ergo-da-coreml`)**.
8. **Sealed `e2b-s1-data/acceptance.jsonl` (R11) remains untouched** (`$14.72 / $250` cumulative cloud spend).

---

## 1. Same-Backbone 3-Seed Control Experiment (`h256_control_summary.json`)

All three arms use the exact same `XtremeDistil-L6-H256` architecture (`12,767,300` params, `13.00 MiB` INT8), unmodified 5-role training split (`stage2-train.targets.jsonl`, no dev-tuned deflect cap), identical 5-role held-out split (`n = 1,816` questions), identical hyperparameters (`epochs=6, batch=16, lr=5e-5, wd=0.05, max_tokens=320, score_weight=1.4, emd_weight=0.15, esc_weight=0.2, freeze_emb, balance_roles, bf16, quant_bits=8`), and seeds `0, 1, 2`.

### 3-Seed Mean ± Std (INT8, `13.00 MiB` model)

| Arm | Licence | Val (epoch-sel, biased) NLL (`n=1,816`) | Val (epoch-sel, biased) Macro Acc | Dev Choice (`n=720`) | Dev Noul (`n=442`) | Dev Noul Brier | Dev Score MAE argmax (`n=266`) | `v0` Choice / NLL (`n=204`) | `v1` Choice / Noul / NLL (`n=190`) | Tier 15%→`E2B-S1` Choice / argmax MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`h256_base`** (control, NO NLI) | **MIT (clean)** | **`0.738 ± 0.015`** | **`0.768 ± 0.013`** | **`0.783 ± 0.006`** | `0.775 ± 0.001` | `0.172 ± 0.006` | `0.566 ± 0.058` | **`0.445` / `1.429`** | **`0.592` / `0.754` / `0.833`** | **`0.802` / `0.545`** |
| `h256_synthnli` (in-house synth NLI) | MIT (clean) | `0.761 ± 0.008` | `0.753 ± 0.013` | `0.751 ± 0.008` | `0.770 ± 0.001` | `0.168 ± 0.007` | `0.649 ± 0.057` | `0.372` / `1.806` | `0.433` / `0.696` / `1.063` | `0.788` / `0.582` |
| `h256_all33_diag` (33 NLI datasets) | **Non-shipping** (ANLI/SNLI) | `0.741 ± 0.007` | `0.767 ± 0.006` | `0.780 ± 0.013` | `0.778 ± 0.000` | **`0.164 ± 0.013`** | **`0.559 ± 0.015`** | `0.432` / `1.675` | `0.582` / `0.670` / `0.865` | `0.802` / `0.553` |
| *Reference: Label prior* | — | — | — | `0.771` | `0.778` | `0.178` | `0.586` | — | — | — |
| *Reference: `SimAttn` (PR #4, `23.16 MiB`, s1)* | Apache-2.0 | `0.717` | `0.829` | `0.792` | `0.796` | `0.161` | `0.586` | `0.410` / `2.502` | `0.672` / `0.750` / `1.045` | `0.806` / `0.538` |
| *Reference: `E2B-S1` (local 2.3B)* | Gemma | — | — | `0.835` | `0.799` | `0.144` | `0.459` | — | — | — |

Notes:
- **Selection-bias transparency:** `train_nli.py` selects `best_epoch` by minimizing select NLL on the 5-role held-out validation split (`n=1,816`) for every arm (`h256_base` epochs `2, 1, 1`; `h256_synthnli` `1, 1, 2`; `h256_all33_diag` `1, 1, 1`). Accordingly, the `n=1,816` validation columns are **selection-biased**; `character` dev, `eval-new-roles-v0`, and `eval-new-roles-v1` were never used for epoch selection. For pack export (`h256-base-int8`), seed 0 was chosen strictly by lowest validation INT8 select NLL (`0.7181`), while all 3 seeds (`0, 1, 2`) are reported in full above and in `paired_cis.json`.
- **Metric definition note:** `h256_control_summary.json` (from `evaluation/decision_eval/score.py`) reports `score_mae` using the **argmax** option level (`0.485` for `h256_base-s0`), whereas `paired_cis.json` (from `system-one/dev_paired.py`) reports `score_mae_median` using the **CDF median** level (`0.504` for `h256_base-s0`). Both definitions are reported explicitly below.
- **Per-seed `h256_base` variance:** Seed 0 (`best_epoch=2`, held-out-selected by lowest held-out INT8 select NLL `0.7181`) reaches `0.792` dev Choice / `0.485` argmax MAE (`0.504` median MAE) / `0.811` tiered Choice; seed 1 (`0.7447` held NLL) gets `0.776` Choice / `0.613` argmax MAE; seed 2 (`0.7520` held NLL) gets `0.781` Choice / `0.602` argmax MAE. `Score MAE` exhibits high seed variance (`±0.058`).
- **INT8 quantization loss:** Across all 9 runs, FP32 → INT8 shifts held-out select NLL by at most `+0.0021` (`h256_base` s0: `0.7183 -> 0.7181`, s1: `0.7436 -> 0.7447`, s2: `0.7508 -> 0.7520`).
- **Noul collapse warning:** `h256_all33_diag` predicts the exact majority class on `character` dev Noul on all 3 seeds (`0.7783 ± 0.0000` = `344/442`), and `h256_base` is `0.7753 ± 0.0010` (barely below prior).

---

## 2. Paired Bootstrap 95% CIs by Situation (`paired_cis.json`, `dev-looks.jsonl`)

All comparisons below use `system-one/dev_paired.py` (`2,000` bootstrap resamples over whole `character` dev situations: `n=720 / 414 sit` Choice, `n=442 / 442 sit` Noul, `n=266 / 266 sit` Score MAE median).

| Comparison (A vs B) | Choice Δ (A−B) [95% CI] | Noul Acc Δ [95% CI] | Noul Brier Δ [95% CI] | Score MAE median Δ [95% CI] |
| --- | --- | --- | --- | --- |
| `h256_base-s0` vs `h256_all33_diag-s0` | **`+0.029 [+0.007, +0.053]`** | `-0.002 [-0.018, +0.014]` | `+0.021 [+0.009, +0.032]` | **`-0.071 [-0.128, -0.008]`** |
| `h256_base-s1` vs `h256_all33_diag-s1` | `-0.010 [-0.028, +0.010]` | `-0.002 [-0.018, +0.014]` | `+0.005 [-0.008, +0.016]` | `+0.023 [-0.030, +0.079]` |
| `h256_base-s2` vs `h256_all33_diag-s2` | `-0.011 [-0.032, +0.009]` | `-0.005 [-0.011, +0.000]` | `-0.003 [-0.010, +0.004]` | `+0.049 [-0.011, +0.109]` |
| `h256_base-s0` vs `h256_synthnli-s0` | **`+0.042 [+0.016, +0.069]`** | `+0.007 [-0.009, +0.025]` | `+0.013 [+0.001, +0.024]` | **`-0.184 [-0.259, -0.109]`** |
| `h256_base-s0` (held-out-selected) vs `SimAttn` | `+0.000 [-0.028, +0.028]` | `-0.020 [-0.048, +0.005]` | `+0.011 [-0.008, +0.029]` | `-0.083 [-0.165, +0.004]` |
| `h256_base-s2` (median seed) vs `SimAttn` | `-0.011 [-0.040, +0.015]` | `-0.023 [-0.045, +0.000]` | `+0.019 [+0.002, +0.034]` | `+0.004 [-0.083, +0.086]` |
| `h256_base-s0` vs Label Prior | `+0.021 [-0.005, +0.049]` | `-0.002 [-0.018, +0.014]` | `-0.006 [-0.017, +0.004]` | `-0.083 [-0.165, +0.004]` |
| `h256_base-s0` vs `E2B-S1` | `-0.043 [-0.073, -0.015]` | `-0.023 [-0.048, +0.000]` | `+0.027 [+0.010, +0.046]` | `+0.045 [-0.038, +0.135]` |

---

## 3. Portable INT8 Pack, Parity, M4 Max Latency, & E2B Contention

Exported `h256_base-s0` (selected strictly by lowest held-out INT8 select NLL) via `system-one/export_nli_pack.py --quant-bits 8`:
- **Pack size (`cognition/system-one-pack/v2`):** `13.02 MiB` `model.safetensors` (`13.70 MiB` total including `tokenizer.json` generated from `vocab.txt` + `manifest.json` + 20 parity fixtures).
- **Parity (`runtime_nli_mlx.py --check`, all `1,385` `stage2-heldout` questions):** `1385/1385` top-1 agree (`100.0%`), `max |p - p_ref| = 0.00100`, `median = 0.00000`.
- **Whole-decision latency on Mac Studio M4 Max (`Mac16,9`, MLX, NOT iPhone):**
  - **Idle (`pack_bench_idle.json`, `n=150`, avg `3.87` q/dec):** `p50 = 10.28 ms`, **`p95 = 13.35 ms`**, `p99 = 14.65 ms`, `max = 15.55 ms`.
  - **20 s continuous loop alone (`contention-m4max/system-one-alone.json`, `n=1,971`):** `p50 = 10.69 ms`, **`p95 = 15.00 ms`**, `p99 = 16.28 ms`, `max = 18.55 ms`.
  - **Continuous loop alongside E2B dialogue (`contention-m4max/system-one-with-dialogue.json`, `n=739`):** `p50 = 11.07 ms` (`+0.38 ms`), **`p95 = 15.42 ms`** (`+0.42 ms`), `p99 = 16.60 ms`, `max = 18.17 ms`.
- **Concurrent E2B dialogue impact (`arkavo-bench --s1-crowd`, `0` NPCs, `1` dialogue stream, `contention-m4max/dialogue-*.json`):**
  - Alone (`49` turns): `ttftP50Ms = 37.2 ms`, `ttftMaxMs = 42.0 ms`, `turnP50Ms = 119.3 ms`.
  - With `h256-base-int8` at **100% GPU duty cycle** (~90 dec/s, `27` turns): `ttftP50Ms = 58.0 ms` (`+20.8 ms`), `ttftMaxMs = 61.8 ms` (`+19.8 ms`), `turnP50Ms = 211.7 ms` (`+92.4 ms`).
  - *Engineering implication:* Unlike cached-slot `SimAttn` (`+2.4 ms` TTFT), pairwise `H=256` runs a full transformer every call; production integration must throttle System One cadence or run on ANE/CPU rather than sharing continuous Metal bandwidth with E2B generation.

---

## 4. System One MLX GPU Reproducibility (`reproducibility.json`)

Addressing Week-One Scorecard Row 14 (which previously checked only the sensor predictor, not System One): re-ran the full 6-epoch `h256_base` seed-0 training from scratch (`run_h256_control.py --arms h256_base --seeds 0 --epochs 6`) and compared every artifact:
- **`best.safetensors` SHA-256:** `5f42c98e54a4dc491bcf0869adc6e69004248ef53c61d78e47d89dc7c49b59ec` on both runs (**bit-identical checkpoint**).
- **Held-out select NLL diff:** `0.0` (FP32 `0.7182690102556265`, INT8 `0.7180658667729345`).
- **Per-question INT8 basis-point predictions:** `1,816/1,816` exact bp match (`max_diff_bp = 0`) on 5-role held-out; `1,931/1,931` exact bp match (`max_diff_bp = 0`) on `character` dev.

---

## 5. Paired-Noul & Learning-Rate Fix (`h256_noulpaired_lr1e4`, `h256_noulpaired_summary.json`)

> **Selection-bias disclaimer:** `train_nli.py` selects `best_epoch` on the `n=1,816` 5-role validation split (`stage2-heldout` + 4 synthetic held-out roles), so all `Val (epoch-sel, biased)` metrics in this section and in `h256_noulpaired_summary.json` are **optimistic / selection-biased** relative to an untouched split. In addition, `lr=1e-4` was selected across three seed-0 ablation arms (`3e-5`, `5e-5`, `1e-4`), and `character` dev has `25` logged reads in `dev-looks.jsonl` (so dev paired CIs reflect a tuning-contaminated split). Out-of-selection generalization is tracked on `eval-new-roles-v0` and `eval-new-roles-v1` (never used for epoch selection); sealed `e2b-s1-data/acceptance.jsonl` (R11) remains untouched.

### Root-Cause Diagnosis of `h256_base` `Noul` Collapse & `guide`/`business` Underperformance
1. **Asymmetric single-pair `Noul` (`[margin, 0.0]`):** In `train_nli.py`, `Choice` and `Score` compare explicit competing option hypotheses via shift-invariant softmax, whereas legacy `Noul` passed a single hypothesis `(premise, qtext)` against a fixed `0.0` baseline. Two distinct failure modes showed up on `character` dev `should_speak`:
   - **Threshold shift:** Because the shared `classifier.bias` received gradient only from `Noul`, heavily negative keys (`should_update_goals` 99.1% `no`, `should_speak` 75.6% `no`) pushed predictions below `0.5`.
   - **Ranking quality (separate from scalar bias):** A constant bias offset shifts thresholds without changing unrounded ranking order, yet `h256_base-s0` also had coin-flip ranking on `character` dev `should_speak` (`0.498` AUROC). Switching to explicit paired `Yes`/`No` hypotheses (`--noul-paired`) lifted `should_speak` AUROC from **`0.498 → 0.682`** (matching `SimAttn`'s `0.691`), showing the paired representation learned substantially better features/weights rather than merely shifting a bias.
2. **Base-BERT learning rate & random head init:** `microsoft/xtremedistil-l6-h256-uncased` (`4.9M` trainable non-embedding params, randomly initialized `classifier`) was previously trained at `lr=5e-5` (inherited from already-NLI-pretrained checkpoints). Mapping `lr ∈ {3e-5, 5e-5, 1e-4}` on seed 0 with `--noul-paired` + `--small-head-init`:
   - `lr=3e-5` + `label-smooth 0.05` (`h256_v2-s0`) underfit (`val select 0.767`, `business 0.580`).
   - `lr=5e-5` + `--noul-paired` (`h256_noulpaired-s0`) cut held-out `Noul` NLL `0.283 → 0.236`, jumped `character` dev `should_speak` AUROC **`0.498 → 0.682`**, and cut dev `Noul` Brier `0.172 → 0.155`.
   - `lr=1e-4` + `--noul-paired --small-head-init` (`h256_noulpaired_lr1e4`) delivered the strongest validation NLL and multi-role generalization across all 3 seeds (`0, 1, 2`).
3. **Why `character` dev `Noul` threshold accuracy still sits near `0.779` despite `0.682` AUROC:** `should_speak` has a **`4.5×` teacher base-rate mismatch** between Qwen3.8-27B (`stage2-train`: `10.6%` yes, `n=406`; `stage2-heldout`: `10.9%` yes, `n=184`) and Kimi/Ergo (`character.key.jsonl`: `50.3%` yes, `n=191`; `gom-llm-v1`: `51.2%` yes, `n=168`). Calibrating to Qwen's 11% base rate keeps `p(yes) < 0.5` on Kimi dev even when ranking quality matches `SimAttn`.

### 3-Seed Mean ± Std Comparison (`h256_noulpaired_summary.json`, INT8, `13.00 MiB` MLX / `12.30 MiB` Core ML)

| Arm | Val (epoch-sel, biased) Select NLL (`n=1,816`) | Val (epoch-sel, biased) Noul NLL / Acc | Val (epoch-sel, biased) 5-Role Macro Acc | Dev Choice (`n=720`) | Dev Noul Acc / Brier (`n=442`) | Dev Score MAE argmax / med (`n=266`) | `v0` Choice / Noul / NLL (`n=204`) | `v1` Choice / Noul / MAE / NLL (`n=190`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `h256_base` (legacy Noul, `lr=5e-5`) | `0.738 ± 0.015` | `0.285 / 0.904` | `0.768 ± 0.013` | **`0.783 ± 0.006`** | `0.775 ± 0.001` / `0.172 ± 0.006` | **`0.566 ± 0.058`** / `0.563` | `0.445` / `0.544` / **`1.429`** | `0.592` / **`0.754`** / `0.473` / **`0.833`** |
| **`h256_noulpaired_lr1e4`** (paired Noul, `lr=1e-4`) | **`0.679 ± 0.028`** | **`0.197 / 0.933`** | **`0.844 ± 0.005`** | `0.773 ± 0.016` | **`0.779 ± 0.002`** / **`0.164 ± 0.009`** | `0.653 ± 0.070` / `0.610 ± 0.048` | **`0.453`** / **`0.578`** / `1.920` | **`0.652`** / `0.721` / **`0.452`** / `0.892` |
| *Best held-out seed: `h256_noulpaired_lr1e4-s0`* | **`0.6455`** | **`0.157 / 0.946`** | **`0.8503`** | `0.779` | `0.781` / **`0.155`** | `0.575` / `0.549` | `0.474` / **`0.600`** / `1.641` | **`0.672`** / `0.750` / **`0.323`** / **`0.699`** |
| *Reference: `SimAttn` (`23.16 MiB`, s1)* | `0.717` | — | `0.829` | `0.792` | `0.796` / `0.161` | `0.586` / `0.586` | `0.410` / — / `2.502` | `0.672` / `0.750` / — / `1.045` |

- **Selection-bias transparency:** As in Section 1, `train_nli.py` selects `best_epoch` by minimizing select NLL on the `n=1,816` 5-role held-out validation split for every arm, so the validation columns above are **selection-biased** (optimistic relative to an untouched split). In addition, `lr=1e-4` was chosen after inspecting three seed-0 ablation arms (`3e-5`, `5e-5`, `1e-4`), and `character` dev is already tuning-contaminated (`25` logged reads in `dev-looks.jsonl`). `eval-new-roles-v0` and `eval-new-roles-v1` were never used for epoch selection, and sealed `e2b-s1-data/acceptance.jsonl` (R11) remains completely untouched.
- **Paired bootstrap 95% CIs (`paired_cis_noulpaired.json`):** `h256_noulpaired_lr1e4-s0` vs `h256_base-s0` achieves statistically significant Noul Brier improvement **`-0.017 [-0.031, -0.005]`** (`0.155` vs `0.172`, beating `SimAttn`'s `0.161`), while `Choice` (`-0.012 [-0.035, +0.012]`) and median `Score MAE` (`+0.045 [-0.019, +0.109]`) CIs cross 0. Across all 3 seeds, 5-role held-out macro accuracy (`0.850, 0.841, 0.840`) beats `SimAttn` (`0.829`) on every seed, `eval-v0` Noul rises **`+3.3 pp`** (`0.544 → 0.578`, per-seed baseline `[0.511, 0.544, 0.578]`), and `eval-v1` Choice rises **`+6.0 pp`** (`0.592 → 0.652`).
- **Honest trade-off:** `lr=1e-4` sharpens logits on small splits (raising `eval-v0` NLL `1.429 → 1.920` and `character` dev `trust_shift` argmax MAE `0.566 → 0.653`, largely driven by `s1` selecting epoch 3).
- **Updated Core ML Export (`coreml_s1_parity.json`):** Exported `h256_noulpaired_lr1e4-s0` (`schema: cognition/system-one-coreml/v2`, `noul_paired: true`, `12.30 MiB` INT8, `seq_len=320`) and verified all **`1,385 / 1,385`** eligible held-out questions (`missing_reference_rows = 0`) under `CPU_AND_NE`: **`98.41%` top-1 agreement** (up from `97.83%`), `0.0116` median max prob diff, **`9.00 ms p50` / `16.82 ms p95`** (batch=4 `p50=5.90 ms / p95=5.95 ms`).

---

## 6. Core ML `CPU_AND_NE` Contention Isolation on M4 Max (`contention-coreml-ane/`)

To test whether moving pairwise `H=256` off Metal onto Core ML `CPU_AND_NE` eliminates the `+20.8 ms` E2B TTFT regression measured under MLX GPU in Section 3, we added a Core ML whole-decision runner (`system-one/runtime_nli_coreml.py`, chunking option pairs to `max_batch=12` to match `h256_base_int8.mlpackage`) and re-ran `system-one/contention.py --coreml-pack` against the exact same `arkavo-bench --s1-crowd` (`0` NPCs, `1` dialogue stream) workload on M4 Max Studio:

| System One Runtime (100% continuous loop) | E2B TTFT p50 (alone → w/ S1) | E2B TTFT max | E2B Turn p50 (alone → w/ S1) | S1 Whole-Decision p50 / p95 (alone → w/ E2B) |
| --- | ---: | ---: | ---: | ---: |
| MLX Metal GPU (`h256-base-int8`, §3) | `37.2 → 58.0 ms` (`+20.8 ms`) | `42.0 → 61.8 ms` | `119.3 → 211.7 ms` (`+92.4 ms`) | `10.69 / 15.00 ms → 11.07 / 15.42 ms` |
| **Core ML `CPU_AND_NE` (`12.3 MiB` INT8)** | **`37.9 → 38.4 ms` (`+0.5 ms`)** | **`41.8 → 44.3 ms`** | **`125.2 → 121.7 ms` (`-3.5 ms`)** | **`43.89 / 54.33 ms → 46.50 / 56.31 ms`** (`n=521 / 198`, avg `3.9` q/dec) |

**Verdict:** Core ML `CPU_AND_NE` completely eliminates GPU contention with E2B dialogue (`+0.5 ms` TTFT, zero Metal memory increase at `4.97 GB` peak) while keeping whole-situation latency (`56.31 ms p95` under load) well below Creator's `< 100 ms` live co-host budget.

---

## 7. Physical iPhone 16 Pro Max (`A18 Pro`) & iPad Pro (`M1`) Core ML Benchmarks

Built and executed a native Swift Core ML benchmark harness on physically connected **iPhone 16 Pro Max (`iPhone17,2`, `A18 Pro`)** (`iphone16promax_coreml_bench.json`) and **iPad Pro 12.9" 5th gen (`iPad13,10`, `M1`)** (`ipadpro_m1_coreml_bench.json`), both running `iOS/iPadOS 27.2.1 (24B156)`, thermal state `nominal → nominal`, measuring `h256_base_int8.mlpackage` (`12.30 MiB`, `seq_len=320`, `noul_paired=true`) with on-device Swift WordPiece tokenization on 200 real Game of Mods questions (50 four-question bundles) plus `FutureStatePredictor.mlpackage` v2 (`0.85 MiB` FP16) against all 4 real iPad Pro calm+pan fixtures:

| Device & Compute Unit | Fixed `batch=2` p50 / p95 | Fixed `batch=4` p50 / p95 | Fixed `batch=5` p50 / p95 | Real 1-Q (`n=200`) p50 / p95 | Real 4-Q Bundle (`n=50`) per-Q / batched12 p95 | World Model v2 (`n=100`) p50 / p95 & min cos | App `phys_footprint` (before → loaded → after) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **iPhone 16 Pro Max (`A18 Pro`) `CPU_AND_NE`** | **`5.37 / 5.49 ms`** | **`6.65 / 6.72 ms`** | `13.46 / 13.84 ms` | **`14.37 / 19.02 ms`** | **`72.88 ms`** / `88.01 ms` (`61.49` p50) | **`0.05 / 0.07 ms`** (`1.000000`) | `7.8 → 70.7 → 69.2 MiB` |
| iPhone 16 Pro Max (`A18 Pro`) `ALL` | `6.45 / 6.74 ms` | `10.24 / 11.28 ms` | `15.67 / 16.17 ms` | `19.28 / 27.38 ms` | `113.57 ms` / `86.02 ms` (`68.35` p50) | `0.04 / 0.05 ms` (`1.000000`) | *(same session)* |
| **iPad Pro 12.9" (`M1`) `CPU_AND_NE`** | **`8.01 / 8.31 ms`** | **`8.52 / 9.52 ms`** | `19.44 / 19.67 ms` | `20.42 / 26.28 ms` | `103.83 ms` / `111.84 ms` (`80.57` p50) | **`0.08 / 0.10 ms`** (`1.000000`) | `7.8 → 41.2 → 64.3 MiB` |
| iPad Pro 12.9" (`M1`) `ALL` | `8.10 / 8.84 ms` | `8.42 / 10.17 ms` | `16.61 / 16.75 ms` | **`17.27 / 22.11 ms`** | `88.81 ms` / **`81.74 ms`** (`68.07` p50) | `0.08 / 0.11 ms` (`1.000000`) | *(same session)* |

Key hardware findings:
1. **`A18 Pro` clears `≤ 20 ms p95` on real single questions (`19.02 ms p95`) strictly on `CPU_AND_NE`**, outperforming `ALL` (`27.38 ms p95`) because ANE execution avoids GPU dispatch overhead and leaves the GPU completely free for E2B/rendering.
2. **ANE batch-4 tiling sweet spot:** On both `A18 Pro` and `M1`, `batch=4` takes almost the same wall time as `batch=2` (`6.72` vs `5.49 ms` on A18 Pro; `9.52` vs `8.31 ms` on M1), while `batch=5` jumps **~2×** (`13.84 ms` / `19.67 ms`). Padding or tiling Core ML calls into `batch=4` chunks is an immediate ~2× throughput optimization for multi-option Swift inference.
3. **~25× faster than E2B-S1 on iPhone:** A 4-question bundle on iPhone 16 Pro Max takes `61.49 ms p50 / 72.88 ms p95` (`CPU_AND_NE`), vs E2B-S1's `1,566 / 1,942 ms` (`~25×` speedup) at only `~63 MiB` incremental resident memory.
4. **World Model v2 (`FutureStatePredictor.mlpackage`)** runs in **`0.05–0.10 ms`** on both iPhone and iPad with `1.000000` cosine parity and `0.000339` max `expected_err` diff against the PyTorch reference.

---

## 8. Amazon Ergo (`wafer`) `should_speak` Alignment & Escalation Re-Evaluation

> **Selection-bias & dev-look transparency:** `train_nli.py` selects `best_epoch` on the `n=1,816` 5-role validation split (`stage2-heldout-ergo-speak` + 4 synthetic held-out roles), so `Val (epoch-sel, biased)` columns below are optimistic. `character` dev now has `40` cumulative logged reads in `dev-looks.jsonl` (tuning-contaminated). `eval-new-roles-v0` and `eval-new-roles-v1` are never used for epoch selection; sealed `e2b-s1-data/acceptance.jsonl` (R11) remains untouched.

### 8.1 Data Relabelling (`datasets/relabel_should_speak.py`, `datasets/licences.md`)

Because `akashml` removed `Amazon-FMR/Ergo` from HF Router on 2026-12-10, we verified fallback provider **`wafer`** (`mxfp4`, non-competing consumer/on-device use documented in `datasets/licences.md`) and relabelled **only** the `should_speak` key across `stage2-train` and `stage2-heldout` (`K=3`, `temperature=0.7`, `--reasoning-effort low`, 100% valid after a 37-request low-concurrency retry for HTTP 429s):
- **`stage2-train` (`407/407` valid):** `should_speak` `yes` base rate shifted from Qwen3.8-27B's **`10.6%` (`43/407`) → `45.0%` (`183/407`)**, `19.2%` split-vote (`78/407`).
- **`stage2-heldout` (`184/184` valid):** `should_speak` `yes` base rate shifted from **`10.9%` (`20/184`) → `50.0%` (`92/184`)**, `19.6%` split-vote (`36/184`) — matching Kimi `character` dev (`50.3%` yes) and `gom-llm-v1` (`51.2%` yes) within `0.3 pp`.
- **Total cost:** **`$0.85`** (`$0.8472`; cumulative project spend **`$10.72 / $250`**). All other keys in `stage2-train` and `stage2-heldout` were left completely untouched.

### 8.2 3-Seed Results (`h256_ergospeak_summary.json`, INT8 `13.00 MiB` MLX / `12.30 MiB` Core ML)

Tested two 3-seed arms (`0, 1, 2`) on clean MIT `microsoft/xtremedistil-l6-h256-uncased` (`--noul-paired --small-head-init`):
- **`h256_ergospeak_lr1e4`**: Exact PR #12 `h256_noulpaired_lr1e4` hyperparameters (pure 1-variable ablation of Ergo `should_speak` alignment).
- **`h256_ergospeak_stab`**: Stabilized `lr=7e-5`, `label_smooth=0.03`, `emd_weight=0.30`, `score_weight=1.5` targeting `Score MAE` variance.

| Arm | Val (biased) Select NLL / Macro Acc | Dev Choice (`n=720`) | Dev Pooled Noul Acc / Brier (`n=442`) | Dev `should_speak` Acc / Brier / AUROC / Pred-Yes (`n=191`, Plan §8.2) | Dev Score MAE argmax / med (`n=266`) | Dev ECE / NLL | `v0` Choice / NLL | `v1` Choice / Noul / NLL | Tier 15%→`E2B-S1` Ch / Noul / MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `h256_noulpaired_lr1e4` (PR #12, Qwen speak) | `0.679` / `0.844` | **`0.773 ± 0.016`** | `0.779 ± 0.002` / `0.164` | `0.499` / `0.370` / `0.597` / `0.04` | `0.653` / `0.610` | `0.144` / `0.951` | `0.453` / `1.920` | **`0.652`** / `0.721` / **`0.892`** | **`0.800`** / `0.779` / `0.585` |
| **`h256_ergospeak_lr1e4`** (3-seed mean) | **`0.688`** / **`0.855`** | `0.748 ± 0.006` | **`0.861 ± 0.037`** / **`0.089`** | **`0.688`** / **`0.195`** / **`0.745`** / `0.42` | `0.664` / `0.644` | **`0.066`** / `0.912` | `0.466` / `2.121` | `0.627` / **`0.732`** / `0.957` | `0.782` / **`0.860`** / `0.612` |
| `h256_ergospeak_stab` (3-seed mean) | `0.726` / `0.780` | `0.751 ± 0.009` | `0.806 ± 0.020` / `0.113` | `0.565` / `0.249` / `0.604` / `0.51` | **`0.638`** / **`0.583`** | `0.093` / **`0.904`** | **`0.517`** / **`1.563`** | `0.602` / `0.707` / `0.880` | `0.789` / `0.806` / **`0.573`** |
| **Best held-out seed: `h256_ergospeak_lr1e4-s0`** | **`0.6722`** / **`0.8600`** | `0.744` | **`0.882`** / **`0.080`** | **`0.738`** / **`0.175`** / **`0.830`** / `0.44` | **`0.526`** / **`0.538`** | **`0.060`** / **`0.861`** | **`0.551`** / `2.070` | **`0.731`** / **`0.761`** / **`0.802`** | `0.788` / **`0.882`** / **`0.504`** |
| *Reference: `SimAttn` (`23.16 MiB`, s1)* | `0.717` / `0.829` | `0.792` | `0.796` / `0.161` | `0.539` / `0.361` / `0.691` / `0.13` | `0.586` / `0.586` | — | `0.410` / `2.502` | `0.672` / `0.750` / `1.045` | `0.806` / — / `0.538` |
| *Reference: `E2B-S1` (local 2.3B)* | — | `0.835` | `0.799` / `0.144` | `0.545` / `0.325` / `0.783` / `0.11` | `0.459` / `0.459` | — | — | — | — |

- **Strictly held-out arm & seed selection:** `h256_ergospeak_lr1e4` beats `h256_ergospeak_stab` on 5-role held-out validation select NLL (`0.688 ± 0.011` vs `0.726 ± 0.015`) and macro accuracy (`0.855` vs `0.780`), with **`h256_ergospeak_lr1e4-s0`** lowest at `0.6722` (`best_epoch=2`; `s2` also reaches `0.891` dev Noul / `0.759` `should_speak` / `0.827` AUROC, while `s1` still exhibits seed variance at `0.808` Noul / `0.565` `should_speak`).
- **Paired bootstrap 95% CIs (`paired_cis_ergospeak.json`, `2,000` situation resamples):**
  - `h256_ergospeak_lr1e4-s0` vs `h256_noulpaired_lr1e4-s0`: Noul acc **`+0.102 [+0.066, +0.138]`**, Noul Brier **`-0.075 [-0.097, -0.053]`**, Score MAE median `-0.011 [-0.086, +0.064]`, Choice **`-0.035 [-0.059, -0.011]`**.
  - `h256_ergospeak_lr1e4-s0` vs Label Prior: Noul acc **`+0.104 [+0.066, +0.145]`** (first System One model to beat Label Prior on Noul by `> +5 pp` with CI clear of zero), Noul Brier **`-0.098 [-0.125, -0.072]`**, Score MAE median `-0.049 [-0.124, +0.026]`, Choice `-0.026 [-0.057, +0.006]`.
  - `h256_ergospeak_lr1e4-s0` vs `SimAttn`: Noul acc **`+0.086 [+0.048, +0.127]`**, Noul Brier **`-0.081 [-0.107, -0.054]`**, Score MAE median `-0.049 [-0.124, +0.026]`, Choice `-0.047 [-0.076, -0.020]`.
  - `h256_ergospeak_lr1e4-s0` vs `E2B-S1` (2.3B): Noul acc **`+0.084 [+0.045, +0.122]`**, Noul Brier **`-0.064 [-0.088, -0.041]`**, Score MAE median `+0.079 [+0.000, +0.162]`, Choice `-0.090 [-0.118, -0.063]`.
- **Root cause of the `-3.5 pp` `character` dev Choice regression:** Per-key diagnostics show `should_speak` jumped **`+23.6 pp`** (`0.503 → 0.738`, NLL `0.996 → 0.520`), `should_update_goals` held at `0.992`, and `trust_shift` improved (`0.575 → 0.526` argmax MAE), while **`dialogue_intent` dropped `-8.1 pp`** (`0.663 → 0.581`, 13 of the 25 lost Choice items). Because `dialogue_intent` in `stage2-train` was NOT relabelled and still carries Qwen3.8-27B's `deflect` over-prediction bias, selecting `best_epoch=2` instead of `1` overfit `dialogue_intent` to Qwen's `deflect` skew.

### 8.3 Updated Core ML Export Parity & Local System Two Escalation (`coreml_s1_ergospeak_parity.json`, `escalation_h256_ergospeak.json`)

- **Core ML export (`h256-ergospeak-coreml`, `12.30 MiB` INT8, `noul_paired=true`):** Verified all **`1,385 / 1,385`** eligible `stage2-heldout` questions (`missing_reference_rows = 0`) on `CPU_AND_NE`: **`98.48%` top-1 agreement**, `0.0105` median max prob diff, **`7.94 ms p50` / `14.59 ms p95`** (batch=4 `5.91 / 5.94 ms`, `pooled_cos = 0.999614`).
- **System One → System Two escalation (`escalation_h256_ergospeak.json`, `1,931` dev items / `503` Kimi split votes = `26.0%`):**
  - Ambiguity detection (`combo_head_plus_uncert`): `AUROC = 0.5932`, `AUPRC = 0.3081`, `@95%` recall escalation rate `84.3%` (`3.23×` base rate — **still fails `≤ 1.3×` cap**). Selective accuracy on unanimous items climbs from `0.742` (100% coverage) to **`0.874`** (50% coverage, up from `SimAttn`'s `0.821`).
  - Live local `e2b_s2` (`gemma-4-E2B-it-Q4_K_M`, `139 ms` TTFT p50, `197 ms` turn p50, `184/184` episodes): `19.2%` valid JSON (`41/214`), Choice benefit **`+3.73 pp [+0.62, +6.85]`** (`0.652 → 0.689`), All `+0.47 pp [-3.27, +4.21]`.
  - Live local `qwen4_35b_a3b` (`Qwen4-35B-A3B-Q4_K_M`, `17/35` episodes within 300 s cap, `95.2%` valid JSON): escalated All **`+28.57 pp [+9.52, +47.62]`** (`0.524 → 0.810`), Choice **`+23.08 pp [+0.00, +46.15]`** (`0.615 → 0.846`).
  - Tiered `15% → E2B-S1 probes` (`100%` valid): escalated All **`+15.89 pp [+8.41, +23.36]`** (`0.598 → 0.757`), Choice **`+19.25 pp [+11.18, +27.33]`** (`0.652 → 0.845`), full-dev tiered **`0.788` Choice / `0.882` Noul / `0.504` Score MAE**.

---

## 9. Week Three — Ergo Choice Alignment (`h256_ergo_da`) & ANE Batch-4 Tiling

> **Selection-bias, arm-choice, & dev-look transparency:**
> 1. `train_nli.py` selects `best_epoch` on each arm's 5-role validation split, and validation label sets/sizes differ across arms (`h256_ergospeak`: `n=1,816`; `h256_ergo_da`: `n=1,855` after rescuing 39 held-out `dialogue_intent` items; `h256_ergo_dac`: `n=1,855` with relabelled `commit_flag`). Accordingly, `Val (biased)` select NLLs are **not directly comparable across arms** (e.g. PR #14's `h256_ergospeak-s0` had `0.6722` on its split vs `0.6889` for `h256_ergo_da-s0`), and **preferring `h256_ergo_da` over `h256_ergo_dac` used `character` dev results** (within `h256_ergo_da`, seed 0 had the lowest held-out select NLL `0.6889`).
> 2. `character` dev now has **`59` logged entries in `dev-looks.jsonl`** (including automatic entries from `dev_paired.py` and re-running `run_h256_ergospeak.py` aggregation on the 6 PR #15 runs, plus retroactive logs for the 6 PR #14 runs, the direct Core ML dev score, the `escalate_eval.py` dev runs for PR #14 and PR #15, and the `character.key.jsonl` class-marginal audit used to identify which Qwen3.8-27B keys to relabel — an explicit form of dev-marginal peeking). `eval-new-roles-v0` and `eval-new-roles-v1` were never used for epoch selection; sealed `e2b-s1-data/acceptance.jsonl` (R11) remains untouched.
> 3. All multi-seed `±` values in Section 9 use **sample standard deviation (`ddof=1`, `n=3`)** matching `h256_ergo_choice_summary.json` (`std_ddof: 1`). For the PR #14 reference row below, Choice std is recomputed with `ddof=1` from its 3 seeds `[0.7444, 0.7556, 0.7431]` (`0.748 ± 0.007`; `h256_ergospeak_summary.json` originally recorded population std `0.006`).

### 9.1 Multi-Key Ergo (`wafer`) Choice Relabelling (`datasets/relabel_should_speak.py`, `ergo_choice3_merge_stats.json`)

Generalised `datasets/relabel_should_speak.py` for multi-key single-question extraction (emitting unique composite `rid::key` IDs + `origin_request_id` so `evaluation/decision_eval/run.py --resume` never collides, alongside fixing `run.py --resume` to key on `(request_id, key)`). Relabelled `1,589` single-question items (`dialogue_intent`, `ambient_topic`, `commit_flag`) across `stage2-train` + `stage2-heldout` via ToS-verified HF Router `--provider wafer` (`K=3`, `$4.00`; **`1,487 / 1,589` (`93.6%`)** full `3/3` valid + `90` `2/3` partial = **`1,577 / 1,589` (`99.2%`)** merged at `--min-samples 2`, `12` `<2` fallback; cumulative spend **`$14.72 / $250`**). All counts, matched-population before/after distributions, tie counts, and target SHA-256 digests are committed in `ergo_choice3_merge_stats.json`:
- **`dialogue_intent`** (`584/622` full `3/3` valid + `35` `2/3` partial = `619/622` `≥2/3` across train+heldout): on `stage2-train` matched previously-eligible items (`n=320`, plus **`101` rescued** previously-ineligible items, `2` missing, `33.5%` split, `8` ties), `deflect` dropped **`30.6% → 10.9%`** (`8.3%` across all `421` replaced; Kimi dev `6.2%`) and `warn` rose **`5.3% → 15.6%`** (`19.2%` all `421`; Kimi dev `14.4%`). On `stage2-heldout` (`matched=159`, **`39` rescued**, `1` missing), matched `deflect` dropped `22.0% → 12.6%`.
- **`ambient_topic`** (`386/410` full `3/3` + `22` `2/3` = `408/410` `≥2/3`): on `stage2-train` matched (`n=277`, `2` missing, `43.7%` split, `7` ties), `none` dropped **`86.6% → 52.7%`** (Kimi dev `63.5%`), `gossip` rose **`4.7% → 13.7%`** (Kimi dev `16.7%`), and `chore` rose `7.6% → 31.0%`.
- **`commit_flag`** (`517/557` full `3/3` + `33` `2/3` = `550/557` `≥2/3`): on `stage2-train` matched (`n=362`, `6` missing, `19.1%` split, `10` ties), `none` dropped **`76.0% → 51.7%`** (Kimi dev `43.3%`).

### 9.2 3-Seed Results (`h256_ergo_choice_summary.json`, `paired_cis_ergo_da.json`)

Tested two clean 3-seed arms (`0, 1, 2`, exact PR #12 `lr=1e-4` hyperparameters) on clean MIT `XtremeDistil-L6-H256` (`12.77M`, `13.00 MiB` MLX INT8 / `13.70 MiB` full MLX pack / `12.30 MiB` Core ML `.mlpackage` alone):
- **`h256_ergo_da`**: Ergo `should_speak + dialogue_intent + ambient_topic`.
- **`h256_ergo_dac`**: Ergo `should_speak + dialogue_intent + ambient_topic + commit_flag`.

| Arm | Val (arm-specific, biased) Select NLL / Macro Acc | Dev Choice (`n=720`) | Dev Pooled Noul Acc / Brier (`n=442`) | Dev `should_speak` Acc / AUROC (`n=191`) | Dev Score MAE argmax / med (`n=266`) | Dev ECE / NLL | `v0` Choice / `v1` Choice & Noul | Escalation `combo` AUROC / AUPRC | Tier 15%→`E2B-S1` Ch / Noul* / MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `h256_ergospeak_lr1e4` (PR #14, 3-seed) | `0.688` / `0.855` *(n=1,816)* | `0.748 ± 0.007` | **`0.861`** / **`0.089`** | **`0.688`** / **`0.745`** | `0.664` / `0.644` | **`0.066`** / `0.912` | `0.466` / `0.627` & `0.732` | `0.602` / `0.331` | `0.782` / `0.860` / `0.612` |
| `h256_ergo_da` (3-seed mean ± sample std) | `0.729` / `0.832` *(n=1,855)* | **`0.789 ± 0.006`** | `0.843 ± 0.023` / `0.100` | `0.647` / `0.693` | `0.648 ± 0.135` / `0.600 ± 0.081` | `0.108` / `0.868` | `0.491` / **`0.692`** & **`0.761`** | **`0.642`** / **`0.368`** | **`0.804`** / `0.843` / `0.624` |
| `h256_ergo_dac` (3-seed mean ± sample std) | `0.748` / `0.837` *(n=1,855)* | `0.776 ± 0.007` | `0.835 ± 0.039` / `0.100` | `0.628` / `0.680` | **`0.629 ± 0.048`** / **`0.593 ± 0.008`** | `0.123` / **`0.831`** | **`0.500`** / `0.647` & `0.732` | `0.632` / `0.355` | `0.794` / `0.835` / **`0.590`** |
| `h256_ergo_da-s0` (MLX INT8, lowest val NLL in `da`) | `0.6889` / `0.8472` | `0.793` | `0.857` / `0.091` | `0.681` / `0.773` | `0.496` / `0.511` | `0.081` / `0.811` *(dac-s0: `0.801`)* | `0.474` / `0.701` & `0.750` | `0.653` / `0.382` (`head`: `0.665 / 0.391`) | `0.806` / `0.857` / `0.500` |
| **`h256_ergo_da-s0` (Core ML `CPU_AND_NE` `tile=4`, deployed)** | — | `0.790` | **`0.864`** / **`0.090`** | **`0.696`** / `0.771` | **`0.481`** / **`0.504`** | `0.077` / `0.813` | — | — | — |
| *Reference: `SimAttn` (`23.16 MiB` pack, s1)* | `0.717` / `0.829` *(n=1,816 Qwen)* | `0.792` | `0.796` / `0.161` | `0.539` / `0.691` | `0.586` / `0.586` | — | `0.410` / `0.672` & `0.750` | `0.626` / `0.355` | `0.806` / — / `0.538` |
| *Reference: `E2B-S1` (local 2.3B)* | — | `0.835` | `0.799` / `0.144` | `0.545` / `0.783` | `0.459` / `0.459` | — | — | — | — |

*\*Tiered Noul equals standalone System One Noul on `h256_ergo_da` and `h256_ergo_dac` because `escalate_eval.py` escalated zero unanimous Noul items in those runs (`noul_acc: null`); on PR #14's `h256_ergospeak_lr1e4-s2`, tiered Noul was `0.8891` vs `0.8914` standalone (3-seed mean `0.860` vs `0.861`).*

- **Gains vs PR #14 (`paired_cis_ergo_da.json`):** `h256_ergo_da` recovers `character` dev Choice significantly on **3/3 seeds** vs `h256_ergospeak_lr1e4`: **`+0.049 [+0.020, +0.078]`** (s0: `0.744 → 0.793`), **`+0.036 [+0.012, +0.063]`** (s1), **`+0.039 [+0.009, +0.069]`** (s2). On s0, `dialogue_intent` jumped `+18.1 pp` (`0.581 → 0.763`), `next_action` hit `0.923`, `ambient_topic` rose `0.688 → 0.708`, and `trust_shift` argmax MAE dropped `0.526 → 0.496` (seed 0 only; s1/s2 argmax MAE remain high at `0.692` and `0.756`).
- **Honest regressions & null results (from `paired_cis_ergo_da.json` & `h256_ergo_choice_summary.json`):**
  - **Noul regressions vs PR #14:** headline seed 0 Noul dropped **`-0.025 [-0.050, +0.000]`** (`0.882 → 0.857`, borderline / CI touching zero), and seed 2 dropped **`-0.075 [-0.113, -0.038]`** (`0.891 → 0.817`, **failing** the `≥ 0.828` gate); Noul clearance holds on **2/3 seeds** (s0 `0.857`, s1 `0.855`).
  - **Noul Brier & calibration regressions vs PR #14:** Noul Brier worsened significantly on s0 (`+0.011 [+0.003, +0.018]`) and s2 (`+0.036 [+0.024, +0.046]`); 3-seed mean ECE rose (`0.066 → 0.108`) and `should_speak` AUROC fell (`0.745 → 0.693`).
  - **Non-significant Choice vs PR #12 & Label Prior:** `h256_ergo_da-s0` vs pre-Ergo PR #12 (`h256_noulpaired_lr1e4-s0`) Choice is **`+0.014 [-0.014, +0.042]`** (not significant — recovery returns Choice to pre-Ergo levels while keeping `+7.7 pp [+4.1, +11.3]` Noul and `-0.064 [-0.086, -0.042]` Noul Brier); vs Label Prior, Choice is **`+0.022 [-0.007, +0.052]`** (not significant).
  - **Vs `SimAttn` (`23.16 MiB` pack vs `13.70 MiB` MLX pack, `41%` smaller):** On **3-seed mean**, `h256_ergo_da` trails `SimAttn` on Choice (`0.789` vs `0.792`) and Score MAE (`0.648` argmax / `0.600` median vs `0.586`). On **seed 0 point estimates**, `h256_ergo_da-s0` significantly beats `SimAttn` on Noul (`+0.061 [+0.025, +0.100]`) and Noul Brier (`-0.070 [-0.095, -0.045]`), while Choice (`+0.001 [-0.027, +0.031]`) and Score MAE median (`-0.075 [-0.150, +0.004]`) CIs both cross zero. *(Note: `SimAttn`'s `character` dev median Score MAE `0.5865` equals the constant Label Prior's `0.5865` with identical paired CIs in `paired_cis_ergo_da.json`, so the `vs SimAttn` median Score MAE comparison is effectively against a constant predictor.)*
  - **Vs 2.3B `E2B-S1`:** s0 beats `E2B-S1` on Noul (`+0.059 [+0.023, +0.095]`) and Noul Brier (`-0.054 [-0.076, -0.030]`), Score MAE median CI crosses zero (`+0.053 [-0.026, +0.139]`), and Choice still trails significantly (`-0.042 [-0.071, -0.012]`, `0.793` vs `0.835`).
- **Deployed Core ML tiled parity & direct dev metrics (`coreml_s1_ergo_da_parity.json`):**
  - Exported `h256-ergo-da-coreml` (`12.30 MiB` `.mlpackage`, `pooled_cos = 0.999914`; single-file `weights_sha256` & `model_mlmodel_sha256` recorded in JSON). Evaluated under deployed `CPU_AND_NE` `tile_batch=4` (`pad_batch3_to_4=true`):
    - `stage2-heldout`: `1,383 / 1,424` top-1 agree (**`97.12%`**, **`41` top-1 flips**), `0.0127` median prob diff, `6.23 / 11.52 ms`.
    - `character` dev: `1,881 / 1,931` top-1 agree (**`97.41%`**, **`50` top-1 flips**), `0.0135` median prob diff, `8.76 / 11.53 ms` (predictions saved to local gitignored `runs/h256_ergo_da_s0_coreml_tile4_dev.pred.jsonl` with `out_preds_sha256` recorded in JSON). Scored directly via `score.py`, deployed Core ML tiled INT8 achieves **`0.7903` Choice / `0.8643` Noul (`0.0896` Brier, `should_speak` `0.6963` acc / `0.7712` AUROC) / `0.4812` argmax & `0.5038` median Score MAE / `0.0768` ECE / `0.8131` NLL**. Paired bootstrap vs MLX INT8 (`character_dev_paired_vs_mlx_int8`, `2,000` situation resamples) shows **no statistically significant difference on any metric**: Choice `-0.003 [-0.010, +0.004]`, Noul `+0.007 [-0.007, +0.020]`, Noul Brier `-0.001 [-0.003, +0.001]`, Score MAE median `-0.008 [-0.030, +0.015]`.
- **Escalation re-eval (`escalation_h256_ergo_da.json`):**
  - `escalate_head` ambiguity detection improved `+7.1 pp` AUROC (`0.593 → 0.665`) and `+9.0 pp` AUPRC (`0.301 → 0.391`), outperforming `1 - max_p` (`0.643`), though `@95%` recall remains `3.17×` base rate (**still fails `≤ 1.3×` cap**). Selective Choice accuracy reaches `0.829` at `85%` coverage (`0.852` at `50%`).
  - Live `e2b_s2` (`36.0%` valid JSON, `n=214`) showed a non-significant negative delta on overall escalated accuracy (`0.668 → 0.622`, `[-0.098, +0.005]`; Choice `0.693 → 0.683`, `[-0.064, +0.042]`) and **significantly worsened Score MAE** both on escalated items (`+0.56 [+0.28, +0.84]`, `n=25`, `0.60 → 1.16`) and on the full tiered dev set (`+0.053 [+0.023, +0.087]`, `0.496 → 0.549`). Live `qwen4_35b_a3b` (`95.5%` valid, `n=22` from the first 35 situations reached before the 300 s timeout — non-random prefix sample) gained `+22.7 pp [+4.6, +40.9]` (`0.682 → 0.909`). Tiered `15% → E2B-S1` showed a **non-significant** Choice delta (`+0.0125 [-0.010, +0.033]`, `0.793 → 0.806`) and non-significant Score MAE delta (`+0.004 [-0.019, +0.026]`, `0.496 → 0.500`).

### 9.3 ANE Batch-4 Tiling in Swift & Python Core ML (`coreml_ane_tile_ablation_mac.json`, `iphone16promax_ane_tile_bench.json`, `ipadpro_m1_ane_tile_bench.json`)

Implemented `CoreMLSystemOneEngine.decideBatch(premise:questions:)` (with an optional per-question `premise: String?` pass-through hook — Swift does not yet port `build_premise_ids` / `extract_focus_lines` / `format_numeric_cues` from `train_nli.py` — throwing validation instead of `precondition`, cached premise/question tokenization, bounds-checked typed `MLMultiArray` buffer reads with `#if arch(arm64)` Float16 guard, pure `tilePlan(...)` + pack-free mock unit tests run locally via `swift test --package-path apple` [note: `.github/workflows/ci.yml` currently runs Python/MLX jobs on `ubuntu-latest`/`macos-15` and does not yet include a macOS 26 / Swift 6.3 job], and `.mlmodelc` freshness checks) in `apple/Sources/ArkavoCognitionCore/CoreMLSystemOneEngine.swift`. Under `.cpuAndNeuralEngine`, defaults to `aneTileSize = 4` with `padBatch3To4 = true` (`padPartialTiles = false`), while explicit untiled configs (e.g. `aneTileSize = 12`) and `.all` default `padBatch3To4 = false` so `tile=12` remains a true unpadded legacy §6 baseline. Added `--tile-batch` (default `12`, unpadded) and `--sweep-tiles` to `system-one/runtime_nli_coreml.py`.

Each row below reports **one exact configuration** (never spliced across padded/unpadded runs; thermal `nominal → nominal`). **Provenance note:** Mac M4 Max rows were re-run after the backend refactor on `h256-ergo-da-coreml`; iPhone and iPad rows were measured via an external local Xcode harness (`ios-ane-tile-bench/v1`, not committed in this repo) on PR #15's initial `CoreMLSystemOneEngine` (prior to the backend refactor) using `h256-ergospeak-coreml` (identical `12.30 MiB` `XtremeDistil-L6-H256` INT8 Core ML architecture/shapes, different weights — so the `199/200` and `198/200` Choice parity counts are on `h256-ergospeak-coreml`, with post-run single-file SHA-256 digests recorded in each JSON):

| Hardware, Pack, & Exact Config (`19.62` avg pairs / 4-Q bundle on iOS/iPadOS; `3.94` q/dec on Mac) | 4-Q Bundle p50 / p95 (vs `tile=12`) | 1-Q p50 / p95 | Choice Parity vs `tile=12` |
| --- | ---: | ---: | ---: |
| Mac M4 Max (`h256-ergo-da-coreml`, `CPU_AND_NE`, `tile=12` unpadded legacy) | `44.41 / 53.46 ms` *(baseline)* | — | *(ref)* |
| **Mac M4 Max (`h256-ergo-da-coreml`, `CPU_AND_NE`, `tile=4` default w/ `3→4` pad)** | **`31.86 / 39.07 ms`** (**`-28.3%` p50**) | — | — |
| Mac M4 Max (`h256-ergo-da-coreml`, `CPU_AND_NE`, `tile=4` `pad_tiles=true`) | `31.73 / 38.80 ms` (`-28.6%` p50) | — | — |
| iPhone 16 Pro Max `A18 Pro` (`h256-ergospeak-coreml`, `CPU_AND_NE`, `tile=12`) | `64.68 / 70.09 ms` *(baseline)* | `15.51 / 18.81 ms` | *(ref)* |
| **iPhone 16 Pro Max `A18 Pro` (`h256-ergospeak-coreml`, `CPU_AND_NE`, `tile=4` default)** | **`38.60 / 43.00 ms`** (**`-40.3%` p50**, `~41×` vs E2B-S1) | **`11.24 / 13.99 ms`** (**`-25.6%` p95**) | `199/200` (`99.5%`) |
| iPhone 16 Pro Max `A18 Pro` (`h256-ergospeak-coreml`, `CPU_AND_NE`, `tile=4` `padPartialTiles=true`) | `37.48 / 44.59 ms` (`-42.1%` p50) | `14.25 / 14.73 ms` | `199/200` (`99.5%`) |
| iPhone 16 Pro Max `A18 Pro` (`h256-ergospeak-coreml`, `ALL`, `tile=12` / `tile=4 pad`) | `70.89 / 80.41 ms` / `68.71 / 83.68 ms` | `19.57 / 24.23 ms` / `28.22 / 31.02 ms` | `200/200` / `199/200` |
| iPad Pro 12.9" `M1` (`h256-ergospeak-coreml`, `CPU_AND_NE`, `tile=12`) | `90.04 / 99.45 ms` *(baseline)* | `21.45 / 26.21 ms` | *(ref)* |
| **iPad Pro 12.9" `M1` (`h256-ergospeak-coreml`, `CPU_AND_NE`, `tile=4` default)** | **`52.82 / 58.26 ms`** (**`-41.3%` p50**) | **`15.61 / 19.63 ms`** *(narrow `0.37 ms` margin under `20 ms`, `p99=19.8 ms`, 1 session)* | `198/200` (`99.0%`) |
| iPad Pro 12.9" `M1` (`h256-ergospeak-coreml`, `CPU_AND_NE`, `tile=4` `padPartialTiles=true`) | `49.97 / 59.16 ms` (`-44.5%` p50) | `19.07 / 19.52 ms` | `198/200` (`99.0%`) |
| iPad Pro 12.9" `M1` (`h256-ergospeak-coreml`, `ALL`, `tile=12` / `tile=4 pad`) | `65.75 / 75.44 ms` / `50.78 / 60.27 ms` *(tied w/ tiled ANE, but uses GPU)* | `18.27 / 21.42 ms` / `19.35 / 19.76 ms` | `200/200` / `198/200` |

*Fixed-batch `CPU_AND_NE` **p50** from this §9.3 tiling bench session (`b=1, 2, 3, 4, 5, 6, 8, 12`, distinct from the §7 session p95 summary): A18 Pro `3.02, 5.49, 8.16, 6.54, 13.60, 15.94, 21.52, 36.32 ms`; M1 `5.61, 8.97, 12.50, 8.61, 19.37, 24.12, 32.34, 52.18 ms`. On both chips `b=4` is strictly faster than `b=3` (and on M1, `b=4` is also slightly faster than `b=2`), motivating `padBatch3To4` on ANE batch-4 tiling.*

---

## 10. Recommendation & Next Steps

- **Do NOT touch sealed `e2b-s1-data/acceptance.jsonl` yet.** `h256_ergo_da` clears Plan §8.2 Noul (`≥ 0.828`) on 2/3 seeds (deployed Core ML s0 `0.864`), matches `SimAttn` on seed-0 Choice (`0.793` vs `0.792`, CI crosses 0) at `41%` smaller pack size, cuts mobile 4-Q ANE latency ~40% (`38.6 / 43.0 ms` on iPhone A18 Pro, `52.8 / 58.3 ms` on iPad M1), and lifts `escalate_head` AUROC to `0.665` — but standalone Choice (`0.793` vs `≥ 0.821`) and Score MAE (`0.496` s0 / `0.648` 3-seed mean vs `≤ 0.436`) still miss Plan §8.2, and escalation `@95%` recall (`3.17×`) remains above `≤ 1.3×`.
- **Remaining highest-leverage steps before an acceptance look:**
  1. **Close the final `+2.8 pp` Choice & Score MAE gap:** Test `trust_shift` Ergo relabelling (~`$1.50`) and evaluate a larger permissive-licence encoder (e.g. `microsoft/MiniLM-L12-H384-uncased` [MIT] or `sentence-transformers/all-MiniLM-L6-v2` [Apache-2.0] — verify exact licence & weights card in `datasets/licences.md` first, keeping total size `≤ 50M` / `≤ 25 MB` INT8) with a single frozen validation split across arms.
  2. **Record `markerCount > 0` unexpected-movement physical sessions** on iPhone/iPad to measure live AUROC for `FutureStatePredictor` v2 (PR #13).
  3. **Wire `CoreMLSystemOneEngine.decideBatch` (batch-4 ANE tiling + Swift port of `train_nli.py`'s `Focus:` / numeric-cue premise builder) into `ArkavoAgent` / `GameOfMods`** once PRs #13–#15 land.
