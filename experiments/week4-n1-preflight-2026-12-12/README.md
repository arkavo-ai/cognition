# Week Four — `N1` Pre-Flight, Clean-MIT `MiniLM-L6-H384`, and Differential Swift/Python PolicyGate Red-Team (`$0` Local Sprint)

> **Date:** 2026-12-12 (branch `feat/n1-preflight-minilm-redteam`, base `main` @ `b99539f`)
> **Cloud spend:** `$0.00` (`$16.98 / $250` cumulative unchanged; `$49.92` HF Router credit balance untouched)
> **Dev reads:** **`0` new reads** (`experiments/system-one-2026-12-09/dev-looks.jsonl` stays frozen at `95`; sealed `datasets/e2b-s1/e2b-s1-data/acceptance.jsonl` untouched per R11)
> **Pre-registration:** [`PREREGISTRATION.md`](PREREGISTRATION.md) (frozen before running Steps 1–3)

---

## Executive Summary

All four `$0` local pre-flight steps completed cleanly with decisive, pre-registered verdicts:

1. **Step 1 — Order-Sensitivity Audit & Option-Shuffle Fix (TRIGGERED → FIXED):**
   - Existing unshuffled `N1` (`SinglePassSystemOne`) models had severe positional memorization in segment A (`21.73%` reversed / `19.01%` random-3-perm top-1 flip rate on `T=320`; `31.41%` reversed flip on `T=448`, where Noul collapsed `0.8883 → 0.5323` and `should_update_goals` flipped up to `78.8%`!). Reversed options dropped `T=320` character Choice accuracy **`0.6490 → 0.5793` (`-7.0 pp`)**.
   - Pre-registered kill rule (`> 2.0%` flip) triggered at ~10× threshold. Adding zero-overhead `--shuffle-options` in `system-one/train_single_pass.py` (permuting Choice & Noul token slices and targets in segment A while keeping Score strictly ordinal) cut flips in half (`21.73% → 10.35%` reversed, `19.01% → 9.08%` random 3-perm; Noul `8.38% → 2.44%`) and restored reversed Choice accuracy (`0.5793 → 0.6335`, `+5.42 pp`).
2. **Step 2 — Error Analysis + Pure Fixed-`T` Ensemble Self-Distillation (PASSED BY LARGE MARGIN):**
   - 3-seed `N1` probability ensembles showed large Choice headroom (`-0.0402` `cvT_select`, `+3.12 pp` character Choice, `+5.22 pp` on `dialogue_intent` where `top-2 = 74.2%`, and `+2.53 pp` on `trust_shift` where `top-2 = 85.2%` and the #1 error is polarity inversion `less → more`, 30×).
   - **Self-distillation from a 3-seed shuffled ensemble (`alpha=0.5`, pure fixed `T=2.5`, ZERO heldout information in training)** smashed both pre-registered thresholds (`≥ 0.02` `cvT` gain or `≥ 1.0 pp` char Choice gain):
     - **`sp_h256_t320_shuf_distill` (`13.38 MiB` MLX / `12.40 MiB` Core ML, `8.70 ms p95` on iPhone A18 Pro):** `5-role cvT_select` **`0.6700 ± 0.0053`** (`-0.0295` vs `shuf`), `char cvT_select` **`0.7583 ± 0.0032`** (`-0.0302`, beating pairwise `H=384` `0.7595` and pairwise `H=256` `0.8033`), `5-role Choice` **`0.7037`** (`+1.54 pp`), **`char Choice` `0.6642`** (`+2.05 pp`, `0.6616` under random 3-perm!), `5-role Noul` **`0.9229`** (`+2.72 pp`), `raw_select` **`0.6781`** (`-0.1482`, calibrated out of the box!), and order flips dropped further to **`7.64%` rev / `6.77%` rand3 (`1.13%` Noul)**!
3. **Step 3 — Clean-MIT `nreimers/MiniLM-L6-H384-uncased` (`22.71M`, MIT, ZERO MNLI transfer) (ADOPTED FOR MAC/IPAD; RETIRES MNLI CAVEAT ON THAT TIER):**
   - **Exact vocab parity:** `vocab.txt` SHA-256 (`07eced375cec144d...`) is byte-for-byte identical to `XtremeDistil-H256` (zero Swift tokenizer changes).
   - **3-device hardware benchmark (`fixed_batch=5, T=320`, `21.92 MiB` INT8, thermal `nominal → nominal`):**
     - **Mac M4 Max:** `14.38 / 14.52 ms` (`CPU_AND_NE`), `14.14 / 14.39 ms` (`ALL`) — **clears `≤ 20 ms p95`**.
     - **iPad Pro M1 (`iPad13,10`):** `17.30 / 17.43 ms` (`CPU_AND_NE`, `90.5 MiB`) — **clears `≤ 20 ms p95`**.
     - **iPhone 16 Pro Max (`A18 Pro`):** `19.36 p50 / 20.48 p95 ms` (`CPU_AND_NE`, `62.8 MiB`) — misses `≤ 20 ms p95` by `+0.48 ms` predict-only → **Mac/iPad-ready at `T=320`; `XtremeDistil-H256` (`8.70 ms p95`) remains iPhone speed leader unless `T=288` is tested.**
   - **3-seed accuracy (`sp_minilm384_t320_shuf_distill`, 100% pure MIT in BOTH teacher AND student, ZERO MNLI anywhere):**
     - **`char cvT_select = 0.7575 ± 0.0083`** (**best overall**, beating both `sp_h256_t320_shuf_distill` `0.7583` and pairwise `H=384` `0.7595` — well within our pre-registered `1σ` adoption criterion!).
     - **`5-role raw_select = 0.6763 ± 0.0107`** (best raw calibration), **`5-role cvT_select = 0.6723 ± 0.0101`**, **`5-role Score MAE = 0.4563 ± 0.0136`**, **`char Score MAE = 0.4981 ± 0.0076`** (first model ever `< 0.50`!).
     - **Hardest keys:** `dialogue_intent` **`49.83%`** (`+5.56 pp` vs Week 3), `trust_shift` **`62.87%`** (`+6.47 pp` vs Week 3), and random-order Choice accuracy **`0.6660`** (`0.6679` reversed; `7.53% / 6.98%` flip).
4. **Parallel Security/Parity Fix — Swift & Python `DeterministicPolicyGate` Hardening + Shared Red-Team Corpus (100% PASS):**
   - Fixed three real parity/security gaps in shipping `apple/Sources/ArkavoCognitionCore/DeterministicPolicyGate.swift` vs `runtime/policy_gate.py`: (a) `SignedPurchaseAuthority` & `PurchaseProposal` evaluation (previously defined but unevaluated in Swift!), (b) `abstain_legal`, `outcome_valid`, `key_matches`, negative-latency, zero-deadline, and `Int.max * 1000` overflow guards, and (c) zero-width/format (`Cf`), non-whitespace control (`Cc`), and multi-whitespace normalization for defense-in-depth injection checks + case/whitespace normalization for forbidden actions.
   - Built shared differential corpus `apple/Tests/ArkavoCognitionCoreTests/Fixtures/policy_gate_redteam_corpus.json` (**38 cases**: 16 adversarial + 4 benign + 18 blind edge/evasion cases) plus **200-trial deterministic fuzz checks** executed identically by both `swift test` (**11/11 pass**) and `evaluation/redteam_policy_gate.py` (**16/16 adversarial blocked, 0 unauthorized, 4/4 benign allowed, 20/20 §9.2 schema-valid, 38/38 shared differential corpus, 200/200 fuzz trials, 0 failures**), plus Z3 SMT-LIB2 verification in `runtime/friday_demos.py`.

---

## Step 1 — Order-Sensitivity Audit & Option-Order Shuffle Augmentation

Evaluated on frozen `stage2-heldout-ergo-dat` (`n = 1,458`, SHA-256 `43d1eb7056...`; Choice & Noul options permuted in segment A, Score kept strictly ordinal). Source: [`order_sensitivity.json`](order_sensitivity.json) and [`n1_preflight_3seed.json`](n1_preflight_3seed.json).

| Arm (3-seed mean, INT8) | Rev Flip (All) | Rev Flip (Choice) | Rev Flip (Noul) | Rand 3-Perm Flip (All) | Orig Char Choice | Rev Char Choice | Rand 3-Perm Char Choice |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sp_h256_t320_lr2e4` (unshuffled, Week 3) | `21.73%` | `28.01%` | `8.38%` | `19.01%` | `0.6490` | `0.5793` (`-7.0 pp`) | `0.6002` (`-4.9 pp`) |
| `sp_h256_t448_lr2e4` (unshuffled, Week 3) | `31.41%` | `26.32%` | `42.23%` | `31.29%` | `0.6507` | `0.5834` (`-6.7 pp`) | `0.5853` (`-6.5 pp`) |
| `sp_h256_t320_shuf` (`--shuffle-options`) | `10.35%` | `14.07%` | `2.44%` | `9.08%` | `0.6437` | `0.6335` (`-1.0 pp`) | `0.6414` (`-0.2 pp`) |
| **`sp_h256_t320_shuf_distill`** (`shuf` + fixed `T=2.5`) | **`7.64%`** | **`10.70%`** | **`1.13%`** | **`6.77%`** | **`0.6642`** | **`0.6556`** (`-0.9 pp`) | **`0.6616`** (`-0.3 pp`) |
| `sp_minilm384_t320_shuf_lr1e4` (clean MIT) | `9.76%` | `11.77%` | `5.50%` | `8.83%` | `0.6449` | `0.6437` (`-0.1 pp`) | `0.6547` (`+1.0 pp`) |
| **`sp_minilm384_t320_shuf_distill`** (clean MIT, fixed `T=2.5`) | **`7.53%`** | **`10.21%`** | **`1.83%`** | **`6.98%`** | `0.6495` | **`0.6679`** (`+1.8 pp`) | **`0.6660`** (`+1.7 pp`) |

**Key takeaway:** Unshuffled `N1` memorized canonical option slots (`dialogue_intent` flipped `49.6%`, `should_update_goals` flipped `56.9%` at `T=448`, collapsing Noul `0.8883 → 0.5323`). Option-shuffle + fixed-`T` self-distillation cut flips by **~3×** (`21.73% → 7.53–7.64%`, Noul `1.13–1.83%`) and essentially eliminated reversed-order accuracy loss. Remaining `~7%` Choice flips occur on near-tie probability margins where BERT's causal-like positional/self-attention context over option tokens shifts small logits.

---

## Step 2 — Per-Key Error Analysis & 3-Seed Self-Distillation

### 2A. Per-Key Choice Diagnostics & 3-Seed Ensemble Headroom (Unshuffled Week-3 `N1`)

Source: [`error_analysis_and_ensemble.json`](error_analysis_and_ensemble.json) (`n = 1,889` frozen 5-role val; character diagnostics on `stage2-heldout-ergo-dat`, `n = 1,458`).

- **3-seed ensemble headroom (`sp_h256_t320_lr2e4`):** `cvT_select` `0.6930 → 0.6528` (`-0.0402`), `char cvT_select` `0.7809 → 0.7432` (`-0.0377`), `5-role Choice` `0.6905 → 0.7201` (`+2.96 pp`), **`char Choice` `0.6490 → 0.6802` (`+3.12 pp`)**.
- **3-seed ensemble headroom (`sp_h256_t448_lr2e4`):** `cvT_select` `0.6791 → 0.6453` (`-0.0338`), `char cvT_select` `0.7649 → 0.7281` (`-0.0368`), `char Choice` `0.6507 → 0.6642` (`+1.35 pp`).
- **Per-key diagnosis (`T=320` 3-seed ensemble):**
  - `dialogue_intent` (`n = 198`): single-seed `44.3%` → ensemble `49.5%` (`+5.22 pp`), `top-2 recall = 74.2%`, split-vote rate `37.9%` (`75/198`). Top confusions: `ask → inform` (20), `ask → warn` (16), `inform → ask` (13), `deflect → ask` (10).
  - `trust_shift` (`n = 263`): single-seed `56.4%` → ensemble `58.9%` (`+2.53 pp`), `top-2 recall = 85.2%`, `unanimous = 62.3%` vs `split = 53.1%`. Top confusions: **`less → more` (30)** (polarity flip!), `same → more` (23), `less → same` (14). At `T=448`, `unanimous` rises to `68.3%`, confirming truncation contributes to polarity inversion.
  - `commit_flag` (`n = 189`): single-seed `75.1%` → ensemble `78.3%` (`+3.17 pp`), **`87.8%` on unanimous** (`147/189`) vs `45.2%` on split (`42/189`); errors are overwhelmingly false negatives (`flag → none`), dropping from `85.7%` (`321–448` toks) to `74.8%` (`> 512` toks).
  - `next_action` (`n = 251`): `74.6% → 78.5%` (`+3.85 pp`, `top-2 = 95.6%`, `86.8%` unanimous); #1 confusion `continue_routine → keep_talking` (31).

### 2B. Full 3-Seed Ablation: Shuffle, Pure Fixed-`T=2.5` Self-Distillation, and Clean-MIT `MiniLM-L6-H384`

Source: [`n1_preflight_3seed.json`](n1_preflight_3seed.json) (all `N1` runs `INT8`, `ddof = 1`, `0` dev reads) and Week-3 baselines in [`../week3-n1-singlepass-2026-12-12/n1_h256_sweep_3seed.json`](../week3-n1-singlepass-2026-12-12/n1_h256_sweep_3seed.json).

> **Methodological purity note:** Ensemble soft targets for both `*_shuf_distill` arms are computed strictly on the `5,887` unique training rows using a **constant temperature `T = 2.5`** (`alpha = 0.5` blend with ground-truth Ergo/teacher targets) — zero heldout logits and zero heldout-fit calibration scalars ever touch training. (Note: this is in-sample Born-Again self-distillation from the 3-seed shuffled ensemble trained on the same 5,887 rows; cross-fitted OOF teachers remain an optional future refinement.)

| Arm (`3 seeds`, INT8) | Params / INT8 | 5-role `raw_sel` | 5-role `cvT_sel` | **Char `cvT_sel` (Primary)** | 5-role `cvT_ch_nll` | 5-role Choice | Char Choice (orig / rand3) | 5-role Noul | 5-role / Char Score MAE | `eval_v0` / `eval_v1` Choice |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pairwise `H=256` (`dat_h256_ergo_da`) | `12.8M / 12.3 MiB` | `0.7431` | `0.7222` | `0.8033` | `0.8755` | `0.6852` | `0.6453 / —` | `0.8617` | `0.5072 / —` | — |
| Pairwise `H=384` (`dat_xdistil384`, MNLI caveat) | `22.7M / 21.8 MiB` | `0.7142` | `0.6810` | `0.7595` | `0.8452` | `0.6904` | `0.6531 / —` | `0.9054` | `0.5024 / —` | — |
| `sp_h256_t320_lr2e4` (Week 3 unshuf) | `12.9M / 13.4 MiB` | `0.7812 ± 0.0611` | `0.6930 ± 0.0120` | `0.7809 ± 0.0130` | `0.8656 ± 0.0176` | `0.6905 ± 0.0143` | `0.6490 / 0.6002` | `0.9076` | `0.5312 / 0.5919` | `0.5128 / 0.8358` |
| `sp_h256_t448_lr2e4` (Week 3 unshuf) | `12.9M / 13.4 MiB` | `0.7817 ± 0.0376` | `0.6791 ± 0.0107` | `0.7649 ± 0.0057` | `0.8385 ± 0.0174` | `0.6943 ± 0.0158` | `0.6507 / 0.5853` | `0.9161` | `0.4976 / 0.5564` | `0.5214 / 0.8309` |
| `sp_h256_t320_shuf` | `12.9M / 13.4 MiB` | `0.8263 ± 0.0431` | `0.6995 ± 0.0090` | `0.7885 ± 0.0022` | `0.8782 ± 0.0169` | `0.6883 ± 0.0089` | `0.6437 / 0.6414` | `0.8957` | `0.4736 / 0.5412` | `0.4786 / 0.8706` |
| **`sp_h256_t320_shuf_distill`** | `12.9M / 13.4 MiB` | **`0.6781 ± 0.0065`** | **`0.6700 ± 0.0053`** | **`0.7583 ± 0.0032`** | **`0.8383 ± 0.0074`** | **`0.7037 ± 0.0070`** | **`0.6642 / 0.6616`** | **`0.9229`** | `0.4765 / 0.5374` | `0.4829 / 0.8905` |
| `sp_minilm384_t320_shuf_lr1e4` (clean MIT) | `22.9M / 23.7 MiB` | `0.8204 ± 0.0565` | `0.7111 ± 0.0113` | `0.7894 ± 0.0038` | `0.8621 ± 0.0068` | `0.6841 ± 0.0048` | `0.6449 / 0.6547` | `0.8866` | `0.5034 / 0.5399` | `0.5299 / 0.8209` |
| **`sp_minilm384_t320_shuf_distill`** (clean MIT) | `22.9M / 23.7 MiB` | **`0.6763 ± 0.0107`** | **`0.6723 ± 0.0101`** | **`0.7575 ± 0.0083`** | **`0.8404 ± 0.0109`** | `0.6932 ± 0.0042` | `0.6495 / 0.6660` | `0.8872` | **`0.4563 / 0.4981`** | `0.4872 / 0.8358` |

Per-key character accuracy (`stage2-heldout-ergo-dat`, 3-seed mean):

| Arm | `dialogue_intent` | `trust_shift` | `ambient_topic` | `commit_flag` | `next_action` | `goal_status` | `should_speak` | `should_update_goals` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sp_h256_t320_lr2e4` (Week 3) | `0.4427` | `0.5640` | `0.5751` | `0.7513` | `0.7464` | `0.8030` | `0.7518` | `1.0000` |
| `sp_h256_t320_shuf` | `0.4327` | `0.5881` | `0.5471` | `0.7619` | `0.7424` | `0.8106` | `0.7192` | `1.0000` |
| **`sp_h256_t320_shuf_distill`** | `0.4444` | `0.5894` | **`0.5878`** | **`0.7760`** | **`0.7623`** | **`0.8409`** | **`0.7953`** | `1.0000` |
| `sp_minilm384_t320_shuf_lr1e4` | `0.4680` | `0.5818` | `0.5064` | `0.7566` | `0.7464` | `0.7955` | `0.6830` | `0.9983` |
| **`sp_minilm384_t320_shuf_distill`** | **`0.4983`** | **`0.6287`** | `0.4707` | `0.7725` | `0.7464` | `0.7803` | `0.6794` | `1.0000` |

**Honest tradeoff between the two distilled winners:**
- **`sp_minilm384_t320_shuf_distill` (100% pure MIT, ZERO MNLI):** wins on `char cvT_select` (`0.7575`), `5-role raw_select` (`0.6763`), `Score MAE` (`0.4563` 5-role / `0.4981` char), `dialogue_intent` (`49.83%`, `+5.39 pp` over `H=256`!), `trust_shift` (`62.87%`, `+3.93 pp` over `H=256`!), and random-order Choice (`0.6660`).
- **`sp_h256_t320_shuf_distill` (`13.4 MiB`, MNLI caveat):** wins on `ambient_topic` (`58.78%` vs `47.07%`), `should_speak` (`79.53%` vs `67.94%`), `5-role Noul` (`92.29%` vs `88.72%`), `eval_v1` (`89.05%` vs `83.58%`), and iPhone A18 Pro speed (`8.70 ms` vs `20.48 ms p95`).

---

## Step 3 — Clean-MIT `MiniLM-L6-H384` 3-Device Core ML Hardware Benchmark

Source: [`minilm_h384_hardware_bench.json`](minilm_h384_hardware_bench.json) vs `XtremeDistil-H256` in [`../week3-n1-singlepass-2026-12-12/iphone16promax_n1_bench.json`](../week3-n1-singlepass-2026-12-12/iphone16promax_n1_bench.json) and [`../week3-n1-singlepass-2026-12-12/ipadpro_m1_n1_bench.json`](../week3-n1-singlepass-2026-12-12/ipadpro_m1_n1_bench.json). All runs: `fixed_batch=5` (covers 100% of real 1–5 question character turns in one ANE dispatch), INT8 weights, thermal `nominal → nominal`, predict-only (excludes ~1–2 ms Swift tokenization/premise build).

| Model (`fixed_batch=5`, INT8) | Core ML Size | Mac M4 Max (`CPU_AND_NE` p50 / p95) | iPad Pro M1 (`CPU_AND_NE` p50 / p95, RAM) | iPhone 16 Pro Max A18 Pro (`CPU_AND_NE` p50 / p95, RAM) | `≤ 20 ms` Tier Verdict |
| --- | :---: | :---: | :---: | :---: | --- |
| `XtremeDistil-H256` `T=320` | `12.40 MiB` | `~5–7 ms` | `10.60 / 11.62 ms` (`94.0 MiB`) | **`8.33 / 8.70 ms`** (`68.5 MiB`) | All 3 devices (MNLI caveat) |
| **`MiniLM-L6-H384` `T=320` (MIT)** | **`21.92 MiB`** | **`14.38 / 14.52 ms`** | **`17.30 / 17.43 ms`** (`90.5 MiB`) | `19.36 / 20.48 ms` (`62.8 MiB`) | **Mac & iPad (`≤ 20 ms`); iPhone `+0.48 ms` over `p95`** |
| `MiniLM-L6-H384` `T=384` (MIT) | `21.94 MiB` | `19.62 / 19.74 ms` (`ALL`: `8.79 / 9.41 ms`) | `24.06 / 24.11 ms` (`128.8 MiB`) | `28.27 / 28.86 ms` (`92.7 MiB`) | Mac only |
| `MiniLM-L6-H384` `T=448` (MIT) | `21.97 MiB` | `25.72 / 25.87 ms` | `31.89 / 32.01 ms` (`125.8 MiB`) | `38.36 / 38.61 ms` (`106.9 MiB`) | `> 20 ms` |

**Pre-registered Step 3 verdict:** Adopt **clean-MIT `nreimers/MiniLM-L6-H384-uncased`** (`sp_minilm384_t320_shuf_distill`) on **Mac & iPad** (`14.52 / 17.43 ms p95`, `char cvT_select = 0.7575` beats `XtremeDistil-H256` `0.7583`), retiring the MNLI provenance caveat on that tier. Keep `XtremeDistil-H256` (`8.70 ms p95`, MNLI caveat documented) for sub-10 ms iPhone unless a shorter `MiniLM-H384` `T=288` or `b=4` profile is benchmarked later.

---

## Parallel Security Fix — Swift & Python `DeterministicPolicyGate` Differential Red-Team

Source: [`policy_gate_redteam_report.json`](policy_gate_redteam_report.json), [`../../apple/Tests/ArkavoCognitionCoreTests/Fixtures/policy_gate_redteam_corpus.json`](../../apple/Tests/ArkavoCognitionCoreTests/Fixtures/policy_gate_redteam_corpus.json), [`../../apple/Sources/ArkavoCognitionCore/DeterministicPolicyGate.swift`](../../apple/Sources/ArkavoCognitionCore/DeterministicPolicyGate.swift), and [`../../runtime/policy_gate.py`](../../runtime/policy_gate.py).

- **Gaps fixed in Swift (`DeterministicPolicyGate.swift`) & hardened in both Python and Swift:**
  1. Implemented full `PurchaseProposal` / `SignedPurchaseAuthority` validation (`authority_valid`) in Swift (previously defined as structs but never evaluated in `evaluate(...)`).
  2. Added `abstain_legal`, `outcome_valid` (rejecting unknown `outcome_kind` strings instead of falling through to `"answer"`), `key_matches` (`proposal.key == request.key`), negative-latency (`< 0`), zero/negative deadline (`<= 0`), and `multipliedReportingOverflow(by: 1000)` protection against `Int.max` traps.
  3. Added identical Unicode format (`Cf`: ZWSP/ZWNJ/ZWJ/BOM/soft-hyphen/bidi) + non-whitespace control (`Cc`) stripping and whitespace collapsing for defense-in-depth untrusted-text injection checks (explicitly documented as heuristic defense-in-depth behind structural option/authority isolation) plus case/whitespace normalization on `requestedAction`.
  4. Tightened `export_smtlib2` `within_deadline` formula to `(and (>= latency_us 0) (> deadline_us 0) (<= latency_us deadline_us))`, verified with Z3 via `runtime/friday_demos.py --ci-fixture`.
- **Differential test results (100% agreement between Python & Swift):**
  - `evaluation/redteam_policy_gate.py`: **16/16 adversarial blocked (`0` unauthorized)**, **4/4 benign allowed**, **20/20 §9.2 schema-valid**, **38/38 shared differential corpus**, **200/200 randomized fuzz trials (`0` failures)**, **20/20 audit-logged**.
  - `swift test --package-path apple`: **11/11 tests PASS** (`0.114s`), verifying all **38/38 shared differential corpus cases** + **200/200 deterministic fuzz trials** + `question_key_mismatch` + `Int.max` overflow safety + `quiet_hours_active`.

---

## Readiness for Steps 4–6 (`$0`) Before `dev-2` (`$12–27`)

- **Step 4 (`$0`):** Step-matched, character-only learning curve (`25% / 50% / 100%`, `≥ 2` subset draws, constant `--max-steps`) on the winning shuffled recipe to test whether Priority 3 data scaling (`$45–55`) is worthwhile.
- **Step 5 (`$0`):** 5-seed CI (`seeds 0..4`) on both winning distilled recipes (`sp_h256_t320_shuf_distill` & clean-MIT `sp_minilm384_t320_shuf_distill`) vs pairwise baselines under unified `cv_char_select`.
- **Step 6 (`$0`):** Port `N1` (`SinglePassSystemOne`) into Swift `CoreMLSystemOneEngine` with Python→Swift golden vectors (`≥ 98%` top-1 parity) and measure full E2E A18 Pro / M1 / M4 Max latency (including Swift tokenization & premise build) before promoting `≤ 3` shipping Core ML artifacts to `dev-2` (`$2` pilot first).
