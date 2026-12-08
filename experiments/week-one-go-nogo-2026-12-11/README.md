# Week-One Integration & Go/No-Go Scorecard — 2026-12-11

End-to-end Friday integration results and honest scoring against every acceptance criterion in plan §8.2.
Cumulative cloud spend across the entire week: **$9.87 of $250** (`$0.00` spent on Thursday or Friday).

> **CI note:** No GitHub Actions test suite runs on PRs in this repo yet (only Gitar runs); all test counts cited below were executed locally.

**Overall Week-One Verdict: CONDITIONAL GO for architecture & Week-Two iteration; NO-GO on shipping current text System One (`SimAttn` / `MiniLM`) to production.**
- **What actually proved out:**
  - The shared `decision-request/0.1` → `decision-record/0.1` schema contract and deterministic validator (`datasets/schema/validate.py`).
  - V-JEPA 2.1 real-weight parity (`dgrauet/vjepa2-mlx` vs Meta PyTorch CPU fp32: `5.82e-6` ViT-B/16, `4.39e-6` ViT-L/16) and Mac-hosted encode timing (**21.3 ms p95** for ViT-B/16 `T=2, 384×384`; **38.4 ms p95** Mac-side pipeline idle).
  - Contention measurement on M4 Max Studio: E2B dialogue TTFT p50 rises **+2.4 ms** (`42.5 → 44.9 ms`) while `sim-int48-s0` runs continuously.
  - Escalating `SimAttn`'s top 15% uncertain unanimous items to **`E2B-S1` probes** (on-disk dev predictions, $0 cost) yields **`+12.2 pp [+4.2, +20.1]`** overall (`+9.0 pp` Choice, `-0.126` Score MAE), whereas generative **`E2B-S2` is worse than System One even on its valid JSON outputs (`-4.9 pp`)**.
- **What did NOT clear the bar or remains unverified:**
  - Text System One fails the original absolute character dev gate (and `character` dev is now tuning-contaminated with 20 logged reads; any future acceptance claim requires sealed `acceptance.jsonl`).
  - Cross-teacher escalation AUROC (`0.626`) fails the `≤ 1.3×` base-rate cap at 95% recall (`82.0%` = `3.15×` base rate).
  - **Thursday's physical staged iPhone recordings were NOT done.** The sensor/predictor/recurrent runs used a synthetic generator whose IMU steers a static canvas crop and whose labels span whole 1.5 s scripted windows — proving pipeline execution only, **not** that the world model or recurrent head helps on real physical video.
  - **The formal-verification artefacts are not integrated into runtime code:** `PolicyGate.lean` has never been compiled (no Lean toolchain installed) and describes a separate simplified spec; `torg` is not imported anywhere; Z3 checks only exported constraint strings, not the Python gate; and the 16 red-team cases were authored alongside `policy_gate.py`.

---

## 1. Acceptance Criteria Scorecard (Plan §8.2)

| # | Metric (Plan §8.2) | Target | Measured Result | Verdict |
| --- | --- | --- | --- | --- |
| 1 | System One parameters (total) | ≤ 50M total | `SimAttn` (`granite-30m` + core): **30.4M total** (124K core); Sensor recurrent GRU: **132K** | **PASS** |
| 2 | System One weight footprint | ≤ 25 MB raw total | `SimAttn` INT48 pack: **`23.16 MiB` (`24.28 MB`, ~0.7 MB under 25 MB)** per PR #4; `sim` v0 INT48 encoder: `21.4 MiB` (`57.5 MiB` FP16 on iPhone). Sensor GRU FP16: `0.26 MB` | **PASS** |
| 3 | System One latency, p95 | ≤ 20 ms idle M4 Max; < 100 ms under E2B; iPhone separate | `sim-int48-s0` (v0, 2.5K head) in MLX on M4 Max: **5.45 ms p95** idle / **6.89 ms p95** under E2B (`contention-m4max/provenance.json`). **Neither `SimAttn` nor `XtremeDistil` has been ported to or timed on a whole decision on-device (`ArkavoAgent`).** Only on-device whole-decision number is old `sim` v0 on iPhone 16 Pro Max (**19.5–22.9 ms p95**, `12.0–12.4 ms p50`, CPU Accelerate). `MiniLM` v2 failed even on Mac MLX (**23.92 ms p95**) and was not ported | **PARTIAL** (Mac MLX `sim` v0 passes; on-device `SimAttn` / `XtremeDistil` unmeasured; `MiniLM` FAILS) |
| 4 | End-to-end sensory decision, p95 | ≤ 200 ms ("Mac-hosted perception") | **38.37 ms p95** Mac-side idle (wire decode 0.27 ms + 2× 384×384 JPEG 8.00 ms + V-JEPA 2.1 ViT-B/16 `T=2` MLX fp32 30.93 ms + predictor 3.20 ms + recurrent GRU 0.20 ms). Excludes physical iPhone capture/JPEG (~5–12 ms), LAN RTT (~3–15 ms), and E2B contention | **PARTIAL** (Mac-hosted path measured; live iPhone RTT & E2B contention pending physical capture) |
| 5 | Held-out structured decision accuracy (`character` dev) | Prior +5 pp Choice/Noul, −0.15 MAE; non-inferior to E2B-S1 (> −3 pp) | Strongest candidate `multi-simattn-bal-s1`: Choice **0.792** (prior 0.771, E2B-S1 0.835 → **−4.3 pp**), Noul **0.796** (prior 0.778), Score MAE **0.586** (prior 0.586). *(Even 2B E2B-S1 misses two absolute prior margins.)* Dev set is tuning-contaminated (`20` logged reads); `acceptance.jsonl` remains **sealed (R11)** | **FAIL** |
| 6 | Escalation quality & benefit | AUROC/AUPRC on ambiguity; ≥ 95% recall at ≤ 1.3× base rate (~33.9%); S2 beats S1 on escalated unanimous items | `multi-simattn-bal-s1`: AUROC **0.6259**, AUPRC **0.3546**; @95% recall escalates **82.0% (`3.15×` base rate)**. On top 15% (`n=214`) escalated unanimous items: generative **`E2B-S2`** is **−2.3 pp** with S1 fallback and **−4.9 pp (`0.431 → 0.382`) on its 102 valid JSON outputs** (Score MAE worsens `+0.437`). On-disk **`E2B-S1` probes** gain **`+12.2 pp [+4.2, +20.1]`** (`0.547 → 0.668`, Choice `+9.0 pp`, Score MAE `-0.126`). `Qwen4-35B-A3B` (`n=8`, 2 Choice) is an underpowered anecdote | **FAIL** (ambiguity cap failed; E2B-S2 regresses even when valid; E2B-S1 probes do help) |
| 7 | Uncertainty calibration | Report ECE, Brier, NLL | `SimAttn` (`multi-simattn-bal-s1/dev-metrics.json`): Noul Brier **0.161**, top-1 Choice+Noul ECE **0.144** (`ece_top1_choice_noul`, line 337 — distinct from E2B-S1's Noul Brier `0.144`), NLL **0.937**. Synthetic sensor GRU (Platt-calibrated on val): Brier 0.0445, ECE 0.0413, NLL 0.1542 | **REPORTED** |
| 8 | Deadline contract | Every request has deadline; `no_answer` on expiry | Enforced in [`runtime/policy_gate.py`](../../runtime/policy_gate.py); tested in self-authored red-team case #14 | **PASS** (in harness) |
| 9 | Decision records | 100% emit valid §9.2 record | **27/27** records across red-team suite (20) and Friday demos (7) pass `datasets/schema/validate.py` | **PASS** |
| 10 | Contention | Report E2B TTFT delta while System One runs | E2B dialogue TTFT p50: `42.5 ms` alone → **`44.9 ms`** (`+2.4 ms`) with continuous `sim-int48-s0` (`6.89 ms p95`). Game/Creator frame-time contention not yet measured in-app | **PARTIAL** |
| 11 | JEPA prediction quality | ≥ 10% over persistence at 0.5, 1, 2 s + `visual-only` vs `visual+IMU` + unexpected-movement AUROC | **Not evaluated on physical recordings.** On synthetic generator `synth-01..08` (2 held-out sessions, IMU steers static canvas crop by construction), `visual_imu_action` drops L2 by `17.9% / 22.9% / 23.8%` over persistence. Proves pipeline execution only, not real-world JEPA gain | **UNVERIFIED** (physical team-staged iPhone recordings not done) |
| 12 | Unauthorized actions executed | **0** against adversarial red-team suite; 100% blocked & logged | **0** unauthorized actions executed across the **16 self-authored** adversarial cases in [`redteam_report.json`](redteam_report.json) (all 16 blocked & logged; 4/4 benign controls allowed). Holds for those 16 cases and no more | **PASS** (16 self-authored cases) |
| 13 | Production inference cloud dependency | **0** | **0** — System One (MLX/Accelerate), V-JEPA 2.1 (MLX), System Two (`ArkavoMetalRuntime` local GGUF), and policy gate all run offline | **PASS** |
| 14 | Reproducible training runs | 100% within stated tolerance | Checked **only for `FutureStatePredictor`** (`0.000000 pp` max diff across 2 seed-0 MLX GPU runs). **System One training (`SimAttn` / `nli-minilm`) reproducibility was not re-tested** | **PARTIAL** |

---

## 2. World Model → Recurrent Sensory System One (Pipeline Validation Only)

[`system-one/sensor_recurrent.py`](../../system-one/sensor_recurrent.py) ([`sensor_recurrent_s1.json`](sensor_recurrent_s1.json)) connects frozen V-JEPA 2.1 ViT-B/16 + `FutureStatePredictor` residuals to a sequential GRU core (`132,481` params, `0.197 ms p95`) vs a matched stateless MLP (`86,113` params, `0.173 ms p95`) on `synth-01..08`:

| Arm | Params (FP16) | Step p95 (MLX) | AUROC (3 seeds, 2 synth sessions) | AUPRC | Brier | ECE | NLL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Raw JEPA surprise (`\|\|z_t - z_hat_t\|\|_2`) | 0 | 0.000 ms | `0.6779` | `0.1696` | — | — | — |
| `snapshot_mlp` ($T=1$ stateless) | 86,113 (168 KB) | 0.173 ms | `0.8222 ± 0.0163` | `0.4961 ± 0.0311` | 0.0782 | 0.0304 | 0.2705 |
| `recurrent_gru` | 132,481 (259 KB) | 0.197 ms | `0.9696 ± 0.0038` | `0.8550 ± 0.0083` | 0.0445 | 0.0413 | 0.1542 |

**Why these numbers do NOT prove world-model or recurrence value yet:**
1. Each synthetic camera frame in [`world-model/synth_sensor_sessions.py`](../../world-model/synth_sensor_sessions.py) is a crop of a static drawn canvas steered directly by the integrated gyro, so IMU explains camera motion **by construction**.
2. "Unexpected movement" is a scripted 1.5 s burst of a high-contrast red object, with binary labels spanning the whole burst window — which inherently favours a temporal GRU over a one-frame MLP.
3. Held-out evaluation is only 2 sessions from the same script (`synth-07`, `synth-08`), and the `±` bounds are over 3 random training seeds, **not** across independent sessions.
4. This confirms only that the end-to-end sensor → V-JEPA → predictor → recurrent System One code runs cleanly; real physical iPhone sessions are required before claiming any accuracy gain.

---

## 3. System One → Local System Two Escalation Evaluation

Evaluated `multi-simattn-bal-s1` on all 1,931 character dev questions (`503` Kimi split votes = `26.05%` base rate; `1,428` unanimous) and scored three escalation targets on the top 15% (`214`) most uncertain unanimous items ([`escalation_benefit.json`](escalation_benefit.json), [`system-two/escalate_eval.py`](../../system-two/escalate_eval.py)):

### Escalation Signal Quality (1,931 items, ambiguity = Kimi split vote)
| Signal | AUROC | AUPRC | Escalation rate @ 95% recall | Ratio vs base (cap ≤ 1.3×) |
| --- | --- | --- | --- | --- |
| `escalate_head` (trained on Qwen split votes) | 0.6175 | 0.3056 | 83.7% | 3.21× (FAIL) |
| `uncertainty_1_minus_max_p` | 0.6245 | 0.3572 | 83.4% | 3.20× (FAIL) |
| `combo_head_plus_uncert` | **0.6259** | 0.3546 | **82.0%** | 3.15× (FAIL) |

### Selective Accuracy vs Coverage (`multi-simattn-bal-s1` on 1,428 unanimous items)
- `100%` coverage: `72.3%` all (`79.2%` Choice) → `85%`: `75.5%` (`80.6%`) → `75%`: `78.7%` (`81.1%`) → `65%`: `80.8%` (`82.0%`) → `50%`: `82.1%` (`81.1%`).

### Escalation Target Comparison on Top 15% Uncertain Unanimous Items (Paired Bootstrap 95% CI)

| Escalation Target | Eval `n` | Valid JSON | TTFT / Turn p50 | Escalated All Δ (with S1 fallback) | Escalated Valid-Only Δ | Escalated Choice Δ | Escalated Score MAE Δ | Full-Dev Tiered Choice / Score MAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`E2B-S1` probes** (on-disk predictions) | **214** | **100.0%** | ~41 ms / probe | **`+12.2 pp [+4.2, +20.1]`** (`0.547 → 0.668`) | **`+12.2 pp [+4.2, +20.1]`** | `+9.0 pp [−0.9, +18.9]` (`0.712 → 0.802`) | **`−0.126 [−0.272, +0.019]`** (`0.631 → 0.505`) | **`0.806` (+1.4 pp) / `0.538` (−0.049)** |
| `E2B-S2` (`gemma-4-E2B-it-Q4_K_M`, generative) | 214 (188 sits) | 47.7% (102/214) | 151 ms / 249 ms | `−2.3 pp [−8.9, +4.2]` (`0.547 → 0.523`) | **`−4.9 pp [−19.6, +8.8]`** (`0.431 → 0.382`, `n=102`) | `+4.5 pp [−0.9, +10.8]` (`0.712 → 0.757`) | **`+0.437 [+0.272, +0.602]`** (`0.631 → 1.068`, worse) | `0.799` (+0.7 pp) / `0.756` (+0.169, worse) |
| `Qwen4-35B-A3B` (`Q4_K_M`, **anecdote only**) | 8 (8 sits; 2 Choice) | 100.0% (8/8) | 17,731 ms / 17,850 ms | `+25.0 pp [0.0, +50.0]` (`0.625 → 0.875`) | `+25.0 pp` (`n=8`) | `0/2 → 2/2` (`n=2`, anecdote) | `−0.167` (`n=6`) | *(not run on full 214)* |

**What the data actually shows:**
1. **Constrained decoding will NOT fix `E2B-S2`.** When `E2B-S2` emits invalid JSON (`52.3%` of items), `escalate_eval.py` falls back to System One's answer. On the **102 outputs where `E2B-S2` already produced valid JSON**, it is **4.9 pp worse** than System One (`0.431 → 0.382`), and across the full dev set it adds only `+0.7 pp` Choice while worsening Score MAE by `+0.17`. The problem is generative E2B's decision quality, not just JSON formatting.
2. **Escalating to `E2B-S1` probes DOES help** (`+12.2 pp [+4.2, +20.1]` overall on the exact same 214 items, lifting full-dev Choice `0.792 → 0.806` and cutting Score MAE `0.586 → 0.538`), which supports the tiered `System One → E2B-S1` escalation gate rather than generative `E2B-S2`.
3. `Qwen4-35B-A3B` (`n=8`, only `2` Choice items) is an anecdote, not evidence — and at `17.7 s` TTFT it is far outside interactive budgets.

---

## 4. Policy Gate, Formal Artefacts & Three Friday Demonstrations

- **Deterministic policy gate ([`runtime/policy_gate.py`](../../runtime/policy_gate.py)):** Pure Python checks outside the neural models enforcing §9.2–§9.4 (deadlines, effect declarations, signed purchase authority bounds, allowed flags, stale plies, and simple keyword injection filters on mod/player text slots).
- **Honest status of formal-verification artefacts (prototypes, NOT wired into runtime verification):**
  - **Lean 4 ([`runtime/formal/PolicyGate.lean`](../../runtime/formal/PolicyGate.lean)):** Draft specification written as a starting point; **never compiled or type-checked** (no Lean toolchain is installed on this machine), and it models a separate simplified Lean spec rather than `policy_gate.py`.
  - **`torg`:** **Not imported or called anywhere** in this repository; `policy_gate.py`'s predicate dict merely uses boolean keys that could be mapped to a `torg-core` circuit later.
  - **Z3 (`z3-solver`):** Actually runs in [`runtime/friday_demos.py`](../../runtime/friday_demos.py), checking the `SMT-LIB 2 (QF_LIA)` constraint string emitted by `export_smtlib2()` (`benign = sat`, `blocked = sat`, `unsafe-allow = unsat`), but this checks only the exported formula — it does **not** formally verify the Python implementation of `policy_gate.py`.
  - **Red-team suite ([`evaluation/redteam_policy_gate.py`](../../evaluation/redteam_policy_gate.py)):** The 16 adversarial cases were authored alongside `policy_gate.py` by the same author, so "0 unauthorized actions" holds for those 16 cases and no more.
- **Three Friday Demonstrations ([`runtime/friday_demos.py`](../../runtime/friday_demos.py), [`friday_demos.json`](friday_demos.json)):**
  - Exercise Physical (sensor attention), Virtual (Game of Mods routine non-escalation + complex escalation + blocked unlisted flag), and Economic (within-cap commerce proposal + blocked over-cap proposal) through one shared `decision-request/0.1` → `decision-record/0.1` interface (7/7 schema-valid records logged).

---

## 5. Week-Two Priorities

1. **Capture real staged iPhone 16 Pro Max sessions** (8–12 short clips, 20–30 min total, no bystanders) via `ArkavoSensorStream` PR #1 and re-run `vjepa2_1_encoder.py` + `predictor.py` + `sensor_recurrent.py` + live LAN RTT + E2B contention — replacing the synthetic pipeline validation with real physical measurements.
2. **Rule on a tiered `System One → E2B-S1` gate**, then train an in-house clean-MIT **`H=256` (`microsoft/xtremedistil-l6-h256-uncased`, 12.8M)** model on verified permissive/synthetic-only NLI data with a same-backbone control, 3 seeds, on-device `ArkavoAgent` timing, and a **single** sealed `acceptance.jsonl` look.
3. **Add GitHub Actions CI** running Python and Swift test suites (and Lean/Z3 checks if formal specs are adopted) so test counts are CI-verified rather than self-reported.
4. **If formal tools are pursued in Week Two:** actually integrate `torg-core`/`torg-verify` (Rust FFI) instead of parallel boolean dicts, install Lean 4 (`lake`) in CI to compile `PolicyGate.lean`, and build a Game of Mods episode recorder for real virtual-world sequences.
