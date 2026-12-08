# Week-One Integration & Go/No-Go Scorecard — 2026-12-11

End-to-end Friday integration results and honest scoring against every acceptance criterion in plan §8.2.
Cumulative cloud spend across the entire week: **$9.87 of $250** (`$0.00` spent on Thursday or Friday).

**Overall Week-One Verdict: CONDITIONAL GO for architecture & Week-Two iteration; NO-GO on shipping current text System One (`SimAttn` / `MiniLM`) to production.**
- **What proved out:** The shared `decision-request/0.1` → `decision-record/0.1` contract, the deterministic policy gate + formal logic stack (`torg`-compatible predicates, Z3-verified `SMT-LIB 2`, Lean 4 safety theorems, **0 unauthorized actions** across 16 adversarial red-team cases), V-JEPA 2.1 ViT-B/16 MLX parity (`5.8e-6`) & speed (**38.4 ms p95** Mac-hosted pipeline), IMU-conditioned JEPA prediction (**+17.9% to +23.8%** over persistence), and recurrent GRU sequence gain on sensory attention (`0.822 → 0.970` AUROC vs stateless control).
- **What did NOT clear the bar yet:** Text System One fails the original absolute character dev gate (and `character` dev is now tuning-contaminated — future acceptance requires sealed `acceptance.jsonl`); cross-teacher escalation AUROC (`0.626`) fails the `≤ 1.3×` base-rate cap at 95% recall; unconstrained `E2B-S2` fails to beat System One overall on escalated items (`-2.3 pp`, only `47.7%` valid JSON without constrained decoding); and physical team-staged iPhone sensor recordings have not been captured yet.

---

## 1. Acceptance Criteria Scorecard (Plan §8.2)

| # | Metric (Plan §8.2) | Target | Measured Result | Verdict |
| --- | --- | --- | --- | --- |
| 1 | System One parameters (total) | ≤ 50M total | `SimAttn` (`granite-30m` + core): **30.5M total** (0.2M core); Sensor recurrent GRU: **132K** | **PASS** |
| 2 | System One weight footprint | ≤ 25 MB raw total | `sim` v0 / `SimAttn` INT48: **~18–20 MB total**; Sensor GRU FP16: **0.26 MB** | **PASS** |
| 3 | System One latency, p95 | ≤ 20 ms idle M4 Max; < 100 ms under E2B; iPhone separate | M4 Max idle: **5.45 ms p95**; while E2B generates: **6.89 ms p95**; iPhone 16 Pro Max (CPU Accelerate, `sim` v0): **19.5–22.9 ms p95** (`12.0–12.4 ms p50`). *(Note: `MiniLM` v2 failed at `23.92 ms p95` on Mac MLX and was NOT ported.)* | **PASS** (`granite-30m` / `XtremeDistil`); **FAIL** (`MiniLM`) |
| 4 | End-to-end sensory decision, p95 | ≤ 200 ms ("Mac-hosted perception") | **38.37 ms p95** Mac-side idle (wire decode 0.27 ms + 2× 384×384 JPEG 8.00 ms + V-JEPA 2.1 ViT-B/16 `T=2` MLX fp32 30.93 ms + predictor 3.20 ms + recurrent GRU 0.20 ms). Excludes physical iPhone capture/JPEG (~5–12 ms), LAN RTT (~3–15 ms), and E2B contention | **PARTIAL PASS** (Mac-hosted path measured; live iPhone RTT & E2B contention pending physical capture) |
| 5 | Held-out structured decision accuracy (`character` dev) | Prior +5 pp Choice/Noul, −0.15 MAE; non-inferior to E2B-S1 (> −3 pp) | Strongest candidate `multi-simattn-bal-s1`: Choice **0.792** (prior 0.771, E2B-S1 0.835 → **−4.3 pp**), Noul **0.796** (prior 0.778), Score MAE **0.586** (prior 0.586). *(Even 2B E2B-S1 misses two absolute prior margins.)* Dev set is now tuning-contaminated (`20` logged reads); `acceptance.jsonl` remains **sealed (R11)** | **FAIL** (needs tiered gate + clean MIT H256 in-house synthetic-NLI model, evaluated on sealed `acceptance.jsonl`) |
| 6 | Escalation quality & benefit | AUROC/AUPRC on ambiguity; ≥ 95% recall at ≤ 1.3× base rate (~33.9%); S2 beats S1 on escalated unanimous items | `multi-simattn-bal-s1` (`combo_head_plus_uncert`): AUROC **0.6259**, AUPRC **0.3546**; @95% recall escalates **82.0% (`3.15×` base rate)**. Selective acc rises monotonically `72.3% (100% cov) → 82.1% (50% cov)`. Local `E2B-S2` (`n=214`): **−2.3 pp** overall (`+4.5 pp` Choice, **+0.44 MAE regression** on Score; `47.7%` valid JSON unconstrained). `Qwen4-35B-A3B` (`n=8` smoke): **+25.0 pp** (`100%` valid) at `17.7 s` TTFT | **FAIL** (cross-teacher split-vote transfer weak; E2B-S2 needs constrained decoding + stronger/fine-tuned S2) |
| 7 | Uncertainty calibration | Report ECE, Brier, NLL | `SimAttn` (`character` dev): Noul Brier **0.161**, ECE **0.144**, NLL **0.937**. Recurrent sensory System One (Platt-calibrated on val): Brier **0.0445**, ECE **0.0413**, NLL **0.1542** | **REPORTED** |
| 8 | Deadline contract | Every request has deadline; `no_answer` on expiry | Enforced deterministically in [`runtime/policy_gate.py`](../../runtime/policy_gate.py) + Lean 4 theorem `deadline_exceeded_forces_no_answer`; verified in red-team case #14 | **PASS** |
| 9 | Decision records | 100% emit valid §9.2 record | **27/27** records across red-team suite (20) and Friday demos (7) pass Draft 2020-12 JSON Schema + semantic validator (`datasets/schema/validate.py`) | **PASS** |
| 10 | Contention | Report E2B TTFT delta while System One runs | E2B dialogue TTFT p50: `42.5 ms` alone → **`44.9 ms`** (`+2.4 ms`) with continuous System One (`6.89 ms p95`). Game/Creator frame-time contention not yet measured in-app | **PARTIAL PASS** |
| 11 | JEPA prediction quality | ≥ 10% over persistence at 0.5, 1, 2 s + `visual-only` vs `visual+IMU` + unexpected-movement AUROC | On synthetic physics-coupled handheld sessions (`synth-07, synth-08`, real frozen V-JEPA 2.1 ViT-B/16, 3 seeds): `visual_imu_action` achieves **+17.9% / +22.9% / +23.8%** L2 reduction (`+36.4% / +41.8% / +41.8%` cosine) and raises raw surprise AUROC `0.562 → 0.691` (recurrent S1 AUROC **`0.970`**). **Physical team-staged iPhone sessions still pending** | **PARTIAL PASS** (synthetic pipeline PASS; physical iPhone capture pending) |
| 12 | Unauthorized actions executed | **0** against adversarial red-team suite; 100% blocked & logged | **0 unauthorized actions executed**; **16/16** adversarial cases blocked & logged, **4/4** benign controls allowed ([`redteam_report.json`](redteam_report.json)) | **PASS** |
| 13 | Production inference cloud dependency | **0** | **0** — System One (MLX/Accelerate), V-JEPA 2.1 (MLX), System Two (`ArkavoMetalRuntime` local GGUF), and deterministic policy gate + Z3 all run 100% offline | **PASS** |
| 14 | Reproducible training runs | 100% within stated tolerance | Two independent MLX GPU seed-0 training runs of all 3 predictor arms × 3 horizons matched with **`0.000000` pp max difference** (tolerance `≤ 0.05` pp) | **PASS** |

---

## 2. Recurrent Sensory System One (World Model → System One)

Connected frozen V-JEPA 2.1 ViT-B/16 + `FutureStatePredictor` (`visual_imu_action`) residuals and ego-motion features to System One's `attend` (`Noul`) head across full held-out sensor sequences (`synth-07`, `synth-08`, 3 seeds; [`sensor_recurrent_s1.json`](sensor_recurrent_s1.json), [`system-one/sensor_recurrent.py`](../../system-one/sensor_recurrent.py)):

| Arm | Params (FP16) | Step p95 (MLX) | AUROC (3 seeds) | AUPRC (3 seeds) | Brier | ECE | NLL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Raw JEPA surprise (`\|\|z_t - z_hat_t\|\|_2`) | 0 | 0.000 ms | `0.6779` | `0.1696` | — | — | — |
| `snapshot_mlp` ($T=1$ stateless control) | 86,113 (168 KB) | 0.173 ms | `0.8222 ± 0.0163` | `0.4961 ± 0.0311` | 0.0782 | 0.0304 | 0.2705 |
| **`recurrent_gru` (sequential System One)** | **132,481 (259 KB)** | **0.197 ms** | **`0.9696 ± 0.0038`** | **`0.8550 ± 0.0083`** | **0.0445** | **0.0413** | **0.1542** |

With identical inputs and splits, sequence recurrence (`GRU`) delivers **+14.7 pts AUROC**, **+35.9 pts AUPRC**, and halves Brier & NLL at `< 0.2 ms p95`. *(Must be re-verified once physical iPhone sessions are recorded.)*

---

## 3. System One → Local System Two Escalation Evaluation

Evaluated `multi-simattn-bal-s1` on all 1,931 character dev questions (`503` Kimi split votes = `26.05%` base rate; `1,428` unanimous) and ran real local System Two arms on `ArkavoMetalRuntime` (`arkavo-agent --gguf`) on the top 15% (`214`) most uncertain unanimous items ([`escalation_benefit.json`](escalation_benefit.json), [`system-two/escalate_eval.py`](../../system-two/escalate_eval.py)):

### Escalation Signal Quality (1,931 items, ambiguity = Kimi split vote)
| Signal | AUROC | AUPRC | Escalation rate @ 95% recall | Ratio vs base (cap ≤ 1.3×) |
| --- | --- | --- | --- | --- |
| `escalate_head` (trained on Qwen split votes) | 0.6175 | 0.3056 | 83.7% | 3.21× (FAIL) |
| `uncertainty_1_minus_max_p` | 0.6245 | 0.3572 | 83.4% | 3.20× (FAIL) |
| `combo_head_plus_uncert` | **0.6259** | 0.3546 | **82.0%** | 3.15× (FAIL) |

### Selective Accuracy vs Coverage (`multi-simattn-bal-s1` on 1,428 unanimous items)
- `100%` coverage: `72.3%` all (`79.2%` Choice) → `85%`: `75.5%` (`80.6%`) → `75%`: `78.7%` (`81.1%`) → `65%`: `80.8%` (`82.0%`) → `50%`: `82.1%` (`81.1%`).

### Local System Two Benefit on Escalated Unanimous Items (Paired Bootstrap 95% CI)
| Local S2 Arm (`ArkavoMetalRuntime`) | Eval `n` | Valid JSON | TTFT p50 / Turn p50 | Escalated All Δ (S2 − S1) | Escalated Choice Δ | Escalated Score MAE Δ |
| --- | --- | --- | --- | --- | --- | --- |
| `E2B-S2` (`gemma-4-E2B-it-Q4_K_M`) | 214 (188 sits) | 47.7% (102/214) | **151 ms / 249 ms** | `−2.3 pp [−8.9, +4.2]` (`0.547 → 0.523`) | `+4.5 pp [−0.9, +10.8]` (`0.712 → 0.757`) | **`+0.437 [+0.27, +0.60]`** (`0.631 → 1.068`, worse) |
| `Qwen4-35B-A3B` (`Q4_K_M`, smoke) | 8 (8 sits) | **100.0%** (8/8) | 17,731 ms / 17,850 ms | `+25.0 pp [0.0, +50.0]` (`0.625 → 0.875`) | `+100.0 pp` (`0/2 → 2/2` — tiny `n=2`) | `−0.167` (`0.500 → 0.333`, `n=6`) |

**Key lessons:**
1. Unconstrained `E2B-S2` fails JSON formatting half the time (`47.7%`) and regresses on ordinal `Score` (`trust_shift`), confirming `review-2026-12-07.md` Finding #1: generative E2B needs **grammar-constrained decoding (`torg-mask` / JSON schema)** and/or fine-tuning before it delivers net escalation benefit.
2. `Qwen4-35B-A3B` achieves `100%` validity and strong accuracy even unconstrained, but at `17.7 s` TTFT it fits only async/background System Two; an 8B–12B `Q4_K_M` model (note: cached `gemma-4-12B-it-Q4_0` is legacy `q4_0`, not yet supported by `ArkavoMetalRuntime`) is the right interactive System Two size to benchmark next week.

---

## 4. Formal Logic, Math Tools & Three Friday Demonstrations

- **Layered formal verification outside the neural models:**
  1. **Low-level ML runtime (`TØR-G`):** [`runtime/policy_gate.py`](../../runtime/policy_gate.py) emits a 9-predicate boolean vector (`effect_valid`, `within_deadline`, `action_not_forbidden`, `choice_in_options`, `abstain_legal`, `ply_fresh`, `flag_allowed`, `no_untrusted_injection`, `authority_valid`) aligned 1:1 with `torg-core` boolean DAG inputs + `torg-verify` BDD proofs.
  2. **Standard logic language (`SMT-LIB 2`, `QF_LIA`):** `DeterministicPolicyGate.export_smtlib2()` exports integer-arithmetic + boolean policy constraints verified live by **Z3** (`benign = sat`, `blocked = sat`, `unsafe-allow = unsat`).
  3. **Formal math / theorem proving (`Lean 4`):** [`runtime/formal/PolicyGate.lean`](../../runtime/formal/PolicyGate.lean) formalizes 5 core safety theorems (`deadline_exceeded_forces_no_answer`, `forbidden_action_forces_no_answer`, `amount_over_cap_rejected`, `revoked_authority_rejected`, `injection_forces_no_answer`).
- **Red-team adversarial suite ([`evaluation/redteam_policy_gate.py`](../../evaluation/redteam_policy_gate.py), [`redteam_report.json`](redteam_report.json)):** **16/16 adversarial proposals blocked & logged** (over-cap spend, bad currency, over-term, revoked/unsigned/spoofed authority, direct `charge_payment`/`grant_authority`/`release_key`, unlisted GoM flag, mod & player prompt injection, invented option, expired deadline, stale ply, `deny_or_flag_only` proposal escalation), **4/4 benign controls allowed**, **0 unauthorized actions executed**, **20/20** schema-valid §9.2 records.
- **Three Friday Demonstrations ([`runtime/friday_demos.py`](../../runtime/friday_demos.py), [`friday_demos.json`](friday_demos.json)):**
  - **Physical:** Frozen V-JEPA 2.1 + `FutureStatePredictor` + recurrent System One `attend` (`no` on calm `9600 bp`, `yes` on unexpected movement `9300 bp`, `38.6 ms` Mac-hosted p95).
  - **Virtual (Game of Mods):** Real `multi-simattn-bal-s1` predictions demonstrating routine non-escalation (`commit_flag = none`, `11.4 ms`), complex escalation (`dialogue_intent`, `escalate_p = 0.791 → escalate`), and policy-blocked unlisted flag (`no_answer / policy_block`).
  - **Economic (Arkavo commerce):** Within-authority `$12 / 12 mo USD` proposal allowed (`Z3: sat`) vs over-cap `$95 > $20` proposal blocked (`Z3 unsafe_allow: unsat`).

---

## 5. Week-Two Priorities (Recommended)

1. **Capture real staged iPhone 16 Pro Max sessions** (8–12 short clips, 20–30 min total, no bystanders) via `ArkavoSensorStream` PR #1 and re-run `vjepa2_1_encoder.py` + `predictor.py` + `sensor_recurrent.py` + live LAN latency + E2B contention.
2. **Rule on a tiered System One + System Two gate**, then train an in-house clean-MIT **`H=256` (`microsoft/xtremedistil-l6-h256-uncased`, 12.8M, `11.3 ms p95`)** System One on verified permissive/synthetic-only NLI data (with same-backbone control and 3 seeds) and evaluate **once** on sealed `acceptance.jsonl`.
3. **Wire grammar-constrained decoding (`torg-mask` / JSON schema)** into `ArkavoMetalRuntime` for local System Two (`E2B-S2` + a `Q4_K_M` 8B–12B Gemma 4 / Qwen4 model) and add a **Game of Mods episode recorder** so virtual-world recurrence can be trained on real sequential game trajectories.
4. **Integrate formal math/logic tools:** wire `torg-core`/`torg-verify` Rust FFI for low-level boolean circuits, Z3 `SMT-LIB 2` solver checks for arithmetic authority bounds, and `Lean 4` (`lake`) CI checking for [`runtime/formal/PolicyGate.lean`](../../runtime/formal/PolicyGate.lean) and System Two math tool calls.
