# Week Four Pre-Registration — `N1` Pre-Flight, Clean Backbone (`MiniLM-L6-H384`), and `dev-2` Protocol

> **Frozen before running Steps 1–11 (2026-12-11, branch `feat/n1-preflight-minilm-redteam`, base `main` @ `b99539f`).**
> Zero new `character` dev reads (`dev-looks.jsonl` stays frozen at `95`) and zero access to sealed `datasets/e2b-s1/e2b-s1-data/acceptance.jsonl` (R11).

---

## 1. Frozen Rules & Budgets

1. **Unified Checkpoint & Seed Selection Rule:**
   - All `N1` candidates select `best_epoch` and compare seeds using **5-fold situation-grouped CV per-primitive temperature-calibrated character-only `select` NLL (`cv_char_select`)** on the SHA-256-frozen 5-role validation split (`stage2-heldout-ergo-dat` `n = 1,458` + 4 synthetic held-out splits, total `n = 1,889`).
   - Whenever pairwise baselines are compared in Step 5 (`5-seed CI`), both pairwise and `N1` will be evaluated under the **same** selection metric (disclosing both `raw_select` and `cv_char_select`).
   - Shipped Core ML packs MUST export per-primitive temperatures (`temps_by_prim`), full `esc_head.json` `feature_spec`, and the explicit `decode_rule` (Choice/Noul argmax, raw-logit Score CDF-median for simplicity, `temps_by_prim` for calibrated probabilities/NLL/ECE, raw softmax for escalation features).
2. **`dev-2` Evaluation Budget & Candidate Cap:**
   - **Maximum candidates promoted to `dev-2`:** `≤ 3` shipping **Core ML / Swift** artifacts (never MLX-only checkpoints, because Core ML vs MLX disagreement is `1.3–1.9%`, comparable to the `3 pp` non-inferiority margin).
   - **Hard look cap on `dev-2`:** **`≤ 5` looks total**, logged append-only in `experiments/dev2-looks.jsonl`.
   - **Three-way `S1 − E2B-S1` reporting on `dev-2`:** report paired deltas separately on (a) **Ergo-only**, (b) **Qwen4-35B-A3B-only**, and (c) **Ergo ∩ Qwen4 unanimous consensus** (reporting per-key consensus yield and recomputing statistical power on kept counts), while retaining the disagreement stratum with 6-vote fractions as the continuous escalation AUROC target.
   - **Pilot sizing before full `dev-2`:** run a `~100`-situation pilot (`~$2`) first; if keyed consensus yield `< 30%` or length/key mix diverges from `stage2-heldout`, fix the generator before spending `$10–25` on full `dev-2` sized for `≥ 700` keyed Choice items.
3. **Cloud Budget Guardrail (`$49.92` HF Router credit balance; `$16.98 / $100` HF sub-cap spent):**
   - Steps 0–6 (plus parallel PolicyGate red-team & perception plan correction) are **`$0.00`** local work.
   - Steps 7–9 (`dev-2` pilot + full `dev-2` + hybrid ship-matrix + contention/thermal) target `~$12–27` total (inside `$49.92` credits).
   - Priority 3 data scaling (`$45–55`) is **gated** on Step 4 passing AND `dev-2` confirming the Choice gap is on data-fixable keys.

---

## 2. Pre-Registered Kill / Decision Criteria (Steps 1–6)

| Step | Experiment (`$0`) | Metric & Kill / Decision Criterion |
| --- | --- | --- |
| **1** | **Order-sensitivity eval** on existing `sp_h256_t320_lr2e4-s{0,1,2}` & `sp_h256_t448_lr2e4-s{0,1,2}` (`stage2-heldout`, `n=1,458`, reverse + 3 random permutations of Choice & Noul options; Score kept ordinal) | If mean top-1 flip rate `≤ 2.0%` → skip option-order shuffle augmentation; if `> 2.0%` → add Choice/Noul option-order shuffle augmentation in `train_single_pass.py` before Step 5. |
| **2** | **Per-key Choice error analysis** (`dialogue_intent`, `trust_shift`) + **3-seed N1 probability ensemble & self-distillation** (`T=320` / `T=448`) | Measure ensemble headroom first; if ensemble self-distillation yields `< 0.02` calibrated `cvT` select NLL gain **and** `< 1.0 pp` character Choice accuracy gain over single-seed mean → drop self-distillation. |
| **3** | **Clean-MIT `nreimers/MiniLM-L6-H384-uncased`** (`22.71M`, MIT, zero MNLI transfer): random-weight Core ML INT8 `fixed_batch=5, T ∈ {320, 384, 448}` benchmark on M4 Max + physical iPhone 16 Pro Max (`A18 Pro`) + physical iPad Pro (`M1`), then 3 N1 seeds (`0, 1, 2`) on frozen 5-role split | If `A18 Pro` `b=5, T=320` `p95 > 20 ms` → `MiniLM-H384` is Mac/iPad-only (cannot replace `H=256` on iPhone). If `MiniLM-H384` `cv_char_select` is within `1σ` of `XtremeDistil` on the matched tier → adopt `MiniLM-H384` and retire the MNLI provenance caveat on that tier. |
| **4** | **Step-matched, character-only learning curve** (`≥ 2` subset draws) on frozen backbone | If `50% → 100%` character-only NLL drop `< 0.01` or 95% CI includes `0` → cancel Priority 3 data spend. |
| **5** | **5-seed CI** on final N1 recipe | If calibrated Choice NLL 95% CI upper bound is not `≤` pairwise `H=256` `+ 0.02` → fall back to `T=448` / Mac-only. |
| **6** | **Swift `CoreMLSystemOneEngine` N1 port** + Python→Swift golden vectors + A18 Pro E2E latency (including Swift tokenization & premise build) | If Swift–Python top-1 parity `< 98%` or A18 Pro E2E `p95 > 20 ms` → fix before `dev-2` scoring. |
