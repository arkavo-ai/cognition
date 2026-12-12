# Steps 4–6: design addendum to the Week Four pre-registration

Written 2026-12-11, before any Step 4, 5 or 6 run. It fills in details that
[`PREREGISTRATION.md`](../week4-n1-preflight-2026-12-12/PREREGISTRATION.md) left open and changes none of its
thresholds. Cloud spend is `$0`. There are no `character` dev reads, and `acceptance.jsonl` (R11) stays untouched.

## Known before writing this: Week-4 shuffled runs do not reproduce from `main`

Before adding seeds I retrained `sp_h256_t320_shuf` seed 0 on `main` (`1409428`):

| Run (seed 0, INT8) | Character `cvT_select` |
| --- | :---: |
| Recorded in Week 4 | `0.7862` |
| Retrained on `main` (three runs, identical to each other) | `0.7668` |
| Retrained on `main` with one line reverted | `0.7862` (matches the record at every checkpoint) |

The line is `shuf_rng` in `train_single_pass.py`. The PR #19 review commit (`6d93b15`) moved option shuffling from
the shared data-order generator to its own stream, after the runs were recorded. Both versions are valid, but the
`0.0194` gap for one seed is about nine times the published 3-seed std (`0.0022`), so that std understates the
real spread. Every shuffled arm is therefore retrained here on current code. Week-4 runs are not mixed in.

## Step 5 (run first)

- **Arms, seeds 0–4:** `sp_h256_t320_shuf`, `sp_h256_t320_shuf_distill`, `sp_minilm384_t320_shuf_lr1e4`,
  `sp_minilm384_t320_shuf_distill`, and pairwise `H=256` (`h256_ergo_da` recipe on the `ergo-dat` targets).
- **Teacher:** the seed 0–2 ensemble of the matching `shuf` arm, retrained here, for all five students. The CI is
  therefore conditional on one teacher.
- **Selection:** every arm, pairwise included, picks its checkpoint by `cv_char_select`. The pairwise result under
  raw `select` is also reported, from the per-epoch log.
- **Gate metric:** INT8 cross-validated temperature-calibrated Choice NLL, on both the 5-role split and the
  character subset. Both must pass.
- **Gate test:** the upper bound of the two-sided 95% Welch CI on `mean(N1) − mean(pairwise)` must be `≤ 0.02`.
  This is stricter than the pre-registered wording, which treats the pairwise mean as fixed. That version is
  reported too.
- **Distillation re-check:** the Step 2 rule (`≥ 0.02` `cvT` gain or `≥ 1.0 pp` character Choice gain) is
  re-evaluated with 5 seeds and Welch CIs.
- **MiniLM re-check:** the Step 3 `1σ` adoption rule is re-evaluated with 5 seeds.

## Step 4

- **Recipe:** `sp_h256_t320_shuf`, without distillation. A teacher trained on all the data would leak it into the
  25% and 50% students. "Frozen backbone" is read as "fixed recipe"; encoder weights still train.
- **What shrinks:** character situations only, sampled by `request_id` within each source file. Subsets are nested
  within a draw (25% ⊂ 50% ⊂ 100%). The four synthetic roles keep all their data.
- **What stays fixed:** 3,456 optimizer steps, 6 evenly spaced checkpoints, and the role mix. Character rows are
  repeated `1/fraction` times, so the model sees about the same number of character rows per epoch.
- **Runs:** 50% = 5 draws × 2 seeds; 25% = 3 draws × 2 seeds; 100% = the five Step 5 seeds.
- **Primary metric:** INT8 character `cvT_select`. Raw character NLL and character Choice NLL are secondary.
- **Test:** draws are the unit. Average seeds within a draw, then take a 95% Welch CI on
  `mean(50%) − mean(100%)`. Cancel Priority 3 data spend if the drop is `< 0.01` or the CI includes `0`.

## Step 6

- **Packs:** the best seed by `cv_char_select` for `sp_h256_t320_shuf_distill` (all devices) and
  `sp_minilm384_t320_shuf_distill` (Mac and iPad), exported at fixed batch 5, `T=320`, INT8.
- **Parity on `stage2-heldout` (`n = 1,458`), three separate numbers:**
  1. Swift vs Python token ids, token types and option spans. Must be 100% exact.
  2. Swift vs Python running the same Core ML package. Isolates port bugs.
  3. Swift Core ML vs MLX INT8, top-1. This is the pre-registered `≥ 98%` gate. Core ML vs MLX alone already
     differs on 1.3–1.9% of questions, so (2) is what shows whether a miss comes from the port.
- **Latency gate:** A18 Pro p95 `≤ 20 ms` for a whole decision, including prompt building and tokenization.
- **Fixtures:** committed fixtures use only the tracked `eval-new-roles` requests and synthetic edge cases.
  Held-out text stays local; only aggregate numbers are committed.

## Not in scope

The `dev-2` pilot costs money and needs separate approval.
