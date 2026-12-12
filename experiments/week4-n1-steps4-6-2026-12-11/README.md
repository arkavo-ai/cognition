# Week Four, Steps 4–6: learning curve, 5-seed CI and Swift port

2026-12-11, branch `feat/n1-steps-4-6`, base `main` @ `1409428`. Cloud spend `$0`. No `character` dev reads (the log stays
at 95), and `acceptance.jsonl` was not touched. Thresholds are in the
[pre-registration](../week4-n1-preflight-2026-12-12/PREREGISTRATION.md); the detailed design was fixed beforehand in
[`ADDENDUM.md`](ADDENDUM.md).

## Verdicts

| Step | Question | Result | Verdict |
| --- | --- | --- | --- |
| 4 | Does more character data still help? | Going from 50% to 100% lowers character `cvT_select` by `0.048` (95% CI `0.038` to `0.059`); needed `≥ 0.01` | **Pass.** Priority 3 spend still waits on `dev-2` |
| 5 | Is single-pass as good as pairwise `H=256`? | Best arm: calibrated Choice NLL lower by `0.041` (5-role) and `0.032` (character), both CIs below zero | **Pass** for 3 of 4 arms |
| 6 | Does the Swift port match, and is it fast enough? | Same output as Python on 1,459 of 1,459 questions; `98.7–99.0%` top-1 vs MLX INT8; A18 Pro p95 `8.8 ms` (`H=256`) | **Pass** |

Two Week-4 conclusions change:

- **Self-distillation on `H=256` no longer clears its Step 2 rule.** With 5 seeds it gains `0.017` `cvT_select` (needed
  `0.02`) and `0.8 pp` character Choice (needed `1.0 pp`). The `cvT` gain is real (CI `0.006` to `0.028`) but below the
  bar, so plain `sp_h256_t320_shuf` becomes the iPhone candidate.
- **Week-4 shuffled runs cannot be reproduced from `main`.** See the last section.

All accuracy numbers come from the validation split that also selected each checkpoint. `dev-2` is the independent test.

## Proposed `dev-2` candidates

The cap is three packs. All are INT8 Core ML, fixed batch 5, `T=320`.

| Pack | Source run | Size | Role |
| --- | --- | :---: | --- |
| `h256-shuf` | `sp_h256_t320_shuf-s3` | 12.40 MiB | iPhone candidate |
| `h256-distill` | `sp_h256_t320_shuf_distill-s2` | 12.40 MiB | Exploratory: same size and speed, missed the Step 2 rule |
| `minilm384-distill` | `sp_minilm384_t320_shuf_distill-s3` | 21.95 MiB | Mac and iPad candidate, no MNLI caveat |

Each is the best of five seeds by `cv_char_select`, so its own validation score is optimistic. Use the arm means below.

## Step 5: five seeds against pairwise

Source: [`step5_ci.json`](step5_ci.json). INT8, mean ± std over seeds 0–4, every arm selected by `cv_char_select`. Lower is
better except for accuracy.

| Arm | Char `cvT_select` | 5-role `cvT_select` | Char Choice acc. | 5-role Noul acc. | Char Score MAE | Choice + Noul flips, reversed options |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pairwise `H=256` | `0.7946 ± 0.0143` | `0.7162 ± 0.0209` | `0.645` | `0.873` | `0.558` | — |
| `sp_h256_t320_shuf` | `0.7700 ± 0.0047` | `0.6839 ± 0.0082` | `0.657` | `0.912` | `0.561` | `9.4%` |
| `sp_h256_t320_shuf_distill` | `0.7558 ± 0.0066` | `0.6667 ± 0.0063` | `0.665` | `0.912` | `0.557` | `6.6%` |
| `sp_minilm384_t320_shuf_lr1e4` | `0.7811 ± 0.0072` | `0.6950 ± 0.0082` | `0.651` | `0.887` | `0.546` | `8.8%` |
| `sp_minilm384_t320_shuf_distill` | `0.7508 ± 0.0145` | `0.6682 ± 0.0115` | `0.662` | `0.895` | `0.519` | `7.6%` |

Gate: calibrated Choice NLL minus pairwise, with a 95% Welch CI. The upper bound must be `≤ 0.02` on both measures.

| Arm | 5-role | Character | Gate |
| --- | :---: | :---: | --- |
| `sp_h256_t320_shuf` | `−0.017 [−0.038, +0.005]` | `−0.013 [−0.033, +0.007]` | Pass |
| `sp_h256_t320_shuf_distill` | `−0.041 [−0.062, −0.020]` | `−0.032 [−0.051, −0.014]` | Pass |
| `sp_minilm384_t320_shuf_lr1e4` | `−0.005 [−0.030, +0.020]` | `−0.001 [−0.023, +0.021]` | Miss (character upper bound `0.0207`) |
| `sp_minilm384_t320_shuf_distill` | `−0.028 [−0.052, −0.004]` | `−0.025 [−0.051, +0.001]` | Pass |

The looser pre-registered wording, which treats the pairwise mean as fixed, passes all four arms.

Re-checks of earlier rules with 5 seeds:

| Rule | Result |
| --- | --- |
| Step 2, `H=256` distillation | `cvT` gain `0.017` (CI `0.006` to `0.028`), character Choice `+0.8 pp` (CI `−0.7` to `+2.3`). **Misses** |
| Step 2, MiniLM distillation | `cvT` gain `0.027` (CI `0.012` to `0.042`), character Choice `+1.0 pp` (CI `−0.5` to `+2.5`). Passes |
| Step 3, MiniLM within `1σ` of `H=256` (both distilled) | `0.7508` vs `0.7558`. Passes |

Limits: all distilled students share one 3-seed teacher, so their CIs do not cover teacher variation. The CIs also cover
training seeds only, not the choice of validation questions.

## Step 4: learning curve

Source: [`step4_learning_curve.json`](step4_learning_curve.json). Recipe `sp_h256_t320_shuf`, 3,456 steps for every run,
character situations subsampled, role mix held fixed.

| Character data | Runs | Char `cvT_select` | Char calibrated Choice NLL | Char Choice acc. |
| :---: | --- | :---: | :---: | :---: |
| 25% | 3 draws × 2 seeds | `0.868` | `1.072` | `0.598` |
| 50% | 5 draws × 2 seeds | `0.818` | `1.017` | `0.624` |
| 100% | 5 seeds | `0.770` | `0.953` | `0.657` |

Each doubling so far has bought about the same gain (`0.049`, then `0.048`), so there is no sign of a plateau yet. The
curve does not show that the next doubling will do the same. `dialogue_intent` (`0.41 → 0.45`), `trust_shift`
(`0.56 → 0.59`) and `should_speak` (`0.70 → 0.76`) all improved from 50% to 100%.

## Step 6: Swift port

`CoreMLSinglePassEngine` and `SinglePassPromptBuilder` run single-pass packs. `WordPieceTokenizer` now matches Hugging
Face on every Unicode 8 character except seven rare-script ones that were later recategorized. One difference is
deliberate: a literal `[SEP]` or `[CLS]` inside input text stays plain text in Swift, while the Python tokenizer turns it
into a control token.

Parity on `stage2-heldout` (`parity_*.json`):

| Pack | Prompts identical to Python | Swift vs Python, same pack | Swift vs MLX INT8 top-1 (gate `≥ 98%`) |
| --- | :---: | :---: | :---: |
| `h256-shuf` | 1,459 / 1,459 | 100% | `98.70%` |
| `h256-distill` | 1,459 / 1,459 | 100% | `98.77%` |
| `minilm384-distill` | 1,459 / 1,459 | 100% | `98.97%` |

Python Core ML scores the same against MLX, so the remaining 1.0–1.3% comes from Core ML conversion, not the port.

Whole-decision p95 in ms, including prompt building and tokenization. `CPU_AND_NE`, 382 real decisions of 2–5 questions,
range over three launches ([iPhone](latency_iphone16promax.json), [iPad](latency_ipadpro_m1.json)); thermal state nominal.

| Pack | iPhone 16 Pro Max (A18 Pro) | iPad Pro (M1) | Mac (M4 Max) |
| --- | :---: | :---: | :---: |
| `h256-shuf` | `8.8` | `11.5–11.7` | `8.1–8.2` |
| `h256-distill` | `8.8` | `11.6–11.7` | `8.1` |
| `minilm384-distill` | `20.1–20.3` (over 20 ms) | `19.0–19.1` | `16.1–18.3` |

- A first pass measured MiniLM at `20.4 ms` on the iPad, over the limit. Profiling showed about 1 ms spent allocating
  input arrays, so the engine now reuses its buffers. Parity was re-run afterwards. The table is after that change.
- MiniLM stays excluded on iPhone. On iPad it has under 1 ms to spare.
- **Neural Engine contention is a shipping risk.** In two early dry runs with the Week-3 pack, right after installing on
  the iPhone, decisions stalled for about 390 ms roughly every ten decisions (p95 `390 ms` and `42 ms`). Later launches
  had no stalls. The cause was not identified; another process using the Neural Engine is the likely one. The app needs a
  deadline and a fallback.

## Week-4 reproducibility

`6d93b15`, the review commit in PR #19, moved option shuffling to its own random stream after the Week-4 runs were
recorded. On `main`, seed 0 of `sp_h256_t320_shuf` gives character `cvT_select` `0.7668`; the record says `0.7862`.
Reverting that one line reproduces the record at every checkpoint.

- All shuffled arms were retrained here. Use these numbers instead of the Week-4 ones.
- The Week-4 order-sensitivity and unshuffled results do not use that random stream and still stand.
- `summary.json` now records a hash of the trainer, and the Step 4–5 runner refuses to mix trainer versions.

## Reproduce

```sh
PY="uv run --python 3.12 --with mlx --with numpy --with tokenizers --with huggingface_hub --with safetensors python3"
$PY system-one/run_n1_steps456.py ci      # about 1.8 h on an M4 Max
$PY system-one/run_n1_steps456.py curve   # about 35 min, needs the ci runs
```

Then export with `export_coreml_single_pass.py --seq-len 320 --fixed-batch 5 --verify-heldout`, check parity with
`single_pass_parity.py`, and time devices with [`SystemOneBench`](../../apple/Apps/SystemOneBench/README.md).
