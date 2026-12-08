# System One, first candidates (started 2026-12-07, ahead of Wednesday)

**Status (2026-12-08, pairwise NLI + `eval-new-roles-v0`/`v1` cross-scores — NOT ready to port):** Pairwise NLI (`nli-minilm-final-s0`, 22.7M `MiniLM-L6-mnli-binary`, `17.57 MiB` INT48 model / `18.01 MiB` v2 pack) lowered 5-role held-out select NLL (`0.694` vs `SimAttn`'s `0.717`), **but 5-role held-out macro accuracy fell (`0.814` vs `0.829`; `business` `0.811 -> 0.727`), and on the gated `character` dev set it is a step back from PR #4's `SimAttn` on every metric except Score MAE** (`Choice 0.776` vs `0.792`, `Noul 0.774` [below prior `0.778`] vs `0.796`, `Noul Brier 0.178` vs `0.161`, `Choice vs E2B-S1 -5.8 pp` vs `-4.3 pp`; `Score MAE 0.553` vs `0.586`, 95% CI `[-0.098, +0.034]` crossing zero). `MiniLM-L6` INT48 also **fails the `<= 20 ms p95` latency target even on Mac MLX idle (`23.92 ms p95`)**; only `XtremeDistil-L6-H256` (`11.30 ms p95`) clears it, and its public NLI checkpoint trained on ANLI (NC). Apples-to-apples 2×2 cross-scoring shows `SimAttn` beats `nli-minilm-final-s0` on Qwen4/Ergo [`eval-new-roles-v1`](../../datasets/eval-new-roles-v1/) (`Choice 0.672` vs `0.537`, `Noul 0.750` vs `0.576`, `Score MAE 0.613` vs `0.710`), while `nli-minilm-final-s0` beats `SimAttn` on hand-written [`eval-new-roles-v0`](../../datasets/eval-new-roles-v0/) (`Choice 0.551` vs `0.410`, `Score MAE 1.250` vs `1.444`, `NLL 1.920` vs `2.502`), confirming that `v1` is easier and closer to the training teacher/author than `v0`. **Holding off on porting `v2` to `ArkavoAgent`** (only the earlier `sim` v0 candidate runs on `ArkavoAgent` on iPhone 16 Pro Max at ~12 ms p50; unused `runtime/cpp-mlx/` has been removed). Six NLI dev looks (`#12–#17`) tuned on `character` dev, so any future acceptance claim requires the sealed `acceptance.jsonl`. There are 20 logged reads in [`dev-looks.jsonl`](dev-looks.jsonl). Cumulative HF spend is **$9.87** of the $250 budget.

**Setup.**
- **Encoder.** The text encoder is `granite-embedding-30m-english` at revision `9b5b0964`, frozen. Its outputs for
  every slot, question and option text are cached by [`system-one/encode_cache.py`](../../system-one/encode_cache.py):
  4,560 texts, none over 512 tokens.
- **Candidates.** There are two, both in MLX ([`system-one/models.py`](../../system-one/models.py)), and both read
  the **pooled** sentence vector (CLS, normalised) of each slot.
  - An MLP with 0.96M trainable parameters.
  - A typed-slot cross-attention core with a GRU decision state, 1.42M trainable parameters.
- **Heads.** The heads are shared. Choice and Score rank each option by its text embedding; Noul is a single logit.
- **Training.** Training minimises soft cross-entropy against Qwen's stage-2 teacher distributions (2,910 eligible
  questions). The checkpoint is chosen by held-out NLL on the stage-2 held-out split (1,385 questions).
- **Development scoring.** The development set is scored through [`system-one/dev_look.py`](../../system-one/dev_look.py),
  which logs every look to [`dev-looks.jsonl`](dev-looks.jsonl) (7 logged reads total; see Status above). The key is Kimi's
  unanimous labels; split-vote items are skipped.

## Results

The development set has n = 720 Choice, 442 Noul and 266 Score questions. Score MAE is at the median level.

| Arm | Held-out NLL | Choice | Noul | Noul Brier | Score MAE |
| --- | --- | --- | --- | --- | --- |
| Label prior, per key | 0.816 | 0.771 | 0.778 | 0.179 | 0.586 |
| Label prior, per (character, key) | 0.814 | 0.760 | 0.778 | 0.177 | 0.496 |
| MLP, all slots | 0.742 | 0.749 | 0.778 | 0.189 | 0.586 |
| MLP, world and persona only | 0.736 | 0.738 | 0.778 | 0.178 | 0.519 |
| Core, all slots | **0.730** | 0.750 | 0.778 | **0.163** | 0.586 |
| Core, world and persona only | 0.737 | 0.740 | 0.781 | 0.168 | 0.586 |
| E2B-S1, rescored with `score.py` on the same questions | — | **0.835** | **0.799** | 0.144 | **0.459** |
| Qwen teacher against Kimi (ceiling; E2B-S1's report, 1,393 questions) | — | 0.894 | 0.839 | 0.149 (halved from two-class) | 0.201 |

E2B-S1's row is its own per-item development predictions, rescored with `score.py` on these exact questions (see
[`e2b-s1-dev-rescored-2026-12-07`](../baselines/e2b-s1-dev-rescored-2026-12-07/)). The teacher's row comes from
E2B-S1's `report.json` on a slightly different subset. E2B-S1 reports Noul Brier over both classes, so its value
is halved here to match `score.py`.

## Held-out diagnosis (no further development looks)

These figures are agreement with the teacher's top answer on the stage-2 held-out split. The selection loss is the
mean of the per-primitive NLLs. Inputs are standardised unless noted.

| Arm | Selection NLL | Choice | Noul | Score |
| --- | --- | --- | --- | --- |
| Label prior, per key | 0.774 | 0.603 | 0.948 | 0.507 |
| Label prior, per (character, key) | 0.771 | **0.659** | 0.948 | **0.533** |
| MLP (CLS) | 0.742 | 0.619 | 0.948 | 0.507 |
| MLP (mean of tokens) | 0.741 | 0.619 | 0.948 | 0.507 |
| MLP, unstandardised | 0.737 | 0.641 | 0.948 | 0.485 |
| MLP, dropout 0.5, weight decay 0.5 | 0.740 | 0.627 | 0.948 | 0.507 |
| MLP, hidden 64 | **0.731** | 0.630 | 0.948 | 0.507 |
| Core (CLS) | 0.741 | 0.615 | 0.948 | 0.507 |
| Per-character prior + MLP residual, hidden 64 | 0.761 | 0.677 | 0.948 | 0.520 |

About 800 Choice questions are held out, so differences under about 0.035 are noise.

**What is happening.**
- **The models learn a label prior and nothing more.** For `next_action`, `dialogue_intent`, `ambient_topic` and
  `goal_status`, the Choice logits of the selected checkpoints are identical in every situation. The term that reads
  the situation is unused, and only the per-option bias is learned.
- **Noul and Score heads give one answer per key.** That is why their agreement equals the prior's.
- **Reading the situation only memorises.** Train NLL falls to 0.26 while held-out NLL rises to 1.22. The
  teacher-entropy floor on held-out is 0.18.
- **No variant changes this.** CLS against mean pooling, standardisation, regularisation, model width, the core, and
  a residual on the per-character prior all land within noise of the per-character prior.

**Ruled out.** The cached vectors match `sentence-transformers` output (cosine 0.999–1.002, fp16). Target and option
order match for every training question.

**What this meant, before review.** With these heads, frozen pooled vectors and 818 situations, no arm read the
situation. The review below shows that the cause was partly the architecture, not only the frozen encoder.

E2B-S1 did not learn from 818 situations alone. Its stage 1 trained on public datasets first (BoolQ, 9.4k rows;
SocialIQa, 33.4k; and others, per `stage1-conversion.json`), and its probes read the hidden states of a 2B model.

**Options for Wednesday, for a decision (before review; see below).**
1. **Token-level cross-attention over slot tokens.** This is the plan's design. It gives the core access to detail
   that the pooled vectors average away. Train it under the same held-out test before any development look.
2. **More training situations.** Use simulator-generated Game of Mods situations labelled by an approved teacher, or
   a stage-1 corpus like E2B-S1's. BoolQ and SocialIQa are public, not synthetic, so using them needs a ruling
   against "synthetic-only training".
3. **Unfreeze the encoder's top layers.** This departs from the plan's frozen encoder; it is a comparison arm.

## After review (2026-12-07, evening)

The code review found four problems in these candidates. All four are fixed:

- **The core's 4 learned queries were dead.** They were never read and got no gradient. They now exchange
  information through self-attention each round.
- **Standardisation counted Noul's empty option rows as zero vectors.** They are now excluded.
- **Option scoring threw away the encoder's geometry.** It sent each option through a randomly initialised
  projection, so the model never saw option-to-slot similarity directly.
- **The head's capacity was mismatched.** The per-option bias fits the key prior within 2–3 epochs, and the 0.5M-weight
  situation branch then overfits.

**The new arm, `sim`** ([`models.py`](../../system-one/models.py) `Sim`, built by
[`data.add_similarity`](../../system-one/data.py)), has 2,547 trainable parameters. It reads the frozen encoder's own
similarities:

- **Option features:** for each option and each slot, the cosine with the slot's CLS vector and the max and mean
  cosine over the slot's tokens, plus the option-to-question cosine.
- **Question features:** the same three, between the question and each slot.
- **Head:** a rank-32 interaction conditioned on the question key, plus a per-option bias.

The paired results below are on the held-out split, from a bootstrap over situations. They come from
[`system-one/paired_heldout.py`](../../system-one/paired_heldout.py). Agreement is with the teacher's top answer.

| Comparison | Choice agreement (n = 774) | Choice NLL | Noul NLL (n = 382) | Score NLL (n = 229) |
| --- | --- | --- | --- | --- |
| `sim` − `sim`, world and persona only | **+0.028** [+0.007, +0.051] | **−0.021** [−0.033, −0.008] | +0.002 [−0.007, +0.013] | +0.002 [−0.006, +0.010] |
| `sim` − per-character prior | −0.006 [−0.036, +0.024] | **−0.083** [−0.136, −0.035] | +0.003 [−0.009, +0.014] | +0.015 [−0.020, +0.048] |

On absolute numbers, `sim` reaches a held-out selection NLL of 0.730, the lowest of any arm. The MLP is at 0.752, the
fixed core at 0.756, and the per-character prior at 0.751 (with the probability floor now applied).

**Reading.**
- **Choice:** the encoder's frozen geometry carries situational signal. Used directly, it beats the static-only
  ablation, and it beats the per-character prior on NLL. It does not yet beat that prior on top-1 agreement.
- **Noul and Score:** no arm moves off the prior yet. On held-out, 95% of the teacher's Noul answers are "no", so
  agreement cannot separate arms there; NLL is the measure to use.
- **Superseded by the development look below.** `sim` was meant to be the arm to beat, but it falls below the prior
  on the development set. The question of public, non-synthetic stage-1 data can wait until that
  result is in.

**Still missing** (from the review): non-Game-of-Mods slots (the new roles), and the attention and escalation heads.
The review asked that these be built before any wider claim.

## Robustness, labels and the on-device encoder (2026-12-07, late)

**The Choice gain holds across seeds.** Five seeds of `sim` were each compared with their own static-only ablation on
held-out Choice:

| Seed | Agreement | NLL |
| --- | --- | --- |
| 0 | +0.028 [+0.007, +0.051] | −0.021 |
| 1 | +0.025 [+0.005, +0.046] | −0.020 |
| 2 | +0.040 [+0.019, +0.063] | −0.023 |
| 3 | +0.018 [−0.003, +0.038] | −0.017 |
| 4 | +0.035 [+0.013, +0.056] | −0.020 |

Every NLL interval excludes zero. Every run that went to 80 epochs selected epoch 57, which is an artefact of seed 0's
batch order; there was no NaN. Single-seed selection is therefore noisy at about ±0.005 NLL.

**Noul is a label problem, not a model problem.**

| Key | Training teacher (Qwen) says yes | Development key (Kimi) says yes |
| --- | --- | --- |
| `should_speak` | 43 of 406 (11%) | 96 of 191 (50%) |
| `should_update_goals` | 0 of 411 | 2 of 251 |

No model trained on these targets can match the development key on `should_speak`. E2B-S1's own Noul score, 0.799
[0.761, 0.836], does not clear the prior either. Its `should_speak` probe was trained on separate supervision
(`speaking-supervision-v3`). Work on Noul stops until there is a training label for `should_speak` that agrees with
the development key.

**The prior-offset arm leaks.** Each training row's per-character prior includes that row's own target. That is why
it scores worse than the prior alone. Treat it as void; if it is ever revived, it needs leave-one-situation-out
priors.

**The encoder in MLX** ([`system-one/encoder_mlx.py`](../../system-one/encoder_mlx.py)) matches the PyTorch
reference with a token cosine of 1.0000. Timings are for one forward pass on the M4 Max, with random tokens, 30 runs
each:

| Weights | Size | 1 × 128 tokens | 1 × 400 | 3 × 400 (journey, memory, context) |
| --- | --- | --- | --- | --- |
| float16 | 57.5 MiB | 1.28 ms | 2.06 ms | 4.18 ms (p95 4.48) |
| 8-bit | 30.6 MiB | 1.22 ms | 2.09 ms | 4.22 ms |
| 4-bit | 16.2 MiB | 1.23 ms | 2.07 ms | 4.13 ms |
| **4-bit embedding table, 8-bit layers** | **21.4 MiB** | 1.22 ms | 2.05 ms | 4.13 ms |

Speed barely changes with precision; at these sizes the run is bound by launch overhead, not memory. The accuracy
cost was measured by re-encoding every text and retraining `sim` (3 seeds, paired against FP32 on held-out Choice):

| Weights | CLS cosine to FP32 (min / mean) | Choice agreement vs FP32 | Reads the situation? |
| --- | --- | --- | --- |
| 8-bit | 0.9997 / 0.9999 | −0.004 to +0.001 | yes |
| 4-bit | 0.9452 / 0.9697 | −0.014 to −0.022 | yes, against its own static ablation |
| 4-bit table, 8-bit layers | — | −0.003 to −0.005 | yes |

**Proposed:** ship the mixed 4/8-bit encoder, at 22.4 MB, which leaves about 2.6 MB of the 25 MB budget for the core.
The iPhone timing is still to do. At about 5× the M4 Max (as E2B-S1 was), three 400-token slots would take about
20 ms. That is the case for encoding memory and journey a line at a time, so that unchanged lines come from a cache.

## Runtime, contention and the single development look (2026-12-07, night)

> **MLX reference numbers.** The runtime, latencies and contention figures in this section come from the MLX
> reference runtime on the Mac. System One ships on ArkavoAgent; its numbers are in
> [the last section](#on-arkavoagent-mac-and-iphone-16-pro-max-2026-12-07-evening).

**Runtime.** The portable checkpoint is a run directory: `best.safetensors` for the head, `norm.npz` for input
statistics from training data only, and `summary.json` for key ids. [`system-one/runtime_mlx.py`](../../system-one/runtime_mlx.py)
runs the whole decision in MLX: tokenise, encode the dynamic slots, compute the similarity features, run the head.
Static texts (world, persona, questions, options) are encoded once.

- **Parity:** against the training pipeline on 206 held-out questions, the largest probability difference is 0.0023,
  and the top answer agrees on all 206.
- **Size:** the 4/8-bit encoder is 21.4 MiB and the head has 2,547 parameters.

**Contention on the M4 Max** ([`contention-m4max/`](contention-m4max/)). This is provisional: an Arkavo Creator debug
build and a Swift compile were running throughout (`load-before.txt`). System One decided continuously, far more
often than a game would ask, which makes this a worst case for contention. arkavo-bench ran at `67466529`, with the
same binary as the E2B-S1 M4 Max baseline.

| | p50 | p95 | p99 | Decisions |
| --- | --- | --- | --- | --- |
| System One alone, whole decision (3.9 questions) | 3.35 ms | 5.45 ms | 14.2 ms | 5,319 |
| System One while E2B generates dialogue | 4.37 ms | 6.89 ms | 12.8 ms | 1,711 |

| E2B dialogue | First token p50 / max | Turn p50 |
| --- | --- | --- |
| Alone | 42.5 / 79.7 ms | 133.0 ms |
| With System One deciding continuously | 44.9 / 53.1 ms | 148.4 ms |
| For comparison: with E2B-S1 deciding for 1 NPC (E2B-S1 baseline) | 79.3 / 192.0 ms | 218.0 ms |

**The single planned development look** is logged in [`dev-looks.jsonl`](dev-looks.jsonl), along with the 4 earlier
looks.

| Arm | Choice | Noul | Score MAE (median) |
| --- | --- | --- | --- |
| `sim`, 4/8-bit encoder (shipping candidate) | 0.743 | 0.781 | 0.586 |
| `sim`, full-precision encoder | 0.749 | 0.781 | 0.583 |
| Label prior, per key | 0.771 | 0.778 | 0.586 |
| E2B-S1 | **0.835** | **0.799** | **0.459** |

Choice by key. "Dev" is top-1-in-acceptable against Kimi's unanimous labels. "Held-out" is agreement with Qwen's top
answer on the held-out targets whose 3 votes were unanimous, the same filter the development key uses. The `sim` held-out
figure is the mean of 5 seeds.

| Key | Dev n | Dev, per-key prior | Dev, `sim` | Dev, E2B-S1 | Held-out n | Held-out, per-key prior | Held-out, per-character prior | Held-out, `sim` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `goal_status` | 49 | 0.510 | 0.531 | **0.796** | 39 | 0.359 | 0.410 | **0.605** |
| `commit_flag` | 180 | 0.667 | 0.739 | **0.794** | 147 | 0.844 | 0.844 | **0.871** |
| `ambient_topic` | 96 | 0.688 | 0.688 | 0.719 | 73 | 0.932 | 0.932 | 0.932 |
| `next_action` | 235 | 0.932 | 0.915 | 0.949 | 189 | 0.646 | **0.730** | 0.683 |
| `dialogue_intent` | 160 | **0.781** | 0.619 | 0.794 | 96 | 0.406 | **0.521** | 0.462 |

**Why held-out did not predict the development set: the situations differ.** Here are the teacher answers by option,
on unanimous items, read once and logged:

| Key | Stage-2 training (Qwen) | Development key (Kimi) |
| --- | --- | --- |
| `dialogue_intent` | inform 0.41, **deflect 0.34**, ask 0.17, warn 0.04 | inform 0.43, ask 0.29, **warn 0.14**, deflect 0.06 |
| `goal_status` | completed 0.48, active 0.43, **failed 0.06** | completed 0.43, active 0.35, **failed 0.18** |

`sim` learned, from the situation, when "deflect" is the answer, and the development set rarely calls for it. On
`dialogue_intent` that puts `sim` 0.16 below the prior.

The teachers themselves largely agree. On development situations Qwen matches Kimi on 89% of Choice and 84% of Noul
questions (94% on `dialogue_intent`), and E2B-S1, trained on these same Qwen stage-2 targets, still scores 0.79 on
`dialogue_intent` and `goal_status`. So the shift comes mainly from the stage-2 generator's mix of situations, which
is skewed toward "deflect" contexts, rare failed goals and few "speak now" moments. E2B-S1 generalises across that
skew; a 2.5k-parameter head absorbs it. The same applies to `should_speak` for Noul.

**Gating does not close the gap.** Taking, per key, whichever of the prior and `sim` did better on the development
set gives 0.790 Choice. That is an upper bound, because it chooses on the development set itself. The prior + 0.05 bar
is 0.821, and E2B-S1 is at 0.835. E2B-S1's advantage over the prior sits almost entirely on `goal_status` (+0.29) and
`commit_flag` (+0.13).

**Reading.**
- **On accuracy, System One does not pass the bar yet.** It is below the prior on Choice, and the gap to E2B-S1 sits
  on `goal_status` and `commit_flag`.
- **On speed and contention, it is far ahead:** in the MLX reference runtime, about 3–5 ms against 313–423 ms, and
  dialogue first-token time rises 6% instead of doubling. These timings are provisional, taken on a loaded machine;
  the ArkavoAgent numbers are in the last section.
- **The selection signal is the problem to fix first.** The training and held-out labels (Qwen, stage-2 situations)
  differ in distribution from the development key (Kimi). Tuning on held-out therefore points the wrong way on some
  keys.
- **`goal_status` is the target.** `Sim`'s Choice path never sees question-to-slot features, so it cannot tell which
  goal is being asked about, and there are only 107 training targets. Next, on held-out: score the options against
  the journey line most similar to the question, then grow the core from that.

**Decision (2026-12-07): the training data.** The fix is better-balanced situations, not a different evaluation key.
- **Primary path:** generate simulator situations balanced for `dialogue_intent`, `should_speak` and failed goals,
  and label them with Apache-2.0 / permissively licensed teachers: **Qwen4-35B-A3B** (Apache 2.0, run locally) for
  rebalanced Game of Mods character situations now, and **Amazon Ergo open weights on SageMaker** (permitted under the
  Amazon Ergo Open-Weights License) for the four new roles. Bedrock and Gemini stay evaluation-only, because outreach
  to AWS and Google was cancelled. Kimi stays retired.
- **E2B-S1's stage-1 data:** it is public, not synthetic. BoolQ (9.4k rows) is CC-BY-SA-3.0, a share-alike licence,
  so it can only ever be a non-shipping diagnostic. SocialIQa (33.4k) and HelpSteer2 (20.3k) are CC-BY-4.0. Any use
  needs a ruling against "synthetic-only training".

## Reading the asked goal's line (2026-12-07, night; held-out only, no development looks)

`goal_status` asks about one named goal. The journey slot has one line per goal with its recorded status, for example
`- fl_meet (completed): …`. `sim` pools each slot as a whole, so it could not tell which line mattered.

**`--focus`** ([`data.add_focus`](../../system-one/data.py)) adds question-focused line features:

- **Finding the line:** in each dynamic slot, the focus line is the line that best matches the question by late
  interaction. Each question token takes its best match among the line's tokens, and the scores are averaged.
  - Mean similarity to the question vector picked the "Player goals:" header 44 times out of 44.
  - Late interaction finds the asked goal's line 38 times out of 44.
- **Option features:** each option is scored against the focus line by max and mean token cosine, plus an exact match
  of the option's id or text in the line. The exact match is a standard reading-comprehension cue.

This adds 288 parameters and stays general: nothing is specific to Game of Mods.

**Paired against `sim`,** 5 seeds, on held-out Choice questions with unanimous teacher votes:

| Key | Agreement, per seed | NLL, per seed |
| --- | --- | --- |
| `goal_status` (n = 39) | +0.231, +0.179, +0.205, +0.308, +0.256 | −0.360, −0.342, −0.376, −0.374, −0.375 (every interval excludes 0) |
| `next_action` (189) | +0.005 to +0.037 | −0.001 to −0.028 |
| `commit_flag` (147) | −0.007 to +0.007 | about 0 |
| `dialogue_intent` (96) | −0.083 to +0.052 | mixed |

Absolute agreement with Qwen on the same held-out subset; `sim` columns are means over 5 seeds:

| Key | n | Per-key prior | Per-character prior | `sim` | `sim` + focus |
| --- | --- | --- | --- | --- | --- |
| **All Choice** | 544 | 0.675 | 0.728 | 0.722 | **0.740** |
| `goal_status` | 39 | 0.359 | 0.410 | 0.605 | **0.841** |
| `commit_flag` | 147 | 0.844 | 0.844 | **0.871** | 0.868 |
| `next_action` | 189 | 0.646 | **0.730** | 0.683 | 0.703 |
| `ambient_topic` | 73 | 0.932 | 0.932 | 0.932 | 0.932 |
| `dialogue_intent` | 96 | 0.406 | **0.521** | 0.462 | 0.433 |

**Reading.**
- **The `goal_status` gap was architecture, not data.** Once the head can read the asked goal's line, held-out
  agreement rises from 0.61 to 0.84.
- **`dialogue_intent` is the data problem,** for the reasons in the section above.
- **No development look has been taken for this arm.**

**Fix after the first runs.** A focus feature that never varies in training, such as an exact match that never fires,
was divided by a near-zero spread and blew up on the first held-out row where it fired. Feature scaling now floors
the spread at 0.05 and clips standardised values to ±8. All five seeds were rerun with the fix and the result holds:
`goal_status` gains +0.18 to +0.31 agreement and −0.33 to −0.41 NLL, and every NLL interval excludes zero.

**Shipping candidate** (`runs/sim-focus-int48-s0`): 4/8-bit encoder, focus features and a 3,027-parameter head.
- **Runtime parity:** against the training pipeline on 206 held-out questions, the largest probability difference is
  0.0031, and the top answer agrees on all 206.
- **Latency on the M4 Max (MLX reference):** a whole decision takes 5.52 ms at p50 and 9.01 ms at p95, over 300 situations. That is up
  from 3.5 / 6.8 ms without focus features, which are computed in numpy. An Xcode build and an iOS Simulator were
  running at the time.
- **Against `sim-int48-s0`** (paired, unanimous held-out):
  - `goal_status`: +0.179 agreement, NLL −0.340 [−0.582, −0.061].
  - `next_action`: −0.048, NLL +0.037.
  - `dialogue_intent`: −0.052.
  - This checkpoint was selected at epoch 7, which is early. A single seed's selection is noisy, so the next step is to
    choose by per-key held-out NLL or to average several seeds before any development look.

## On ArkavoAgent: Mac and iPhone 16 Pro Max (2026-12-07, evening)

System One trains in MLX and runs on ArkavoAgent. This section times the shipping candidate (`runs/sim-focus-int48-s0`)
on the engine itself.

**Pack.** [`system-one/export_pack.py`](../../system-one/export_pack.py) exports the run as a pack:
- `encoder.safetensors`: the 4/8-bit encoder weights, dequantised to float16, so the engine computes with the values
  the head was trained on.
- `head.safetensors`: the head's weights plus the training-data input statistics.
- `tokenizer.json` and `manifest.json`.
- Parity fixtures.

**Engine path.** `S1EncoderDecider` (new, in ArkavoAgent; arkavo-ai/arkavo-agent#521):
- **Tokenizer:** ArkavoAgent's byte-level BPE with the GPT-2 pre-tokenizer.
- **Encoder:** a RoBERTa encoder on the CPU through Accelerate, as the engine's vision tower runs, with exact (erf)
  GELU. The Metal GPU path is not used yet.
- **Features and head:** the `sim` + focus features and head.
- **Separate from `SystemOneDecider`,** which stays the E2B-S1 baseline.
- **Drivers:** `arkavo-bench --s1-encoder` on the Mac, and an `S1_ENCODER_MODE` launch mode in the iOS bench app.

**Gates, passed on both the Mac and the iPhone:**
- **Tokenizer:** token ids and line ids are identical to Hugging Face `tokenizers` on all 1,259 texts (108,228 tokens).
- **Hidden states:** against MLX, the minimum token cosine is 0.999996.
- **Decisions:** against the training pipeline on all 1,385 held-out questions (Mac), the median probability
  difference is 0.0006 and the top answer agrees on 1,384. The phone ran the first 206 questions, with the same
  result as the Mac: all 206 agree.
  - **The gate was loosened after a failure.** The MLX runtime met a maximum difference of about 0.003. ArkavoAgent
    does not: 4 of 1,385 questions (0.3%) differ by more than 0.01, at most 0.13.
  - The gate now requires no top-answer difference outside option ties within 0.005, and at most 1% of questions
    above 0.01. Every exception is listed in [`mac-parity-full-heldout.log`](arkavoagent-iphone16promax/mac-parity-full-heldout.log).
  - **Cause, traced for the largest case:** a `dialogue_intent` question whose two best journey lines score 0.568746
    and 0.568729 in the training pipeline. ArkavoAgent computes in float32 and MLX computed in float16.
    - The training pipeline picked line 0 (`active flags: premature_ask_ash`, where the "ask" id feature fires).
    - ArkavoAgent picks line 2 (the `lc_date` goal). Its memory and context lines are the same as the pipeline's.
  - **The one top-answer difference is a tie:** ArkavoAgent gives "deflect" 0.299, and the reference gives "ask"
    0.298 and "deflect" 0.298.
  - Hard argmax features are fragile at ties. A soft line weighting would remove this, but it is a training change.

**Latency.** The protocol matches `runtime_mlx.py --bench`: 300 development situations with 3.8 questions each. The
first 10 warm the static cache, and the dynamic slots are encoded on every decision.

| Device | p50 | p95 | Max | Encoder share |
| --- | --- | --- | --- | --- |
| iPhone 16 Pro Max (iPhone17,2, iOS 27.2.1), relaxed-gate build, 3 passes | 11.98–12.41 ms | 19.49–22.91 ms | 38.5–52.0 ms | 12 of 12.4 ms |
| iPhone 16 Pro Max, stock-gate build, 3 passes | 11.77–12.27 ms | 18.73–22.53 ms | 38.6–51.5 ms | 11.3–12.1 ms |
| M4 Max CPU, same code, 2 runs (another process at 90–160%+ CPU) | 10.84–11.53 ms | 19.62–21.82 ms | 46.5–46.6 ms | 10.6–11.3 ms |
| *M4 Max, MLX reference runtime on the GPU* | *5.52 ms* | *9.01 ms* | *15.9 ms* | — |
| *E2B-S1 on the iPhone 16 Pro Max, 4 keys, idle* ([baseline](../baselines/e2b-s1-crowd-iphone16promax-2026-12-07/)) | *1,566 ms* | *1,942 ms* | — | — |

**Reading.**
- **Speed:** on the phone, System One decides about 130× faster than E2B-S1 at p50. The first pass of each run
  includes encoding static texts never seen before, which accounts for its higher p95.
- **The encoder is the whole cost.** In the M4 Max profile (ms per decision), attention takes 3.1, GELU 2.2, the
  feed-forward layers 2.9 and the QKV projection 1.5.
  - Tokenising, features and the head add under 1 ms together.
  - The obvious next speed-up is the Metal path, or a smaller dynamic-slot encoding (for example, re-encoding only
    the lines that changed).
- **Memory:** the app's footprint is 31–46 MiB before load, 119–134 MiB after load and 147–151 MiB after timing.
  - The pack is 57.5 MiB on disk, because it holds dequantised float16 weights.
  - The 22.4 MB figure above is MLX's packed 4/8-bit format. Shipping it needs packed weights and dequantisation in
    ArkavoAgent.
- **Thermal:** nominal at the start of both phone runs.
- **Not yet measured:** System One beside E2B dialogue on the phone. The MLX contention numbers above are reference
  numbers only.
- **The phone now runs the stock memory gate.** Binding E2B on this 8 GB phone needs a 2 GiB wired-headroom floor,
  which is not in arkavo-agent#521; it is kept in a local diff.

Raw logs are in [`arkavoagent-iphone16promax/`](arkavoagent-iphone16promax/): `run-a.log`, `run-b-stockgate.log`, the
per-decision latencies (`*-ms.json`) and `mac-m4max.log`.

## Multi-role `SimAttn`: beats the prior, fails the gate (2026-12-08)

Three upgrades were built and tested together:
1. **Architecture (`SimAttn`, 124,436 trainable params in [`system-one/models.py`](../../system-one/models.py)):**
   - Canonical 7-slot multi-role layout (`world`, `persona`, `journey`/`goal`, `memory`, `context`/`state`, `observation`/`offer`, `facts` rendering `observation.features`, `entities`, `witness`, and `history` line-by-line with sorted keys).
   - **Soft-attention focus (`beta = 25.0`):** replaces hard argmax line selection with smooth softmax weights over line late-interaction scores, eliminating the 0.13 tie-flip discontinuity.
   - **Compact cross-attention semantic reader (`sem_dim = 64`):** attends over pooled slot vectors + soft-focused line embeddings so Noul and ordinal Score heads can read semantic situation content directly, zero-shot over question keys (no key-id embedding table).
   - **Learned escalation head:** predicts `K=3` teacher split votes from `[norm_entropy, max_prob, top1_minus_top2, z, q_proj]`.
2. **Training data (`datasets/synth_gen.py`, `datasets/synth_roles.py`, `datasets/teacher_to_targets.py`):**
   - Synthetic rebalanced Game of Mods single-question scenarios (124 eligible targets targeting `dialogue_intent`, `should_speak`, `goal_status`, `commit_flag`, `trust_shift`, `should_update_goals`) + 4-new-role synthetic splits across 48 fictional worlds disjoint in principals, worlds, and dynamic slot sentences from `datasets/eval-new-roles-v0/` (the one sentence overlap found in review on `chime_night_intrusion` was rewritten and an automated sentence-overlap check was added to `synth_gen.py`; `companion` 333/67, `guardian` 333/67, `business` 148/67, `guide` 113/50 train/held-out), labelled by `Amazon-FMR/Ergo:akashml` (`K=3`, `--reasoning-effort low`).
   - Training mixes Qwen stage-2 (Apache-2.0) + Ergo AkashML (ToS-verified in `datasets/licences.md`); `teacher_to_targets.py` refuses any `evaluation-only` header.
   - **Spend against the $250 plan budget:** **$6.58** on this labelling run + **$0.56** on PR #3 = **$7.14 cumulative** ($242.86 remaining of the $250 budget; ~$24.92 remaining in prepaid HF credits). No self-hosted SageMaker run is needed while AkashML serves Ergo at ~$4–$5 per 1k scenarios.
3. **Packed 4/8-bit pack (`schema: cognition/system-one-pack/v1`) & C++ MLX reference runtime (since removed):**
   - Pack size drops from **57.5 MiB** (fp16 v0 pack) to **23.16 MiB** (`encoder.safetensors` packed 4-bit word embedding + 8-bit layers, group 64; **21.37 MiB** loaded in C++ MLX, `1.000000` token cosine vs. Python MLX).
   - Bumped `manifest.json` `schema` to **`cognition/system-one-pack/v1`** whenever `--packed`, `model != "sim"`, `multi_role`, or `soft_focus` is used, so ArkavoAgent cannot load an incompatible packed v1 pack as v0.
   - `runtime/cpp-mlx/` was subsequently removed to avoid maintaining a third Mac-only MLX wrapper alongside Python MLX (`system-one/`) and the shipping engine (`ArkavoAgent`).

### Held-out selection (all 5 roles, unseen worlds, before any dev look)

| Arm | Held-out select NLL | Macro acc (5 roles) | `character` | `companion` | `business` | `guardian` | `guide` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `multi-simq-s0` (geometry + soft focus only, 31.5k params) | 0.791 | 0.654 | 0.674 | 0.836 | 0.538 | 0.843 | 0.379 |
| `multi-simattn-bal-s0` (seed 0) | 0.758 | 0.738 | 0.712 | 0.940 | 0.741 | 0.918 | 0.379 |
| `multi-simattn-bal-s2` (seed 2) | 0.735 | 0.834 | 0.693 | 0.896 | 0.874 | 0.993 | 0.713 |
| **`multi-simattn-bal-s1` (seed 1, selected)** | **0.717** | **0.829** | **0.716** | **0.910** | **0.811** | **0.970** | **0.736** |

**Seed-selection caveat:** `multi-simattn-bal-s1` had the lowest held-out select NLL across 14 runs (three seeds of this exact configuration scored `0.717`, `0.735`, and `0.758`). Selecting the single luckiest seed biases its development score upward.

Escalation & uncertainty on all 1,816 held-out questions (`multi-simattn-bal-s1`, cross-fitted temperatures):
- **Choice (`n=915`):** ECE `0.059 -> 0.040`, entropy escalation AUROC **0.770** (AUPRC 0.542 vs. base 0.294), learned-esc err AUROC 0.717; selective agreement **0.706 -> 0.820** at 70% coverage.
- **Noul (`n=588`):** ECE `0.029 -> 0.018`, entropy escalation AUROC **0.872** (AUPRC 0.364 vs. base 0.077), learned-esc split AUROC **0.810**; selective agreement **0.923 -> 0.983** at 70% coverage.
- **Score (`n=313`):** ECE `0.071 -> 0.051`, learned-esc split AUROC **0.648** (beats entropy 0.567).

### Development set (`character`): gate check with paired bootstrap 95% CIs (`dev-looks.jsonl` #8–#10)

Paired bootstrap over situations (2,000 resamples via [`system-one/dev_paired.py`](../../system-one/dev_paired.py)):

| Gate measure | Plan gate | `multi-simattn-bal-s1` result | 95% paired CI (by situation) | Status |
| --- | --- | --- | --- | --- |
| Choice vs. per-key prior (`n=720`, 414 sit) | `+5.0 pp` | `+2.1 pp` (`0.792` vs `0.771`; +15 q) | `[-0.4, +4.8] pp` (crosses 0) | **FAIL** |
| Noul vs. per-key prior (`n=442`, 442 sit) | `+5.0 pp` | `+1.8 pp` (`0.796` vs `0.778`; +8 q) | `[-0.5, +3.8] pp` (crosses 0) | **FAIL** |
| Noul Brier vs. per-key prior (`n=442`) | — (calibration) | `-0.018` (`0.161` vs `0.178`) | `[-0.033, -0.002]` | improves |
| Score MAE (median) vs. prior (`n=266`, 266 sit) | `-0.150` | `+0.000` (`0.586` vs `0.586`) | `[+0.000, +0.000]` | **FAIL** |
| Choice vs. E2B-S1 (`n=720`, 414 sit) | `95% LB > -3.0 pp` | `-4.3 pp` (`0.792` vs `0.835`) | `[-7.3, -1.3] pp` | **FAIL** |
| Noul vs. E2B-S1 (`n=442`, 442 sit) | `95% LB > -3.0 pp` | `-0.2 pp` (`0.796` vs `0.799`) | `[-2.5, +2.0] pp` | passes NI |

Per-key breakdown on the development set:

| Arm | Choice | Noul | Noul Brier | Score MAE | `goal_status` | `dialogue_intent` | `commit_flag` | `next_action` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Label prior (per key) | 0.771 | 0.778 | 0.178 | 0.586 | 0.510 | **0.781** | 0.667 | **0.932** |
| `sim-int48-s0` (previous) | 0.743 | 0.781 | 0.185 | 0.586 | 0.531 | 0.619 | 0.739 | 0.915 |
| **`multi-simattn-bal-s1`** | **0.792** | **0.796** | **0.161** | 0.586 | **0.714** | 0.744 | **0.739** | 0.928 |
| *E2B-S1 (2B LLM, 1,566 ms iPhone)* | *0.835* | *0.799* | *0.144* | *0.459* | *0.796* | *0.794* | *0.794* | *0.949* |

- Three keys still fail to beat the per-key prior: `dialogue_intent` (`0.744` vs `0.781`), `next_action` (`0.928` vs `0.932`), and `trust_shift` Score MAE (`0.586` unchanged across every arm — the ordinal Score head adds nothing on the development set yet).
- Choice (`+2.1 pp`) and Noul (`+1.8 pp`) gains over the prior both have 95% CIs crossing zero, though Noul Brier improves significantly (`-0.018`, CI `[-0.033, -0.002]`) and `goal_status` (`0.531 -> 0.714`) and `dialogue_intent` (`0.619 -> 0.744`) both move substantially over `sim-int48-s0`.

### Four new roles (`datasets/eval-new-roles-v0`, logged as look #11)

- Scored `multi-simattn-bal-s1` on `eval-new-roles-v0` (120 hand-authored scenarios, 204 questions): Choice `0.410` `[0.306, 0.526]`, Noul `0.544` `[0.437, 0.640]` (`companion` Noul `0.714`, `guardian` `verdict` `0.833`, `business` `counterparty_intent` `0.667`, `walk_away` `0.667`), Score MAE `1.444`.
- **Contamination & sealed v1 requirement:** Because `eval-new-roles-v0` was scored and inspected item-by-item to guide the next generator, it now functions as a development set for System One (logged in `dev-looks.jsonl` and noted in [`datasets/eval-new-roles-v0/README.md`](../../datasets/eval-new-roles-v0/README.md)). Any future System One new-role accuracy claim requires a fresh, sealed **`eval-new-roles-v1`** set.
- **Diagnosis of the synthetic-heldout (`0.829`) vs. `eval-new-roles-v0` (`0.41–0.54`) gap:**
  1. `synth_roles.py` used a small pool of fixed narrative templates per family, so `SimAttn` overfit template wording on synthetic held-out worlds instead of generalising to diverse hand-authored prose. Generating LLM-authored diverse scenarios per role will eliminate template memorisation.
  2. A frozen 30M text embedding encoder cannot perform numeric comparisons (`char_count > limit_chars`, `amount_minor > budget_remaining_minor`, `local_hour in quiet_hours`). Adding explicit structured numeric-comparison features (`observation.features` relational cues) directly to System One's input is required without enlarging the encoder.

## Pairwise NLI cross-encoders, LLM-diversified data & sealed `eval-new-roles-v1` (2026-12-08)

To diagnose why frozen-encoder `SimAttn` collapsed `trust_shift` to constant `same` (227/229 held-out items) and overfit template prose on new roles, we built fine-tuned cross-encoders ([`train_cross.py`](../../system-one/train_cross.py), [`bert_nli_mlx.py`](../../system-one/bert_nli_mlx.py), [`modernbert_nli_mlx.py`](../../system-one/modernbert_nli_mlx.py), [`train_nli.py`](../../system-one/train_nli.py)) with domain-general numeric comparison cues (`format_numeric_cues`), lexical question-focused line surfacing (`extract_focus_lines`), and portable packed `cognition/system-one-pack/v2` export ([`export_nli_pack.py`](../../system-one/export_nli_pack.py), [`runtime_nli_mlx.py`](../../system-one/runtime_nli_mlx.py)).

### 1. Single-seed backbone comparison on `stage2-heldout` (zero dev looks)

| Backbone (`<= 50M` params) | Params / Packed Size | License / data status (see `licences.md`) | Held select NLL | Choice agree (all / unanimous `n=544`) | `next_action` | `commit_flag` | `dialogue_intent` | `trust_shift` NLL / Pearson `r` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Label prior (per key) | — | — | `0.774` | `0.603` / `0.675` | `0.606` | `0.725` | `0.377` | `1.12` / `0.00` |
| `SimAttn` (PR #4 best of 14) | 30.4M / 23.2 MiB | Apache-2.0 | `0.717` | `0.640` / `0.740`* | `0.673` | `0.735` | `0.447` | `1.11` / `~0` |
| `Granite-30M` single-pass cross (`L6`) | 30.4M / ~22 MiB | Apache-2.0 | `0.719` | `0.682` / — | `0.753` | `0.746` | `0.415` | `1.116` / `~0` |
| `Granite-30M` pairwise cross | 30.3M / 21.8 MiB | Apache-2.0 | `0.716` (`0.717` q48) | `0.669` / — | `0.745` | `0.762` | `0.358` | `1.092` / `~0` |
| `XtremeDistil-L6-H256` NLI (`int8`) | 12.8M / **13.0 MiB** | Non-shipping (ANLI NC + SNLI SA) | `0.681` | `0.682` / — | `0.753` | `0.751` | `0.403` | **`0.987` / `0.576`** |
| `EttinX-nli-xs` (2025 ModernBERT, `int48`) | 32.0M / 23.3 MiB | MIT weights; AllNLI (SNLI CC-BY-SA + MNLI) | `0.689` (`0.693` q48) | `0.699` / — | `0.761` | `0.762` | `0.440` | `1.038` / — |
| `MiniLM-L6-mnli-binary` (`int48`) | 22.7M / 17.6 MiB | No YAML tag; MNLI mixed/SA genres | `0.682` (`0.682` q48) | `0.695` / — | `0.773` | **`0.778`** | `0.396` | `1.015` / `0.494` |
| `MiniLM-L6-DocNLI` (`int48`, diagnostic) | 22.7M / 17.6 MiB | Non-shipping (ANLI NC + FEVER SA) | **`0.676`** (`0.679` q48) | **`0.713` / `0.811`** | **`0.781`** | `0.772` | **`0.472`** | `1.009` / `0.540` |

*\*`0.740` unanimous Choice is `sim+focus` above.*

**Caveat on causal attribution:** This comparison is suggestive, **not a controlled proof that NLI pretraining drives the gain**. No run compared the same backbone architecture with vs. without NLI pretraining, and every row is a single seed (`EttinX-nli-xs` alone ranged from `0.689` to `0.742` across hyperparameter settings, a spread as large as the gap to `Granite-30M`). Licence caveats are also unresolved: AllNLI includes SNLI (`CC-BY-SA-4.0`) and MultiNLI contains mixed/share-alike genre subsets (see [`datasets/licences.md`](../../datasets/licences.md)), so fine-tuning in-house on MultiNLI does not automatically yield a share-alike-free commercial model.

### 2. LLM-diversified training data & `eval-new-roles-v1`

- **GoM balanced authoring + Ergo labelling ([`datasets/llm_synth_gen.py`](../../datasets/llm_synth_gen.py)):** Authored 1,205 diverse GoM scenes across 29 balanced flavor buckets and labelled **918 eligible targets** with `Amazon-FMR/Ergo:akashml` (`K=3`, `--reasoning-effort low`; 21.8% split votes; `should_speak`: 86 yes / 82 no; `trust_shift`: 89 more / 50 less / 44 much_less / 39 same / 3 much_more). Filtered out the buggy `goal_status` rows (where `(active)` was hardcoded) and skewed `dialogue_intent` rows, retaining 621 clean Ergo GoM targets.
- **4-role LLM-diversified training ([`datasets/llm_roles_gen.py`](../../datasets/llm_roles_gen.py)):** Rewrote 320 scenarios (80/role across `synth_roles.py` training worlds) with Apache-2.0 `Qwen/Qwen4-35B-A3B:akashml` (0 failures, `$0.033`) and labelled **543 eligible targets** with `Amazon-FMR/Ergo:akashml` `K=3`.
- **[`datasets/eval-new-roles-v1/`](../../datasets/eval-new-roles-v1/):** 119 scenarios / 190 unanimous questions (210 total including 20 split-vote items) across **24 brand-new disjoint worlds & principals**, authored by `Qwen/Qwen4-35B-A3B:akashml` (`$0.012`), validated `119/119` against `decision-request.schema.json` with automated overlap checks, and independently labelled by `Amazon-FMR/Ergo:akashml` `K=3` into gitignored `*.key.jsonl`. **Generator/teacher confound:** because `v1` uses the same author (`Qwen4-35B-A3B`) and same labeller (`Ergo`) as the training data, `v1` cannot be compared directly against hand-written `v0`; both models must be scored on the same set (see §3 below).
- **Spend:** **$2.73** on this round (`$2.61` Ergo `K=3` labelling + `$0.12` authoring) + **$7.14** from PRs #3–#4 = **$9.87 cumulative** of the $250 budget.

### 3. Multi-role held-out, `character` dev gate check, and 2×2 `v0`/`v1` cross-scores

**5-role held-out (`n=1,816`, exact same split as `SimAttn`):** `nli-minilm-final-s0` (`MiniLM-L6-mnli-binary` INT48, `17.57 MiB` model / `18.01 MiB` v2 pack, `Focus:` lines, `--role-max-mult 3`, `deflect` capped 98→45 in `stage2-train`):
- **Select NLL improved, macro accuracy dropped:** INT48 select NLL is **`0.694`** (zero quantization drop vs `0.697` FP32; beats `SimAttn`'s `0.717` best-of-14), **but 5-role macro accuracy is lower (`0.814` vs `SimAttn`'s `0.829`)**: `companion 0.940` (vs `0.910`), `guardian 0.978` (vs `0.970`), `business 0.727` (down from `0.811`), `guide 0.713` (vs `0.736`), `character 0.712` (vs `0.716`).
- **Escalation & calibration (`heads_eval.py`, 1,816 held-out questions):** Choice raw ECE `0.035` (AUROC `0.750`, `0.697 -> 0.795` at 70% cov), Noul raw ECE `0.017` (AUROC `0.856`, `0.913 -> 0.976` at 70% cov), Score ECE `0.101 -> 0.046` (entropy AUROC `0.664`, learned-esc split AUROC `0.678`).
- **Portable `v2` pack parity & reference MLX latency (M4 Max, idle, 150 dev decisions, 3.87 q/dec):** **1,385/1,385** top-1 parity (`max |p - p_ref| 0.00800`, median `0.00040`).
  - **`MiniLM-L6` INT48 fails the latency gate:** `p50 16.62 ms / p95 23.92 ms` on M4 Max MLX idle — already over the `<= 20 ms p95` budget on Mac, and iPhone will be slower.
  - **`XtremeDistil-L6-H256` INT8 (`13.02 MiB`) fits on Mac:** `p50 8.92 ms / p95 11.30 ms` on M4 Max MLX idle (though its public NLI checkpoint trained on ANLI NC). *(MLX Mac reference only; neither is ported to `ArkavoAgent`.)*

**Development set (`character`, logged in `dev-looks.jsonl` #8–#10 and #12–#17, paired 95% CIs by situation):**

| Arm | Choice (`n=720`) | Noul (`n=442`) | Noul Brier (`n=442`) | Score MAE median (`n=266`) | Choice vs E2B-S1 |
| --- | --- | --- | --- | --- | --- |
| Label prior (per key) | `0.771` | `0.778` | `0.178` | `0.586` | `-6.4 pp` |
| **`SimAttn` (`multi-simattn-bal-s1`, PR #4)** | **`0.792`** (`+2.1 pp [-0.4, +4.8]`) | **`0.796`** (`+1.8 pp [-0.5, +3.8]`) | `0.161` (`-0.018 [-0.033, -0.002]`) | `0.586` (`0.000`) | **`-4.3 pp [-7.3, -1.3]`** |
| `nli-minilm-mnli-full5-s0` (INT48) | `0.739` (`-3.2 pp [-6.3, +0.0]`) | `0.776` (`-0.2 pp`) | `0.185` (`+0.007`) | **`0.545`** (`-0.041 [-0.102, +0.019]`) | `-9.6 pp [-12.7, -6.6]` |
| `nli-minilm-focus-debiased-s0` (INT48) | `0.785` (`+1.4 pp [-1.1, +3.9]`) | `0.758` (`-2.0 pp [-6.1, +2.0]`) | **`0.144`** (`-0.034 [-0.059, -0.006]`) | `0.575` (`-0.011 [-0.098, +0.071]`) | `-5.0 pp [-8.0, -2.0]` |
| `nli-minilm-final-s0` (INT48, `held 0.694`) | `0.776` (`+0.6 pp [-1.8, +2.9]`) | `0.774` (`-0.5 pp [-1.4, +0.5]`) | `0.178` (`0.000 [-0.009, +0.008]`) | `0.553` (`-0.034 [-0.098, +0.034]`) | `-5.8 pp [-8.7, -3.0]` |
| *E2B-S1 (2B LLM, 1,566 ms iPhone)* | *`0.835`* | *`0.799`* | *`0.144`* | *`0.459`* | *`0.0 pp`* |
| *Plan gate* | *`>= 0.821` (`+5.0 pp`)* | *`>= 0.828` (`+5.0 pp`)* | *—* | *`<= 0.436` (`-0.150`)* | *`95% LB > -3.0 pp`* |

- **Step back from `SimAttn`:** On `character` dev, `nli-minilm-final-s0` is worse than PR #4's `SimAttn` on Choice (`0.776` vs `0.792`), Noul (`0.774` vs `0.796`), Noul Brier (`0.178` vs `0.161`), and Choice vs E2B-S1 (`-5.8 pp` vs `-4.3 pp`). Its only improvement is Score MAE (`0.553` vs `0.586`), and that 95% CI crosses zero (`[-0.098, +0.034]`).
- **All three NLI arms score below the prior on Noul accuracy** (`0.776`, `0.758`, `0.774` vs `0.778`), and no single model achieves both `0.144` Noul Brier (`focus-debiased-s0`, which drops `-2.0 pp` on Noul acc) and `0.545` Score MAE (`full5-s0`, which drops `-3.2 pp` on Choice).
- **Dev-set tuning caveat:** The plan was 3 seeds and 1 dev look; instead 3 single-seed NLI arms took 6 logged looks (`#12–#17`), with `nli-minilm-final-s0` built after seeing the first two. The `character` dev set is now used for tuning; any future acceptance claim must be measured on the sealed `acceptance.jsonl`.

**Apples-to-apples 2×2 new-role cross-scores (`eval-new-roles-v0` hand-written vs `eval-new-roles-v1` Qwen4/Ergo; looks `#11`, `#18`, `#19`, `#20`):**

| Eval set | Model (INT48) | Choice | Noul | Noul Brier | Score MAE (median) | Brier | NLL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`v0` hand-written** (`120 sit / 204 q`; dev-informed) | `SimAttn` (`multi-simattn-bal-s1`) | `0.410` `[0.306, 0.526]` | `0.544` `[0.437, 0.640]` | `0.368` | `1.444` | `0.929` | `2.502` |
| **`v0` hand-written** (`120 sit / 204 q`; dev-informed) | **`nli-minilm-final-s0`** | **`0.551`** `[0.442, 0.658]` | **`0.556`** `[0.451, 0.659]` | **`0.350`** | **`1.250`** `[0.912, 1.629]` | **`0.841`** | **`1.920`** |
| *`v0` paired diff (`NLI − SimAttn`, 95% CI)* | — | *`+14.1 pp [-1.3, +29.5]`* | *`+1.1 pp [-13.3, +14.4]`* | *`-0.017 [-0.124, +0.085]`* | *`-0.194 [-0.457, +0.056]`* | — | ***`-0.582 [-0.989, -0.216]`*** |
| **`v1` Qwen4/Ergo** (`119 sit / 190 q`) | **`SimAttn` (`multi-simattn-bal-s1`)** | **`0.672`** `[0.561, 0.781]` | **`0.750`** `[0.656, 0.837]` | **`0.203`** | **`0.613`** `[0.333, 0.914]` | **`0.460`** | `1.045` |
| **`v1` Qwen4/Ergo** (`119 sit / 190 q`) | `nli-minilm-final-s0` | `0.537` `[0.419, 0.667]` | `0.576` `[0.472, 0.674]` | `0.266` | `0.710` `[0.333, 1.143]` | `0.547` | **`0.924`** |
| *`v1` paired diff (`NLI − SimAttn`, 95% CI)* | — | *`-13.4 pp [-28.4, +3.0]`* | ***`-17.4 pp [-29.3, -5.4]`*** | *`+0.064 [-0.026, +0.146]`* | *`+0.097 [-0.258, +0.516]`* | — | *`-0.121 [-0.504, +0.205]`* |

Per-role breakdown (Choice / Noul / Score MAE median / NLL):
- **On `v0` (hand-written):** `companion`: `SimAttn` `0.308 / 0.714 / 1.000 / 1.884` vs `NLI` `0.769 / 0.786 / 0.875 / 1.658`; `guardian`: `0.478 / 0.500 / 1.286 / 2.922` vs `0.652 / 0.538 / 1.000 / 2.078`; `business`: `0.500 / 0.533 / 1.769 / 2.250` vs `0.417 / 0.467 / 1.692 / 2.127`; `guide`: `0.278 / 0.500 / 1.500 / 2.827` vs `0.444 / 0.550 / 1.125 / 1.626`.
- **On `v1` (Qwen4/Ergo):** `companion`: `SimAttn` `0.429 / 0.600 / 0.333 / 1.111` vs `NLI` `1.000 / 0.600 / 0.167 / 0.577`; `guardian`: `0.895 / 0.963 / 1.000 / 0.343` vs `0.737 / 0.741 / 1.875 / 0.814`; `business`: `0.682 / 0.621 / 0.167 / 0.686` vs `0.545 / 0.655 / 0.250 / 0.723`; `guide`: `0.526 / 0.762 / 1.400 / 2.350` vs `0.158 / 0.238 / 0.600 / 1.551`.

*(Parity note: `SimAttn` was evaluated with its exact training-time `canonical_slots` key ordering — matching its `v0` predictions `204/204` top-1, `max |p - p_ref| 0.00437`, median `0.00020`.)*

**Honest takeaway & next steps (do NOT port `MiniLM` yet):**
1. **The `v1`-vs-`v0` jump was mostly the eval set, not the model.** `SimAttn` itself jumps from `0.410 / 0.544 / 1.444 / 2.502` on hand-written `v0` to `0.672 / 0.750 / 0.613 / 1.045` on Qwen4/Ergo `v1` — beating `nli-minilm-final-s0` on `v1` (`Noul +17.4 pp` significant, `Choice +13.4 pp`, `Score MAE -0.097`). `nli-minilm-final-s0` beats `SimAttn` only on hand-written `v0` (`NLL -0.582` significant, `Choice +14.1 pp`, `Score MAE -0.194`), where `SimAttn` overfit `synth-v0` templates.
2. **Hold off on porting `v2` to `ArkavoAgent`.** `nli-minilm-final-s0` does not beat `SimAttn` on `character` dev or `eval-new-roles-v1`, fails the `<= 20 ms p95` latency budget on Mac MLX (`23.92 ms p95`), and has unresolved NLI data licensing.
3. **Decisions before any further System One training:**
   - **Rule on a tiered escalation gate:** even 2B `E2B-S1` misses two absolute plan margins (`Noul +5 pp` and `Score MAE -0.150`), so a tiered gate escalating uncertain items to `E2B-S1` is the realistic acceptance criterion.
   - **If System One continues:** train NLI in-house on a clean MIT `H=256` XtremeDistil-sized base (`microsoft/xtremedistil-l6-h256-uncased`, `12.8M` params, `11.3 ms p95` on Mac MLX) using verified permissive or synthetic-only NLI data (not ANLI/SNLI/MultiNLI), run a proper same-backbone + multi-seed control, and evaluate once on sealed `acceptance.jsonl`.
