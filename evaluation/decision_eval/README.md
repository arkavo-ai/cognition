# decision_eval

Runs a teacher, or later System One, over decision requests from [`datasets/schema`](../../datasets/schema/) and
scores its answers against the answer keys with E2B-S1's metrics:

- **Choice:** top-1-in-acceptable.
- **Noul:** accuracy and Brier.
- **Score:** mean absolute error in levels.

It also reports structured-output validity and the multiclass Brier and negative log-likelihood. Each metric is split
by clear and contested items.

```sh
# Offline self-test of the runner and scorer, with a fake Bedrock client
python3 evaluation/decision_eval/selftest.py

# Floor and scorer self-check; neither needs the network
python3 evaluation/decision_eval/run.py --teacher uniform --requests datasets/eval-new-roles-v0/*.requests.jsonl --out runs/uniform.jsonl
python3 evaluation/decision_eval/run.py --teacher oracle  --requests datasets/eval-new-roles-v0/*.requests.jsonl \
    --key datasets/eval-new-roles-v0/*.key.jsonl --out runs/oracle.jsonl

# A teacher on Bedrock. You need AWS credentials and a region. Smoke test first with --limit 2.
uv run --with boto3 python evaluation/decision_eval/run.py --teacher bedrock --model-id <id> --region <region> \
    --samples 3 --temperature 0.7 --workers 4 --requests datasets/eval-new-roles-v0/*.requests.jsonl --out runs/ergo.jsonl

python3 evaluation/decision_eval/score.py --pred runs/ergo.jsonl \
    --requests datasets/eval-new-roles-v0/*.requests.jsonl --key datasets/eval-new-roles-v0/*.key.jsonl
```

**Usage rights.** The first line of every output file records the rights attached to it. Bedrock outputs are for
evaluation only (Service Terms §50.5); no permission has been requested. They must never be used to train, fit a
threshold or calibrate.

**How the distribution is built.** With `--samples k`, the distribution is the vote share across k sampled answers;
with one sample it is one-hot. The harness never asks a teacher to state its own confidence.

**What the scorer reports.** Scoring runs over the answer key. A keyed question with no prediction counts as an invalid answer, and a duplicate prediction stops the run. Results are grouped by role, pooled, and by catalog key (`key:<name>`). Pooled metrics come with 95% intervals from a bootstrap over requests, and top-1 confidence gets an ECE over Choice and Noul. Escalation metrics (AUROC, selective accuracy) wait for System One's escalation head.

**Failed and malformed answers.** A call that raises, returns no tool block, or names an option the question does not
offer is an invalid answer. It gets an all-zero distribution, and the scorer counts it as wrong on every metric. A
fully failed run therefore scores zero, not the first option's share. The runner prints the invalid count and the
commonest errors when it finishes. If a model rejects the forced tool choice, retry with `--tool-choice any`.
`label_prior.py` builds the no-reading baseline from training targets; see
[`experiments/baselines/label-prior-character-2026-12-07`](../../experiments/baselines/label-prior-character-2026-12-07/).
