# Teacher evaluation: Amazon Ergo open weights via Hugging Face Router (AkashML), 2026-12-07

**Teacher:** `hf-router:Amazon-FMR/Ergo:akashml` (`fp4`, explicitly pinned to `akashml` — never routed to Bedrock).
**Rights:** training-permitted under the Amazon Ergo Open-Weights License + AkashML Terms of Service
(`akashml.com/terms` §4.1–§4.3, verified 2026-12-07; see [`datasets/licences.md`](../../datasets/licences.md)).
**Settings:** `--reasoning-effort low --samples 3 --temperature 0.7 --max-tokens 2048 --workers 8`, structured JSON
output (`response_format: json_schema`).

## Results on `eval-new-roles-v0` (120 scenarios, 204 questions)

Scored by [`evaluation/decision_eval/score.py`](../../evaluation/decision_eval/score.py). Full metrics are in
[`ergo-akashml-k3-metrics.json`](ergo-akashml-k3-metrics.json).

| Group | Items | Choice top-1 | Noul acc | Noul Brier | Score MAE (median) | Score within | Valid (all 3 samples) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **all** | **any** | **0.962** | **0.944** | **0.051** | **0.583** | **0.889** | **0.926** |
| all | clear | 0.969 | 0.952 | 0.042 | 0.542 | 0.917 | 0.924 |
| all | contested | 0.929 | 0.833 | 0.167 | 0.667 | 0.833 | 0.938 |
| business | any | 1.000 | 1.000 | 0.004 | 0.308 | 1.000 | 0.910 |
| companion | any | 1.000 | 0.857 | 0.103 | 0.250 | 1.000 | 1.000 |
| guardian | any | 0.957 | 0.923 | 0.077 | 0.429 | 1.000 | 0.964 |
| guide | any | 0.889 | 0.950 | 0.050 | 1.500 | 0.500 | 0.848 |

- **95% bootstrap intervals (all/any, by request):** Choice `[0.918, 1.000]`, Noul `[0.894, 0.988]`, Score MAE `[0.290, 0.943]`.
- **Calibration:** top-1 ECE (Choice + Noul, 10 bins) = **0.035**.
- **Unanimity signal (`K = 3`):**
  - Clear items (`n = 172`): 163 unanimous (94.8%) at **98.2% accuracy**, vs. 7 split votes (4.1%) at **57.1% accuracy**.
  - Contested items (`n = 32`): 28 unanimous (87.5%) at 85.7%, 4 split votes (12.5%) at 100.0%.

## Cost, speed and operational findings

- **Tokens (360 API calls):** `151,548` prompt tokens (**421/call**) and `135,159` completion tokens (**375/call**).
- **Cost (at $1.00 / $3.00 per 1M tokens, before prompt-cache discounts):** **$0.557 total** (**$4.64 per 1,000 `K = 3`
  scenarios**). Existing HF credits cover ~6,700 `K = 3` scenarios with no GPU rental required.
- **Latency:** 4m08s wall time across 8 workers (**4.55 s/call** mean).
- **1-sample logprobs pilot finding:** On a 5-scenario pilot with `--logprobs`, post-reasoning token logprobs collapsed
  to `P ≈ 0.99998` because the chain of thought already committed to an option. Keep **`K = 3` independent samples**
  for soft targets and escalation disagreement rather than 1-sample logprobs.
- **`max_tokens` tuning:** 6 of 360 calls returned empty `message.content` (3 hit `finish_reason: length` at 2,048
  tokens during reasoning, 3 stopped with empty content), reducing `valid` to 0.926 (0.848 on `guide`). Use
  `--max-tokens 4096` for bulk training-label generation; it adds zero cost on calls that finish normally.
