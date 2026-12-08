# experiments

Configurations and reproducible results. Each run directory records its provenance.

- [`baselines/`](baselines/): E2B-S1 baselines measured for the week-one comparison (M4 Max Studio, M6 Mac mini 32 GB, iPhone 16 Pro Max, label prior).
- [`teachers-2026-12-08/`](teachers-2026-12-08/): Tuesday teacher evaluation (`Amazon-FMR/Ergo:akashml` `K=3` vs independent keys).
- [`system-one-2026-12-09/`](system-one-2026-12-09/): Wednesday System One candidates (`SimAttn`, pairwise NLI, M4 Max contention, iPhone 16 Pro Max Accelerate parity & timing, `dev-looks.jsonl`).
- [`perception-2026-12-10/`](perception-2026-12-10/): Thursday V-JEPA 2.1 ViT-B vs ViT-L real-weight parity & encode timing, Mac-hosted perception latency, and JEPA+IMU future-state predictor ablation.
- [`week-one-go-nogo-2026-12-11/`](week-one-go-nogo-2026-12-11/): Friday integration, recurrent sensory System One, System One → System Two escalation benefit, deterministic policy gate red-team report, three end-to-end demonstrations, and Week-One Go/No-Go Scorecard.
- [`week2-h256-2026-12-12/`](week2-h256-2026-12-12/): Week Two clean-MIT `XtremeDistil-L6-H256` 3-seed same-backbone NLI control (`h256_base` vs `h256_synthnli` vs `h256_all33_diag`), paired bootstrap CIs, INT8 pack parity/latency/E2B-contention, and bit-identical MLX GPU reproducibility check.
