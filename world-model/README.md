# world-model

JEPA temporal prediction on frozen V-JEPA 2.1 embeddings with IMU ego-motion conditioning and unexpected-movement detection (plan §8, Thursday).

| File | Purpose |
| --- | --- |
| [`predictor.py`](predictor.py) | Compact MLX GRU + residual future-state predictor and 4-arm ablation (`persistence`, `visual_only`, `visual_imu_past`, `visual_imu_action`) across 0.5 / 1.0 / 2.0 s horizons on whole-session holdouts with paired bootstrap 95% CIs and scripted unexpected-movement AUROC |
| [`synth_sensor_sessions.py`](synth_sensor_sessions.py) | Physics-coupled handheld camera + 6-DoF IMU + audio synthetic session generator (tagged `synthetic_pipeline_validation`) for end-to-end validation prior to physical iPhone recordings |

See [`experiments/perception-2026-12-10/README.md`](../experiments/perception-2026-12-10/README.md) for benchmark results and [`datasets/sensor-sessions/README.md`](../datasets/sensor-sessions/README.md) for the staged iPhone recording runbook.
