# world-model

JEPA temporal prediction on frozen V-JEPA 2.1 embeddings with IMU ego-motion conditioning and unexpected-movement detection (plan §8, Thursday).

| File | Purpose |
| --- | --- |
| [`predictor.py`](predictor.py) | Compact MLX future-state predictors (`v1` legacy GRU & `v2` pose-/viewpoint-invariant `ShiftEquivariantPredictor` with `expected_err` head) and 5-arm ablation (`persistence`, `moving_avg`, `visual_only`, `visual_imu_past`, `visual_imu_action`) across 0.5 / 1.0 / 2.0 s horizons on whole-session holdouts with motion stratification, paired bootstrap 95% CIs, and unexpected-movement AUROC |
| [`export_coreml.py`](export_coreml.py) | 1:1 PyTorch mirror and Core ML MLProgram FP16 exporter producing `FutureStatePredictor.mlpackage` (`0.85 MiB`, `0.064 ms p95` on ANE) + real-session parity fixtures |
| [`synth_sensor_sessions.py`](synth_sensor_sessions.py) | Physics-coupled handheld camera + 6-DoF IMU + audio synthetic session generator (tagged `synthetic_pipeline_validation`) for end-to-end validation prior to physical iPhone recordings |

See [`experiments/perception-2026-12-10/README.md`](../experiments/perception-2026-12-10/README.md) for benchmark results and [`datasets/sensor-sessions/README.md`](../datasets/sensor-sessions/README.md) for the staged iPhone recording runbook.
