# Staged Sensor Sessions — Provenance & Recording Protocol

Raw sensor media (`datasets/raw/`, `*.mov`, `*.mp4`, `*.m4a`, `*.wav`, `*.caf`, `*.cam1`, `*.imu1`, `*.aud1`) **never enters git** (plan §5). Only provenance manifests and aggregate experiment reports are committed.

## Governance Rules (plan §5 & review §5)
1. **Internal team-staged research data only** — no user data, no bystanders, no background camera capture (iOS `videoDeviceNotAvailableInBackground`).
2. **Whole-session holdout** — record **multiple short sessions** (e.g. 8–12 sessions of 2–3 minutes each, 20–30 minutes total) in distinct settings/lighting so entire sessions are held out for validation and test. Never split frames from the same session across train/val/test.
3. **Scripted unexpected-movement markers** — during each session, perform 2–4 scripted unexpected object movements (e.g. tossing/sliding/dropping an object while holding or panning the phone) and stamp `unexpected_movement_start` / `unexpected_movement_end` markers on the shared clock via `ForegroundSensorCaptureSession.emitMarker(...)`.

## Recording & Processing Runbook

### 1. Capture on iPhone (`ArkavoSensorStream` ≥ 0.3)
- Use `ForegroundSensorCaptureSession` (default: 8 Hz camera @ 384 px JPEG, 16 kHz audio, 100 Hz Core Motion IMU on `SharedSensorClock`).
- Either record directly on-device via `SensorSessionRecorder` or stream live to the Mac Studio via `LiveMotionPublisher(serviceName: ..., advertisedStreams: LiveMotionPublisher.multimodalStreams)` and capture with:
  ```bash
  uv run --python 3.13 --with websockets --with numpy \
    python3 perception/live_receiver.py \
    --url ws://<iphone-ip>:<port> \
    --session-id staged-01 \
    --out-dir datasets/raw/staged-iphone/staged-01
  ```

### 2. Extract Frozen V-JEPA 2.1 ViT-B/16 Embeddings (Mac Studio, MLX fp32)
```bash
uv run --python 3.13 --with mlx --with numpy --with torch --with einops --with timm \
  --with safetensors --with huggingface-hub --with opencv-python-headless --with imageio \
  --with /tmp/vjepa-ref/vjepa2-mlx/packages/vjepa2-core-mlx \
  python3 perception/vjepa2_1_encoder.py \
  --sessions-dir datasets/raw/staged-iphone \
  --out-dir experiments/perception-2026-12-10/cache/staged-iphone \
  --variant vitb --img-size 384 --dtype fp32
```

### 3. Train & Evaluate Future-State Predictor Ablation (0.5 / 1.0 / 2.0 s + AUROC)
```bash
uv run --python 3.13 --with mlx --with numpy \
  python3 world-model/predictor.py \
  --features-dir experiments/perception-2026-12-10/cache/staged-iphone \
  --train staged-01 staged-02 staged-03 staged-04 staged-05 \
  --val staged-06 \
  --test staged-07 staged-08 \
  --out experiments/perception-2026-12-10/ablation_staged_iphone.json
```

## Provenance Log

| Dataset batch | Origin | Sessions | Total duration | Consent / licence | Status |
| --- | --- | --- | --- | --- | --- |
| `synth-validation` | `world-model/synth_sensor_sessions.py` (physics-coupled handheld camera + 6-DoF IMU sim) | 8 (`synth-01..08`) | 320 s (5.3 min) | Synthetic internal pipeline validation | Pipeline validated with real frozen V-JEPA 2.1 ViT-B/16 (`v1` & `v2`) |
| `real-sessions` (`iphone-live-*` + `env-multicam-20261208-182307`) | Team-staged iPhone 16 Pro Max (27) & iPad Pro (1) via `ArkavoSensorStream` (`4` additional empty/short clips skipped) | 28 encoded (`17` train / `4` val / `7` unseen test) | 1,083 s (18.05 min) | Internal staged research, no bystanders (`markerCount = 0`) | Encoded with V-JEPA 2.1 ViT-B/16; `v1` & `v2` ablations + Core ML `FutureStatePredictor.mlpackage` exported ([report](../../experiments/perception-2026-12-10/README.md)) |
| `staged-iphone-marked` | Team-staged iPhone/iPad clips with `unexpected_movement_start`/`end` markers (`emitMarker`) & varied handheld scenes | *(pending marked recording)* | Target 6–10 clips | Internal staged research, no bystanders | Needed for real-video unexpected-movement AUROC and richer handheld training diversity |
