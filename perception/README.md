# perception

Multimodal encoders and `ArkavoSensorStream` ingestion for Thursday's sensor/vision track (plan §4, §8).

| File | Purpose |
| --- | --- |
| [`sensor_codec.py`](sensor_codec.py) | Byte-exact Python encoder/decoder for `ArkavoSensorStream` `IMU1`, `CAM1`, `AUD1`, `events.jsonl`, `manifest.json`, and ADR-0047 `LiveEnvelope` (`0x12..0x15`) |
| [`live_receiver.py`](live_receiver.py) | Mac-side WebSocket receiver for `LiveMotionPublisher` (`_arkavo-sensor._tcp`) that records live iPhone sessions to `datasets/raw/<session_id>/` |
| [`vjepa2_1_bench.py`](vjepa2_1_bench.py) | Real-weight parity (`dgrauet/vjepa2-mlx` vs Meta `facebookresearch/vjepa2`) and M4 Max encode latency benchmark for V-JEPA 2.1 ViT-B/16 and ViT-L/16 |
| [`vjepa2_1_encoder.py`](vjepa2_1_encoder.py) | Frozen V-JEPA 2.1 MLX encoder extracting tubelet latents + shared-clock aligned 32-dim IMU windows + anomaly labels into `.npz` caches |
| [`selftest.py`](selftest.py) | Unit tests for binary codecs, envelopes, session round-trips, and world-model metric helpers |

V-JEPA 2.1 checkpoints are **research-only** pending Meta's explicit checkpoint-weights licence statement; see [`datasets/licences.md`](../datasets/licences.md).
