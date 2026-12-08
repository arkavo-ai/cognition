# Perception & JEPA World Model — 2026-12-10

Thursday's sensory intelligence and V-JEPA 2.1 track (plan §8, §8.2). All measurements below were taken on an **M4 Max Mac Studio (128 GB, macOS 27.2.1, MLX 0.32.5, PyTorch 2.15.0)**, idle unless noted.

> **Licence posture:** V-JEPA 2.1 checkpoints (`vjepa2_1_vitb_dist_vitG_384.pt`, `vjepa2_1_vitl_dist_vitG_384.pt`) are **research-only** pending Meta's explicit checkpoint-weights licence statement (see [`datasets/licences.md`](../../datasets/licences.md)).
>
> **Data & interpretation caveat:** Thursday's staged physical iPhone recordings (20–30 min, no bystanders) **were not done**. Section 4 below uses a synthetic generator (`world-model/synth_sensor_sessions.py`) where each frame is a crop of a static drawn canvas steered directly by the integrated gyro and "unexpected movement" is a scripted 1.5 s red-object burst labelled by the same script. Because IMU explains all camera motion by construction, `visual + IMU` winning is guaranteed by the generator; held-out evaluation is only 2 sessions from the same script, and `±` is variance across 3 random seeds, not across sessions. **Section 4 verifies only that the end-to-end pipeline runs; it does NOT demonstrate that the world model helps on real physical video.**
>
> **CI note:** No GitHub Actions test CI runs on this repo yet (only Gitar runs); all test counts are locally executed.

---

## 1. V-JEPA 2.1 Real-Weight Parity (`dgrauet/vjepa2-mlx` vs Meta `facebookresearch/vjepa2`)

Verified against `facebookresearch/vjepa2@204698b45b37` and `dgrauet/vjepa2-mlx@5c7e5bca8e49`:
- Upstream parity suite (`test_rope`, `test_rope_attention`, `test_patch_embed`, `test_encoder`, `test_predictor`): **9/9 PASS**.
- Full-model real-weight parity (`strict=True` on `ema_encoder`, seeded clip `B=1, C=3, T=4, 384×384`, [`vjepa2_1_bench.json`](vjepa2_1_bench.json)):

| Variant | Params | Comparison vs PyTorch CPU fp32 | Rel L2 | Max Abs | Mean Cos |
| --- | --- | --- | --- | --- | --- |
| **ViT-B/16** | 86,833,152 | MLX fp32 | `5.82e-6` | `5.12e-4` | `1.000000` |
| ViT-B/16 | 86,833,152 | MLX fp16 | `8.79e-4` | `7.99e-2` | `1.000000` |
| ViT-B/16 | 86,833,152 | MLX bf16 | `4.89e-3` | `1.75e-1` | `0.999988` |
| ViT-B/16 | 86,833,152 | PyTorch MPS fp32 | `7.12e-6` | `1.13e-3` | `1.000000` |
| **ViT-L/16** | 304,680,960 | MLX fp32 | `4.39e-6` | `2.37e-4` | `1.000000` |
| ViT-L/16 | 304,680,960 | MLX fp16 | `1.56e-3` | `6.89e-2` | `0.999999` |
| ViT-L/16 | 304,680,960 | PyTorch MPS fp32 | `4.40e-6` | `2.40e-4` | `1.000000` |

MLX fp32 matches Meta's PyTorch CPU reference to ~`5e-6` relative L2 (as tight as or tighter than PyTorch MPS fp32).

---

## 2. ViT-B/16 vs ViT-L/16 Encode Latency on M4 Max Studio

Warm `B=1` single-clip encode latency (4 warmup, 15 timed iterations, [`vjepa2_1_bench.json`](vjepa2_1_bench.json)):

| Variant | Clip `(T, H×W)` | MLX fp32 p50 / p95 (ms) | MLX fp16 p50 / p95 (ms) | PyTorch MPS amp_fp16 p50 / p95 (ms) | Peak Metal (fp32, MB) |
| --- | --- | --- | --- | --- | --- |
| **ViT-B/16 (86.8M)** | `T=2, 256×256` | **8.59 / 8.72** | 9.05 / 9.38 | 17.59 / 17.92 | 582 |
| ViT-B/16 | `T=4, 256×256` | 23.27 / 44.29 | 17.56 / 19.55 | 30.00 / 38.28 | 809 |
| ViT-B/16 | `T=8, 256×256` | **25.27 / 25.50** | 32.21 / 37.94 | 41.48 / 45.45 | 1,118 |
| **ViT-B/16 (selected)** | **`T=2, 384×384`** | **18.81 / 21.33** | 19.49 / 20.12 | 30.36 / 53.30 | **866** |
| **ViT-B/16** | **`T=4, 384×384`** | **29.26 / 29.63** | 33.24 / 35.33 | 38.02 / 38.64 | **1,213** |
| ViT-B/16 | `T=8, 384×384` | **63.06 / 63.95** | 66.75 / 68.29 | 70.08 / 70.64 | 1,979 |
| ViT-B/16 | `T=16, 384×384` | 157.56 / 158.37 | 157.59 / 158.44 | — | 1,983 |
| ViT-L/16 (304.7M) | `T=2, 256×256` | 24.14 / 25.01 | 26.05 / 26.39 | 42.69 / 43.41 | 1,701 |
| ViT-L/16 | `T=2, 384×384` | 45.20 / 50.15 | 50.26 / 59.16 | 65.68 / 87.81 | 2,227 |
| ViT-L/16 | `T=4, 384×384` | 86.16 / 87.36 | 89.92 / 97.88 | 106.32 / 118.92 | 2,597 |
| ViT-L/16 | `T=8, 384×384` | 186.20 / 187.24 | 190.12 / 192.07 | 196.72 / 198.25 | 2,810 |
| ViT-L/16 | `T=16, 384×384` | 463.73 / 466.83 | 469.29 / 472.87 | — | 2,904 |

**Encoder pick:** **V-JEPA 2.1 ViT-B/16 (`86.8M`) at native `384×384`, MLX fp32.**
- In `vjepa2-mlx`, `fp32` is both slightly faster and lower peak memory than `fp16`/`bf16` while preserving `5.8e-6` parity.
- At `T=2` (1 tubelet = 250 ms at 8 Hz), ViT-B/16 takes **21.3 ms p95** (2.4× faster than ViT-L's 50.2 ms p95) and at `T=4` takes **29.6 ms p95** (vs ViT-L's 87.4 ms p95; ViT-L `T=8` at 187 ms leaves virtually zero headroom inside the 200 ms end-to-end budget).

---

## 3. End-to-End "Mac-Hosted Perception" Latency Breakdown

Measured warm `B=1` on M4 Max Studio ([`e2e_mac_hosted_latency.json`](e2e_mac_hosted_latency.json), 30 iterations, avg 13.3 KB 384×384 JPEG frames, 2 frames + 25 IMU samples per 250 ms step):

| Stage | p50 (ms) | p95 (ms) | p99 (ms) |
| --- | --- | --- | --- |
| Wire envelope decode (`LiveEnvelope` + 2× `CAM1` + 25× `IMU1`) | 0.07 | 0.27 | 0.65 |
| JPEG decode + normalize (`384×384 × 2`) | 4.41 | 8.00 | 10.69 |
| Frozen V-JEPA 2.1 ViT-B/16 MLX fp32 (`T=2, 384×384`) | 24.00 | 30.93 | 32.73 |
| `FutureStatePredictor` (`1.55M` params) + surprise norm | 0.92 | 3.20 | 5.79 |
| **Total Mac-hosted pipeline (local wire decode)** | **32.27** | **38.37** | **38.41** |

**Caveat:** This measures the Mac side idle (with pre-encoded wire envelopes). Live iPhone-to-Mac operation adds iPhone capture/JPEG encode (~5–12 ms), Wi-Fi LAN RTT (~3–15 ms), and System One decision latency (~12–20 ms), leaving **> 110 ms of headroom** inside the **≤ 200 ms p95** Mac-hosted perception target. Contention while E2B generates has not yet been measured for the perception path.

---

## 4. Future-State Predictor Ablation (Synthetic Pipeline Validation)

**Important:** This run validates the full pipeline on **8 synthetic physics-coupled handheld camera + 6-DoF IMU sessions** (`synth-01..08`, 40 s each, 8 Hz camera / 100 Hz IMU, 3 scripted unexpected object movement bursts per session) encoded through the **real frozen V-JEPA 2.1 ViT-B/16 checkpoint**. Whole-session split: `train = synth-01..05` (2,285 pairs), `val = synth-06` (457 pairs), `test = synth-07, synth-08` (914 pairs across 2 completely unseen scenes). Three random seeds (`0, 1, 2`), [`ablation_synth_validation.json`](ablation_synth_validation.json).

We report **both** causal past-only IMU (`visual_imu_past`, `[t-K, t]`) and ego-motion action-conditioned IMU (`visual_imu_action`, `[t-K, t+Δ]`, V-JEPA 2-AC style) separately so there is zero ambiguity about what future self-motion information each arm uses:

### Pooled Held-Out Sessions (3-Seed Mean ± Std, % Error Reduction vs Persistence)

| Arm | Params (FP16) | 0.5 s L2 red | 1.0 s L2 red | 2.0 s L2 red | 0.5 s Cos red | 1.0 s Cos red | 2.0 s Cos red | Anom AUROC @ 0.5 s | Predictor p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `persistence` | 0 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | `0.5622` | 0.000 ms |
| `visual_only` | 1.46M (2.8 MB) | `+5.38 ± 2.56%` | `+10.25 ± 1.15%` | `+7.72 ± 1.18%` | `+15.33 ± 4.64%` | `+21.59 ± 2.48%` | `+16.39 ± 2.87%` | `0.5820 ± 0.0287` | 0.514 ms |
| `visual_imu_past` (causal) | 1.54M (3.0 MB) | `+12.01 ± 1.46%` | `+12.59 ± 1.50%` | `+3.74 ± 0.97%` | `+26.84 ± 2.59%` | `+25.28 ± 3.07%` | `+7.05 ± 2.42%` | `0.6408 ± 0.0188` | 0.580 ms |
| **`visual_imu_action`** | **1.55M (3.0 MB)** | **`+17.92 ± 0.49%`** | **`+22.90 ± 0.30%`** | **`+23.76 ± 0.40%`** | **`+36.37 ± 0.89%`** | **`+41.81 ± 0.69%`** | **`+41.78 ± 0.56%`** | **`0.6912 ± 0.0060`** | **0.514 ms** |

### Per-Session Held-Out Breakdown & Paired Bootstrap 95% CIs (Seed 0)

| Session | Arm | 0.5 s L2 red [95% CI] | 1.0 s L2 red [95% CI] | 2.0 s L2 red [95% CI] | Anom AUROC @ 0.5 s |
| --- | --- | --- | --- | --- | --- |
| `synth-07` | `visual_only` | `+4.13% [-0.92, +9.16]` | `+10.68% [+6.11, +14.97]` | `+10.36% [+6.19, +13.86]` | 0.5328 |
| `synth-07` | `visual_imu_past` | `+15.31% [+11.41, +19.20]` | `+12.88% [+7.62, +17.94]` | `+2.83% [-2.78, +7.95]` | 0.5568 |
| `synth-07` | `visual_imu_action` | **`+16.99% [+12.57, +21.02]`** | **`+22.45% [+17.57, +27.06]`** | **`+22.37% [+17.35, +26.80]`** | **0.6083** |
| `synth-08` | `visual_only` | `+0.33% [-4.47, +4.77]` | `+8.89% [+4.57, +12.71]` | `+6.94% [+2.73, +10.89]` | 0.5552 |
| `synth-08` | `visual_imu_past` | `+11.99% [+7.25, +16.26]` | `+13.61% [+8.69, +18.26]` | `+5.05% [-1.02, +10.69]` | 0.7283 |
| `synth-08` | `visual_imu_action` | **`+17.97% [+13.53, +21.98]`** | **`+24.31% [+19.70, +28.70]`** | **`+24.13% [+19.58, +28.24]`** | **0.7778** |

**Paired IMU vs `visual_only` (seed 0, pooled L2 reduction):**
- `visual_imu_action` vs `visual_only`: **`+15.48% [+13.48, +17.49]`** at 0.5 s, **`+14.96% [+12.37, +17.29]`** at 1.0 s, **`+15.85% [+13.00, +18.40]`** at 2.0 s.
- `visual_imu_past` vs `visual_only`: **`+11.68% [+9.85, +13.47]`** at 0.5 s, **`+3.75% [+1.92, +5.60]`** at 1.0 s, **`-5.32% [-7.86, -2.82]`** at 2.0 s (overfitting past angular velocity hurts once camera direction reverses over 2 s).

**Takeaway (pipeline check only):** These synthetic results verify that the full data → frozen V-JEPA 2.1 → MLX predictor → paired-bootstrap/AUROC harness executes cleanly end-to-end. They do **not** show that the world model or IMU conditioning helps on real video, because `synth_sensor_sessions.py` steers a static canvas crop directly from the integrated gyro (making IMU predictive by construction), uses scripted 1.5 s burst labels from the same script, and scores only 2 held-out sessions (with `±` reflecting seed variance, not session variance). Real team-staged physical iPhone recordings remain required before claiming any JEPA prediction gain.
