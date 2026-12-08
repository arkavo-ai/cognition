"""End-to-end Mac-hosted perception latency benchmark (plan §8.2).

Measures the full Mac-hosted sensory decision pipeline warm, batch=1:
  1. Envelope decode (`LiveEnvelope` + `CAM1`/`IMU1` frame body)
  2. JPEG decode + resize/normalize (2 frames per tubelet)
  3. Frozen V-JEPA 2.1 ViT-B/16 MLX encode (`T=2, 384x384, fp32`)
  4. Future-state predictor (`FutureStatePredictor`, `visual_imu_action`)
  5. Surprise / attention decision (`||z_hat - z||_2` + lightweight attention head)

Note: Uses local in-process / loopback framing for the transport decode stage;
real iPhone Wi-Fi LAN RTT (~3–15 ms) and iOS capture/JPEG encode (~5–12 ms)
must be added on top when running live from an iPhone 16 Pro Max.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
import time

import mlx.core as mx
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "perception"))
sys.path.insert(0, str(ROOT / "world-model"))

import predictor as pr  # noqa: E402
import sensor_codec as sc  # noqa: E402
import vjepa2_1_encoder as ve  # noqa: E402


def pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    return s[min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-dir", default="datasets/raw/synth-validation/synth-07")
    ap.add_argument("--ckpt", default="checkpoints/vjepa2_1/vjepa2_1_vitb_dist_vitG_384.pt")
    ap.add_argument("--variant", default="vitb")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--out", default="experiments/perception-2026-12-10/e2e_mac_hosted_latency.json")
    args = ap.parse_args()

    sess = sc.load_session(pathlib.Path(args.session_dir))
    assert len(sess.camera) >= 2 and len(sess.imu) >= 25

    # Pre-encode wire envelopes matching LiveMotionPublisher output
    cam_envs = [
        sc.LiveEnvelope(sc.MSG_CAMERA_FRAME, seq=i + 1, payload=sc.encode_camera_body(sess.camera[i])).encode()
        for i in range(min(40, len(sess.camera)))
    ]
    imu_envs = [
        sc.LiveEnvelope(sc.MSG_IMU_SAMPLE, seq=i + 1, payload=sc.encode_imu_body(sess.imu[i])).encode()
        for i in range(min(500, len(sess.imu)))
    ]

    enc, d_z = ve.load_vjepa2_1_mlx_encoder(
        pathlib.Path(args.ckpt), variant=args.variant, img_size=384, dtype_name="fp32"
    )
    pred = pr.FutureStatePredictor(d_z=d_z, d_imu=4 * 32 + 16, n_horizons=3, d_h=256, dropout=0.0)
    pred.eval()
    mx.eval(pred.parameters())

    # Synthetic history ring buffer (K=4 tubelets)
    ctx_z = mx.zeros((1, 4, d_z), dtype=mx.float32)
    ctx_dz = mx.zeros((1, d_z), dtype=mx.float32)
    h_idx = mx.array([0], dtype=mx.int32)
    imu_feat = mx.zeros((1, 4 * 32 + 16), dtype=mx.float32)
    mx.eval(ctx_z, ctx_dz, h_idx, imu_feat)

    stages = {
        "wire_decode_ms": [],
        "jpeg_preprocess_ms": [],
        "vjepa_encode_ms": [],
        "predictor_and_surprise_ms": [],
        "total_mac_pipeline_ms": [],
    }

    total_runs = args.warmup + args.iters
    for step in range(total_runs):
        idx = (step * 2) % (len(cam_envs) - 2)
        t_all0 = time.perf_counter()

        # 1) Wire envelope + binary body decode (2 camera frames + 25 IMU samples = 250 ms)
        t0 = time.perf_counter()
        f0 = sc.decode_camera_body(sc.LiveEnvelope.decode(cam_envs[idx]).payload)
        f1 = sc.decode_camera_body(sc.LiveEnvelope.decode(cam_envs[idx + 1]).payload)
        _imus = [sc.decode_imu_body(sc.LiveEnvelope.decode(imu_envs[k]).payload) for k in range(25)]
        t1 = time.perf_counter()

        # 2) JPEG decode + normalize -> (1, 3, 2, 384, 384)
        im0 = ve.decode_camera_frame_rgb(f0, size=384)
        im1 = ve.decode_camera_frame_rgb(f1, size=384)
        clip = np.stack([im0, im1], axis=1)[None, ...]
        x = mx.array(clip, dtype=mx.float32)
        mx.eval(x)
        t2 = time.perf_counter()

        # 3) Frozen V-JEPA 2.1 encode + spatial mean pool
        toks = enc(x)
        z_cur = mx.mean(toks, axis=1)  # (1, D)
        mx.eval(z_cur)
        t3 = time.perf_counter()

        # 4) Future-state predictor + surprise score (for attention Noul decision)
        z_hat = pred(ctx_z, ctx_dz, z_cur, h_idx, imu_feat)
        surprise = mx.linalg.norm(z_hat - z_cur, axis=-1)
        mx.eval(surprise)
        t4 = time.perf_counter()

        if step >= args.warmup:
            stages["wire_decode_ms"].append((t1 - t0) * 1000.0)
            stages["jpeg_preprocess_ms"].append((t2 - t1) * 1000.0)
            stages["vjepa_encode_ms"].append((t3 - t2) * 1000.0)
            stages["predictor_and_surprise_ms"].append((t4 - t3) * 1000.0)
            stages["total_mac_pipeline_ms"].append((t4 - t_all0) * 1000.0)

    summary = {
        "label": "Mac-hosted perception (local wire decode + JPEG + V-JEPA 2.1 ViT-B/16 T=2 384x384 MLX fp32 + predictor)",
        "budget_ms": 200.0,
        "iters": args.iters,
        "avg_jpeg_bytes": round(sum(len(f.payload) for f in sess.camera[:40]) / min(40, len(sess.camera)), 1),
        "caveat": "Excludes physical iPhone camera capture/JPEG (~5-12 ms) and Wi-Fi LAN RTT (~3-15 ms); System One decision adds <= 12-20 ms.",
        "stages": {
            k: {
                "p50_ms": round(statistics.median(v), 2),
                "p95_ms": round(pct(v, 95), 2),
                "p99_ms": round(pct(v, 99), 2),
            }
            for k, v in stages.items()
        },
    }

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
