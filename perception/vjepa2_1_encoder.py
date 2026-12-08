"""Frozen V-JEPA 2.1 MLX video encoder and session embedding extractor.

Loads Meta's official V-JEPA 2.1 checkpoint (`vjepa2_1_vitb_dist_vitG_384.pt` or
`vjepa2_1_vitl_dist_vitG_384.pt`) directly into `dgrauet/vjepa2-mlx` (verified
<= 5.8e-6 rel_l2 vs Meta PyTorch CPU reference), encodes ArkavoSensorStream
sessions into spatially-pooled tubelet embeddings + shared-clock aligned IMU
windows + unexpected-movement anomaly intervals, and writes compact `.npz`
feature caches for world-model predictor training/ablation.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any

import cv2
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch

from sensor_codec import (
    CAM_ENC_BGRA8,
    CAM_ENC_JPEG,
    CameraFrameSample,
    IMUSample,
    SessionEventMarker,
    load_session,
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def decode_camera_frame_rgb(frame: CameraFrameSample, size: int = 384) -> np.ndarray:
    """Decode one CameraFrameSample into float32 normalized CHW (3, size, size)."""
    if frame.encoding == CAM_ENC_JPEG:
        buf = np.frombuffer(frame.payload, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to decode JPEG camera frame at t={frame.t:.3f}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    elif frame.encoding == CAM_ENC_BGRA8:
        bgra = np.frombuffer(frame.payload, dtype=np.uint8).reshape(frame.height, frame.width, 4)
        rgb = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGB)
    else:
        raise ValueError(f"Unsupported camera encoding: {frame.encoding}")

    if rgb.shape[0] != size or rgb.shape[1] != size:
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    chw = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))
    return (chw - IMAGENET_MEAN) / IMAGENET_STD


def load_vjepa2_1_mlx_encoder(
    ckpt_path: pathlib.Path,
    variant: str = "vitb",
    img_size: int = 384,
    num_frames: int = 16,
    dtype_name: str = "fp32",
) -> tuple[nn.Module, int]:
    """Load Meta V-JEPA 2.1 `.pt` checkpoint directly into MLX VisionTransformer."""
    from vjepa2_core_mlx.models import vision_transformer as mx_vit

    common = dict(
        img_size=(img_size, img_size),
        patch_size=16,
        num_frames=num_frames,
        tubelet_size=2,
        uniform_power=False,
        use_rope=True,
        img_temporal_dim_size=1,
        interpolate_rope=True,
        use_silu=False,
        wide_silu=True,
    )
    if variant == "vitb":
        enc = mx_vit.vit_base(**common)
    elif variant == "vitl":
        enc = mx_vit.vit_large(**common)
    else:
        raise ValueError(f"Unknown V-JEPA 2.1 variant: {variant}")

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    enc_key = "ema_encoder" if "ema_encoder" in raw else "target_encoder"
    sd = raw[enc_key]

    dtype = {"fp32": mx.float32, "fp16": mx.float16, "bf16": mx.bfloat16}[dtype_name]
    weights: list[tuple[str, mx.array]] = []
    for k, v in sd.items():
        nk = k.replace("module.", "").replace("backbone.", "")
        if nk == "pos_embed":
            continue
        arr = v.detach().cpu().float().numpy()
        if nk in ("patch_embed.proj.weight", "patch_embed_img.proj.weight"):
            if arr.ndim == 4:
                arr = np.transpose(arr, (0, 2, 3, 1))
            elif arr.ndim == 5:
                arr = np.transpose(arr, (0, 2, 3, 4, 1))
        weights.append((nk, mx.array(arr).astype(dtype)))

    enc.load_weights(weights, strict=True)
    enc.eval()
    mx.eval(enc.parameters())
    return enc, int(enc.embed_dim)


def summarize_imu_window(
    imu_t: np.ndarray,
    imu_vec: np.ndarray,
    t_start: float,
    t_end: float,
) -> np.ndarray:
    """Compute fixed 32-dim IMU summary over [t_start, t_end]:
      - mean of 13 raw IMU channels (user_accel[3], gravity[3], gyro[3], quat[4])
      - std of 9 kinematic channels (accel[3], gravity[3], gyro[3])
      - integrated angular displacement (dt * gyro[3]) and velocity proxy (dt * accel[3])
      - quaternion delta (q_end - q_start)[4]
    """
    if len(imu_t) == 0:
        return np.zeros(32, dtype=np.float32)
    i0 = int(np.searchsorted(imu_t, t_start, side="left"))
    i1 = int(np.searchsorted(imu_t, t_end, side="right"))
    if i1 <= i0:
        idx = min(len(imu_t) - 1, max(0, i0))
        sub_t = imu_t[idx : idx + 1]
        sub_v = imu_vec[idx : idx + 1]
    else:
        sub_t = imu_t[i0:i1]
        sub_v = imu_vec[i0:i1]

    mean13 = sub_v.mean(axis=0)  # (13,)
    std9 = sub_v[:, :9].std(axis=0)  # (9,)
    dt = max(1e-3, float(t_end - t_start))
    if len(sub_t) >= 2:
        dts = np.diff(sub_t, prepend=sub_t[0]).reshape(-1, 1)
        int_accel = (sub_v[:, 0:3] * dts).sum(axis=0)
        int_gyro = (sub_v[:, 6:9] * dts).sum(axis=0)
    else:
        int_accel = sub_v[0, 0:3] * dt
        int_gyro = sub_v[0, 6:9] * dt
    dq = sub_v[-1, 9:13] - sub_v[0, 9:13]
    return np.concatenate([mean13, std9, int_accel, int_gyro, dq]).astype(np.float32)


def extract_anomaly_labels(
    step_times: np.ndarray,
    markers: list[SessionEventMarker],
) -> np.ndarray:
    """Build binary per-step labels for scripted unexpected-movement intervals."""
    intervals: list[tuple[float, float]] = []
    open_t: float | None = None
    for m in sorted(markers, key=lambda x: x.t):
        lbl = m.label.lower()
        if lbl in ("unexpected_movement_start", "anomaly_start", "unexpected_start"):
            open_t = m.t
        elif lbl in ("unexpected_movement_end", "anomaly_end", "unexpected_end"):
            if open_t is not None:
                intervals.append((open_t, m.t))
                open_t = None
        elif lbl in ("unexpected_movement", "anomaly"):
            # Point marker: treat [t - 0.25, t + 0.75] as active window
            intervals.append((m.t - 0.25, m.t + 0.75))
    if open_t is not None and len(step_times) > 0:
        intervals.append((open_t, float(step_times[-1])))

    y = np.zeros(len(step_times), dtype=np.int32)
    for lo, hi in intervals:
        y[(step_times >= lo) & (step_times <= hi)] = 1
    return y


def encode_session(
    session_dir: pathlib.Path,
    encoder: nn.Module,
    embed_dim: int,
    *,
    img_size: int = 384,
    tubelet_size: int = 2,
    dtype_name: str = "fp32",
) -> dict[str, Any]:
    """Encode every consecutive `tubelet_size`-frame window of a session with frozen V-JEPA 2.1."""
    sess = load_session(session_dir)
    n_cam = len(sess.camera)
    if n_cam < tubelet_size:
        raise ValueError(f"Session {sess.session_id} has only {n_cam} camera frames (< {tubelet_size})")

    dtype = {"fp32": mx.float32, "fp16": mx.float16, "bf16": mx.bfloat16}[dtype_name]
    imu_t = np.array([s.t for s in sess.imu], dtype=np.float64)
    imu_vec = (
        np.array([s.as_vector() for s in sess.imu], dtype=np.float32)
        if sess.imu
        else np.zeros((0, 13), dtype=np.float32)
    )

    n_steps = n_cam // tubelet_size
    z_mean = np.zeros((n_steps, embed_dim), dtype=np.float32)
    z_grid4 = np.zeros((n_steps, 4, embed_dim), dtype=np.float32)  # 2x2 spatial quadrant pools
    imu_step = np.zeros((n_steps, 32), dtype=np.float32)
    t_start = np.zeros(n_steps, dtype=np.float64)
    t_end = np.zeros(n_steps, dtype=np.float64)
    encode_ms: list[float] = []

    grid_side = img_size // 16
    half = grid_side // 2

    for i in range(n_steps):
        f0 = sess.camera[i * tubelet_size]
        f1 = sess.camera[i * tubelet_size + tubelet_size - 1]
        imgs = [decode_camera_frame_rgb(sess.camera[i * tubelet_size + k], size=img_size) for k in range(tubelet_size)]
        # Shape: (1, C, T, H, W)
        clip = np.stack(imgs, axis=1)[None, ...]
        x = mx.array(clip).astype(dtype)
        t0 = time.perf_counter()
        toks = encoder(x)  # (1, N_spatial, D)
        mx.eval(toks)
        encode_ms.append((time.perf_counter() - t0) * 1000.0)

        toks_np = np.array(toks[0].astype(mx.float32))  # (grid_side*grid_side, D)
        z_mean[i] = toks_np.mean(axis=0)
        grid = toks_np.reshape(grid_side, grid_side, embed_dim)
        z_grid4[i, 0] = grid[:half, :half].mean(axis=(0, 1))
        z_grid4[i, 1] = grid[:half, half:].mean(axis=(0, 1))
        z_grid4[i, 2] = grid[half:, :half].mean(axis=(0, 1))
        z_grid4[i, 3] = grid[half:, half:].mean(axis=(0, 1))

        t_start[i] = f0.t
        t_end[i] = f1.t
        imu_step[i] = summarize_imu_window(imu_t, imu_vec, f0.t, f1.t)

    t_mid = 0.5 * (t_start + t_end)
    anomaly = extract_anomaly_labels(t_mid, sess.markers)

    return {
        "session_id": sess.session_id,
        "z_mean": z_mean,
        "z_grid4": z_grid4,
        "imu_step": imu_step,
        "imu_t": imu_t,
        "imu_vec": imu_vec,
        "t_start": t_start,
        "t_end": t_end,
        "t_mid": t_mid,
        "anomaly": anomaly,
        "encode_ms": np.array(encode_ms, dtype=np.float32),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions-dir", required=True, help="Directory containing session subdirs")
    ap.add_argument("--out-dir", required=True, help="Directory to write cached .npz features")
    ap.add_argument("--ckpt", default="checkpoints/vjepa2_1/vjepa2_1_vitb_dist_vitG_384.pt")
    ap.add_argument("--variant", default="vitb", choices=["vitb", "vitl"])
    ap.add_argument("--img-size", type=int, default=384)
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16", "bf16"])
    args = ap.parse_args()

    sessions_root = pathlib.Path(args.sessions_dir)
    out_root = pathlib.Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    enc, embed_dim = load_vjepa2_1_mlx_encoder(
        pathlib.Path(args.ckpt),
        variant=args.variant,
        img_size=args.img_size,
        dtype_name=args.dtype,
    )
    print(f"Loaded V-JEPA 2.1 {args.variant} (D={embed_dim}, dtype={args.dtype})", flush=True)

    summary = []
    for sub in sorted(sessions_root.iterdir()):
        if not (sub.is_dir() and (sub / "manifest.json").exists()):
            continue
        res = encode_session(sub, enc, embed_dim, img_size=args.img_size, dtype_name=args.dtype)
        out_path = out_root / f"{res['session_id']}.npz"
        np.savez_compressed(
            out_path,
            z_mean=res["z_mean"],
            z_grid4=res["z_grid4"],
            imu_step=res["imu_step"],
            imu_t=res["imu_t"],
            imu_vec=res["imu_vec"],
            t_start=res["t_start"],
            t_end=res["t_end"],
            t_mid=res["t_mid"],
            anomaly=res["anomaly"],
            encode_ms=res["encode_ms"],
        )
        p50 = float(np.median(res["encode_ms"]))
        p95 = float(np.percentile(res["encode_ms"], 95))
        summary.append(
            {
                "session_id": res["session_id"],
                "steps": int(len(res["t_mid"])),
                "duration_s": round(float(res["t_end"][-1] - res["t_start"][0]), 2),
                "anomaly_steps": int(res["anomaly"].sum()),
                "encode_p50_ms": round(p50, 2),
                "encode_p95_ms": round(p95, 2),
            }
        )
        print(
            f"  {res['session_id']}: {len(res['t_mid'])} tubelets "
            f"({res['anomaly'].sum()} anomaly)  encode p50={p50:.1f} ms p95={p95:.1f} ms",
            flush=True,
        )

    (out_root / "extract_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
