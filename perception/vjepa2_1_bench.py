"""V-JEPA 2.1 ViT-B/16 vs ViT-L/16 real-weight parity and M4 Max encode latency benchmark.

Compares Meta's authoritative PyTorch reference (`facebookresearch/vjepa2`) against the
MLX port (`dgrauet/vjepa2-mlx`) on the exact downloaded V-JEPA 2.1 checkpoints:
  - checkpoints/vjepa2_1/vjepa2_1_vitb_dist_vitG_384.pt (ViT-B/16, ~86M)
  - checkpoints/vjepa2_1/vjepa2_1_vitl_dist_vitG_384.pt (ViT-L/16, ~304M)

Usage:
    uv run --python 3.13 --with mlx --with numpy --with torch --with einops --with timm \\
      --with safetensors --with huggingface-hub --with opencv-python-headless --with imageio \\
      --with /tmp/vjepa-ref/vjepa2-mlx/packages/vjepa2-core-mlx \\
      python3 perception/vjepa2_1_bench.py \\
      --vjepa2-repo /tmp/vjepa-ref/vjepa2 \\
      --out experiments/perception-2026-12-10/vjepa2_1_bench.json
"""
from __future__ import annotations

import argparse
import gc
import json
import pathlib
import platform
import statistics
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch


def clean_state_dict(raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        nk = k.replace("module.", "").replace("backbone.", "")
        out[nk] = v
    return out


def transpose_pt_conv(arr: np.ndarray) -> np.ndarray:
    # PyTorch Conv2d (O, I, H, W) -> MLX (O, H, W, I)
    # PyTorch Conv3d (O, I, T, H, W) -> MLX (O, T, H, W, I)
    if arr.ndim == 4:
        return np.transpose(arr, (0, 2, 3, 1))
    if arr.ndim == 5:
        return np.transpose(arr, (0, 2, 3, 4, 1))
    raise ValueError(f"Expected 4D or 5D conv weight, got shape {arr.shape}")


def load_pt_into_mlx_encoder(mx_encoder: nn.Module, pt_sd: dict[str, torch.Tensor]) -> int:
    """Transplant PyTorch V-JEPA 2.1 encoder state_dict directly into MLX VisionTransformer."""
    weights: list[tuple[str, mx.array]] = []
    for k, v in pt_sd.items():
        if k == "pos_embed":
            # RoPE encoder does not use static pos_embed
            continue
        arr = v.detach().cpu().float().numpy()
        if k in ("patch_embed.proj.weight", "patch_embed_img.proj.weight"):
            arr = transpose_pt_conv(arr)
        weights.append((k, mx.array(arr)))
    mx_encoder.load_weights(weights, strict=True)
    mx.eval(mx_encoder.parameters())
    return sum(int(w.size) for _, w in weights)


def build_models(
    variant: str,
    ckpt_path: pathlib.Path,
    img_size: int = 384,
    num_frames: int = 16,
) -> tuple[torch.nn.Module, nn.Module, int, dict[str, Any]]:
    from app.vjepa_2_1.models import vision_transformer as pt_vit
    from vjepa2_core_mlx.models import vision_transformer as mx_vit

    common_kwargs = dict(
        img_size=(img_size, img_size),
        patch_size=16,
        num_frames=num_frames,
        tubelet_size=2,
        uniform_power=False,
        use_rope=True,
        img_temporal_dim_size=1,
        interpolate_rope=True,
    )

    if variant == "vitb":
        pt_enc = pt_vit.vit_base(
            use_sdpa=True,
            use_SiLU=False,
            wide_SiLU=True,
            **common_kwargs,
        )
        mx_enc = mx_vit.vit_base(
            use_silu=False,
            wide_silu=True,
            **common_kwargs,
        )
    elif variant == "vitl":
        pt_enc = pt_vit.vit_large(
            use_sdpa=True,
            use_SiLU=False,
            wide_SiLU=True,
            **common_kwargs,
        )
        mx_enc = mx_vit.vit_large(
            use_silu=False,
            wide_silu=True,
            **common_kwargs,
        )
    else:
        raise ValueError(f"Unknown variant: {variant}")

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    ckpt_keys = list(raw.keys())
    enc_key = "ema_encoder" if "ema_encoder" in raw else "target_encoder"
    pt_sd = clean_state_dict(raw[enc_key])

    pt_enc.load_state_dict(pt_sd, strict=True)
    pt_enc.eval()

    n_params = load_pt_into_mlx_encoder(mx_enc, pt_sd)
    mx_enc.eval()
    return pt_enc, mx_enc, n_params, {"checkpoint_keys": ckpt_keys, "encoder_key": enc_key}


def diff_metrics(ref: np.ndarray, test: np.ndarray) -> dict[str, float]:
    ref64 = ref.astype(np.float64)
    test64 = test.astype(np.float64)
    diff = np.abs(ref64 - test64)
    rel_l2 = float(np.linalg.norm(ref64 - test64) / (np.linalg.norm(ref64) + 1e-12))
    # Mean token cosine similarity along last dim
    r_flat = ref64.reshape(-1, ref64.shape[-1])
    t_flat = test64.reshape(-1, test64.shape[-1])
    cos = np.sum(r_flat * t_flat, axis=-1) / (
        np.linalg.norm(r_flat, axis=-1) * np.linalg.norm(t_flat, axis=-1) + 1e-12
    )
    return {
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "rel_l2": rel_l2,
        "mean_cos": float(cos.mean()),
        "min_cos": float(cos.min()),
    }


def pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def bench_mlx(
    mx_enc: nn.Module,
    master_weights: list[tuple[str, mx.array]],
    clip_np: np.ndarray,
    dtype_name: str,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    dtype = {"fp32": mx.float32, "fp16": mx.float16, "bf16": mx.bfloat16}[dtype_name]
    mx_enc.load_weights([(k, v.astype(dtype)) for k, v in master_weights], strict=True)
    mx.eval(mx_enc.parameters())
    x = mx.array(clip_np).astype(dtype)
    mx.eval(x)

    mx.clear_cache()
    mx.reset_peak_memory()
    for _ in range(warmup):
        y = mx_enc(x)
        mx.eval(y)

    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        y = mx_enc(x)
        mx.eval(y)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    out_np = np.array(y.astype(mx.float32))
    peak_mb = mx.get_peak_memory() / (1024.0 * 1024.0)
    return {
        "dtype": dtype_name,
        "shape": list(clip_np.shape),
        "out_shape": list(out_np.shape),
        "warmup": warmup,
        "iters": iters,
        "p50_ms": round(statistics.median(times_ms), 2),
        "p95_ms": round(pct(times_ms, 95), 2),
        "p99_ms": round(pct(times_ms, 99), 2),
        "min_ms": round(min(times_ms), 2),
        "max_ms": round(max(times_ms), 2),
        "peak_metal_mb": round(peak_mb, 1),
        "_out": out_np,
    }


def bench_torch_mps(
    pt_enc: torch.nn.Module,
    clip_np: np.ndarray,
    dtype_name: str,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    if not torch.backends.mps.is_available():
        return {"available": False}
    dev = torch.device("mps")
    pt_enc = pt_enc.to(device=dev, dtype=torch.float32)
    x = torch.from_numpy(clip_np).to(device=dev, dtype=torch.float32)
    use_amp = dtype_name in ("fp16", "bf16")
    amp_dtype = torch.float16 if dtype_name == "fp16" else torch.bfloat16

    with torch.no_grad():
        for _ in range(warmup):
            if use_amp:
                with torch.autocast(device_type="mps", dtype=amp_dtype):
                    y = pt_enc(x)
            else:
                y = pt_enc(x)
            torch.mps.synchronize()
        times_ms: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            if use_amp:
                with torch.autocast(device_type="mps", dtype=amp_dtype):
                    y = pt_enc(x)
            else:
                y = pt_enc(x)
            torch.mps.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        out_np = y.float().cpu().numpy()

    return {
        "available": True,
        "dtype": f"amp_{dtype_name}" if use_amp else "fp32",
        "shape": list(clip_np.shape),
        "out_shape": list(out_np.shape),
        "warmup": warmup,
        "iters": iters,
        "p50_ms": round(statistics.median(times_ms), 2),
        "p95_ms": round(pct(times_ms, 95), 2),
        "p99_ms": round(pct(times_ms, 99), 2),
        "min_ms": round(min(times_ms), 2),
        "max_ms": round(max(times_ms), 2),
        "_out": out_np,
    }


def run_variant(
    variant: str,
    ckpt_path: pathlib.Path,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    from mlx.utils import tree_flatten

    print(f"\n=== V-JEPA 2.1 {variant.upper()} ({ckpt_path.name}) ===", flush=True)
    pt_enc, mx_enc, n_params, meta = build_models(variant, ckpt_path, img_size=384, num_frames=16)
    master_weights = [(k, v.astype(mx.float32)) for k, v in tree_flatten(mx_enc.parameters())]
    mx.eval([v for _, v in master_weights])
    print(f"Loaded {n_params:,} params (key={meta['encoder_key']})", flush=True)

    rng = np.random.default_rng(20261210)

    # 1) Real-weight parity check at native 384x384, T=4 (2 tubelets, 1152 tokens)
    clip_parity = rng.standard_normal((1, 3, 4, 384, 384), dtype=np.float32)
    with torch.no_grad():
        t0 = time.perf_counter()
        ref_cpu = pt_enc(torch.from_numpy(clip_parity)).numpy()
        cpu_ms = (time.perf_counter() - t0) * 1000.0

    parity: dict[str, Any] = {
        "clip_shape": list(clip_parity.shape),
        "out_shape": list(ref_cpu.shape),
        "torch_cpu_fp32_ms": round(cpu_ms, 2),
    }

    for dt in ("fp32", "fp16", "bf16"):
        mx_res = bench_mlx(mx_enc, master_weights, clip_parity, dt, warmup=2, iters=5)
        dm = diff_metrics(ref_cpu, mx_res.pop("_out"))
        parity[f"mlx_{dt}_vs_torch_cpu_fp32"] = dm
        print(
            f"  Parity MLX {dt} vs PyTorch CPU fp32: "
            f"rel_l2={dm['rel_l2']:.2e} max_abs={dm['max_abs']:.2e} mean_cos={dm['mean_cos']:.6f}",
            flush=True,
        )

    mps_parity_res = bench_torch_mps(pt_enc, clip_parity, "fp32", warmup=2, iters=5)
    if mps_parity_res.get("available"):
        dm_mps = diff_metrics(ref_cpu, mps_parity_res.pop("_out"))
        parity["torch_mps_fp32_vs_cpu_fp32"] = dm_mps
        print(
            f"  Parity PyTorch MPS fp32 vs CPU fp32: "
            f"rel_l2={dm_mps['rel_l2']:.2e} max_abs={dm_mps['max_abs']:.2e} mean_cos={dm_mps['mean_cos']:.6f}",
            flush=True,
        )

    # 2) Latency sweep across streaming clip shapes on MLX (fp16, bf16, fp32) + PyTorch MPS
    configs = [
        (2, 256),
        (4, 256),
        (8, 256),
        (2, 384),
        (4, 384),
        (8, 384),
        (16, 384),
    ]
    timings: list[dict[str, Any]] = []
    for t_frames, res in configs:
        clip = rng.standard_normal((1, 3, t_frames, res, res), dtype=np.float32)
        for dt in ("fp16", "bf16", "fp32"):
            r = bench_mlx(mx_enc, master_weights, clip, dt, warmup=warmup, iters=iters)
            r.pop("_out", None)
            r["backend"] = "mlx"
            r["t_frames"] = t_frames
            r["resolution"] = res
            timings.append(r)
            print(
                f"  MLX {dt:4s} T={t_frames:2d} {res}x{res}: "
                f"p50={r['p50_ms']:6.2f} ms  p95={r['p95_ms']:6.2f} ms  peak={r['peak_metal_mb']:6.1f} MB",
                flush=True,
            )

        if t_frames <= 8:
            for mps_dt in ("fp16", "fp32"):
                rm = bench_torch_mps(pt_enc, clip, mps_dt, warmup=warmup, iters=iters)
                if rm.get("available"):
                    rm.pop("_out", None)
                    rm["backend"] = "torch_mps"
                    rm["t_frames"] = t_frames
                    rm["resolution"] = res
                    timings.append(rm)
                    print(
                        f"  MPS {rm['dtype']:8s} T={t_frames:2d} {res}x{res}: "
                        f"p50={rm['p50_ms']:6.2f} ms  p95={rm['p95_ms']:6.2f} ms",
                        flush=True,
                    )

    del pt_enc, mx_enc, master_weights
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    mx.clear_cache()

    return {
        "variant": variant,
        "checkpoint": ckpt_path.name,
        "params": n_params,
        "fp16_weights_mb": round(n_params * 2 / (1024 * 1024), 1),
        "fp32_weights_mb": round(n_params * 4 / (1024 * 1024), 1),
        "meta": meta,
        "parity": parity,
        "timings": timings,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vjepa2-repo", default="/tmp/vjepa-ref/vjepa2")
    ap.add_argument("--ckpt-dir", default="checkpoints/vjepa2_1")
    ap.add_argument("--variants", nargs="+", default=["vitb", "vitl"])
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--out", default="experiments/perception-2026-12-10/vjepa2_1_bench.json")
    args = ap.parse_args()

    sys.path.insert(0, str(pathlib.Path(args.vjepa2_repo).resolve()))

    ckpt_map = {
        "vitb": pathlib.Path(args.ckpt_dir) / "vjepa2_1_vitb_dist_vitG_384.pt",
        "vitl": pathlib.Path(args.ckpt_dir) / "vjepa2_1_vitl_dist_vitG_384.pt",
    }

    report: dict[str, Any] = {
        "machine": platform.machine(),
        "platform": platform.platform(),
        "mlx_version": mx.__version__,
        "mlx_device": str(mx.default_device()),
        "torch_version": torch.__version__,
        "variants": {},
    }

    for v in args.variants:
        report["variants"][v] = run_variant(v, ckpt_map[v], warmup=args.warmup, iters=args.iters)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
