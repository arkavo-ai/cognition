"""Export frozen Meta V-JEPA 2.1 ViT-B/16 (T=2, 384x384) to Core ML (.mlpackage) for macOS/iOS ANE & GPU.

Wraps `facebookresearch/vjepa2` ViT-B/16 (`ema_encoder`) to take a normalized
2-frame clip `(1, 3, 2, 384, 384)` and directly output:
  - `pooled_embedding`: `(768,)` L2-normalized global embedding
  - `spatial_blocks`  : `(16, 768)` L2-normalized 4x4 spatial block embeddings
    (directly feeds Swift `OnlineIMUSurpriseDetector` with zero post-processing!)

Usage:
    uv run --python 3.12 --with coremltools --with torch==2.7.0 --with numpy \\
      --with einops --with timm \\
      python3 perception/export_vjepa_coreml.py \\
      --ckpt checkpoints/vjepa2_1/vjepa2_1_vitb_dist_vitG_384.pt \\
      --vjepa2-repo /tmp/vjepa-ref/vjepa2 \\
      --out checkpoints/vjepa2_1/vjepa2_1_vitb_t2.mlpackage
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
import time
from typing import Any

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class VJEPA21CoreMLWrapper(nn.Module):
    """Exports both L2-normalized global pooled embedding and 4x4 (16) spatial block embeddings."""

    def __init__(self, encoder: nn.Module, img_size: int = 384, patch_size: int = 16) -> None:
        super().__init__()
        if img_size % (patch_size * 4) != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by {patch_size * 4} for 4x4 block pooling")
        self.encoder = encoder
        self.grid_hw = img_size // patch_size
        self.pool_k = self.grid_hw // 4

    def forward(self, clip: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # clip: (1, 3, 2, H, W) -> feats: (1, grid_hw^2, D)
        feats = self.encoder(clip)
        pooled = F.normalize(feats.mean(dim=1).squeeze(0), p=2, dim=-1)  # (D,)
        # Pool grid_hw x grid_hw -> 4x4 blocks via rank-4 avg_pool2d (Core ML max rank is 5)
        d = feats.shape[-1]
        grid = feats.view(1, self.grid_hw, self.grid_hw, d).permute(0, 3, 1, 2)
        blocks = F.avg_pool2d(grid, kernel_size=self.pool_k, stride=self.pool_k).permute(0, 2, 3, 1).reshape(16, d)
        blocks = F.normalize(blocks, p=2, dim=-1)  # (16, D)
        return pooled, blocks


def dir_size_mib(path: pathlib.Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024 * 1024)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=pathlib.Path, default=pathlib.Path("checkpoints/vjepa2_1/vjepa2_1_vitb_dist_vitG_384.pt"))
    ap.add_argument("--vjepa2-repo", type=pathlib.Path, default=pathlib.Path("/tmp/vjepa-ref/vjepa2"))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("checkpoints/vjepa2_1/vjepa2_1_vitb_t2.mlpackage"))
    ap.add_argument("--img-size", type=int, default=384)
    args = ap.parse_args()

    if not args.ckpt.exists():
        raise FileNotFoundError(f"V-JEPA 2.1 checkpoint not found: {args.ckpt}")
    if not args.vjepa2_repo.exists():
        raise FileNotFoundError(f"vjepa2 reference repo not found: {args.vjepa2_repo}")

    sys.path.insert(0, str(args.vjepa2_repo))
    from app.vjepa_2_1.models import vision_transformer as pt_vit
    from app.vjepa_2_1.models.utils import modules as vjepa_modules

    def _coreml_safe_rotate_queries_or_keys(x, pos, n_registers, has_cls_first):
        """Identical to Meta's rotate_queries_or_keys, replacing 1D torch.einsum with broadcast multiply."""
        _, _, n_tok, d = x.size()
        n_cls = 1 if has_cls_first else 0
        start_ctx = n_cls
        end_ctx = n_tok - n_registers

        x_cls = x[..., :n_cls, :] if n_cls else None
        x_ctx = x[..., start_ctx:end_ctx, :]
        x_reg = x[..., end_ctx:, :] if n_registers > 0 else None

        omega = torch.arange(d // 2, dtype=x.dtype, device=x.device)
        omega = 1.0 / (10000.0 ** (omega / (d / 2.0)))
        freq = pos.to(x.dtype).unsqueeze(-1) * omega

        emb_sin = freq.sin().repeat_interleave(2, dim=-1)
        emb_cos = freq.cos().repeat_interleave(2, dim=-1)

        y = x_ctx.unflatten(-1, (-1, 2))
        y1, y2 = y.unbind(dim=-1)
        y = torch.stack((-y2, y1), dim=-1).flatten(-2)

        out_ctx = (x_ctx * emb_cos) + (y * emb_sin)

        parts = []
        if n_cls:
            parts.append(x_cls)
        parts.append(out_ctx)
        if n_registers:
            parts.append(x_reg)
        return torch.cat(parts, dim=-2)

    enc = pt_vit.vit_base(
        img_size=(args.img_size, args.img_size),
        patch_size=16,
        num_frames=2,
        tubelet_size=2,
        uniform_power=False,
        use_rope=True,
        img_temporal_dim_size=1,
        interpolate_rope=True,
        use_silu=False,
        wide_silu=True,
    )

    raw = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)
    enc_key = "ema_encoder" if "ema_encoder" in raw else "target_encoder"
    sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in raw[enc_key].items()}
    enc.load_state_dict(sd, strict=True)
    enc.eval()

    wrapper = VJEPA21CoreMLWrapper(enc, img_size=args.img_size).eval()
    rng = np.random.default_rng(42)
    ex_clip = torch.tensor(rng.standard_normal((1, 3, 2, args.img_size, args.img_size)), dtype=torch.float32)

    # Compute unpatched PyTorch reference first, then patch RoPE for Core ML tracing
    print("Computing unpatched PyTorch reference & tracing V-JEPA 2.1 ViT-B/16 (T=2, 384x384)...", flush=True)
    with torch.no_grad():
        ref_pooled, ref_blocks = wrapper(ex_clip)
        vjepa_modules.rotate_queries_or_keys = _coreml_safe_rotate_queries_or_keys
        patched_pooled, patched_blocks = wrapper(ex_clip)
        patch_diff = float(torch.max(torch.abs(ref_pooled - patched_pooled)).item())
        print(f"RoPE CoreML-safe patch max|diff| = {patch_diff:.2e}", flush=True)
        if patch_diff > 1e-5:
            raise RuntimeError(f"RoPE patch diverged from reference: {patch_diff}")
        traced = torch.jit.trace(wrapper, ex_clip)

    print("Converting to Core ML MLProgram (FP16)...", flush=True)
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="clip", shape=(1, 3, 2, args.img_size, args.img_size), dtype=np.float32)],
        outputs=[
            ct.TensorType(name="pooled_embedding", dtype=np.float32),
            ct.TensorType(name="spatial_blocks", dtype=np.float32),
        ],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        shutil.rmtree(args.out)
    mlmodel.save(str(args.out))
    size_mib = round(dir_size_mib(args.out), 2)
    print(f"Saved {args.out} ({size_mib} MiB)", flush=True)

    # Parity + latency benchmark across compute units
    inp = {"clip": ex_clip.numpy().astype(np.float32)}
    results: dict[str, Any] = {}
    for cu_name, cu in [
        ("ALL", ct.ComputeUnit.ALL),
        ("CPU_AND_GPU", ct.ComputeUnit.CPU_AND_GPU),
        ("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE),
    ]:
        loaded = ct.models.MLModel(str(args.out), compute_units=cu)
        for _ in range(3):
            out = loaded.predict(inp)
        times = []
        for _ in range(15):
            t0 = time.perf_counter()
            out = loaded.predict(inp)
            times.append((time.perf_counter() - t0) * 1000.0)
        times.sort()
        p_out = out["pooled_embedding"]
        p_ref = ref_pooled.numpy()
        p_cos = float(np.dot(p_out, p_ref) / (np.linalg.norm(p_out) * np.linalg.norm(p_ref) + 1e-8))
        b_out = out["spatial_blocks"]
        b_ref = ref_blocks.numpy()
        b_cos = float(
            np.mean(
                np.sum(b_out * b_ref, axis=-1)
                / (np.linalg.norm(b_out, axis=-1) * np.linalg.norm(b_ref, axis=-1) + 1e-8)
            )
        )
        results[cu_name] = {
            "p50_ms": round(times[len(times) // 2], 2),
            "p95_ms": round(times[int(0.95 * len(times))], 2),
            "pooled_cosine": round(p_cos, 6),
            "blocks_mean_cosine": round(b_cos, 6),
        }
        print(
            f"CoreML V-JEPA [{cu_name:11s}]: p50={results[cu_name]['p50_ms']}ms "
            f"p95={results[cu_name]['p95_ms']}ms | pooled_cos={p_cos:.6f} blocks_cos={b_cos:.6f}",
            flush=True,
        )

    summary_path = args.out.parent / "vjepa2_1_vitb_t2_coreml_bench.json"
    summary_path.write_text(
        json.dumps({"package": str(args.out.name), "size_mib": size_mib, "bench_mac": results}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
