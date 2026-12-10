"""Export MLX ShiftEquivariantPredictor (v2) to Core ML (.mlpackage) for Apple Silicon ANE/GPU.

Mirrors `world-model/predictor.py::ShiftEquivariantPredictor` 1:1 in PyTorch, baking
the training-fit `imu_scale` and `z_scale` buffers inside the MLProgram so Swift
(`CoreMLFutureStatePredictor`) passes raw L2-normalized V-JEPA 2.1 embeddings +
62-dim pose-invariant IMU kinematics and directly receives:
  - `z_hat`: `(1, 768)` L2-normalized predicted future embedding
  - `expected_err`: `(1,)` calibrated expected L2 prediction error (for ego-motion-compensated surprise)
  - `filter_weights`: `(1, 3)` adaptive shift-equivariant temporal filter weights

Usage:
    uv run --python 3.12 --with coremltools --with torch==2.7.0 --with numpy --with safetensors \\
      python3 world-model/export_coreml.py \\
      --run experiments/perception-2026-12-10/runs/predictor-v2-l2norm/visual_imu_action \\
      --out checkpoints/world_model/future-state-predictor-v2 \\
      --fixture-npz experiments/perception-2026-12-10/cache/real-sessions/env-multicam-20261208-182307-ipad-pro.npz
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
import safetensors.torch as st_torch
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent


class TorchShiftEquivariantPredictor(nn.Module):
    """Exact 1:1 PyTorch mirror of `predictor.py::ShiftEquivariantPredictor` (v2)."""

    def __init__(
        self,
        d_z: int,
        d_imu: int,
        ctx_steps: int,
        n_horizons: int,
        d_r: int,
        d_g: int,
        l2_normalize_out: bool,
        z_scale: float,
        imu_scale: np.ndarray | None,
    ) -> None:
        super().__init__()
        self.d_z = d_z
        self.d_imu = d_imu
        self.ctx_steps = ctx_steps
        self.n_lags = ctx_steps - 1
        self.l2_normalize_out = l2_normalize_out

        self.register_buffer("z_scale", torch.tensor(float(z_scale), dtype=torch.float32))
        if imu_scale is not None:
            self.register_buffer("imu_scale", torch.tensor(imu_scale.reshape(1, -1), dtype=torch.float32))
        else:
            self.imu_scale = None

        self.n_vis_scalars = self.n_lags * 2 + max(1, self.n_lags)
        self.h_emb = nn.Embedding(n_horizons, 16)
        self.imu_proj = nn.Linear(d_imu, 64) if d_imu > 0 else None
        self.imu_norm = nn.LayerNorm(64, eps=1e-5) if d_imu > 0 else None

        g_in = self.n_vis_scalars + 16 + (64 if d_imu > 0 else 0)
        self.g_fc1 = nn.Linear(g_in, d_g)
        self.g_norm1 = nn.LayerNorm(d_g, eps=1e-5)
        self.g_fc2 = nn.Linear(d_g, d_g)
        self.g_norm2 = nn.LayerNorm(d_g, eps=1e-5)
        self.fc_w = nn.Linear(d_g, self.n_lags)
        self.fc_gate = nn.Linear(d_g, 1)
        self.fc_err = nn.Linear(d_g, 1)

        self.vel_proj = nn.Linear(d_z, d_r, bias=False)
        self.res_fc1 = nn.Linear(self.n_lags * d_r + d_g, d_r * 2)
        self.res_norm1 = nn.LayerNorm(d_r * 2, eps=1e-5)
        self.res_fc2 = nn.Linear(d_r * 2, d_z)

    def forward(
        self,
        ctx_z: torch.Tensor,
        h_idx: torch.Tensor,
        imu_kin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # ctx_z: (B, K, D), h_idx: (B,) int32, imu_kin: (B, d_imu) float32
        cz = ctx_z / self.z_scale
        cur_z = cz[:, -1, :]  # (B, D)
        offs = torch.stack([cz[:, self.ctx_steps - 2 - k, :] - cur_z for k in range(self.n_lags)], dim=1)
        vels = torch.stack(
            [cz[:, self.ctx_steps - 1 - k, :] - cz[:, self.ctx_steps - 2 - k, :] for k in range(self.n_lags)],
            dim=1,
        )

        vel_norms = torch.sqrt(torch.sum(vels * vels, dim=-1) + 1e-8)
        off_norms = torch.sqrt(torch.sum(offs * offs, dim=-1) + 1e-8)
        cos_parts = []
        for k in range(self.n_lags - 1):
            dot = torch.sum(vels[:, k, :] * vels[:, k + 1, :], dim=-1)
            cos_parts.append(dot / (vel_norms[:, k] * vel_norms[:, k + 1] + 1e-4))
        dot_span = torch.sum(vels[:, 0, :] * (-offs[:, -1, :]), dim=-1)
        cos_parts.append(dot_span / (vel_norms[:, 0] * off_norms[:, -1] + 1e-4))
        vis_dyn = torch.cat([vel_norms, off_norms, torch.stack(cos_parts, dim=-1)], dim=-1)

        parts = [vis_dyn, self.h_emb(h_idx)]
        if self.imu_proj is not None and self.imu_scale is not None:
            im = torch.clamp(imu_kin / self.imu_scale, -10.0, 10.0)
            parts.append(F.gelu(self.imu_norm(self.imu_proj(im))))

        g = F.gelu(self.g_norm1(self.g_fc1(torch.cat(parts, dim=-1))))
        g = F.gelu(self.g_norm2(self.g_fc2(g)))

        w = self.fc_w(g)  # (B, n_lags)
        z_base = cur_z + torch.sum(w.unsqueeze(-1) * offs, dim=1)

        v_h = self.vel_proj(vels).flatten(1)
        r = F.gelu(self.res_norm1(self.res_fc1(torch.cat([v_h, g], dim=-1))))
        gate = torch.sigmoid(self.fc_gate(g))
        z_hat = z_base + gate * self.res_fc2(r)
        if self.l2_normalize_out:
            z_hat = z_hat / (torch.sqrt(torch.sum(z_hat * z_hat, dim=-1, keepdim=True) + 1e-12) + 1e-8)
        z_hat = z_hat * self.z_scale

        raw_err = self.fc_err(g).squeeze(-1)
        expected_err = (torch.log(1.0 + torch.exp(torch.clamp(raw_err, -10.0, 10.0))) + 1e-4) * self.z_scale
        return z_hat, expected_err, w


def dir_size_mib(path: pathlib.Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024 * 1024)


def _quat_rel_rotvec(q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    n0 = float(np.linalg.norm(q0))
    n1 = float(np.linalg.norm(q1))
    if n0 < 1e-6 or n1 < 1e-6:
        return np.zeros(3, dtype=np.float32)
    x0, y0, z0, w0 = (q0 / n0).tolist()
    x1, y1, z1, w1 = (q1 / n1).tolist()
    cx, cy, cz, cw = -x0, -y0, -z0, w0
    rx = cw * x1 + cx * w1 + cy * z1 - cz * y1
    ry = cw * y1 - cx * z1 + cy * w1 + cz * x1
    rz = cw * z1 + cx * y1 - cy * x1 + cz * w1
    rw = cw * w1 - cx * x1 - cy * y1 - cz * z1
    if rw < 0.0:
        rx, ry, rz = -rx, -ry, -rz
    return np.array([2.0 * rx, 2.0 * ry, 2.0 * rz], dtype=np.float32)


def _summarize_kin(imu_t: np.ndarray, imu_vec: np.ndarray, t0: float, t1: float) -> np.ndarray:
    if len(imu_t) == 0 or t1 <= t0:
        return np.zeros(20, dtype=np.float32)
    i0 = int(np.searchsorted(imu_t, t0, side="left"))
    i1 = int(np.searchsorted(imu_t, t1, side="right"))
    if i1 <= i0:
        idx = min(len(imu_t) - 1, max(0, i0))
        sub_t, sub_v = imu_t[idx : idx + 1], imu_vec[idx : idx + 1]
    else:
        sub_t, sub_v = imu_t[i0:i1], imu_vec[i0:i1]
    dt = max(1e-3, float(t1 - t0))
    if len(sub_t) >= 2:
        dts = np.diff(sub_t, prepend=sub_t[0]).reshape(-1, 1)
        int_accel = (sub_v[:, 0:3] * dts).sum(axis=0)
        int_gyro = (sub_v[:, 6:9] * dts).sum(axis=0)
    else:
        int_accel = sub_v[0, 0:3] * dt
        int_gyro = sub_v[0, 6:9] * dt
    mean_accel = sub_v[:, 0:3].mean(axis=0)
    mean_gyro = sub_v[:, 6:9].mean(axis=0)
    gyro_rms = np.array([float(np.sqrt(np.mean(np.sum(sub_v[:, 6:9] ** 2, axis=-1))))], dtype=np.float32)
    accel_rms = np.array([float(np.sqrt(np.mean(np.sum(sub_v[:, 0:3] ** 2, axis=-1))))], dtype=np.float32)
    delta_grav = sub_v[-1, 3:6] - sub_v[0, 3:6]
    rel_rot = _quat_rel_rotvec(sub_v[0, 9:13], sub_v[-1, 9:13])
    return np.concatenate([int_gyro, mean_gyro, gyro_rms, int_accel, mean_accel, accel_rms, delta_grav, rel_rot]).astype(
        np.float32
    )


def build_real_fixtures(npz_path: pathlib.Path, ctx_steps: int, l2_norm: bool) -> list[dict[str, Any]]:
    d = np.load(str(npz_path))
    z = d["z_mean"].astype(np.float32)
    if l2_norm:
        z = z / (np.linalg.norm(z, axis=-1, keepdims=True) + 1e-8)
    t_mid = d["t_mid"].astype(np.float64)
    imu_t = d["imu_t"].astype(np.float64)
    imu_vec = d["imu_vec"].astype(np.float32)

    # Pick 4 representative timestamps: 2 calm + 2 highest-gyro pan windows
    n = len(z)
    scored: list[tuple[float, int]] = []
    for i in range(ctx_steps, n - 3):
        a20 = _summarize_kin(imu_t, imu_vec, float(t_mid[i]), float(t_mid[i + 2]))
        scored.append((float(a20[6]), i))
    scored.sort(key=lambda x: x[0])
    calm_lo = scored[len(scored) // 6][1]
    calm_mid = scored[len(scored) // 2][1]
    pan_hi1 = scored[-1][1]
    pan_hi2 = scored[max(0, len(scored) - 8)][1]
    cand_indices = sorted(set([calm_lo, calm_mid, pan_hi2, pan_hi1]))
    fixtures = []
    for i in cand_indices:
        t_cur = float(t_mid[i])
        t_ctx0 = float(t_mid[i - ctx_steps + 1])
        t_prev = float(t_mid[i - 1])
        t_fut = float(t_mid[i + 2])  # ~0.5s ahead
        p_win = _summarize_kin(imu_t, imu_vec, t_ctx0, t_cur)
        p_step = _summarize_kin(imu_t, imu_vec, t_prev, t_cur)
        a_kin20 = _summarize_kin(imu_t, imu_vec, t_cur, t_fut)
        p_mg, a_mg = p_step[3:6], a_kin20[3:6]
        g_align = float(np.dot(p_mg, a_mg) / (float(np.linalg.norm(p_mg)) * float(np.linalg.norm(a_mg)) + 0.05))
        s_ratio = float(min(5.0, float(a_kin20[6]) / (float(p_step[6]) + 0.05)))
        imu_kin = np.concatenate([p_win, p_step, a_kin20, np.array([g_align, s_ratio], dtype=np.float32)])
        fixtures.append(
            {
                "step_index": int(i),
                "ctx_z": z[i - ctx_steps + 1 : i + 1],
                "h_idx": 0,
                "imu_kin": imu_kin,
                "tgt_z": z[i + 2],
                "gyro_rms": float(a_kin20[6]),
            }
        )
    return fixtures


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=pathlib.Path, required=True, help="Saved MLX predictor v2 run dir")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output Core ML pack directory")
    ap.add_argument("--fixture-npz", type=pathlib.Path, default=None, help="Optional real .npz for parity fixtures")
    ap.add_argument("--bench-out", type=pathlib.Path, default=None, help="Optional path to write bench JSON")
    args = ap.parse_args()

    cfg = json.loads((args.run / "config.json").read_text())
    if cfg.get("arch") != "v2":
        raise ValueError(f"Expected arch=v2 checkpoint, got {cfg.get('arch')}")
    norm = np.load(str(args.run / "norm.npz"))
    z_scale = float(norm["z_scale"][0])
    imu_scale = norm["imu_scale"] if "imu_scale" in norm else None

    d_z = int(cfg["d_z"])
    d_imu = int(cfg["d_imu"])
    ctx_steps = int(cfg["ctx_steps"])
    n_horizons = int(cfg["n_horizons"])
    d_r = int(cfg["d_r"])
    d_g = int(cfg["d_g"])
    l2_norm = bool(cfg["l2_normalize_z"])

    model = TorchShiftEquivariantPredictor(
        d_z=d_z,
        d_imu=d_imu,
        ctx_steps=ctx_steps,
        n_horizons=n_horizons,
        d_r=d_r,
        d_g=d_g,
        l2_normalize_out=l2_norm,
        z_scale=z_scale,
        imu_scale=imu_scale,
    ).eval()

    sd = st_torch.load_file(str(args.run / "best.safetensors"))
    # Strict key mapping check (MLX saves exact matching linear/layernorm/embedding parameter names)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    allowed_missing = {"z_scale", "imu_scale"}
    bad_missing = [k for k in missing if k not in allowed_missing]
    if bad_missing or unexpected:
        raise RuntimeError(f"Weight load mismatch: missing={bad_missing}, unexpected={unexpected}")

    rng = np.random.default_rng(7)
    ex_ctx = rng.standard_normal((1, ctx_steps, d_z)).astype(np.float32)
    if l2_norm:
        ex_ctx /= np.linalg.norm(ex_ctx, axis=-1, keepdims=True) + 1e-8
    ex_h = np.array([0], dtype=np.int32)
    ex_imu = rng.standard_normal((1, max(1, d_imu))).astype(np.float32) * 0.2

    with torch.no_grad():
        t_ctx = torch.from_numpy(ex_ctx)
        t_h = torch.from_numpy(ex_h)
        t_imu = torch.from_numpy(ex_imu)
        ref_z, ref_e, ref_w = model(t_ctx, t_h, t_imu)
        traced = torch.jit.trace(model, (t_ctx, t_h, t_imu))

    print("Converting ShiftEquivariantPredictor (v2) to Core ML MLProgram (FP16)...", flush=True)
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="ctx_z", shape=(1, ctx_steps, d_z), dtype=np.float32),
            ct.TensorType(name="h_idx", shape=(1,), dtype=np.int32),
            ct.TensorType(name="imu_kin", shape=(1, max(1, d_imu)), dtype=np.float32),
        ],
        outputs=[
            ct.TensorType(name="z_hat", dtype=np.float32),
            ct.TensorType(name="expected_err", dtype=np.float32),
            ct.TensorType(name="filter_weights", dtype=np.float32),
        ],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    pkg_path = args.out / "FutureStatePredictor.mlpackage"
    if pkg_path.exists():
        shutil.rmtree(pkg_path)
    mlmodel.save(str(pkg_path))
    size_mib = round(dir_size_mib(pkg_path), 2)
    print(f"Saved {pkg_path} ({size_mib} MiB)", flush=True)

    # Parity & latency benchmark across compute units
    inp = {"ctx_z": ex_ctx, "h_idx": ex_h, "imu_kin": ex_imu}
    bench: dict[str, Any] = {}
    for cu_name, cu in [
        ("ALL", ct.ComputeUnit.ALL),
        ("CPU_AND_GPU", ct.ComputeUnit.CPU_AND_GPU),
        ("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE),
    ]:
        loaded = ct.models.MLModel(str(pkg_path), compute_units=cu)
        for _ in range(10):
            out = loaded.predict(inp)
        ts = []
        for _ in range(100):
            t0 = time.perf_counter()
            out = loaded.predict(inp)
            ts.append((time.perf_counter() - t0) * 1000.0)
        ts.sort()
        oz = out["z_hat"][0]
        rz = ref_z.numpy()[0]
        cos = float(np.dot(oz, rz) / (np.linalg.norm(oz) * np.linalg.norm(rz) + 1e-8))
        max_z_diff = float(np.max(np.abs(oz - rz)))
        err_diff = float(abs(float(out["expected_err"][0]) - float(ref_e.numpy()[0])))
        bench[cu_name] = {
            "p50_ms": round(ts[len(ts) // 2], 3),
            "p95_ms": round(ts[int(round(0.95 * (len(ts) - 1)))], 3),
            "z_hat_cosine": round(cos, 6),
            "z_hat_max_abs_diff": round(max_z_diff, 6),
            "expected_err_abs_diff": round(err_diff, 6),
        }
        print(
            f"CoreML Predictor [{cu_name:11s}]: p50={bench[cu_name]['p50_ms']:.3f}ms "
            f"p95={bench[cu_name]['p95_ms']:.3f}ms | cos={cos:.6f} max_z={max_z_diff:.6f} err_diff={err_diff:.6f}",
            flush=True,
        )

    # Real-session parity fixtures for Swift verification
    fixture_summary: list[dict[str, Any]] = []
    if args.fixture_npz is not None and args.fixture_npz.exists():
        loaded_ne = ct.models.MLModel(str(pkg_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
        raw_fx = build_real_fixtures(args.fixture_npz, ctx_steps=ctx_steps, l2_norm=l2_norm)
        for fx in raw_fx:
            with torch.no_grad():
                pz, pe, pw = model(
                    torch.from_numpy(fx["ctx_z"][None, ...]),
                    torch.tensor([fx["h_idx"]], dtype=torch.int32),
                    torch.from_numpy(fx["imu_kin"][None, ...]),
                )
            cm_out = loaded_ne.predict(
                {
                    "ctx_z": fx["ctx_z"][None, ...].astype(np.float32),
                    "h_idx": np.array([fx["h_idx"]], dtype=np.int32),
                    "imu_kin": fx["imu_kin"][None, ...].astype(np.float32),
                }
            )
            cm_z = cm_out["z_hat"][0]
            pt_z = pz.numpy()[0]
            fixture_summary.append(
                {
                    "step_index": fx["step_index"],
                    "gyro_rms": round(fx["gyro_rms"], 4),
                    "h_idx": fx["h_idx"],
                    "ctx_z": np.round(fx["ctx_z"], 6).tolist(),
                    "imu_kin": np.round(fx["imu_kin"], 6).tolist(),
                    "ref_z_hat": np.round(pt_z, 6).tolist(),
                    "ref_expected_err": round(float(pe.numpy()[0]), 6),
                    "ref_filter_weights": np.round(pw.numpy()[0], 6).tolist(),
                    "coreml_cos": round(
                        float(np.dot(cm_z, pt_z) / (np.linalg.norm(cm_z) * np.linalg.norm(pt_z) + 1e-8)), 6
                    ),
                    "coreml_expected_err": round(float(cm_out["expected_err"][0]), 6),
                }
            )
        (args.out / "parity_fixtures.json").write_text(json.dumps(fixture_summary, indent=2) + "\n")
        print(f"Wrote {len(fixture_summary)} real-session parity fixtures -> {args.out / 'parity_fixtures.json'}", flush=True)

    manifest = {
        "schema": "cognition/world-model-coreml/v2",
        "arch": "ShiftEquivariantPredictor",
        "arm": cfg["arm"],
        "package": "FutureStatePredictor.mlpackage",
        "size_mib": size_mib,
        "params": cfg["params"],
        "d_z": d_z,
        "d_imu": d_imu,
        "ctx_steps": ctx_steps,
        "horizons_s": cfg["horizons_s"],
        "l2_normalize_z": l2_norm,
        "bench_mac": bench,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if args.bench_out is not None:
        args.bench_out.parent.mkdir(parents=True, exist_ok=True)
        args.bench_out.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Wrote bench summary -> {args.bench_out}", flush=True)


if __name__ == "__main__":
    main()
