"""Future-state JEPA latent predictor & IMU ablation harness (MLX).

Implements Thursday's world-model evaluation (plan §8 & §8.2):
  - Frozen V-JEPA 2.1 latent embeddings (z_mean + optional 2x2 spatial grid)
  - Multi-horizon prediction at Δ ∈ {0.5, 1.0, 2.0} seconds
  - Four strictly-separated arms:
      1. persistence       : z_hat(t+Δ) = z(t)
      2. visual_only       : z_hat(t+Δ) = z(t) + f_theta(z_{t-K+1:t}, Δ)
      3. visual_imu_past   : causal past IMU over [t-K+1, t] (inertia/velocity)
      4. visual_imu_action : action/ego-motion conditioned IMU over [t-K+1, t+Δ]
                             (knows self-motion during [t, t+Δ], isolating world
                              dynamics & unexpected external object movement)
  - Whole-session holdout (never splitting frames inside a session)
  - Per-horizon and per-held-out-session L2 error & cosine distance vs persistence,
    with paired bootstrap 95% confidence intervals
  - Scripted unexpected-movement AUROC from surprise score ||z_hat(t) - z(t)||_2
  - Warm single-step predictor latency benchmark (ms) for end-to-end budget accounting
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np


# --- Dataset alignment & pair construction ---


def _quat_rel_rotvec(q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    """Body-frame relative rotation vector 2 * (conj(q0) * q1).xyz, invariant to world orientation
    and quaternion double-cover sign. Quaternions are stored as [x, y, z, w].
    """
    n0 = float(np.linalg.norm(q0))
    n1 = float(np.linalg.norm(q1))
    if n0 < 1e-6 or n1 < 1e-6:
        return np.zeros(3, dtype=np.float32)
    x0, y0, z0, w0 = (q0 / n0).tolist()
    x1, y1, z1, w1 = (q1 / n1).tolist()
    # conj(q0) = (-x0, -y0, -z0, w0)
    cx, cy, cz, cw = -x0, -y0, -z0, w0
    rx = cw * x1 + cx * w1 + cy * z1 - cz * y1
    ry = cw * y1 - cx * z1 + cy * w1 + cz * x1
    rz = cw * z1 + cx * y1 - cy * x1 + cz * w1
    rw = cw * w1 - cx * x1 - cy * y1 - cz * z1
    if rw < 0.0:
        rx, ry, rz = -rx, -ry, -rz
    return np.array([2.0 * rx, 2.0 * ry, 2.0 * rz], dtype=np.float32)


def summarize_kinematic_imu_span(
    imu_t: np.ndarray,
    imu_vec: np.ndarray,
    t0: float,
    t1: float,
) -> np.ndarray:
    """Pose- and compass-invariant 20-dim IMU kinematics over [t0, t1]:
      int_gyro(3), mean_gyro(3), gyro_rms(1),
      int_accel(3), mean_accel(3), accel_rms(1),
      delta_gravity(3), body_frame_rel_rotvec(3).
    All 20 features are identically zero for a stationary device at any world orientation.
    """
    if len(imu_t) == 0 or t1 <= t0:
        return np.zeros(20, dtype=np.float32)
    i0 = int(np.searchsorted(imu_t, t0, side="left"))
    i1 = int(np.searchsorted(imu_t, t1, side="right"))
    if i1 <= i0:
        idx = min(len(imu_t) - 1, max(0, i0))
        sub_t = imu_t[idx : idx + 1]
        sub_v = imu_vec[idx : idx + 1]
    else:
        sub_t = imu_t[i0:i1]
        sub_v = imu_vec[i0:i1]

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


def summarize_imu_span(
    imu_t: np.ndarray,
    imu_vec: np.ndarray,
    t0: float,
    t1: float,
) -> np.ndarray:
    """Summarize raw 13-dim IMU stream over [t0, t1] into 16 motion-delta features:
    integrated gyro (3), integrated accel (3), mean gyro (3), mean accel (3),
    quaternion delta (4).
    """
    if len(imu_t) == 0:
        return np.zeros(16, dtype=np.float32)
    i0 = int(np.searchsorted(imu_t, t0, side="left"))
    i1 = int(np.searchsorted(imu_t, t1, side="right"))
    if i1 <= i0:
        idx = min(len(imu_t) - 1, max(0, i0))
        sub_t = imu_t[idx : idx + 1]
        sub_v = imu_vec[idx : idx + 1]
    else:
        sub_t = imu_t[i0:i1]
        sub_v = imu_vec[i0:i1]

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
    dq = sub_v[-1, 9:13] - sub_v[0, 9:13]
    return np.concatenate([int_gyro, int_accel, mean_gyro, mean_accel, dq]).astype(np.float32)


def load_cached_session(
    npz_path: pathlib.Path,
    use_grid4: bool = False,
    l2_normalize_z: bool = False,
) -> dict[str, Any]:
    d = np.load(str(npz_path))
    z_mean = d["z_mean"].astype(np.float32)  # (N, D)
    if l2_normalize_z:
        z_mean = z_mean / (np.linalg.norm(z_mean, axis=-1, keepdims=True) + 1e-8)
    if use_grid4 and "z_grid4" in d:
        g4 = d["z_grid4"].astype(np.float32)
        if l2_normalize_z:
            g4 = g4 / (np.linalg.norm(g4, axis=-1, keepdims=True) + 1e-8)
        z = np.concatenate([z_mean, g4.reshape(len(z_mean), -1)], axis=-1).astype(np.float32)
    else:
        z = z_mean
    return {
        "session_id": npz_path.stem,
        "z": z,
        "imu_step": d["imu_step"].astype(np.float32),
        "imu_t": d["imu_t"].astype(np.float64),
        "imu_vec": d["imu_vec"].astype(np.float32),
        "t_mid": d["t_mid"].astype(np.float64),
        "anomaly": d["anomaly"].astype(np.int32),
        "encode_ms": d["encode_ms"].astype(np.float32) if "encode_ms" in d else np.array([], dtype=np.float32),
    }


def build_horizon_samples(
    sess: dict[str, Any],
    horizons_s: list[float],
    ctx_steps: int = 4,
    max_time_err_s: float = 0.18,
) -> dict[str, np.ndarray]:
    """Construct (context_z, past_imu, action_imu, horizon_idx, target_z, target_anomaly) arrays."""
    z = sess["z"]
    t_mid = sess["t_mid"]
    imu_step = sess["imu_step"]
    imu_t = sess["imu_t"]
    imu_vec = sess["imu_vec"]
    anomaly = sess["anomaly"]
    n, d_z = z.shape
    d_imu_step = imu_step.shape[1]

    ctx_z_list = []
    ctx_dz_list = []
    past_imu_list = []
    act_imu_list = []
    h_idx_list = []
    h_sec_list = []
    cur_z_list = []
    tgt_z_list = []
    tgt_idx_list = []
    tgt_anom_list = []
    act_gyro_rms_list = []
    past_imu_kin_list = []
    act_imu_kin_list = []

    for i in range(ctx_steps - 1, n):
        t_cur = float(t_mid[i])
        t_ctx0 = float(t_mid[i - ctx_steps + 1])
        t_prev = float(t_mid[i - 1])
        z_win = z[i - ctx_steps + 1 : i + 1]  # (K, D)
        dz_last = z[i] - z[i - 1]  # velocity in latent space
        p_imu = imu_step[i - ctx_steps + 1 : i + 1].reshape(-1)  # (K * 32,)
        p_kin_win = summarize_kinematic_imu_span(imu_t, imu_vec, t_ctx0, t_cur)  # (20,)
        p_kin_step = summarize_kinematic_imu_span(imu_t, imu_vec, t_prev, t_cur)  # (20,)
        p_kin = np.concatenate([p_kin_win, p_kin_step], axis=0)  # (40,)
        p_mean_gyro = p_kin_step[3:6]
        p_gyro_rms = float(p_kin_step[6])

        for hi, h_s in enumerate(horizons_s):
            t_want = t_cur + h_s
            j = int(np.searchsorted(t_mid, t_want))
            best_j = -1
            best_err = 1e9
            for cand in (j - 1, j):
                if i < cand < n:
                    err = abs(float(t_mid[cand]) - t_want)
                    if err < best_err:
                        best_err = err
                        best_j = cand
            if best_j < 0 or best_err > max_time_err_s:
                continue

            t_fut = float(t_mid[best_j])
            a_imu = summarize_imu_span(imu_t, imu_vec, t_cur, t_fut)  # (16,)
            a_kin20 = summarize_kinematic_imu_span(imu_t, imu_vec, t_cur, t_fut)  # (20,)
            a_mean_gyro = a_kin20[3:6]
            g_rms = float(a_kin20[6])
            gyro_align = float(
                np.dot(p_mean_gyro, a_mean_gyro)
                / (float(np.linalg.norm(p_mean_gyro)) * float(np.linalg.norm(a_mean_gyro)) + 0.05)
            )
            speed_ratio = float(min(5.0, g_rms / (p_gyro_rms + 0.05)))
            a_kin = np.concatenate([a_kin20, np.array([gyro_align, speed_ratio], dtype=np.float32)], axis=0)  # (22,)

            ctx_z_list.append(z_win)
            ctx_dz_list.append(dz_last)
            past_imu_list.append(p_imu)
            act_imu_list.append(a_imu)
            past_imu_kin_list.append(p_kin)
            act_imu_kin_list.append(a_kin)
            h_idx_list.append(hi)
            h_sec_list.append(float(t_fut - t_cur))
            cur_z_list.append(z[i])
            tgt_z_list.append(z[best_j])
            tgt_idx_list.append(best_j)
            tgt_anom_list.append(int(anomaly[best_j]))
            act_gyro_rms_list.append(g_rms)

    if not ctx_z_list:
        return {
            "ctx_z": np.zeros((0, ctx_steps, d_z), dtype=np.float32),
            "ctx_dz": np.zeros((0, d_z), dtype=np.float32),
            "past_imu": np.zeros((0, ctx_steps * d_imu_step), dtype=np.float32),
            "act_imu": np.zeros((0, 16), dtype=np.float32),
            "past_imu_kin": np.zeros((0, 40), dtype=np.float32),
            "act_imu_kin": np.zeros((0, 22), dtype=np.float32),
            "h_idx": np.zeros((0,), dtype=np.int32),
            "h_sec": np.zeros((0,), dtype=np.float32),
            "cur_z": np.zeros((0, d_z), dtype=np.float32),
            "tgt_z": np.zeros((0, d_z), dtype=np.float32),
            "tgt_idx": np.zeros((0,), dtype=np.int32),
            "tgt_anom": np.zeros((0,), dtype=np.int32),
            "act_gyro_rms": np.zeros((0,), dtype=np.float32),
        }

    return {
        "ctx_z": np.stack(ctx_z_list, axis=0),
        "ctx_dz": np.stack(ctx_dz_list, axis=0),
        "past_imu": np.stack(past_imu_list, axis=0),
        "act_imu": np.stack(act_imu_list, axis=0),
        "past_imu_kin": np.stack(past_imu_kin_list, axis=0),
        "act_imu_kin": np.stack(act_imu_kin_list, axis=0),
        "h_idx": np.array(h_idx_list, dtype=np.int32),
        "h_sec": np.array(h_sec_list, dtype=np.float32),
        "cur_z": np.stack(cur_z_list, axis=0),
        "tgt_z": np.stack(tgt_z_list, axis=0),
        "tgt_idx": np.array(tgt_idx_list, dtype=np.int32),
        "tgt_anom": np.array(tgt_anom_list, dtype=np.int32),
        "act_gyro_rms": np.array(act_gyro_rms_list, dtype=np.float32),
    }


def concat_batches(batches: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = list(batches[0].keys())
    return {k: np.concatenate([b[k] for b in batches], axis=0) for k in keys}


# --- Compact MLX Residual Future-State Predictor ---


class FutureStatePredictor(nn.Module):
    """Lightweight residual latent predictor:
      - Projects each context frame z_{t-k} -> hidden dim `d_h`, runs a GRU over
        the context window to maintain recurrent latent dynamics,
      - Concatenates horizon embedding + optional IMU features (past-only or
        ego-motion action-conditioned),
      - Predicts residual Δz_hat so z_hat(t+Δ) = z(t) + Δz_hat.
    """

    def __init__(
        self,
        d_z: int,
        d_imu: int,
        n_horizons: int = 3,
        d_h: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_z = d_z
        self.d_imu = d_imu
        self.in_proj = nn.Linear(d_z, d_h)
        self.in_norm = nn.LayerNorm(d_h)
        self.gru = nn.GRU(d_h, d_h)
        self.h_emb = nn.Embedding(n_horizons, 32)
        self.imu_proj = nn.Linear(d_imu, 128) if d_imu > 0 else None
        self.imu_norm = nn.LayerNorm(128) if d_imu > 0 else None
        head_in = d_h + d_h + 32 + (128 if d_imu > 0 else 0)
        self.dz_proj = nn.Linear(d_z, d_h)
        self.fc1 = nn.Linear(head_in, d_h * 2)
        self.norm1 = nn.LayerNorm(d_h * 2)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_h * 2, d_z)

    def __call__(
        self,
        ctx_z: mx.array,
        ctx_dz: mx.array,
        cur_z: mx.array,
        h_idx: mx.array,
        imu_feat: mx.array | None = None,
    ) -> mx.array:
        # ctx_z: (B, K, D)
        h_seq = nn.gelu(self.in_norm(self.in_proj(ctx_z)))
        h_out = self.gru(h_seq)[:, -1, :]  # (B, d_h)
        dz_h = nn.gelu(self.dz_proj(ctx_dz))
        he = self.h_emb(h_idx)
        parts = [h_out, dz_h, he]
        if self.imu_proj is not None and imu_feat is not None:
            parts.append(nn.gelu(self.imu_norm(self.imu_proj(imu_feat))))
        cat = mx.concatenate(parts, axis=-1)
        x = self.drop(nn.gelu(self.norm1(self.fc1(cat))))
        delta = self.fc2(x)
        return cur_z + delta


class ShiftEquivariantPredictor(nn.Module):
    """Viewpoint- and pose-invariant JEPA world-model predictor (v2, Core ML ANE-native):
      - Strictly shift-equivariant in V-JEPA embedding space (reads only frame offsets
        `z_{t-k} - z_t` and step velocities `z_{t-k+1} - z_{t-k}`, never absolute `z`, so it
        cannot memorize training-room appearances or drift on unseen viewpoints/devices).
      - Reads only pose-invariant IMU kinematics (`int_gyro`, `mean_gyro`, `gyro_rms`,
        `int_accel`, `mean_accel`, `accel_rms`, `delta_gravity`, `rel_rotvec`), never
        static compass quaternion or raw gravity.
      - Predicts both:
          1. `z_hat(t + Δ)` = `z_t + Σ w_k (z_{t-1-k} - z_t) + gate * Δz_res`
          2. `expected_err(t, Δ)` > 0: calibrated expected L2 prediction error conditioned
             on visual motion speed, horizon, and IMU kinematics (for ego-motion-compensated
             world-model surprise in Swift `CoreMLFutureStatePredictor`).
      - Pure Linear / LayerNorm / GELU / matmul ops (no RNN ops) for <0.5 ms ANE execution.
    """

    def __init__(
        self,
        d_z: int,
        d_imu: int,
        ctx_steps: int = 4,
        n_horizons: int = 3,
        d_r: int = 128,
        d_g: int = 64,
        dropout: float = 0.1,
        l2_normalize_out: bool = False,
    ):
        super().__init__()
        self.d_z = d_z
        self.d_imu = d_imu
        self.ctx_steps = ctx_steps
        self.n_lags = ctx_steps - 1
        self.l2_normalize_out = l2_normalize_out

        # Scalar room-invariant visual dynamics: ||vels[k]||, ||offs[k]||, and pairwise cosines
        self.n_vis_scalars = self.n_lags * 2 + max(1, self.n_lags)
        self.h_emb = nn.Embedding(n_horizons, 16)
        self.imu_proj = nn.Linear(d_imu, 64) if d_imu > 0 else None
        self.imu_norm = nn.LayerNorm(64) if d_imu > 0 else None

        g_in = self.n_vis_scalars + 16 + (64 if d_imu > 0 else 0)
        self.g_fc1 = nn.Linear(g_in, d_g)
        self.g_norm1 = nn.LayerNorm(d_g)
        self.g_fc2 = nn.Linear(d_g, d_g)
        self.g_norm2 = nn.LayerNorm(d_g)
        self.fc_w = nn.Linear(d_g, self.n_lags)
        self.fc_gate = nn.Linear(d_g, 1)
        self.fc_err = nn.Linear(d_g, 1)

        # Low-rank velocity encoder (bias=False so zero motion -> zero latent)
        self.vel_proj = nn.Linear(d_z, d_r, bias=False)
        self.res_fc1 = nn.Linear(self.n_lags * d_r + d_g, d_r * 2)
        self.res_norm1 = nn.LayerNorm(d_r * 2)
        self.drop = nn.Dropout(dropout)
        self.res_fc2 = nn.Linear(d_r * 2, d_z)
        # Zero-init residual output & start temporal filter near uniform moving average
        self.res_fc2.weight = mx.zeros_like(self.res_fc2.weight)
        self.res_fc2.bias = mx.zeros_like(self.res_fc2.bias)
        self.fc_w.weight = mx.zeros_like(self.fc_w.weight)
        self.fc_w.bias = mx.full((self.n_lags,), 1.0 / float(ctx_steps))
        self.fc_gate.bias = mx.array([-2.0], dtype=mx.float32)

    def __call__(
        self,
        ctx_z: mx.array,
        h_idx: mx.array,
        imu_feat: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        # ctx_z: (B, K, D), ordered oldest -> newest (cur_z = ctx_z[:, -1, :])
        cur_z = ctx_z[:, -1, :]  # (B, D)
        # Offsets z_{t-1}-z_t, ..., z_{t-K+1}-z_t: (B, K-1, D)
        offs = mx.stack([ctx_z[:, self.ctx_steps - 2 - k, :] - cur_z for k in range(self.n_lags)], axis=1)
        # Step velocities z_t-z_{t-1}, z_{t-1}-z_{t-2}, ...: (B, K-1, D)
        vels = mx.stack(
            [ctx_z[:, self.ctx_steps - 1 - k, :] - ctx_z[:, self.ctx_steps - 2 - k, :] for k in range(self.n_lags)],
            axis=1,
        )

        # Room-invariant scalar visual dynamics
        vel_norms = mx.sqrt(mx.sum(vels * vels, axis=-1) + 1e-8)  # (B, n_lags)
        off_norms = mx.sqrt(mx.sum(offs * offs, axis=-1) + 1e-8)  # (B, n_lags)
        cos_parts = []
        for k in range(self.n_lags - 1):
            dot = mx.sum(vels[:, k, :] * vels[:, k + 1, :], axis=-1)
            cos_parts.append(dot / (vel_norms[:, k] * vel_norms[:, k + 1] + 1e-4))
        # Alignment between most recent velocity and full window offset
        dot_span = mx.sum(vels[:, 0, :] * (-offs[:, -1, :]), axis=-1)
        cos_parts.append(dot_span / (vel_norms[:, 0] * off_norms[:, -1] + 1e-4))
        vis_dyn = mx.concatenate([vel_norms, off_norms, mx.stack(cos_parts, axis=-1)], axis=-1)

        parts = [vis_dyn, self.h_emb(h_idx)]
        if self.imu_proj is not None and imu_feat is not None:
            parts.append(nn.gelu(self.imu_norm(self.imu_proj(imu_feat))))
        g = nn.gelu(self.g_norm1(self.g_fc1(mx.concatenate(parts, axis=-1))))
        g = nn.gelu(self.g_norm2(self.g_fc2(g)))

        # Adaptive shift-equivariant temporal filter
        w = self.fc_w(g)  # (B, n_lags)
        z_base = cur_z + mx.sum(w[:, :, None] * offs, axis=1)

        # Motion-gated nonlinear residual in Δz space
        v_h = self.vel_proj(vels).reshape(ctx_z.shape[0], -1)  # (B, n_lags * d_r)
        r = self.drop(nn.gelu(self.res_norm1(self.res_fc1(mx.concatenate([v_h, g], axis=-1)))))
        gate = mx.sigmoid(self.fc_gate(g))  # (B, 1)
        z_hat = z_base + gate * self.res_fc2(r)
        if self.l2_normalize_out:
            z_hat = z_hat / (mx.linalg.norm(z_hat, axis=-1, keepdims=True) + 1e-8)

        # Heteroscedastic expected L2 drift (softplus > 0)
        raw_err = self.fc_err(g).squeeze(-1)
        expected_err = mx.log(1.0 + mx.exp(mx.clip(raw_err, -10.0, 10.0))) + 1e-4
        return z_hat, expected_err


def count_params(model: nn.Module) -> int:
    from mlx.utils import tree_flatten

    return sum(int(v.size) for _, v in tree_flatten(model.parameters()))


# --- Metrics & Paired Bootstrap ---


def compute_errors(pred: np.ndarray, tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    diff = pred.astype(np.float64) - tgt.astype(np.float64)
    l2 = np.linalg.norm(diff, axis=-1)
    p_norm = np.linalg.norm(pred.astype(np.float64), axis=-1) + 1e-12
    t_norm = np.linalg.norm(tgt.astype(np.float64), axis=-1) + 1e-12
    cos_sim = np.sum(pred.astype(np.float64) * tgt.astype(np.float64), axis=-1) / (p_norm * t_norm)
    cos_dist = 1.0 - np.clip(cos_sim, -1.0, 1.0)
    return l2, cos_dist


def paired_pct_reduction_ci(
    base_err: np.ndarray,
    model_err: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap 95% CI on percentage error reduction: 100 * (1 - mean(model)/mean(base))."""
    n = len(base_err)
    mean_b = float(base_err.mean())
    mean_m = float(model_err.mean())
    pct_red = 100.0 * (1.0 - mean_m / (mean_b + 1e-12))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_means = base_err[idx].mean(axis=1)
    m_means = model_err[idx].mean(axis=1)
    reds = 100.0 * (1.0 - m_means / (b_means + 1e-12))
    lo, hi = np.percentile(reds, [2.5, 97.5])
    return {
        "mean": round(mean_m, 5),
        "base_mean": round(mean_b, 5),
        "pct_reduction": round(pct_red, 2),
        "ci95_lo": round(float(lo), 2),
        "ci95_hi": round(float(hi), 2),
    }


def roc_auc_score(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    """Exact Mann-Whitney U AUROC (handles ties via average ranks)."""
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s)
    s_sorted = s[order]
    y_sorted = y[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1
    pos_rank_sum = float(ranks[y_sorted == 1].sum())
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return round(float(auc), 4)


# --- Training & Evaluation ---


def get_imu_matrix(batch: dict[str, np.ndarray], arm: str, arch: str = "v1") -> np.ndarray | None:
    if arm == "visual_only":
        return None
    if arch == "v2":
        if arm == "visual_imu_past":
            return batch["past_imu_kin"]
        if arm == "visual_imu_action":
            return np.concatenate([batch["past_imu_kin"], batch["act_imu_kin"]], axis=-1)
    else:
        if arm == "visual_imu_past":
            return batch["past_imu"]
        if arm == "visual_imu_action":
            return np.concatenate([batch["past_imu"], batch["act_imu"]], axis=-1)
    raise ValueError(f"Unknown arm: {arm}")


def train_and_eval_arm(
    arm: str,
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    test_sessions: dict[str, dict[str, np.ndarray]],
    horizons_s: list[float],
    *,
    arch: str = "v1",
    seed: int = 0,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    d_h: int = 256,
    dropout: float = 0.1,
    l2_normalize_z: bool = False,
    save_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    d_z = int(train_data["cur_z"].shape[-1])
    ctx_steps = int(train_data["ctx_z"].shape[1])
    n_h = len(horizons_s)

    if arm == "persistence":
        all_preds = {sid: td["cur_z"] for sid, td in test_sessions.items()}
        return {"arm": arm, "params": 0, "latency_ms": {"p50": 0.0, "p95": 0.0}, "preds": all_preds, "exp_err": None}

    if arm == "moving_avg":
        all_preds = {}
        for sid, td in test_sessions.items():
            if len(td["ctx_z"]) == 0:
                all_preds[sid] = np.zeros_like(td["cur_z"])
            else:
                m = td["ctx_z"].mean(axis=1)
                if l2_normalize_z:
                    m = m / (np.linalg.norm(m, axis=-1, keepdims=True) + 1e-8)
                all_preds[sid] = m
        return {"arm": arm, "params": 0, "latency_ms": {"p50": 0.0, "p95": 0.0}, "preds": all_preds, "exp_err": None}

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)

    if arch == "v2":
        # Scalar RMS normalization preserves exact Euclidean geometry & shift-equivariance
        z_scale = float(np.sqrt(np.mean(np.sum(train_data["cur_z"] ** 2, axis=-1)))) if not l2_normalize_z else 1.0
        z_scale = max(z_scale, 1e-5)

        tr_imu_raw = get_imu_matrix(train_data, arm, arch="v2")
        if tr_imu_raw is not None:
            # Zero-preserving RMS scale so stationary 0.0 stays exact 0.0 across unseen devices
            imu_scale = np.sqrt(np.mean(tr_imu_raw ** 2, axis=0, keepdims=True)) + 0.05
            d_imu = int(tr_imu_raw.shape[-1])
        else:
            imu_scale = None
            d_imu = 0

        def norm_v2(b: dict[str, np.ndarray]) -> tuple[mx.array, mx.array, mx.array | None, mx.array]:
            cz = mx.array(b["ctx_z"] / z_scale)
            tgt = mx.array(b["tgt_z"] / z_scale)
            im_raw = get_imu_matrix(b, arm, arch="v2")
            im = mx.array(np.clip(im_raw / imu_scale, -10.0, 10.0)) if im_raw is not None else None
            return cz, mx.array(b["h_idx"]), im, tgt

        model = ShiftEquivariantPredictor(
            d_z=d_z,
            d_imu=d_imu,
            ctx_steps=ctx_steps,
            n_horizons=n_h,
            d_r=min(128, d_h),
            d_g=64,
            dropout=dropout,
            l2_normalize_out=l2_normalize_z,
        )
        n_params = count_params(model)
        opt = optim.AdamW(learning_rate=lr, weight_decay=weight_decay)

        def loss_fn_v2(m: ShiftEquivariantPredictor, cz, hi, im, tgt):
            pred, exp_err = m(cz, hi, im)
            l2_vec = mx.sqrt(mx.sum((pred - tgt) ** 2, axis=-1) + 1e-8)
            p_norm = pred / (mx.linalg.norm(pred, axis=-1, keepdims=True) + 1e-6)
            t_norm = tgt / (mx.linalg.norm(tgt, axis=-1, keepdims=True) + 1e-6)
            cos_loss = mx.mean(1.0 - mx.sum(p_norm * t_norm, axis=-1))
            # Calibrate expected_err against stop_gradient(l2_vec) without distorting z_hat
            err_diff = exp_err - mx.stop_gradient(l2_vec)
            err_loss = mx.mean(mx.abs(err_diff))
            return mx.mean(l2_vec) + 0.5 * cos_loss + 0.25 * err_loss

        def val_z_loss_v2(m: ShiftEquivariantPredictor, cz, hi, im, tgt):
            pred, _ = m(cz, hi, im)
            l2_vec = mx.sqrt(mx.sum((pred - tgt) ** 2, axis=-1) + 1e-8)
            return float(mx.mean(l2_vec).item())

        loss_and_grad = nn.value_and_grad(model, loss_fn_v2)
        tr_cz, tr_hi, tr_im, tr_tgt = norm_v2(train_data)
        va_cz, va_hi, va_im, va_tgt = norm_v2(val_data)
        n_tr = len(train_data["cur_z"])

        best_val = float("inf")
        best_weights = None
        for epoch in range(epochs):
            model.train()
            perm = rng.permutation(n_tr)
            for s in range(0, n_tr, batch_size):
                idx = mx.array(perm[s : s + batch_size])
                b_im = tr_im[idx] if tr_im is not None else None
                _, grads = loss_and_grad(model, tr_cz[idx], tr_hi[idx], b_im, tr_tgt[idx])
                opt.update(model, grads)
                mx.eval(model.parameters(), opt.state)
            model.eval()
            # Select checkpoint on combined z + calibrated expected_err val loss
            v_loss = float(loss_fn_v2(model, va_cz, va_hi, va_im, va_tgt).item())
            if v_loss < best_val:
                best_val = v_loss
                from mlx.utils import tree_flatten

                best_weights = [(k, mx.array(np.array(v))) for k, v in tree_flatten(model.parameters())]

        if best_weights is not None:
            model.load_weights(best_weights, strict=True)
        model.eval()

        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            model.save_weights(str(save_dir / "best.safetensors"))
            norm_payload: dict[str, np.ndarray] = {"z_scale": np.array([z_scale], dtype=np.float32)}
            if imu_scale is not None:
                norm_payload["imu_scale"] = imu_scale.astype(np.float32)
            np.savez(str(save_dir / "norm.npz"), **norm_payload)
            cfg = {
                "schema": "cognition/world-model-predictor/v2",
                "arch": "v2",
                "arm": arm,
                "seed": seed,
                "d_z": d_z,
                "d_imu": d_imu,
                "d_r": min(128, d_h),
                "d_g": 64,
                "ctx_steps": ctx_steps,
                "horizons_s": horizons_s,
                "n_horizons": n_h,
                "l2_normalize_z": l2_normalize_z,
                "z_scale": z_scale,
                "params": n_params,
                "best_val_loss": round(best_val, 5),
                "best_val_l2": round(val_z_loss_v2(model, va_cz, va_hi, va_im, va_tgt) * z_scale, 5),
            }
            (save_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

        preds: dict[str, np.ndarray] = {}
        exp_errs: dict[str, np.ndarray] = {}
        for sid, td in test_sessions.items():
            if len(td["cur_z"]) == 0:
                preds[sid] = np.zeros_like(td["cur_z"])
                exp_errs[sid] = np.zeros((0,), dtype=np.float32)
                continue
            cz, hi, im, _ = norm_v2(td)
            p_out, e_out = model(cz, hi, im)
            mx.eval(p_out, e_out)
            preds[sid] = np.array(p_out) * z_scale
            exp_errs[sid] = np.array(e_out) * z_scale

        b1_cz, b1_hi = va_cz[:1], va_hi[:1]
        b1_im = va_im[:1] if va_im is not None else None
        for _ in range(10):
            y1, y2 = model(b1_cz, b1_hi, b1_im)
            mx.eval(y1, y2)
        ts: list[float] = []
        for _ in range(100):
            t0 = time.perf_counter()
            y1, y2 = model(b1_cz, b1_hi, b1_im)
            mx.eval(y1, y2)
            ts.append((time.perf_counter() - t0) * 1000.0)
        ts.sort()

        return {
            "arm": arm,
            "params": n_params,
            "fp16_mb": round(n_params * 2 / (1024 * 1024), 2),
            "best_val_loss": round(best_val, 5),
            "latency_ms": {
                "p50": round(statistics.median(ts), 3),
                "p95": round(ts[int(round(0.95 * (len(ts) - 1)))], 3),
            },
            "preds": preds,
            "exp_err": exp_errs,
        }

    # --- Legacy v1 FutureStatePredictor ---
    z_mean = train_data["cur_z"].mean(axis=0, keepdims=True)
    z_std = train_data["cur_z"].std(axis=0, keepdims=True) + 1e-5

    tr_imu_raw = get_imu_matrix(train_data, arm, arch="v1")
    if tr_imu_raw is not None:
        imu_mean = tr_imu_raw.mean(axis=0, keepdims=True)
        imu_std = tr_imu_raw.std(axis=0, keepdims=True) + 1e-5
        d_imu = int(tr_imu_raw.shape[-1])
    else:
        imu_mean = None
        imu_std = None
        d_imu = 0

    def norm_batch(b: dict[str, np.ndarray]) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array | None, mx.array]:
        cz = (b["ctx_z"] - z_mean[:, None, :]) / z_std[:, None, :]
        dz = b["ctx_dz"] / z_std
        cur = (b["cur_z"] - z_mean) / z_std
        tgt = (b["tgt_z"] - z_mean) / z_std
        im_raw = get_imu_matrix(b, arm, arch="v1")
        im = mx.array((im_raw - imu_mean) / imu_std) if im_raw is not None else None
        return mx.array(cz), mx.array(dz), mx.array(cur), mx.array(b["h_idx"]), im, mx.array(tgt)

    model_v1 = FutureStatePredictor(d_z=d_z, d_imu=d_imu, n_horizons=n_h, d_h=d_h, dropout=dropout)
    n_params = count_params(model_v1)
    opt = optim.AdamW(learning_rate=lr, weight_decay=weight_decay)

    def loss_fn(m: FutureStatePredictor, cz, dz, cur, hi, im, tgt):
        pred = m(cz, dz, cur, hi, im)
        mse = mx.mean((pred - tgt) ** 2)
        p_norm = pred / (mx.linalg.norm(pred, axis=-1, keepdims=True) + 1e-6)
        t_norm = tgt / (mx.linalg.norm(tgt, axis=-1, keepdims=True) + 1e-6)
        cos_loss = mx.mean(1.0 - mx.sum(p_norm * t_norm, axis=-1))
        return mse + 0.5 * cos_loss

    loss_and_grad = nn.value_and_grad(model_v1, loss_fn)

    tr_cz, tr_dz, tr_cur, tr_hi, tr_im, tr_tgt = norm_batch(train_data)
    va_cz, va_dz, va_cur, va_hi, va_im, va_tgt = norm_batch(val_data)
    n_tr = len(train_data["cur_z"])

    best_val = float("inf")
    best_weights = None

    for epoch in range(epochs):
        model_v1.train()
        perm = rng.permutation(n_tr)
        for s in range(0, n_tr, batch_size):
            idx = mx.array(perm[s : s + batch_size])
            b_im = tr_im[idx] if tr_im is not None else None
            _, grads = loss_and_grad(model_v1, tr_cz[idx], tr_dz[idx], tr_cur[idx], tr_hi[idx], b_im, tr_tgt[idx])
            opt.update(model_v1, grads)
            mx.eval(model_v1.parameters(), opt.state)

        model_v1.eval()
        v_loss = float(loss_fn(model_v1, va_cz, va_dz, va_cur, va_hi, va_im, va_tgt).item())
        if v_loss < best_val:
            best_val = v_loss
            from mlx.utils import tree_flatten

            best_weights = [(k, mx.array(np.array(v))) for k, v in tree_flatten(model_v1.parameters())]

    if best_weights is not None:
        model_v1.load_weights(best_weights, strict=True)
    model_v1.eval()

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model_v1.save_weights(str(save_dir / "best.safetensors"))
        norm_payload = {"z_mean": z_mean.astype(np.float32), "z_std": z_std.astype(np.float32)}
        if imu_mean is not None and imu_std is not None:
            norm_payload["imu_mean"] = imu_mean.astype(np.float32)
            norm_payload["imu_std"] = imu_std.astype(np.float32)
        np.savez(str(save_dir / "norm.npz"), **norm_payload)
        cfg = {
            "schema": "cognition/world-model-predictor/v1",
            "arch": "v1",
            "arm": arm,
            "seed": seed,
            "d_z": d_z,
            "d_imu": d_imu,
            "d_h": d_h,
            "ctx_steps": ctx_steps,
            "horizons_s": horizons_s,
            "n_horizons": n_h,
            "l2_normalize_z": l2_normalize_z,
            "params": n_params,
            "best_val_loss": round(best_val, 5),
        }
        (save_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    preds = {}
    for sid, td in test_sessions.items():
        if len(td["cur_z"]) == 0:
            preds[sid] = np.zeros_like(td["cur_z"])
            continue
        cz, dz, cur, hi, im, _ = norm_batch(td)
        p_norm = model_v1(cz, dz, cur, hi, im)
        mx.eval(p_norm)
        preds[sid] = np.array(p_norm) * z_std + z_mean

    b1_cz, b1_dz, b1_cur, b1_hi = va_cz[:1], va_dz[:1], va_cur[:1], va_hi[:1]
    b1_im = va_im[:1] if va_im is not None else None
    for _ in range(10):
        y = model_v1(b1_cz, b1_dz, b1_cur, b1_hi, b1_im)
        mx.eval(y)
    ts = []
    for _ in range(100):
        t0 = time.perf_counter()
        y = model_v1(b1_cz, b1_dz, b1_cur, b1_hi, b1_im)
        mx.eval(y)
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()

    return {
        "arm": arm,
        "params": n_params,
        "fp16_mb": round(n_params * 2 / (1024 * 1024), 2),
        "best_val_loss": round(best_val, 5),
        "latency_ms": {
            "p50": round(statistics.median(ts), 3),
            "p95": round(ts[int(round(0.95 * (len(ts) - 1)))], 3),
        },
        "preds": preds,
        "exp_err": None,
    }


def evaluate_ablation(
    features_dir: pathlib.Path,
    train_ids: list[str],
    val_ids: list[str],
    test_ids: list[str],
    horizons_s: list[float] = [0.5, 1.0, 2.0],
    ctx_steps: int = 4,
    seeds: list[int] = [0, 1, 2],
    epochs: int = 80,
    d_h: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.1,
    arch: str = "v1",
    l2_normalize_z: bool = False,
    motion_gyro_thresh: float = 0.15,
    save_dir: pathlib.Path | None = None,
    save_arm: str = "visual_imu_action",
) -> dict[str, Any]:
    all_ids = sorted(set(train_ids + val_ids + test_ids))
    sessions = {
        sid: load_cached_session(features_dir / f"{sid}.npz", l2_normalize_z=l2_normalize_z)
        for sid in all_ids
    }

    train_b = concat_batches([build_horizon_samples(sessions[s], horizons_s, ctx_steps) for s in train_ids])
    val_b = concat_batches([build_horizon_samples(sessions[s], horizons_s, ctx_steps) for s in val_ids])
    test_b = {s: build_horizon_samples(sessions[s], horizons_s, ctx_steps) for s in test_ids}

    arms = ["persistence", "moving_avg", "visual_only", "visual_imu_past", "visual_imu_action"]
    arm_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}

    for arm in arms:
        run_seeds = [0] if arm in ("persistence", "moving_avg") else seeds
        for sd in run_seeds:
            arm_save = (save_dir / arm) if (save_dir is not None and arm == save_arm and sd == run_seeds[0]) else None
            r = train_and_eval_arm(
                arm,
                train_b,
                val_b,
                test_b,
                horizons_s,
                arch=arch,
                seed=sd,
                epochs=epochs,
                lr=lr,
                weight_decay=weight_decay,
                d_h=d_h,
                dropout=dropout,
                l2_normalize_z=l2_normalize_z,
                save_dir=arm_save,
            )
            arm_runs[arm].append(r)

    pers_preds = arm_runs["persistence"][0]["preds"]

    report: dict[str, Any] = {
        "arch": arch,
        "split": {
            "train_sessions": train_ids,
            "val_sessions": val_ids,
            "test_sessions": test_ids,
            "train_pairs": int(len(train_b["cur_z"])),
            "val_pairs": int(len(val_b["cur_z"])),
            "test_pairs_by_session": {sid: int(len(td["cur_z"])) for sid, td in test_b.items()},
        },
        "l2_normalize_z": l2_normalize_z,
        "motion_gyro_thresh_rad_s": motion_gyro_thresh,
        "horizons_s": horizons_s,
        "ctx_steps": ctx_steps,
        "seeds": seeds,
        "arms": {},
    }

    for arm in arms:
        runs = arm_runs[arm]
        seed_summaries = []
        for r in runs:
            pooled_by_h: dict[str, Any] = {}
            stratified_by_h: dict[str, dict[str, Any]] = {"active_ego_motion": {}, "stationary_camera": {}}
            per_session_by_h: dict[str, dict[str, Any]] = {}
            uncertainty_by_h: dict[str, Any] = {}

            for sid in test_ids:
                td = test_b[sid]
                per_session_by_h[sid] = {}
                for hi, hs in enumerate(horizons_s):
                    mask = td["h_idx"] == hi
                    if mask.sum() == 0:
                        continue
                    pl2, pcos = compute_errors(pers_preds[sid][mask], td["tgt_z"][mask])
                    ml2, mcos = compute_errors(r["preds"][sid][mask], td["tgt_z"][mask])
                    per_session_by_h[sid][f"{hs:.1f}s"] = {
                        "n": int(mask.sum()),
                        "l2": paired_pct_reduction_ci(pl2, ml2),
                        "cos": paired_pct_reduction_ci(pcos, mcos),
                    }

                m0 = td["h_idx"] == 0
                if m0.sum() > 0:
                    ml2_0, mcos_0 = compute_errors(r["preds"][sid][m0], td["tgt_z"][m0])
                    ratio_auroc_0 = None
                    if r.get("exp_err") is not None:
                        ee_0 = r["exp_err"][sid][m0].astype(np.float64)
                        ratio_auroc_0 = roc_auc_score(td["tgt_anom"][m0], ml2_0 / (ee_0 + 1e-6))
                    per_session_by_h[sid]["anomaly_auroc_0.5s"] = {
                        "l2_auroc": roc_auc_score(td["tgt_anom"][m0], ml2_0),
                        "cos_auroc": roc_auc_score(td["tgt_anom"][m0], mcos_0),
                        "normalized_ratio_auroc": ratio_auroc_0,
                        "n_pos": int(td["tgt_anom"][m0].sum()),
                        "n_total": int(m0.sum()),
                    }

            for hi, hs in enumerate(horizons_s):
                pl2_all, pcos_all, ml2_all, mcos_all, g_all, ee_all = [], [], [], [], [], []
                for sid in test_ids:
                    td = test_b[sid]
                    mask = td["h_idx"] == hi
                    if mask.sum() == 0:
                        continue
                    pl2, pcos = compute_errors(pers_preds[sid][mask], td["tgt_z"][mask])
                    ml2, mcos = compute_errors(r["preds"][sid][mask], td["tgt_z"][mask])
                    pl2_all.append(pl2)
                    pcos_all.append(pcos)
                    ml2_all.append(ml2)
                    mcos_all.append(mcos)
                    g_all.append(td["act_gyro_rms"][mask])
                    if r.get("exp_err") is not None:
                        ee_all.append(r["exp_err"][sid][mask])
                if pl2_all:
                    pl2_c = np.concatenate(pl2_all)
                    pcos_c = np.concatenate(pcos_all)
                    ml2_c = np.concatenate(ml2_all)
                    mcos_c = np.concatenate(mcos_all)
                    g_c = np.concatenate(g_all)
                    pooled_by_h[f"{hs:.1f}s"] = {
                        "n": int(len(pl2_c)),
                        "l2": paired_pct_reduction_ci(pl2_c, ml2_c),
                        "cos": paired_pct_reduction_ci(pcos_c, mcos_c),
                    }
                    if ee_all:
                        ee_c = np.concatenate(ee_all).astype(np.float64)
                        r_val = float(np.corrcoef(ee_c, ml2_c)[0, 1]) if np.std(ee_c) > 1e-8 and np.std(ml2_c) > 1e-8 else 0.0
                        mae_val = float(np.mean(np.abs(ee_c - ml2_c)))
                        act_m = g_c > motion_gyro_thresh
                        sta_m = ~act_m
                        uncertainty_by_h[f"{hs:.1f}s"] = {
                            "pearson_r": round(r_val, 4),
                            "mae": round(mae_val, 5),
                            "mean_pred_err": round(float(ee_c.mean()), 5),
                            "mean_actual_err": round(float(ml2_c.mean()), 5),
                            "active_ratio_actual_over_pred": round(float((ml2_c[act_m] / (ee_c[act_m] + 1e-6)).mean()), 3) if act_m.sum() >= 5 else None,
                            "stationary_ratio_actual_over_pred": round(float((ml2_c[sta_m] / (ee_c[sta_m] + 1e-6)).mean()), 3) if sta_m.sum() >= 5 else None,
                        }
                    for regime, rmask in [
                        ("active_ego_motion", g_c > motion_gyro_thresh),
                        ("stationary_camera", g_c <= motion_gyro_thresh),
                    ]:
                        if rmask.sum() >= 5:
                            stratified_by_h[regime][f"{hs:.1f}s"] = {
                                "n": int(rmask.sum()),
                                "l2": paired_pct_reduction_ci(pl2_c[rmask], ml2_c[rmask]),
                                "cos": paired_pct_reduction_ci(pcos_c[rmask], mcos_c[rmask]),
                            }

            pooled_anom: dict[str, Any] = {}
            for hi, hs in enumerate(horizons_s[:2]):
                y_all, l2_all, cos_all, ratio_all = [], [], [], []
                for sid in test_ids:
                    td = test_b[sid]
                    mask = td["h_idx"] == hi
                    if mask.sum() == 0:
                        continue
                    ml2, mcos = compute_errors(r["preds"][sid][mask], td["tgt_z"][mask])
                    y_all.append(td["tgt_anom"][mask])
                    l2_all.append(ml2)
                    cos_all.append(mcos)
                    if r.get("exp_err") is not None:
                        ee = r["exp_err"][sid][mask].astype(np.float64)
                        ratio_all.append(ml2 / (ee + 1e-6))
                if y_all:
                    y_cat = np.concatenate(y_all)
                    pooled_anom[f"{hs:.1f}s"] = {
                        "l2_auroc": roc_auc_score(y_cat, np.concatenate(l2_all)),
                        "cos_auroc": roc_auc_score(y_cat, np.concatenate(cos_all)),
                        "normalized_ratio_auroc": roc_auc_score(y_cat, np.concatenate(ratio_all)) if ratio_all else None,
                        "n_pos": int(y_cat.sum()),
                        "n_total": int(len(y_cat)),
                    }

            seed_summaries.append(
                {
                    "pooled_by_horizon": pooled_by_h,
                    "stratified_by_motion": stratified_by_h,
                    "per_session": per_session_by_h,
                    "pooled_anomaly_auroc": pooled_anom,
                    "uncertainty_calibration": uncertainty_by_h,
                }
            )

        multi_seed_pooled: dict[str, Any] = {}
        multi_seed_stratified: dict[str, dict[str, Any]] = {"active_ego_motion": {}, "stationary_camera": {}}
        multi_seed_uncert: dict[str, Any] = {}
        for hs in [f"{h:.1f}s" for h in horizons_s]:
            l2_reds = [s["pooled_by_horizon"][hs]["l2"]["pct_reduction"] for s in seed_summaries if hs in s["pooled_by_horizon"]]
            cos_reds = [s["pooled_by_horizon"][hs]["cos"]["pct_reduction"] for s in seed_summaries if hs in s["pooled_by_horizon"]]
            if l2_reds:
                multi_seed_pooled[hs] = {
                    "l2_pct_red_mean": round(float(np.mean(l2_reds)), 2),
                    "l2_pct_red_std": round(float(np.std(l2_reds)), 2),
                    "cos_pct_red_mean": round(float(np.mean(cos_reds)), 2),
                    "cos_pct_red_std": round(float(np.std(cos_reds)), 2),
                }
            rs = [s["uncertainty_calibration"][hs]["pearson_r"] for s in seed_summaries if hs in s["uncertainty_calibration"]]
            maes = [s["uncertainty_calibration"][hs]["mae"] for s in seed_summaries if hs in s["uncertainty_calibration"]]
            if rs:
                multi_seed_uncert[hs] = {
                    "pearson_r_mean": round(float(np.mean(rs)), 4),
                    "pearson_r_std": round(float(np.std(rs)), 4),
                    "mae_mean": round(float(np.mean(maes)), 5),
                }
            for regime in ("active_ego_motion", "stationary_camera"):
                r_l2 = [s["stratified_by_motion"][regime][hs]["l2"]["pct_reduction"] for s in seed_summaries if hs in s["stratified_by_motion"][regime]]
                r_cos = [s["stratified_by_motion"][regime][hs]["cos"]["pct_reduction"] for s in seed_summaries if hs in s["stratified_by_motion"][regime]]
                if r_l2:
                    multi_seed_stratified[regime][hs] = {
                        "n": seed_summaries[0]["stratified_by_motion"][regime][hs]["n"],
                        "l2_pct_red_mean": round(float(np.mean(r_l2)), 2),
                        "l2_pct_red_std": round(float(np.std(r_l2)), 2),
                        "cos_pct_red_mean": round(float(np.mean(r_cos)), 2),
                        "cos_pct_red_std": round(float(np.std(r_cos)), 2),
                    }

        auroc_05_l2 = [
            s["pooled_anomaly_auroc"]["0.5s"]["l2_auroc"]
            for s in seed_summaries
            if "0.5s" in s["pooled_anomaly_auroc"] and s["pooled_anomaly_auroc"]["0.5s"]["l2_auroc"] is not None
        ]
        auroc_05_cos = [
            s["pooled_anomaly_auroc"]["0.5s"]["cos_auroc"]
            for s in seed_summaries
            if "0.5s" in s["pooled_anomaly_auroc"] and s["pooled_anomaly_auroc"]["0.5s"]["cos_auroc"] is not None
        ]
        auroc_05_ratio = [
            s["pooled_anomaly_auroc"]["0.5s"]["normalized_ratio_auroc"]
            for s in seed_summaries
            if "0.5s" in s["pooled_anomaly_auroc"] and s["pooled_anomaly_auroc"]["0.5s"].get("normalized_ratio_auroc") is not None
        ]

        report["arms"][arm] = {
            "params": runs[0]["params"],
            "fp16_mb": runs[0].get("fp16_mb", 0.0),
            "latency_ms": runs[0]["latency_ms"],
            "multi_seed_pooled": multi_seed_pooled,
            "multi_seed_stratified": multi_seed_stratified,
            "multi_seed_uncertainty": multi_seed_uncert,
            "multi_seed_anomaly_auroc_0.5s": {
                "l2_mean": round(float(np.mean(auroc_05_l2)), 4) if auroc_05_l2 else None,
                "l2_std": round(float(np.std(auroc_05_l2, ddof=1 if len(auroc_05_l2) > 1 else 0)), 4) if auroc_05_l2 else None,
                "cos_mean": round(float(np.mean(auroc_05_cos)), 4) if auroc_05_cos else None,
                "cos_std": round(float(np.std(auroc_05_cos, ddof=1 if len(auroc_05_cos) > 1 else 0)), 4) if auroc_05_cos else None,
                "normalized_ratio_mean": round(float(np.mean(auroc_05_ratio)), 4) if auroc_05_ratio else None,
                "normalized_ratio_std": round(float(np.std(auroc_05_ratio, ddof=1 if len(auroc_05_ratio) > 1 else 0)), 4) if auroc_05_ratio else None,
            },
            "seed0_detail": seed_summaries[0],
        }

    # Direct paired comparisons (seed 0): IMU vs visual_only, AND learned arms vs moving_avg
    if "visual_only" in arm_runs and "visual_imu_action" in arm_runs:
        vo_p = arm_runs["visual_only"][0]["preds"]
        via_p = arm_runs["visual_imu_action"][0]["preds"]
        vip_p = arm_runs["visual_imu_past"][0]["preds"]
        ma_p = arm_runs["moving_avg"][0]["preds"]
        paired_imu_gain: dict[str, Any] = {}
        paired_imu_gain_active: dict[str, Any] = {}
        for hi, hs in enumerate(horizons_s):
            vo_l2s, via_l2s, vip_l2s, ma_l2s, g_l2s = [], [], [], [], []
            for sid in test_ids:
                td = test_b[sid]
                mask = td["h_idx"] == hi
                if mask.sum() == 0:
                    continue
                vo_l2s.append(compute_errors(vo_p[sid][mask], td["tgt_z"][mask])[0])
                via_l2s.append(compute_errors(via_p[sid][mask], td["tgt_z"][mask])[0])
                vip_l2s.append(compute_errors(vip_p[sid][mask], td["tgt_z"][mask])[0])
                ma_l2s.append(compute_errors(ma_p[sid][mask], td["tgt_z"][mask])[0])
                g_l2s.append(td["act_gyro_rms"][mask])
            if vo_l2s:
                vo_c = np.concatenate(vo_l2s)
                via_c = np.concatenate(via_l2s)
                vip_c = np.concatenate(vip_l2s)
                ma_c = np.concatenate(ma_l2s)
                g_c = np.concatenate(g_l2s)
                paired_imu_gain[f"{hs:.1f}s"] = {
                    "imu_action_vs_visual_only_l2": paired_pct_reduction_ci(vo_c, via_c),
                    "imu_past_vs_visual_only_l2": paired_pct_reduction_ci(vo_c, vip_c),
                    "imu_action_vs_moving_avg_l2": paired_pct_reduction_ci(ma_c, via_c),
                    "visual_only_vs_moving_avg_l2": paired_pct_reduction_ci(ma_c, vo_c),
                }
                am = g_c > motion_gyro_thresh
                if am.sum() >= 5:
                    paired_imu_gain_active[f"{hs:.1f}s"] = {
                        "n": int(am.sum()),
                        "imu_action_vs_visual_only_l2": paired_pct_reduction_ci(vo_c[am], via_c[am]),
                        "imu_past_vs_visual_only_l2": paired_pct_reduction_ci(vo_c[am], vip_c[am]),
                        "imu_action_vs_moving_avg_l2": paired_pct_reduction_ci(ma_c[am], via_c[am]),
                    }
        report["paired_imu_gain_seed0"] = paired_imu_gain
        report["paired_imu_gain_active_ego_seed0"] = paired_imu_gain_active

    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--horizons", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    ap.add_argument("--ctx-steps", type=int, default=4)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--arch", default="v1", choices=["v1", "v2"], help="v1=legacy GRU on abs z; v2=ShiftEquivariantPredictor")
    ap.add_argument("--l2-normalize-z", action="store_true", help="L2-normalize z_mean per frame (matches CoreMLVJEPAEngine)")
    ap.add_argument("--motion-gyro-thresh", type=float, default=0.15)
    ap.add_argument("--save-dir", type=pathlib.Path, default=None, help="Save seed-0 best checkpoint for Core ML export")
    ap.add_argument("--save-arm", default="visual_imu_action")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rep = evaluate_ablation(
        pathlib.Path(args.features_dir),
        train_ids=args.train,
        val_ids=args.val,
        test_ids=args.test,
        horizons_s=args.horizons,
        ctx_steps=args.ctx_steps,
        seeds=args.seeds,
        epochs=args.epochs,
        d_h=args.hidden,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        arch=args.arch,
        l2_normalize_z=args.l2_normalize_z,
        motion_gyro_thresh=args.motion_gyro_thresh,
        save_dir=args.save_dir,
        save_arm=args.save_arm,
    )
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2) + "\n")

    print(f"\n=== JEPA Future-State Predictor Ablation [arch={args.arch}, l2_norm={args.l2_normalize_z}] (3 Seeds) ===")
    print(f"{'Arm':20s} | {'0.5s L2 red':>14s} | {'1.0s L2 red':>14s} | {'2.0s L2 red':>14s} | {'Err r@0.5s':>12s} | {'p95 ms':>6s}")
    print("-" * 98)
    for arm, info in rep["arms"].items():
        mp = info["multi_seed_pooled"]
        def fmt_h(k: str) -> str:
            if k not in mp:
                return "—"
            return f"{mp[k]['l2_pct_red_mean']:+6.2f}±{mp[k]['l2_pct_red_std']:.2f}%"
        uc = info.get("multi_seed_uncertainty", {}).get("0.5s")
        uc_s = f"{uc['pearson_r_mean']:.3f}±{uc['pearson_r_std']:.3f}" if uc else "—"
        print(
            f"{arm:20s} | {fmt_h('0.5s'):>14s} | {fmt_h('1.0s'):>14s} | {fmt_h('2.0s'):>14s} | "
            f"{uc_s:>12s} | {info['latency_ms']['p95']:6.3f}"
        )
    for regime in ("active_ego_motion", "stationary_camera"):
        has_any = any(rep["arms"][a]["multi_seed_stratified"].get(regime) for a in rep["arms"])
        if not has_any:
            continue
        print(f"\n--- Stratified: {regime} (gyro_rms {'>' if regime == 'active_ego_motion' else '<='} {args.motion_gyro_thresh} rad/s) ---")
        for arm, info in rep["arms"].items():
            st = info["multi_seed_stratified"].get(regime, {})
            def fmt_s(k: str) -> str:
                if k not in st:
                    return "—"
                return f"{st[k]['l2_pct_red_mean']:+6.2f}±{st[k]['l2_pct_red_std']:.2f}% (n={st[k]['n']})"
            print(f"{arm:20s} | 0.5s: {fmt_s('0.5s'):24s} | 1.0s: {fmt_s('1.0s'):24s} | 2.0s: {fmt_s('2.0s'):24s}")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
