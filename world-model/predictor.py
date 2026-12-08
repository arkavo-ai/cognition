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


def load_cached_session(npz_path: pathlib.Path, use_grid4: bool = False) -> dict[str, Any]:
    d = np.load(str(npz_path))
    z_mean = d["z_mean"].astype(np.float32)  # (N, D)
    if use_grid4 and "z_grid4" in d:
        # Concatenate mean + 2x2 grid? Keep z_mean for compact predictor unless grid requested
        z = np.concatenate([z_mean, d["z_grid4"].reshape(len(z_mean), -1)], axis=-1).astype(np.float32)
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

    for i in range(ctx_steps - 1, n):
        t_cur = float(t_mid[i])
        z_win = z[i - ctx_steps + 1 : i + 1]  # (K, D)
        dz_last = z[i] - z[i - 1]  # velocity in latent space
        p_imu = imu_step[i - ctx_steps + 1 : i + 1].reshape(-1)  # (K * 32,)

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

            ctx_z_list.append(z_win)
            ctx_dz_list.append(dz_last)
            past_imu_list.append(p_imu)
            act_imu_list.append(a_imu)
            h_idx_list.append(hi)
            h_sec_list.append(float(t_fut - t_cur))
            cur_z_list.append(z[i])
            tgt_z_list.append(z[best_j])
            tgt_idx_list.append(best_j)
            tgt_anom_list.append(int(anomaly[best_j]))

    if not ctx_z_list:
        return {
            "ctx_z": np.zeros((0, ctx_steps, d_z), dtype=np.float32),
            "ctx_dz": np.zeros((0, d_z), dtype=np.float32),
            "past_imu": np.zeros((0, ctx_steps * d_imu_step), dtype=np.float32),
            "act_imu": np.zeros((0, 16), dtype=np.float32),
            "h_idx": np.zeros((0,), dtype=np.int32),
            "h_sec": np.zeros((0,), dtype=np.float32),
            "cur_z": np.zeros((0, d_z), dtype=np.float32),
            "tgt_z": np.zeros((0, d_z), dtype=np.float32),
            "tgt_idx": np.zeros((0,), dtype=np.int32),
            "tgt_anom": np.zeros((0,), dtype=np.int32),
        }

    return {
        "ctx_z": np.stack(ctx_z_list, axis=0),
        "ctx_dz": np.stack(ctx_dz_list, axis=0),
        "past_imu": np.stack(past_imu_list, axis=0),
        "act_imu": np.stack(act_imu_list, axis=0),
        "h_idx": np.array(h_idx_list, dtype=np.int32),
        "h_sec": np.array(h_sec_list, dtype=np.float32),
        "cur_z": np.stack(cur_z_list, axis=0),
        "tgt_z": np.stack(tgt_z_list, axis=0),
        "tgt_idx": np.array(tgt_idx_list, dtype=np.int32),
        "tgt_anom": np.array(tgt_anom_list, dtype=np.int32),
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


def get_imu_matrix(batch: dict[str, np.ndarray], arm: str) -> np.ndarray | None:
    if arm == "visual_only":
        return None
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
    seed: int = 0,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    d_h: int = 256,
) -> dict[str, Any]:
    d_z = int(train_data["cur_z"].shape[-1])
    n_h = len(horizons_s)

    if arm == "persistence":
        per_sess: dict[str, Any] = {}
        all_preds: dict[str, np.ndarray] = {}
        for sid, td in test_sessions.items():
            all_preds[sid] = td["cur_z"]
            per_sess[sid] = {"n": int(len(td["cur_z"]))}
        return {"arm": arm, "params": 0, "latency_ms": {"p50": 0.0, "p95": 0.0}, "preds": all_preds}

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Fit z and IMU standardization strictly on train_data
    z_mean = train_data["cur_z"].mean(axis=0, keepdims=True)
    z_std = train_data["cur_z"].std(axis=0, keepdims=True) + 1e-5

    tr_imu_raw = get_imu_matrix(train_data, arm)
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
        im_raw = get_imu_matrix(b, arm)
        im = mx.array((im_raw - imu_mean) / imu_std) if im_raw is not None else None
        return mx.array(cz), mx.array(dz), mx.array(cur), mx.array(b["h_idx"]), im, mx.array(tgt)

    model = FutureStatePredictor(d_z=d_z, d_imu=d_imu, n_horizons=n_h, d_h=d_h, dropout=0.1)
    n_params = count_params(model)
    opt = optim.AdamW(learning_rate=lr, weight_decay=weight_decay)

    def loss_fn(m: FutureStatePredictor, cz, dz, cur, hi, im, tgt):
        pred = m(cz, dz, cur, hi, im)
        # Smooth L2 + cosine alignment loss in normalized latent space
        mse = mx.mean((pred - tgt) ** 2)
        p_norm = pred / (mx.linalg.norm(pred, axis=-1, keepdims=True) + 1e-6)
        t_norm = tgt / (mx.linalg.norm(tgt, axis=-1, keepdims=True) + 1e-6)
        cos_loss = mx.mean(1.0 - mx.sum(p_norm * t_norm, axis=-1))
        return mse + 0.5 * cos_loss

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    tr_cz, tr_dz, tr_cur, tr_hi, tr_im, tr_tgt = norm_batch(train_data)
    va_cz, va_dz, va_cur, va_hi, va_im, va_tgt = norm_batch(val_data)
    n_tr = len(train_data["cur_z"])

    best_val = float("inf")
    best_weights = None

    for epoch in range(epochs):
        model.train()
        perm = rng.permutation(n_tr)
        for s in range(0, n_tr, batch_size):
            idx = mx.array(perm[s : s + batch_size])
            b_im = tr_im[idx] if tr_im is not None else None
            loss, grads = loss_and_grad(model, tr_cz[idx], tr_dz[idx], tr_cur[idx], tr_hi[idx], b_im, tr_tgt[idx])
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state)

        model.eval()
        v_loss = float(loss_fn(model, va_cz, va_dz, va_cur, va_hi, va_im, va_tgt).item())
        if v_loss < best_val:
            best_val = v_loss
            from mlx.utils import tree_flatten

            best_weights = [(k, mx.array(np.array(v))) for k, v in tree_flatten(model.parameters())]

    if best_weights is not None:
        model.load_weights(best_weights, strict=True)
    model.eval()

    # Predict on each held-out test session (denormalized back to frozen V-JEPA space!)
    preds: dict[str, np.ndarray] = {}
    for sid, td in test_sessions.items():
        if len(td["cur_z"]) == 0:
            preds[sid] = np.zeros_like(td["cur_z"])
            continue
        cz, dz, cur, hi, im, _ = norm_batch(td)
        p_norm = model(cz, dz, cur, hi, im)
        mx.eval(p_norm)
        preds[sid] = np.array(p_norm) * z_std + z_mean

    # Warm batch=1 latency benchmark
    b1_cz = va_cz[:1]
    b1_dz = va_dz[:1]
    b1_cur = va_cur[:1]
    b1_hi = va_hi[:1]
    b1_im = va_im[:1] if va_im is not None else None
    for _ in range(10):
        y = model(b1_cz, b1_dz, b1_cur, b1_hi, b1_im)
        mx.eval(y)
    ts: list[float] = []
    for _ in range(100):
        t0 = time.perf_counter()
        y = model(b1_cz, b1_dz, b1_cur, b1_hi, b1_im)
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
) -> dict[str, Any]:
    all_ids = sorted(set(train_ids + val_ids + test_ids))
    sessions = {sid: load_cached_session(features_dir / f"{sid}.npz") for sid in all_ids}

    train_b = concat_batches([build_horizon_samples(sessions[s], horizons_s, ctx_steps) for s in train_ids])
    val_b = concat_batches([build_horizon_samples(sessions[s], horizons_s, ctx_steps) for s in val_ids])
    test_b = {s: build_horizon_samples(sessions[s], horizons_s, ctx_steps) for s in test_ids}

    arms = ["persistence", "visual_only", "visual_imu_past", "visual_imu_action"]
    arm_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}

    for arm in arms:
        run_seeds = [0] if arm == "persistence" else seeds
        for sd in run_seeds:
            r = train_and_eval_arm(
                arm,
                train_b,
                val_b,
                test_b,
                horizons_s,
                seed=sd,
                epochs=epochs,
                d_h=d_h,
            )
            arm_runs[arm].append(r)

    # Aggregate predictions across seeds (and report mean ± std across seeds + seed-0 paired CIs)
    pers_preds = arm_runs["persistence"][0]["preds"]

    report: dict[str, Any] = {
        "split": {
            "train_sessions": train_ids,
            "val_sessions": val_ids,
            "test_sessions": test_ids,
            "train_pairs": int(len(train_b["cur_z"])),
            "val_pairs": int(len(val_b["cur_z"])),
            "test_pairs_by_session": {sid: int(len(td["cur_z"])) for sid, td in test_b.items()},
        },
        "horizons_s": horizons_s,
        "ctx_steps": ctx_steps,
        "seeds": seeds,
        "arms": {},
    }

    for arm in arms:
        runs = arm_runs[arm]
        # Compute per-session & pooled metrics per seed
        seed_summaries = []
        for r in runs:
            pooled_by_h: dict[str, Any] = {}
            per_session_by_h: dict[str, dict[str, Any]] = {}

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

                # Unexpected-movement AUROC at 0.5s (shortest horizon = tightest surprise localization)
                m0 = td["h_idx"] == 0
                if m0.sum() > 0:
                    ml2_0, mcos_0 = compute_errors(r["preds"][sid][m0], td["tgt_z"][m0])
                    per_session_by_h[sid]["anomaly_auroc_0.5s"] = {
                        "l2_auroc": roc_auc_score(td["tgt_anom"][m0], ml2_0),
                        "cos_auroc": roc_auc_score(td["tgt_anom"][m0], mcos_0),
                        "n_pos": int(td["tgt_anom"][m0].sum()),
                        "n_total": int(m0.sum()),
                    }

            # Pooled across held-out test sessions
            for hi, hs in enumerate(horizons_s):
                pl2_all, pcos_all, ml2_all, mcos_all = [], [], [], []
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
                if pl2_all:
                    pooled_by_h[f"{hs:.1f}s"] = {
                        "n": int(sum(len(x) for x in pl2_all)),
                        "l2": paired_pct_reduction_ci(np.concatenate(pl2_all), np.concatenate(ml2_all)),
                        "cos": paired_pct_reduction_ci(np.concatenate(pcos_all), np.concatenate(mcos_all)),
                    }

            # Pooled unexpected-movement AUROC at 0.5s (and 1.0s)
            pooled_anom: dict[str, Any] = {}
            for hi, hs in enumerate(horizons_s[:2]):
                y_all, l2_all, cos_all = [], [], []
                for sid in test_ids:
                    td = test_b[sid]
                    mask = td["h_idx"] == hi
                    if mask.sum() == 0:
                        continue
                    ml2, mcos = compute_errors(r["preds"][sid][mask], td["tgt_z"][mask])
                    y_all.append(td["tgt_anom"][mask])
                    l2_all.append(ml2)
                    cos_all.append(mcos)
                if y_all:
                    y_cat = np.concatenate(y_all)
                    pooled_anom[f"{hs:.1f}s"] = {
                        "l2_auroc": roc_auc_score(y_cat, np.concatenate(l2_all)),
                        "cos_auroc": roc_auc_score(y_cat, np.concatenate(cos_all)),
                        "n_pos": int(y_cat.sum()),
                        "n_total": int(len(y_cat)),
                    }

            seed_summaries.append(
                {
                    "pooled_by_horizon": pooled_by_h,
                    "per_session": per_session_by_h,
                    "pooled_anomaly_auroc": pooled_anom,
                }
            )

        # Multi-seed mean & std summary on pooled horizons and anomaly AUROC
        multi_seed_pooled: dict[str, Any] = {}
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

        report["arms"][arm] = {
            "params": runs[0]["params"],
            "fp16_mb": runs[0].get("fp16_mb", 0.0),
            "latency_ms": runs[0]["latency_ms"],
            "multi_seed_pooled": multi_seed_pooled,
            "multi_seed_anomaly_auroc_0.5s": {
                "l2_mean": round(float(np.mean(auroc_05_l2)), 4) if auroc_05_l2 else None,
                "l2_std": round(float(np.std(auroc_05_l2)), 4) if auroc_05_l2 else None,
                "cos_mean": round(float(np.mean(auroc_05_cos)), 4) if auroc_05_cos else None,
                "cos_std": round(float(np.std(auroc_05_cos)), 4) if auroc_05_cos else None,
            },
            "seed0_detail": seed_summaries[0],
        }

    # Direct paired comparison: visual_imu_action vs visual_only (seed 0) on pooled horizons
    if "visual_only" in arm_runs and "visual_imu_action" in arm_runs:
        vo_p = arm_runs["visual_only"][0]["preds"]
        via_p = arm_runs["visual_imu_action"][0]["preds"]
        vip_p = arm_runs["visual_imu_past"][0]["preds"]
        paired_imu_gain: dict[str, Any] = {}
        for hi, hs in enumerate(horizons_s):
            vo_l2s, via_l2s, vip_l2s = [], [], []
            for sid in test_ids:
                td = test_b[sid]
                mask = td["h_idx"] == hi
                if mask.sum() == 0:
                    continue
                vo_l2s.append(compute_errors(vo_p[sid][mask], td["tgt_z"][mask])[0])
                via_l2s.append(compute_errors(via_p[sid][mask], td["tgt_z"][mask])[0])
                vip_l2s.append(compute_errors(vip_p[sid][mask], td["tgt_z"][mask])[0])
            if vo_l2s:
                paired_imu_gain[f"{hs:.1f}s"] = {
                    "imu_action_vs_visual_only_l2": paired_pct_reduction_ci(
                        np.concatenate(vo_l2s), np.concatenate(via_l2s)
                    ),
                    "imu_past_vs_visual_only_l2": paired_pct_reduction_ci(
                        np.concatenate(vo_l2s), np.concatenate(vip_l2s)
                    ),
                }
        report["paired_imu_gain_seed0"] = paired_imu_gain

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
    )
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2) + "\n")

    print("\n=== JEPA Future-State Predictor Ablation (Pooled Held-Out Sessions, 3 Seeds) ===")
    print(f"{'Arm':20s} | {'0.5s L2 red':>14s} | {'1.0s L2 red':>14s} | {'2.0s L2 red':>14s} | {'Anom AUROC@0.5s':>16s} | {'p95 ms':>6s}")
    print("-" * 100)
    for arm, info in rep["arms"].items():
        mp = info["multi_seed_pooled"]
        def fmt_h(k: str) -> str:
            if k not in mp:
                return "—"
            return f"{mp[k]['l2_pct_red_mean']:+6.2f}±{mp[k]['l2_pct_red_std']:.2f}%"
        au = info["multi_seed_anomaly_auroc_0.5s"]
        au_s = f"{au['l2_mean']:.4f}±{au['l2_std']:.4f}" if au["l2_mean"] is not None else "—"
        print(
            f"{arm:20s} | {fmt_h('0.5s'):>14s} | {fmt_h('1.0s'):>14s} | {fmt_h('2.0s'):>14s} | "
            f"{au_s:>16s} | {info['latency_ms']['p95']:6.3f}"
        )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
