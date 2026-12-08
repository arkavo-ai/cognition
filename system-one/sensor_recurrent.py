"""Recurrent System One attention & escalation head on JEPA predictive state (plan §8 Friday).

Connects Thursday's frozen V-JEPA 2.1 + `FutureStatePredictor` world-model outputs
(latent state `z_t`, predicted state `z_hat_t`, residual `e_t = z_t - z_hat_t`,
surprise scalars, and IMU kinematics) to System One's recurrent core (`GRU`) and
`attend` (`Noul`) decision head over full sensor sequences.

Includes a same-feature stateless (`T=1`) MLP control so recurrence is tested honestly
on whole held-out sessions (3 seeds), reporting AUROC, AUPRC, Brier, ECE, NLL, and
warm single-step latency.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "world-model"))
import predictor as pr  # noqa: E402


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if mask.sum() == 0:
            continue
        acc = float(y_true[mask].mean())
        conf = float(probs[mask].mean())
        ece += (mask.sum() / n) * abs(acc - conf)
    return round(float(ece), 5)


def compute_auprc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=np.int32)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return None
    order = np.argsort(-scores)
    y_s = y[order]
    tp = np.cumsum(y_s == 1)
    fp = np.cumsum(y_s == 0)
    prec = tp / np.maximum(1, tp + fp)
    rec = tp / n_pos
    # Step-function average precision
    ap = float(np.sum(prec[y_s == 1]) / n_pos)
    return round(ap, 4)


def binary_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    brier = float(np.mean((p - y) ** 2))
    nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    acc = float(np.mean((p >= 0.5) == (y >= 0.5)))
    return {
        "auroc": pr.roc_auc_score(y.astype(np.int32), p),
        "auprc": compute_auprc(y.astype(np.int32), p),
        "brier": round(brier, 5),
        "nll": round(nll, 5),
        "ece": compute_ece(y, p),
        "acc_at_0.5": round(acc, 4),
    }


def extract_predictive_sequences(
    features_dir: pathlib.Path,
    train_ids: list[str],
    val_ids: list[str],
    test_ids: list[str],
    *,
    ctx_steps: int = 4,
    horizon_s: float = 0.5,
    seed: int = 0,
) -> dict[str, dict[str, np.ndarray]]:
    """Train the world-model predictor on `train_ids` (selected on `val_ids`), then
    roll it out over every session to produce sequential predictive-state features:
      x_t = [e_t (projected/raw surprise stats), z_cur_norm, imu_summary] -> (T_seq, D_feat)
    """
    all_ids = sorted(set(train_ids + val_ids + test_ids))
    sessions = {sid: pr.load_cached_session(features_dir / f"{sid}.npz") for sid in all_ids}

    horizons = [horizon_s]
    train_b = pr.concat_batches([pr.build_horizon_samples(sessions[s], horizons, ctx_steps) for s in train_ids])
    val_b = pr.concat_batches([pr.build_horizon_samples(sessions[s], horizons, ctx_steps) for s in val_ids])
    all_b = {s: pr.build_horizon_samples(sessions[s], horizons, ctx_steps) for s in all_ids}

    # Train visual_imu_action predictor strictly on train_ids (selected on val_ids)
    res = pr.train_and_eval_arm(
        "visual_imu_action",
        train_b,
        val_b,
        all_b,
        horizons,
        seed=seed,
        epochs=60,
        d_h=256,
    )

    seqs: dict[str, dict[str, np.ndarray]] = {}
    for sid in all_ids:
        b = all_b[sid]
        pred_z = res["preds"][sid]  # (T, 768)
        tgt_z = b["tgt_z"]          # (T, 768)
        cur_z = b["cur_z"]          # (T, 768)
        err = tgt_z - pred_z        # (T, 768)
        pers = tgt_z - cur_z        # (T, 768)

        pred_l2, pred_cos = pr.compute_errors(pred_z, tgt_z)
        pers_l2, pers_cos = pr.compute_errors(cur_z, tgt_z)
        ratio_l2 = pred_l2 / (pers_l2 + 1e-4)
        ratio_cos = pred_cos / (pers_cos + 1e-5)

        # Compact 26-dim world-model + ego-motion summary + 768-dim residual error vector
        act_imu = b["act_imu"]  # (T, 16)
        gyro_mag = np.linalg.norm(act_imu[:, 0:3], axis=-1, keepdims=True)
        accel_mag = np.linalg.norm(act_imu[:, 3:6], axis=-1, keepdims=True)
        scalars = np.stack(
            [
                pred_l2.astype(np.float32),
                pred_cos.astype(np.float32),
                pers_l2.astype(np.float32),
                pers_cos.astype(np.float32),
                ratio_l2.astype(np.float32),
                ratio_cos.astype(np.float32),
                (pred_l2 - pers_l2).astype(np.float32),
                np.linalg.norm(tgt_z, axis=-1).astype(np.float32),
            ],
            axis=-1,
        )  # (T, 8)
        feats = np.concatenate([scalars, gyro_mag, accel_mag, act_imu, err], axis=-1).astype(np.float32)
        seqs[sid] = {
            "x": feats,                       # (T, 794)
            "y_attend": b["tgt_anom"],        # (T,) 1 = unexpected movement deserves attention
            "pred_l2": pred_l2.astype(np.float32),
            "pers_l2": pers_l2.astype(np.float32),
            "t_idx": b["tgt_idx"],
        }
    return seqs


class SensorSystemOne(nn.Module):
    """System One sensory attention + escalation core.

    `recurrent=True` runs a GRU over the full sequence (exercising recurrent state
    on Thursday's sensor streams); `recurrent=False` is a matched stateless MLP control.
    """

    def __init__(self, d_in: int, d_h: int = 96, recurrent: bool = True, dropout: float = 0.2):
        super().__init__()
        self.recurrent = recurrent
        self.proj = nn.Linear(d_in, d_h)
        self.norm = nn.LayerNorm(d_h)
        self.drop = nn.Dropout(dropout)
        if recurrent:
            self.core = nn.GRU(d_h, d_h)
        else:
            self.core = nn.Linear(d_h, d_h)
        self.head_norm = nn.LayerNorm(d_h)
        self.attend_head = nn.Linear(d_h, 1)  # Noul: should system attend?

    def __call__(self, x: mx.array) -> mx.array:
        # x: (B, T, D_in)
        h = self.drop(nn.gelu(self.norm(self.proj(x))))
        if self.recurrent:
            h = self.core(h)
        else:
            h = nn.gelu(self.core(h))
        return self.attend_head(self.head_norm(h)).squeeze(-1)  # (B, T)


def train_and_eval_decider(
    seqs: dict[str, dict[str, np.ndarray]],
    train_ids: list[str],
    val_ids: list[str],
    test_ids: list[str],
    *,
    recurrent: bool,
    seed: int = 0,
    epochs: int = 120,
    lr: float = 1e-3,
) -> dict[str, Any]:
    mx.random.seed(seed)

    # Fit feature standardization strictly on train_ids
    tr_x_cat = np.concatenate([seqs[s]["x"] for s in train_ids], axis=0)
    mu = tr_x_cat.mean(axis=0, keepdims=True)
    sd = tr_x_cat.std(axis=0, keepdims=True) + 1e-5
    d_in = int(tr_x_cat.shape[-1])

    # Positive class weight for imbalanced unexpected-movement windows (~11% positive)
    tr_y_cat = np.concatenate([seqs[s]["y_attend"] for s in train_ids], axis=0)
    pos_rate = float(tr_y_cat.mean())
    pos_weight = float((1.0 - pos_rate) / max(1e-4, pos_rate))

    def prep(sids: list[str]) -> list[tuple[mx.array, mx.array]]:
        out = []
        for s in sids:
            xn = ((seqs[s]["x"] - mu) / sd)[None, :, :]  # (1, T, D)
            yn = seqs[s]["y_attend"].astype(np.float32)[None, :]  # (1, T)
            out.append((mx.array(xn), mx.array(yn)))
        return out

    tr_list = prep(train_ids)
    va_list = prep(val_ids)
    te_list = prep(test_ids)

    model = SensorSystemOne(d_in=d_in, d_h=96, recurrent=recurrent, dropout=0.2)
    from mlx.utils import tree_flatten

    n_params = sum(int(v.size) for _, v in tree_flatten(model.parameters()))
    opt = optim.AdamW(learning_rate=lr, weight_decay=1e-2)

    def bce_weighted(logits: mx.array, targets: mx.array) -> mx.array:
        # Numerically stable weighted BCE
        loss = mx.maximum(logits, 0) - logits * targets + mx.log(1.0 + mx.exp(-mx.abs(logits)))
        w = 1.0 + (pos_weight - 1.0) * targets
        return mx.mean(loss * w)

    def loss_fn(m: SensorSystemOne, x: mx.array, y: mx.array) -> mx.array:
        return bce_weighted(m(x), y)

    lag = nn.value_and_grad(model, loss_fn)

    best_val_auroc = -1.0
    best_weights = None

    for _ep in range(epochs):
        model.train()
        for x, y in tr_list:
            _, grads = lag(model, x, y)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state)

        model.eval()
        va_p, va_y = [], []
        for x, y in va_list:
            lg = model(x)
            mx.eval(lg)
            va_p.append(1.0 / (1.0 + np.exp(-np.array(lg)[0])))
            va_y.append(np.array(y)[0])
        va_auc = pr.roc_auc_score(np.concatenate(va_y).astype(np.int32), np.concatenate(va_p)) or 0.0
        if va_auc > best_val_auroc:
            best_val_auroc = va_auc
            best_weights = [(k, mx.array(np.array(v))) for k, v in tree_flatten(model.parameters())]

    if best_weights is not None:
        model.load_weights(best_weights, strict=True)
    model.eval()

    # Temperature + bias calibration on val_ids (Platt scaling) so Brier/ECE/NLL are honest
    va_logits_list, va_y_list = [], []
    for x, y in va_list:
        lg = model(x)
        mx.eval(lg)
        va_logits_list.append(np.array(lg)[0])
        va_y_list.append(np.array(y)[0])
    va_lg = np.concatenate(va_logits_list).astype(np.float64)
    va_y = np.concatenate(va_y_list).astype(np.float64)
    # Fit a, b minimizing NLL of sigmoid(a * logit + b) via Newton/grid
    a, b = 1.0, 0.0
    for _ in range(40):
        z = np.clip(a * va_lg + b, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = p * (1.0 - p) + 1e-6
        ga = float(np.mean((p - va_y) * va_lg))
        gb = float(np.mean(p - va_y))
        haa = float(np.mean(w * va_lg * va_lg)) + 1e-3
        hbb = float(np.mean(w)) + 1e-3
        a = max(0.05, a - 0.5 * ga / haa)
        b = b - 0.5 * gb / hbb

    # Evaluate on held-out test sessions
    per_sess = {}
    te_probs_all, te_y_all = [], []
    for sid, (x, y) in zip(test_ids, te_list):
        lg = model(x)
        mx.eval(lg)
        lg_np = np.array(lg)[0].astype(np.float64)
        p_cal = 1.0 / (1.0 + np.exp(-np.clip(a * lg_np + b, -20.0, 20.0)))
        y_np = np.array(y)[0]
        per_sess[sid] = binary_metrics(y_np, p_cal)
        te_probs_all.append(p_cal)
        te_y_all.append(y_np)

    pooled = binary_metrics(np.concatenate(te_y_all), np.concatenate(te_probs_all))

    # Warm single-step latency (T=1 online tick)
    x1 = va_list[0][0][:, :1, :]
    for _ in range(10):
        out = model(x1)
        mx.eval(out)
    ts = []
    for _ in range(100):
        t0 = time.perf_counter()
        out = model(x1)
        mx.eval(out)
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()

    return {
        "arm": "recurrent_gru" if recurrent else "snapshot_mlp",
        "params": n_params,
        "fp16_kb": round(n_params * 2 / 1024.0, 1),
        "val_auroc": round(best_val_auroc, 4),
        "calibration": {"scale_a": round(a, 4), "bias_b": round(b, 4)},
        "latency_ms": {
            "p50": round(statistics.median(ts), 3),
            "p95": round(ts[int(round(0.95 * (len(ts) - 1)))], 3),
        },
        "pooled_test": pooled,
        "per_session_test": per_sess,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", default="experiments/perception-2026-12-10/cache/synth-validation")
    ap.add_argument("--train", nargs="+", default=["synth-01", "synth-02", "synth-03", "synth-04", "synth-05"])
    ap.add_argument("--val", nargs="+", default=["synth-06"])
    ap.add_argument("--test", nargs="+", default=["synth-07", "synth-08"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="experiments/week-one-go-nogo-2026-12-11/sensor_recurrent_s1.json")
    args = ap.parse_args()

    seqs = extract_predictive_sequences(
        pathlib.Path(args.features_dir),
        train_ids=args.train,
        val_ids=args.val,
        test_ids=args.test,
        seed=0,
    )

    # Raw scalar surprise baseline (zero extra parameters)
    te_y = np.concatenate([seqs[s]["y_attend"] for s in args.test])
    te_s = np.concatenate([seqs[s]["pred_l2"] for s in args.test])
    raw_surprise = {
        "auroc": pr.roc_auc_score(te_y, te_s),
        "auprc": compute_auprc(te_y, te_s),
        "pos_rate": round(float(te_y.mean()), 4),
    }

    report: dict[str, Any] = {
        "caveat": "Evaluated on synthetic physics-coupled handheld camera+IMU sessions encoded through real frozen V-JEPA 2.1 ViT-B/16; physical iPhone recordings pending.",
        "split": {"train": args.train, "val": args.val, "test": args.test},
        "raw_jepa_surprise_baseline": raw_surprise,
        "arms": {},
    }

    for rec in (False, True):
        arm = "recurrent_gru" if rec else "snapshot_mlp"
        runs = [
            train_and_eval_decider(seqs, args.train, args.val, args.test, recurrent=rec, seed=sd)
            for sd in args.seeds
        ]
        aurocs = [r["pooled_test"]["auroc"] for r in runs]
        auprcs = [r["pooled_test"]["auprc"] for r in runs]
        briers = [r["pooled_test"]["brier"] for r in runs]
        eces = [r["pooled_test"]["ece"] for r in runs]
        nlls = [r["pooled_test"]["nll"] for r in runs]
        report["arms"][arm] = {
            "params": runs[0]["params"],
            "fp16_kb": runs[0]["fp16_kb"],
            "latency_ms": runs[0]["latency_ms"],
            "multi_seed_mean_std": {
                "auroc": [round(float(np.mean(aurocs)), 4), round(float(np.std(aurocs)), 4)],
                "auprc": [round(float(np.mean(auprcs)), 4), round(float(np.std(auprcs)), 4)],
                "brier": [round(float(np.mean(briers)), 5), round(float(np.std(briers)), 5)],
                "ece": [round(float(np.mean(eces)), 5), round(float(np.std(eces)), 5)],
                "nll": [round(float(np.mean(nlls)), 5), round(float(np.std(nlls)), 5)],
            },
            "runs": runs,
        }

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")

    print("\n=== Sensory Attention (Noul) on Frozen V-JEPA 2.1 + Predictive State (3 Seeds) ===")
    print(f"Raw JEPA surprise baseline: AUROC={raw_surprise['auroc']:.4f}  AUPRC={raw_surprise['auprc']:.4f}  (pos_rate={raw_surprise['pos_rate']:.3f})")
    for arm, info in report["arms"].items():
        m = info["multi_seed_mean_std"]
        print(
            f"  {arm:15s} ({info['params']:>7,d} params, {info['fp16_kb']:5.1f} KB, p95={info['latency_ms']['p95']:.3f} ms): "
            f"AUROC={m['auroc'][0]:.4f}±{m['auroc'][1]:.4f}  AUPRC={m['auprc'][0]:.4f}±{m['auprc'][1]:.4f}  "
            f"Brier={m['brier'][0]:.4f}  ECE={m['ece'][0]:.4f}  NLL={m['nll'][0]:.4f}"
        )
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
