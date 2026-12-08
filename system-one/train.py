"""Train a System One candidate on E2B-S1 stage-2 teacher targets, select on held-out, write predictions.

  uv run --with mlx --with numpy python system-one/train.py --model mlp --out experiments/system-one-2026-12-09/runs/mlp

Training uses stage2-train targets only. The checkpoint with the lowest held-out NLL against the teacher's soft
targets is kept, and predictions are written for the development set in decision_eval's format. Scoring the
development set is a separate, logged step (dev_look.py), so each look at it is recorded.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
from models import build  # noqa: E402

ROOT = HERE.parent
E2B = ROOT / "datasets" / "e2b-s1"


def to_mx(b: D.Batch, idx: np.ndarray) -> dict:
    return {"slots": mx.array(b.slots[idx]), "slot_mask": mx.array(b.slot_mask[idx]),
            "question": mx.array(b.question[idx]), "options": mx.array(b.options[idx]),
            "option_mask": mx.array(b.option_mask[idx]), "primitive": mx.array(b.primitive[idx]),
            "key": mx.array(b.key[idx]), "prior": mx.array(b.prior[idx]) if b.prior is not None else None,
            "f_opt": mx.array(b.f_opt[idx]) if b.f_opt is not None else None,
            "f_q": mx.array(b.f_q[idx]) if b.f_q is not None else None}


def log_probs(model, x: dict) -> mx.array:
    """[B, K] log-probabilities over each question's options (noul: [yes, no])."""
    logits = model(x)
    if x.get("prior") is not None:
        logits = logits + x["prior"]  # the model learns a residual on the per-character prior
    logits = mx.where(x["option_mask"] > 0, logits, -1e9)
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def soft_nll(model, x: dict, target: mx.array) -> mx.array:
    return -(target * log_probs(model, x)).sum(axis=-1).mean()


def evaluate(model, b: D.Batch, batch: int = 512) -> dict:
    """Soft NLL and agreement with the teacher's argmax, per primitive. Selection uses the mean of the three NLLs,
    so the most common primitive (Choice) cannot stop training before the others have learned."""
    model.eval()
    nll, agree = np.zeros(len(b.primitive)), np.zeros(len(b.primitive))
    for i in range(0, len(b.primitive), batch):
        idx = np.arange(i, min(i + batch, len(b.primitive)))
        lp = np.array(log_probs(model, to_mx(b, idx)))
        nll[idx] = -(b.target[idx] * lp).sum(-1)
        agree[idx] = lp.argmax(-1) == b.target[idx].argmax(-1)
    model.train()
    out = {}
    for name, pid in D.PRIMITIVES.items():
        m = b.primitive == pid
        out[f"{name}_nll"], out[f"{name}_agree"] = float(nll[m].mean()), float(agree[m].mean())
    out["nll"] = float(nll.mean())
    out["select"] = float(np.mean([out[f"{n}_nll"] for n in D.PRIMITIVES]))
    return out


def predict(model, b: D.Batch, name: str, out: pathlib.Path, batch: int = 512) -> None:
    model.eval()
    with out.open("w") as f:
        f.write(json.dumps({"header": {"teacher": name, "use": "System One candidate; trained on Qwen stage-2 targets"}}) + "\n")
        for i in range(0, len(b.primitive), batch):
            idx = np.arange(i, min(i + batch, len(b.primitive)))
            p = np.exp(np.array(log_probs(model, to_mx(b, idx))))
            for row, j in enumerate(idx):
                opts = b.option_ids[j]
                raw = p[row, : len(opts)] * 10000
                bp = np.floor(raw).astype(int)
                for k in np.argsort(-(raw - bp))[: 10000 - bp.sum()]:
                    bp[k] += 1
                f.write(json.dumps({"request_id": b.request_ids[j], "key": b.question_keys[j], "teacher": name,
                                    "samples": [], "distribution_bp": dict(zip(opts, map(int, bp))),
                                    "valid": True, "usage": {}}) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlp")
    ap.add_argument("--cache", type=pathlib.Path, default=E2B / "cache" / "granite-30m")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--static-only", action="store_true", help="ablation: world and persona slots only")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool", choices=["cls", "mean"], default="cls")
    ap.add_argument("--no-standardise", action="store_true")
    ap.add_argument("--prior-offset", action="store_true", help="start from the per-(character, key) prior")
    ap.add_argument("--focus", action="store_true", help="add question-focused line features (data.add_focus)")
    args = ap.parse_args()

    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    cache = D.Cache(args.cache)
    cache.pool = args.pool
    keys: dict = {}
    train = D.load(E2B / "stage2-train.requests.jsonl", cache, keys, E2B / "stage2-train.targets.jsonl", args.static_only)
    held = D.load(E2B / "stage2-heldout.requests.jsonl", cache, keys, E2B / "stage2-heldout.targets.jsonl", args.static_only)
    dev = D.load(E2B / "character.requests.jsonl", cache, keys, None, args.static_only)
    norm = {}
    if args.model.startswith("sim"):
        for b in (train, held, dev):
            D.add_similarity(b, cache)
            if args.focus:
                D.add_focus(b, cache)
        real = (train.option_mask > 0) & (train.primitive[:, None] != 0)
        # Floor the spread: a feature that never varies in training (an exact match that never fires) would otherwise
        # be divided by ~0 and explode on the first held-out row where it does. Clip as a second guard.
        fm, fs = train.f_opt[real].mean(0), np.maximum(train.f_opt[real].std(0), 0.05)
        qm, qs = train.f_q[train.primitive == 0].mean(0), np.maximum(train.f_q[train.primitive == 0].std(0), 0.05)
        for b in (train, held, dev):
            r = ((b.option_mask > 0) & (b.primitive[:, None] != 0))[..., None]
            b.f_opt = np.where(r, np.clip((b.f_opt - fm) / fs, -8, 8), 0).astype(np.float32)
            b.f_q = np.clip((b.f_q - qm) / qs, -8, 8).astype(np.float32)
        norm.update(fm=fm, fs=fs, qm=qm, qs=qs)
    if args.prior_offset:
        for b in (train, held, dev):
            D.add_prior(b, E2B / "stage2-train.targets.jsonl")
    if not args.no_standardise:
        # Per-feature standardisation with training statistics. CLS vectors are unit-norm with small per-feature
        # spread, which leaves the first layer's inputs badly scaled.
        # Noul rows have a mask over [yes, no] but no option vectors; leave them out of the statistics.
        real_opts = (train.option_mask > 0) & (train.primitive[:, None] != 0)
        allv = np.concatenate([train.slots[train.slot_mask > 0], train.question, train.options[real_opts]])
        mu, sd = allv.mean(0), allv.std(0) + 1e-6
        for b in (train, held, dev):
            b.slots = np.where(b.slot_mask[..., None] > 0, (b.slots - mu) / sd, 0).astype(np.float32)
            b.question = ((b.question - mu) / sd).astype(np.float32)
            real = ((b.option_mask > 0) & (b.primitive[:, None] != 0))[..., None]
            b.options = np.where(real, (b.options - mu) / sd, 0).astype(np.float32)
        norm.update(mu=mu, sd=sd)

    extra = {"f_opt": train.f_opt.shape[-1], "f_q": train.f_q.shape[-1]} if train.f_opt is not None else {}
    model = build(args.model, dim=cache.dim, hidden=args.hidden, keys=len(keys) + 8, dropout=args.dropout, cache=cache, **extra)
    params = sum(v.size for _, v in nn.utils.tree_flatten(model.parameters()))
    opt = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)
    loss_and_grad = nn.value_and_grad(model, lambda m, x, t: soft_nll(m, x, t))

    args.out.mkdir(parents=True, exist_ok=True)
    best, best_epoch, log = float("inf"), -1, []
    started = time.time()
    for epoch in range(args.epochs):
        order = rng.permutation(len(train.primitive))
        for i in range(0, len(order), args.batch):
            idx = order[i: i + args.batch]
            loss, grads = loss_and_grad(model, to_mx(train, idx), mx.array(train.target[idx]))
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state)
        h = evaluate(model, held)
        log.append({"epoch": epoch, "heldout": h, "train": evaluate(model, train)})
        if h["select"] < best:
            best, best_epoch = h["select"], epoch
            model.save_weights(str(args.out / "best.safetensors"))
    model.load_weights(str(args.out / "best.safetensors"))
    np.savez(args.out / "norm.npz", **norm)  # input statistics the runtime needs, from training data only
    name = f"system-one:{args.model}{':static' if args.static_only else ''}{':prior' if args.prior_offset else ''}{':focus' if args.focus else ''}"
    predict(model, dev, name, args.out / "dev-predictions.jsonl")
    predict(model, held, name, args.out / "heldout-predictions.jsonl")  # for paired comparisons on held-out
    summary = {"model": args.model, "static_only": args.static_only, "params": params, "best_epoch": best_epoch,
               "heldout_select": best, "heldout": log[best_epoch]["heldout"], "train_at_best": log[best_epoch]["train"], "train_rows": len(train.primitive), "heldout_rows": len(held.primitive),
               "dev_rows": len(dev.primitive), "seconds": round(time.time() - started, 1), "args": {
                   k: str(v) for k, v in vars(args).items()}, "keys": keys, "log": log}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    h = log[best_epoch]["heldout"]
    print(f"{name}: {params:,} params, epoch {best_epoch}, held-out select {best:.3f} | agree choice "
          f"{h['choice_agree']:.3f} noul {h['noul_agree']:.3f} score {h['score_agree']:.3f} | train NLL "
          f"{log[best_epoch]['train']['nll']:.3f}, {summary['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
