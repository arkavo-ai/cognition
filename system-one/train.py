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
    d = {"slots": mx.array(b.slots[idx]), "slot_mask": mx.array(b.slot_mask[idx]),
         "question": mx.array(b.question[idx]), "options": mx.array(b.options[idx]),
         "option_mask": mx.array(b.option_mask[idx]), "primitive": mx.array(b.primitive[idx]),
         "key": mx.array(b.key[idx]), "prior": mx.array(b.prior[idx]) if b.prior is not None else None,
         "f_opt": mx.array(b.f_opt[idx]) if b.f_opt is not None else None,
         "f_q": mx.array(b.f_q[idx]) if b.f_q is not None else None}
    if b.focus_vecs is not None:
        d["focus_vecs"] = mx.array(b.focus_vecs[idx])
        d["focus_mask"] = mx.array(b.focus_mask[idx])
    if b.split_vote is not None:
        d["split_vote"] = mx.array(b.split_vote[idx])
    return d


def log_probs(model, x: dict) -> mx.array:
    """[B, K] log-probabilities over each question's options (noul: [yes, no])."""
    logits = model(x)
    if x.get("prior") is not None:
        logits = logits + x["prior"]  # the model learns a residual on the per-character prior
    logits = mx.where(x["option_mask"] > 0, logits, -1e9)
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def soft_nll(model, x: dict, target: mx.array, esc_weight: float = 0.0, esc_pos_weight: float = 2.0) -> mx.array:
    if esc_weight > 0 and hasattr(model, "forward_with_state") and x.get("split_vote") is not None:
        logits, z, qh = model.forward_with_state(x)
        if x.get("prior") is not None:
            logits = logits + x["prior"]
        masked = mx.where(x["option_mask"] > 0, logits, -1e9)
        lp = masked - mx.logsumexp(masked, axis=-1, keepdims=True)
        dec_loss = -(target * lp).sum(axis=-1).mean()
        esc_logit = model.escalate_logit(logits, x["option_mask"], z, qh)
        y = x["split_vote"]
        # Numerically stable weighted BCE: max(l, 0) - l*y + log(1 + exp(-|l|))
        bce = nn.losses.binary_cross_entropy(esc_logit, y, with_logits=True, reduction="none")
        w = mx.where(y > 0.5, esc_pos_weight, 1.0)
        return dec_loss + esc_weight * (bce * w).mean()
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


def predict(model, b: D.Batch, name: str, out: pathlib.Path, batch: int = 512,
            use_note: str = "System One candidate") -> None:
    model.eval()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        f.write(json.dumps({"header": {"teacher": name, "use": use_note}}) + "\n")
        for i in range(0, len(b.primitive), batch):
            idx = np.arange(i, min(i + batch, len(b.primitive)))
            xm = to_mx(b, idx)
            esc_p = None
            if hasattr(model, "forward_with_state"):
                logits, z, qh = model.forward_with_state(xm)
                if xm.get("prior") is not None:
                    logits = logits + xm["prior"]
                masked = mx.where(xm["option_mask"] > 0, logits, -1e9)
                lp = masked - mx.logsumexp(masked, axis=-1, keepdims=True)
                esc_p = np.array(mx.sigmoid(model.escalate_logit(logits, xm["option_mask"], z, qh)))
                p = np.exp(np.array(lp))
            else:
                p = np.exp(np.array(log_probs(model, xm)))
            for row, j in enumerate(idx):
                opts = b.option_ids[j]
                raw = p[row, : len(opts)] * 10000
                bp = np.floor(raw).astype(int)
                for k in np.argsort(-(raw - bp))[: 10000 - bp.sum()]:
                    bp[k] += 1
                rec = {"request_id": b.request_ids[j], "key": b.question_keys[j], "teacher": name,
                       "samples": [], "distribution_bp": dict(zip(opts, map(int, bp))),
                       "valid": True, "usage": {}}
                if esc_p is not None:
                    rec["escalate_p"] = round(float(esc_p[row]), 5)
                f.write(json.dumps(rec) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlp")
    ap.add_argument("--cache", type=pathlib.Path, default=E2B / "cache" / "granite-30m")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--static-only", action="store_true", help="ablation: world and persona slots only")
    ap.add_argument("--multi-role", action="store_true", help="use 7-slot multi-role layout + soft focus")
    ap.add_argument("--soft-focus", action="store_true", help="use smooth softmax focus instead of hard argmax")
    ap.add_argument("--train-requests", type=pathlib.Path, nargs="+")
    ap.add_argument("--train-targets", type=pathlib.Path, nargs="+")
    ap.add_argument("--held-requests", type=pathlib.Path, nargs="+")
    ap.add_argument("--held-targets", type=pathlib.Path, nargs="+")
    ap.add_argument("--eval-roles", type=pathlib.Path, nargs="*", default=[], help="extra request files to predict (no keys read)")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--sem-dim", type=int, default=64)
    ap.add_argument("--esc-weight", type=float, default=0.25, help="escalation head BCE loss weight (SimAttn)")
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
    multi = args.multi_role or args.model == "simattn"
    use_focus = args.focus or args.soft_focus or args.model == "simattn"
    soft_focus = args.soft_focus or multi

    tr_reqs = args.train_requests or [E2B / "stage2-train.requests.jsonl"]
    tr_tgts = args.train_targets or [E2B / "stage2-train.targets.jsonl"]
    he_reqs = args.held_requests or [E2B / "stage2-heldout.requests.jsonl"]
    he_tgts = args.held_targets or [E2B / "stage2-heldout.targets.jsonl"]

    train = D.load_many(tr_reqs, cache, keys, tr_tgts, args.static_only, multi_role=multi)
    held = D.load_many(he_reqs, cache, keys, he_tgts, args.static_only, multi_role=multi)
    dev = D.load_many([E2B / "character.requests.jsonl"], cache, keys, None, args.static_only, multi_role=multi)
    extra_batches = [(p.stem.replace(".requests", ""), D.load_many([p], cache, keys, None, args.static_only, multi_role=multi))
                     for p in args.eval_roles]
    all_batches = [train, held, dev] + [b for _, b in extra_batches]

    norm = {}
    if args.model.startswith("sim"):
        for b in all_batches:
            D.add_similarity(b, cache)
            if use_focus:
                D.add_focus(b, cache, soft=soft_focus)
        real = (train.option_mask > 0) & (train.primitive[:, None] != 0)
        fm, fs = train.f_opt[real].mean(0), np.maximum(train.f_opt[real].std(0), 0.05)
        qm, qs = train.f_q.mean(0), np.maximum(train.f_q.std(0), 0.05)
        for b in all_batches:
            r = ((b.option_mask > 0) & (b.primitive[:, None] != 0))[..., None]
            b.f_opt = np.where(r, np.clip((b.f_opt - fm) / fs, -8, 8), 0).astype(np.float32)
            b.f_q = np.clip((b.f_q - qm) / qs, -8, 8).astype(np.float32)
        norm.update(fm=fm, fs=fs, qm=qm, qs=qs)
    if args.prior_offset:
        for b in all_batches:
            D.add_prior(b, tr_tgts[0])
    if not args.no_standardise:
        real_opts = (train.option_mask > 0) & (train.primitive[:, None] != 0)
        parts = [train.slots[train.slot_mask > 0], train.question, train.options[real_opts]]
        if train.focus_vecs is not None and (train.focus_mask > 0).any():
            parts.append(train.focus_vecs[train.focus_mask > 0])
        allv = np.concatenate(parts)
        mu, sd = allv.mean(0), allv.std(0) + 1e-6
        for b in all_batches:
            b.slots = np.where(b.slot_mask[..., None] > 0, (b.slots - mu) / sd, 0).astype(np.float32)
            b.question = ((b.question - mu) / sd).astype(np.float32)
            real = ((b.option_mask > 0) & (b.primitive[:, None] != 0))[..., None]
            b.options = np.where(real, (b.options - mu) / sd, 0).astype(np.float32)
            if b.focus_vecs is not None:
                b.focus_vecs = np.where(b.focus_mask[..., None] > 0, (b.focus_vecs - mu) / sd, 0).astype(np.float32)
        norm.update(mu=mu, sd=sd)

    extra = {"f_opt": train.f_opt.shape[-1], "f_q": train.f_q.shape[-1]} if train.f_opt is not None else {}
    if args.model == "simattn":
        extra.update(sem_dim=args.sem_dim, n_slots=train.slots.shape[1], n_focus=train.focus_vecs.shape[1])
    model = build(args.model, dim=cache.dim, hidden=args.hidden, keys=len(keys) + 8, dropout=args.dropout, cache=cache, **extra)
    params = sum(v.size for _, v in nn.utils.tree_flatten(model.parameters()))
    opt = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)

    n_pos = float(train.split_vote.sum()) if train.split_vote is not None else 0.0
    n_neg = max(float(len(train.primitive)) - n_pos, 1.0)
    esc_pos_w = float(np.clip(n_neg / max(n_pos, 1.0), 1.0, 5.0))
    esc_w = args.esc_weight if (args.model == "simattn" and n_pos >= 10) else 0.0
    loss_and_grad = nn.value_and_grad(model, lambda m, x, t: soft_nll(m, x, t, esc_weight=esc_w, esc_pos_weight=esc_pos_w))

    args.out.mkdir(parents=True, exist_ok=True)
    best, best_epoch, log = float("inf"), -1, []
    started = time.time()
    for epoch in range(args.epochs):
        # Cosine LR decay after first 10% of epochs
        progress = epoch / max(args.epochs - 1, 1)
        opt.learning_rate = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * progress)))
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
    name = f"system-one:{args.model}{':static' if args.static_only else ''}{':prior' if args.prior_offset else ''}{':softfocus' if soft_focus else (':focus' if use_focus else '')}"
    predict(model, dev, name, args.out / "dev-predictions.jsonl")
    predict(model, held, name, args.out / "heldout-predictions.jsonl")
    for role_name, rb in extra_batches:
        predict(model, rb, name, args.out / f"eval-{role_name}-predictions.jsonl")
    summary = {"model": args.model, "static_only": args.static_only, "multi_role": multi, "soft_focus": soft_focus,
               "sem_dim": args.sem_dim if args.model == "simattn" else None,
               "params": params, "best_epoch": best_epoch,
               "heldout_select": best, "heldout": log[best_epoch]["heldout"], "train_at_best": log[best_epoch]["train"],
               "train_rows": len(train.primitive), "heldout_rows": len(held.primitive),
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
