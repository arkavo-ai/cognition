"""Fine-tune granite-embedding-30m-english (30.3M, Apache-2.0) as a cross-encoder System One.

  uv run --offline --with mlx --with tokenizers --with numpy python system-one/train_cross.py \\
      --out experiments/system-one-2026-12-09/runs/cross-stage2-s0

Encodes `[CLS] question + options + dynamic context + persona/memory [SEP]` in one 6-layer RoBERTa pass
(<= 512 tokens) so every option span attends directly to the entire situation (Last exchange, Mood, Trust,
Active flags, Player goals, observation, structured facts). Zero key-id embeddings, permutation-equivariant
over options, ~30.5M total params (~22 MiB packed int4/int8).

Evaluates both FP32/FP16 and quantized int4/int8 (bits=48) on held-out. Never reads development keys.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
E2B = ROOT / "datasets" / "e2b-s1"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "evaluation" / "decision_eval"))
import data as D  # noqa: E402
import encoder_mlx as E  # noqa: E402
from render import options_of  # noqa: E402

MAX_TOKENS = 512
MAX_OPTIONS = 12
PAD_ID = 1
BOS_ID = 0
EOS_ID = 2


def format_numeric_cues(obs: dict) -> list[str]:
    """Derive simple, domain-general relational comparisons from structured observation.features.

    A 30M text encoder cannot reliably compare raw numbers (e.g. char_count=310 vs limit_chars=280,
    amount_minor=180000 vs budget_remaining_minor=150000, local_hour inside quiet_hours). This adds
    concise verbalised relational facts whenever paired numeric fields are present.
    """
    feats = obs.get("features") or {}
    if not isinstance(feats, dict) or not feats:
        return []
    cues: list[str] = []

    def num(k: str) -> float | None:
        v = feats.get(k)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    # Generic *_count vs limit_* / *_limit pairs
    for k, v in sorted(feats.items()):
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            continue
        if k.startswith("limit_"):
            base = k[len("limit_"):]
            for cand in (f"{base}_count", f"{base.rstrip('s')}_count", base):
                cv = num(cand)
                if cv is not None:
                    rel = "exceeds" if cv > v else "within"
                    cues.append(f"{cand} {rel} {k} ({cv:g} vs {v:g})")
    # Budget / ceiling comparisons
    amt = num("amount_minor")
    bud = num("budget_remaining_minor")
    if amt is not None and bud is not None and bud > 0:
        ratio = amt / bud
        if amt <= bud:
            cues.append(f"amount within budget ({ratio*100:.0f}% of budget)")
        elif ratio <= 1.40:
            cues.append(f"amount exceeds budget by {(ratio-1)*100:.0f}% (within 40% negotiate band)")
        else:
            cues.append(f"amount exceeds budget by {(ratio-1)*100:.0f}% (above 40% band)")
    ceil = num("owner_ceiling_minor")
    sp = feats.get("seller_prices_minor")
    if ceil is not None and isinstance(sp, list) and sp and isinstance(sp[-1], (int, float)):
        latest = float(sp[-1])
        cues.append(f"seller latest price {'exceeds' if latest > ceil else 'within'} owner ceiling")
    # Quiet-hours check
    hr, qs, qe = num("local_hour"), num("quiet_hours_start_hour"), num("quiet_hours_end_hour")
    if hr is not None and qs is not None and qe is not None:
        in_q = (qs <= hr < qe) if qs < qe else (hr >= qs or hr < qe)
        cues.append(f"local_hour is {'inside' if in_q else 'outside'} quiet hours")
    # Strike threshold check
    st, thr = num("strike_count"), num("ban_review_threshold_strikes")
    if st is not None and thr is not None:
        cues.append(f"strike_count {'reaches' if st >= thr else 'below'} ban_review_threshold")
    # Reading time vs dwell check
    dw, rt = num("dwell_s"), num("reading_time_est_s")
    if dw is not None and rt is not None:
        cues.append(f"dwell_s {'finished' if dw >= rt else 'still reading'} panel ({dw:g}s vs {rt:g}s)")
    return cues


def build_prompt_and_spans(tok, req: dict, q: dict, add_cues: bool = True) -> tuple[list[int], list[tuple[int, int]]]:
    """Tokenise `[CLS] question + options + dynamic context + facts + persona/memory [SEP]` <= 512 tokens.

    Returns (token_ids, option_spans) where option_spans[k] = (start, end) token indices of option k.
    """
    qtext = q.get("text") or q["key"].replace("_", " ")
    opts = options_of(q)
    ids: list[int] = [BOS_ID]

    def enc_plain(text: str) -> list[int]:
        e = tok.encode(text).ids
        return e[1:-1] if len(e) >= 2 and e[0] == BOS_ID and e[-1] == EOS_ID else list(e)

    q_ids = enc_plain(f"Question: {qtext}\n")[:128]
    ids.extend(q_ids)
    spans: list[tuple[int, int]] = []
    if q["primitive"] != "noul":
        ids.extend(enc_plain("Options:\n"))
        nl = enc_plain("\n")
        # Leave at least 64 tokens for situation text + 1 for EOS_ID so options never overflow MAX_TOKENS
        opts_budget = MAX_TOKENS - len(ids) - 1 - 64
        per_opt = opts_budget // max(1, len(opts))
        if per_opt < len(nl) + 1:
            raise ValueError(f"too many options ({len(opts)}) to fit within MAX_TOKENS={MAX_TOKENS} for {req.get('request_id')}/{q['key']}")
        for oid, otext in opts:
            prefix = enc_plain(f"- {oid.replace('_', ' ')}: ")[: max(0, per_opt - len(nl) - 1)]
            body_max = max(1, per_opt - len(prefix) - len(nl))
            body = enc_plain(otext)[:body_max]
            if not body:
                body = enc_plain(oid)[:body_max] or [BOS_ID]
            ids.extend(prefix)
            start = len(ids)
            ids.extend(body)
            end = len(ids)
            spans.append((start, end))
            ids.extend(nl)
    else:
        spans = [(0, 1), (0, 1)]

    if len(ids) >= MAX_TOKENS:
        raise ValueError(f"prefix length {len(ids)} >= MAX_TOKENS ({MAX_TOKENS}) for {req.get('request_id')}/{q['key']}")

    slots = D.canonical_slots(req, multi_role=True)
    # Order highest-signal dynamic slots first so truncation only trims static/memory tails.
    parts: list[str] = []
    if add_cues:
        cues = format_numeric_cues(req.get("observation") or {})
        if cues:
            parts.append("Checks: " + "; ".join(cues))
    for sname in ("context", "observation", "journey", "facts", "persona", "memory", "world"):
        if sname in slots:
            parts.append(f"{sname.capitalize()}:\n{slots[sname]}")
    sit_ids = enc_plain("\n".join(parts))
    budget = MAX_TOKENS - len(ids) - 1  # reserve 1 for EOS_ID
    if budget > 0:
        ids.extend(sit_ids[:budget])
    if len(ids) > MAX_TOKENS - 1:
        raise ValueError(f"sequence length {len(ids) + 1} exceeds MAX_TOKENS ({MAX_TOKENS}) for {req.get('request_id')}/{q['key']}")
    ids.append(EOS_ID)
    L = len(ids)
    assert L <= MAX_TOKENS and all(0 <= a < b < L for a, b in spans), (L, spans)
    return ids, spans


class CrossSystemOne(nn.Module):
    """30.3M Granite-30M cross-encoder + lightweight permutation-equivariant option/noul/score/escalation heads."""

    def __init__(self, encoder: E.Encoder, dim: int = 384, hidden: int = 128, dropout: float = 0.15):
        super().__init__()
        self.encoder = encoder
        self.drop = nn.Dropout(dropout)
        # Option scoring head: [h_opt, h_cls, h_opt * h_cls] -> 1 logit (works for Choice & Score)
        self.opt_norm = nn.LayerNorm(dim)
        self.cls_norm = nn.LayerNorm(dim)
        self.opt_fc1 = nn.Linear(3 * dim, hidden)
        self.opt_fc2 = nn.Linear(hidden, 1)
        # Noul head: h_cls -> 1 logit ("yes" vs 0 for "no")
        self.noul_fc1 = nn.Linear(dim, hidden)
        self.noul_fc2 = nn.Linear(hidden, 1)
        # Escalation head: [norm_entropy, max_p, margin, stop_grad(h_cls)] -> 1 logit
        self.esc_fc1 = nn.Linear(3 + dim, 64)
        self.esc_fc2 = nn.Linear(64, 1)

    def forward_with_state(self, ids: mx.array, attn_mask: mx.array,
                           opt_pool: mx.array, prim: mx.array) -> tuple[mx.array, mx.array]:
        """ids, attn_mask: [B, T]; opt_pool: [B, K, T] (rows sum to 1 for valid options, 0 for padded); prim: [B]."""
        h = self.encoder(ids, attn_mask).astype(mx.float32)               # [B, T, D]
        h_cls = self.cls_norm(h[:, 0, :])                                 # [B, D]
        # Pool option spans via batched matmul: [B, K, T] @ [B, T, D] -> [B, K, D]
        h_opt = self.opt_norm(mx.matmul(opt_pool, h))                     # [B, K, D]
        cls_exp = mx.broadcast_to(h_cls[:, None, :], h_opt.shape)
        opt_in = mx.concatenate([h_opt, cls_exp, h_opt * cls_exp], axis=-1)
        opt_logits = self.opt_fc2(self.drop(nn.gelu(self.opt_fc1(opt_in)))).squeeze(-1)  # [B, K]

        yes = self.noul_fc2(self.drop(nn.gelu(self.noul_fc1(h_cls))))     # [B, 1]
        k = opt_logits.shape[1]
        noul_logits = mx.concatenate([yes, mx.zeros((yes.shape[0], k - 1), dtype=yes.dtype)], axis=1)
        logits = mx.where((prim == 0)[:, None], noul_logits, opt_logits)
        return logits, h_cls

    def escalate_logit(self, logits: mx.array, option_mask: mx.array, h_cls: mx.array) -> mx.array:
        masked = mx.where(option_mask > 0, logits, -1e9)
        p = mx.stop_gradient(mx.softmax(masked, axis=-1))
        n_opts = mx.maximum(option_mask.sum(-1, keepdims=True), 2.0)
        ent = -(p * mx.log(mx.maximum(p, 1e-6))).sum(-1, keepdims=True) / mx.log(n_opts)
        sp = mx.sort(p, axis=-1)
        max_p = sp[:, -1:]
        margin = max_p - sp[:, -2:-1]
        feat = mx.concatenate([ent, max_p, margin, mx.stop_gradient(h_cls)], axis=-1)
        return self.esc_fc2(self.drop(nn.gelu(self.esc_fc1(feat)))).squeeze(-1)

    def __call__(self, ids: mx.array, attn_mask: mx.array, opt_pool: mx.array, prim: mx.array) -> mx.array:
        logits, _ = self.forward_with_state(ids, attn_mask, opt_pool, prim)
        return logits


def load_examples(req_paths: list[pathlib.Path], tgt_paths: list[pathlib.Path] | None,
                  tok, add_cues: bool = True) -> list[dict]:
    tmap = {}
    if tgt_paths:
        for tp in tgt_paths:
            for line in tp.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                for t in row["targets"]:
                    if t["eligible"] and t["distribution_bp"]:
                        tmap[(row["request_id"], t["key"])] = t
    out = []
    for rp in req_paths:
        for line in rp.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            for q in r["questions"]:
                t = tmap.get((r["request_id"], q["key"])) if tgt_paths else None
                if tgt_paths and t is None:
                    continue
                opts = options_of(q)
                ids, spans = build_prompt_and_spans(tok, r, q, add_cues=add_cues)
                target = np.zeros(MAX_OPTIONS, np.float32)
                split = 0.0
                if t is not None:
                    assert t["options"] == [o for o, _ in opts], (r["request_id"], q["key"])
                    target[: len(opts)] = np.array(t["distribution_bp"], np.float32) / 10000.0
                    split = float(D.is_split_vote(t))
                out.append({
                    "request_id": r["request_id"], "key": q["key"],
                    "primitive": D.PRIMITIVES[q["primitive"]],
                    "option_ids": [o for o, _ in opts],
                    "ids": ids, "spans": spans, "target": target, "split": split,
                })
    return out


def collate(rows: list[dict]) -> dict[str, mx.array]:
    B = len(rows)
    T = max(len(r["ids"]) for r in rows)
    if T > MAX_TOKENS:
        raise ValueError(f"batch sequence length {T} exceeds MAX_TOKENS ({MAX_TOKENS})")
    ids = np.full((B, T), PAD_ID, np.int32)
    mask = np.zeros((B, T), np.int32)
    pool = np.zeros((B, MAX_OPTIONS, T), np.float32)
    omask = np.zeros((B, MAX_OPTIONS), np.float32)
    prim = np.zeros(B, np.int32)
    target = np.zeros((B, MAX_OPTIONS), np.float32)
    split = np.zeros(B, np.float32)
    for i, r in enumerate(rows):
        n = len(r["ids"])
        ids[i, :n] = r["ids"]
        mask[i, :n] = 1
        prim[i] = r["primitive"]
        target[i] = r["target"]
        split[i] = r["split"]
        for k, (a, b) in enumerate(r["spans"]):
            omask[i, k] = 1.0
            if b > a:
                pool[i, k, a:b] = 1.0 / (b - a)
    return {
        "ids": mx.array(ids), "mask": mx.array(mask), "pool": mx.array(pool),
        "omask": mx.array(omask), "prim": mx.array(prim),
        "target": mx.array(target), "split": mx.array(split),
    }


def evaluate(model: CrossSystemOne, rows: list[dict], batch: int = 32) -> dict:
    model.eval()
    n = len(rows)
    nll, agree, mae = np.zeros(n), np.zeros(n), np.zeros(n)
    prims = np.array([r["primitive"] for r in rows])
    for i in range(0, n, batch):
        sub = rows[i: i + batch]
        b = collate(sub)
        logits = model(b["ids"], b["mask"], b["pool"], b["prim"])
        masked = mx.where(b["omask"] > 0, logits, -1e9)
        lp = masked - mx.logsumexp(masked, axis=-1, keepdims=True)
        mx.eval(lp)
        lp_np = np.array(lp)
        tgt_np = np.array(b["target"])
        for j, r in enumerate(sub):
            k = len(r["option_ids"])
            nll[i + j] = -(tgt_np[j, :k] * lp_np[j, :k]).sum()
            agree[i + j] = float(lp_np[j, :k].argmax() == tgt_np[j, :k].argmax())
            if r["primitive"] == 2:
                p = np.exp(lp_np[j, :k])
                p /= p.sum()
                cdf = np.cumsum(p)
                med = int(np.searchsorted(cdf, 0.5 - 1e-9))
                best = int(tgt_np[j, :k].argmax())
                mae[i + j] = abs(med - best)
    model.train()
    out = {}
    for name, pid in D.PRIMITIVES.items():
        m = prims == pid
        out[f"{name}_nll"] = float(nll[m].mean()) if m.any() else 0.0
        out[f"{name}_agree"] = float(agree[m].mean()) if m.any() else 0.0
    if (prims == 2).any():
        out["score_mae"] = float(mae[prims == 2].mean())
    by_key: dict[str, list[int]] = collections.defaultdict(list)
    for idx, r in enumerate(rows):
        by_key[r["key"]].append(idx)
    out["by_key"] = {
        k: {
            "n": len(idxs),
            "agree": float(agree[idxs].mean()),
            "nll": float(nll[idxs].mean()),
            **({"mae": float(mae[idxs].mean())} if rows[idxs[0]]["primitive"] == 2 else {}),
        }
        for k, idxs in sorted(by_key.items())
    }
    out["nll"] = float(nll.mean())
    out["select"] = float(np.mean([out[f"{nm}_nll"] for nm in D.PRIMITIVES]))
    return out


def predict(model: CrossSystemOne, rows: list[dict], name: str, out_path: pathlib.Path, batch: int = 32) -> None:
    model.eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        f.write(json.dumps({"header": {"teacher": name, "use": "System One cross-encoder candidate"}}) + "\n")
        for i in range(0, len(rows), batch):
            sub = rows[i: i + batch]
            b = collate(sub)
            logits, h_cls = model.forward_with_state(b["ids"], b["mask"], b["pool"], b["prim"])
            masked = mx.where(b["omask"] > 0, logits, -1e9)
            lp = masked - mx.logsumexp(masked, axis=-1, keepdims=True)
            esc_p = mx.sigmoid(model.escalate_logit(logits, b["omask"], h_cls))
            mx.eval(lp, esc_p)
            p_np = np.exp(np.array(lp))
            esc_np = np.array(esc_p)
            for j, r in enumerate(sub):
                opts = r["option_ids"]
                raw = p_np[j, : len(opts)] * 10000
                bp = np.floor(raw).astype(int)
                for idx in np.argsort(-(raw - bp))[: 10000 - bp.sum()]:
                    bp[idx] += 1
                f.write(json.dumps({
                    "request_id": r["request_id"], "key": r["key"], "teacher": name,
                    "samples": [], "distribution_bp": dict(zip(opts, map(int, bp))),
                    "escalate_p": round(float(esc_np[j]), 5), "valid": True, "usage": {},
                }) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--train-requests", type=pathlib.Path, nargs="+")
    ap.add_argument("--train-targets", type=pathlib.Path, nargs="+")
    ap.add_argument("--held-requests", type=pathlib.Path, nargs="+")
    ap.add_argument("--held-targets", type=pathlib.Path, nargs="+")
    ap.add_argument("--eval-roles", type=pathlib.Path, nargs="*", default=[])
    ap.add_argument("--unfreeze-layers", type=int, default=6, help="number of top encoder layers to unfreeze (0=frozen, 6=all)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--head-lr-mult", type=float, default=10.0)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--score-weight", type=float, default=1.5)
    ap.add_argument("--esc-weight", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-cues", action="store_true")
    args = ap.parse_args()

    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    tok = E.tokenizer()
    add_cues = not args.no_cues

    tr_reqs = args.train_requests or [E2B / "stage2-train.requests.jsonl"]
    tr_tgts = args.train_targets or [E2B / "stage2-train.targets.jsonl"]
    he_reqs = args.held_requests or [E2B / "stage2-heldout.requests.jsonl"]
    he_tgts = args.held_targets or [E2B / "stage2-heldout.targets.jsonl"]

    train_rows = load_examples(tr_reqs, tr_tgts, tok, add_cues=add_cues)
    held_rows = load_examples(he_reqs, he_tgts, tok, add_cues=add_cues)
    dev_rows = load_examples([E2B / "character.requests.jsonl"], None, tok, add_cues=add_cues)
    extra_roles = [(p.stem.replace(".requests", ""), load_examples([p], None, tok, add_cues=add_cues)) for p in args.eval_roles]

    enc = E.load(mx.float32)
    model = CrossSystemOne(enc, dim=384, hidden=128, dropout=args.dropout)

    # Optionally freeze embedding table + bottom layers so training stays fast and regularised.
    model.encoder.word.freeze()
    model.encoder.position.freeze()
    model.encoder.token_type.freeze()
    model.encoder.emb_norm.freeze()
    for idx in range(max(0, 6 - args.unfreeze_layers)):
        model.encoder.layers[idx].freeze()

    total_params = sum(v.size for _, v in nn.utils.tree_flatten(model.parameters()))
    train_params = sum(v.size for _, v in nn.utils.tree_flatten(model.trainable_parameters()))

    n_pos = sum(r["split"] for r in train_rows)
    n_neg = max(len(train_rows) - n_pos, 1.0)
    esc_pos_w = float(np.clip(n_neg / max(n_pos, 1.0), 1.0, 5.0))

    def loss_fn(m: CrossSystemOne, b: dict[str, mx.array]) -> mx.array:
        logits, h_cls = m.forward_with_state(b["ids"], b["mask"], b["pool"], b["prim"])
        masked = mx.where(b["omask"] > 0, logits, -1e9)
        lp = masked - mx.logsumexp(masked, axis=-1, keepdims=True)
        w_prim = mx.where(b["prim"] == 2, args.score_weight, 1.0)
        dec_loss = (-(b["target"] * lp).sum(axis=-1) * w_prim).mean()
        if args.esc_weight > 0 and n_pos >= 10:
            esc_logit = m.escalate_logit(logits, b["omask"], h_cls)
            bce = nn.losses.binary_cross_entropy(esc_logit, b["split"], with_logits=True, reduction="none")
            ew = mx.where(b["split"] > 0.5, esc_pos_w, 1.0)
            return dec_loss + args.esc_weight * (bce * ew).mean()
        return dec_loss

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    opt_enc = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)
    opt_head = optim.AdamW(learning_rate=args.lr * args.head_lr_mult, weight_decay=args.weight_decay)

    args.out.mkdir(parents=True, exist_ok=True)
    best, best_epoch, log = float("inf"), -1, []
    started = time.time()
    steps_per_epoch = math.ceil(len(train_rows) / args.batch)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, int(0.1 * total_steps))
    step = 0

    for epoch in range(args.epochs):
        order = rng.permutation(len(train_rows))
        for i in range(0, len(order), args.batch):
            step += 1
            if step <= warmup_steps:
                lr = args.lr * (step / warmup_steps)
            else:
                prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
                lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            opt_enc.learning_rate = lr
            opt_head.learning_rate = lr * args.head_lr_mult
            batch_rows = [train_rows[j] for j in order[i: i + args.batch]]
            b = collate(batch_rows)
            loss, grads = loss_and_grad(model, b)
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            flat = nn.utils.tree_flatten(grads)
            enc_flat = [(k, v) for k, v in flat if k.startswith("encoder.")]
            head_flat = [(k, v) for k, v in flat if not k.startswith("encoder.")]
            if enc_flat:
                opt_enc.update(model, nn.utils.tree_unflatten(enc_flat))
            if head_flat:
                opt_head.update(model, nn.utils.tree_unflatten(head_flat))
            mx.eval(model.parameters(), opt_enc.state, opt_head.state)
        h = evaluate(model, held_rows)
        log.append({"epoch": epoch, "heldout": h})
        print(f"epoch {epoch:2d} | held select {h['select']:.3f} | choice {h['choice_agree']:.3f} ({h['choice_nll']:.3f}) "
              f"noul {h['noul_agree']:.3f} ({h['noul_nll']:.3f}) score {h['score_agree']:.3f} ({h['score_nll']:.3f}) mae {h.get('score_mae', 0):.3f}",
              flush=True)
        if h["select"] < best:
            best, best_epoch = h["select"], epoch
            model.save_weights(str(args.out / "best.safetensors"))

    model.load_weights(str(args.out / "best.safetensors"))
    fp32_h = evaluate(model, held_rows)
    name = f"system-one:cross-g30m-L{args.unfreeze_layers}"
    predict(model, dev_rows, name, args.out / "dev-predictions.jsonl")
    predict(model, held_rows, name, args.out / "heldout-predictions.jsonl")
    for rname, rrows in extra_roles:
        predict(model, rrows, name, args.out / f"eval-{rname}-predictions.jsonl")

    # Measure quantized int4/int8 (bits=48) accuracy on held-out right away (plan §3, fp16 scales matching pack v1)
    model.encoder.set_dtype(mx.float16)
    E.quantize(model.encoder, 48)
    mx.eval(model.parameters())
    q48_h = evaluate(model, held_rows)
    predict(model, dev_rows, name + ":int48", args.out / "dev-predictions-int48.jsonl")
    predict(model, held_rows, name + ":int48", args.out / "heldout-predictions-int48.jsonl")
    for rname, rrows in extra_roles:
        predict(model, rrows, name + ":int48", args.out / f"eval-{rname}-predictions-int48.jsonl")

    summary = {
        "model": "cross-g30m", "unfreeze_layers": args.unfreeze_layers,
        "total_params": total_params, "trainable_params": train_params,
        "best_epoch": best_epoch, "heldout_select": best, "heldout": fp32_h, "heldout_int48": q48_h,
        "train_rows": len(train_rows), "heldout_rows": len(held_rows), "dev_rows": len(dev_rows),
        "seconds": round(time.time() - started, 1), "args": {k: str(v) for k, v in vars(args).items()}, "log": log,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"DONE {name} ({total_params:,} total, {train_params:,} trained, {summary['seconds']} s):")
    print(f"  FP32  held select {fp32_h['select']:.3f} | choice {fp32_h['choice_agree']:.3f} noul {fp32_h['noul_agree']:.3f} score {fp32_h['score_agree']:.3f} mae {fp32_h.get('score_mae', 0):.3f}")
    print(f"  INT48 held select {q48_h['select']:.3f} | choice {q48_h['choice_agree']:.3f} noul {q48_h['noul_agree']:.3f} score {q48_h['score_agree']:.3f} mae {q48_h.get('score_mae', 0):.3f}")
    for k, m in q48_h["by_key"].items():
        extra = f" mae {m['mae']:.3f}" if "mae" in m else ""
        print(f"    {k:20s} n={m['n']:3d} agree {m['agree']:.3f} nll {m['nll']:.3f}{extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
