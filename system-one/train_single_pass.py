"""N1 Single-Pass BERT Decision Encoder in MLX (XtremeDistil-L6-H256 / L6-H384 / BERT miniatures).

Encodes one sequence per question:
  `[CLS] Question + Options [SEP] Checks + Focus + Situation Slots [SEP]` (<= max_tokens, default 512)
with segment A (`token_type_id=0`) for Question+Options and segment B (`token_type_id=1`) for Situation.

Key properties:
  - 1 forward pass per question (1-5 question whole decision = ONE static `batch=5` ANE dispatch instead of multi-pass pairwise tiling).
  - Supports up to 512-token context (`T=320/448/512`) with option-aware `Focus:` and numeric `Checks:` prepended ahead of slots.
  - Listwise cross-option attention: every option attends directly to all sibling options and the entire situation.
  - Unified option-span pooling head across ALL primitives (Noul uses explicit `yes`/`no` spans, Choice and Score pool
    their option spans) -> zero primitive branching inside the Core ML graph. Note: the pooling head is permutation-equivariant
    given fixed encoder states, while the full BERT encoder is prompt-order-sensitive because option order appears in segment A.
  - Zero `character` dev reads by default (`--predict-dev` opt-in only) and reports 5-fold CV per-primitive
    temperature-calibrated validation `select` NLL alongside raw NLL.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import pathlib
import random
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
E2B = ROOT / "datasets" / "e2b-s1"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "evaluation" / "decision_eval"))
import bert_nli_mlx as B  # noqa: E402
import data as D  # noqa: E402
import train_nli as TN  # noqa: E402
from render import options_of  # noqa: E402
from train_cross import format_numeric_cues  # noqa: E402

MAX_OPTIONS = 12


def extract_focus_lines_with_options(
    slots: dict[str, str],
    q: dict,
    max_lines: int = 2,
    include_options: bool = True,
) -> list[str]:
    """Domain-general lexical line retrieval using question text, key, and (optionally) option ids/texts.

    Matches `train_nli.extract_focus_lines` scoring while fixing the 0% focus-hit blind spot on
    generic-question keys like `commit_flag` whose discriminating terms live in option IDs/texts.
    """
    if max_lines <= 0:
        return []
    q_toks = TN._tok_set(q.get("text") or "") | TN._tok_set(q["key"].replace(".", " ").replace("_", " "))
    if include_options and q.get("primitive") != "noul":
        for oid, otext in options_of(q):
            q_toks |= TN._tok_set(oid.replace("_", " ").replace(".", " "))
            q_toks |= TN._tok_set(otext)
    if not q_toks:
        return []
    scored: list[tuple[float, str]] = []
    for sname in ("journey", "facts", "observation", "persona", "memory"):
        txt = slots.get(sname)
        if not txt:
            continue
        for raw in txt.splitlines():
            ln = raw.strip()
            if len(ln) < 8 or ln.endswith(":"):
                continue
            lt = TN._tok_set(ln)
            if not lt:
                continue
            ov = len(q_toks & lt)
            if ov >= 2:
                score = ov / math.sqrt(len(lt) + 2.0)
                scored.append((score, ln))
    scored.sort(key=lambda x: -x[0])
    out: list[str] = []
    seen: set[str] = set()
    for _, ln in scored:
        if ln not in seen:
            seen.add(ln)
            out.append(ln)
            if len(out) >= max_lines:
                break
    return out


def build_single_pass_prompt(
    tok,
    req: dict,
    q: dict,
    cls_id: int,
    sep_id: int,
    max_tokens: int = 512,
    add_cues: bool = True,
    option_focus: bool = True,
    slot_order: tuple[str, ...] = ("context", "observation", "journey", "facts", "persona", "memory", "world"),
) -> tuple[list[int], list[int], list[tuple[int, int]]]:
    """Tokenize `[CLS] Q + Options [SEP] Situation [SEP]` <= max_tokens with per-option token spans.

    Returns `(input_ids, token_type_ids, spans)` where `spans[k] = (start, end)` covers option `k`
    (with `0 < start < end < sep1_idx < len(input_ids)` for every option, including Noul `yes`/`no`).
    """
    qtext = q.get("text") or q["key"].replace("_", " ")
    opts = options_of(q)
    if not opts or len(opts) > MAX_OPTIONS:
        raise ValueError(f"Unsupported option count {len(opts)} for {req.get('request_id')}/{q['key']}")

    def enc_plain(text: str) -> list[int]:
        return TN._strip_special(tok.encode(text).ids, cls_id, sep_id)

    ids: list[int] = [cls_id]
    # Reserve at least half of max_tokens (min 96, capped at 256) for Situation + 2 SEPs
    min_sit = min(256, max(96, max_tokens // 2))
    prefix_cap = max(48, max_tokens - min_sit - 2)
    q_cap = min(80, max(24, prefix_cap // 3))
    q_ids = enc_plain(f"Question: {qtext} Options:")[:q_cap]
    ids.extend(q_ids)

    opt_budget = max(len(opts) * 2, prefix_cap - (len(ids) - 1))
    per_opt = max(2, opt_budget // len(opts))
    spans: list[tuple[int, int]] = []
    for oid, otext in opts:
        label = oid.replace("_", " ")
        # Keep option text concise when identical to oid (e.g. yes/Yes)
        if otext.strip().lower() == label.strip().lower():
            opt_toks = enc_plain(f"- {otext}")[:per_opt]
        else:
            opt_toks = enc_plain(f"- {label}: {otext}")[:per_opt]
        if not opt_toks:
            opt_toks = enc_plain(oid)[:per_opt] or [cls_id]
        start = len(ids)
        ids.extend(opt_toks)
        end = len(ids)
        spans.append((start, end))

    ids.append(sep_id)
    seg_a_len = len(ids)

    # Segment B: Checks + Focus + canonical slots
    slots = D.canonical_slots(req, multi_role=True)
    parts: list[str] = []
    if add_cues:
        cues = format_numeric_cues(req.get("observation") or {})
        if cues:
            parts.append("Checks: " + "; ".join(cues))
    flines = extract_focus_lines_with_options(slots, q, max_lines=2, include_options=option_focus)
    if flines:
        parts.append("Focus:\n" + "\n".join(flines))
    for sname in slot_order:
        if sname in slots:
            parts.append(f"{sname.capitalize()}: {slots[sname]}")
    sit_ids = enc_plain("\n".join(parts))

    sit_budget = max(0, max_tokens - seg_a_len - 1)
    if sit_budget > 0:
        ids.extend(sit_ids[:sit_budget])
    ids.append(sep_id)

    tt = [0] * seg_a_len + [1] * (len(ids) - seg_a_len)
    L = len(ids)
    assert L <= max_tokens, (L, max_tokens)
    assert len(tt) == L and all(0 < a < b < seg_a_len for a, b in spans), (L, seg_a_len, spans)
    return ids, tt, spans


class SinglePassSystemOne(nn.Module):
    """Unified single-pass BERT decision encoder with permutation-equivariant option-span pooling.

    All primitives (Noul, Choice, Score) pass through the same option-span scorer, so the Core ML
    graph has zero primitive branching and scores a 4-question bundle in a single `batch=4` pass.
    """

    def __init__(self, nli: B.BertNLI, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.nli = nli
        d = nli.d
        self.d = d
        self.hidden = hidden
        self.drop = nn.Dropout(dropout)
        self.opt_norm = nn.LayerNorm(d)
        self.cls_norm = nn.LayerNorm(d)
        self.opt_fc1 = nn.Linear(3 * d, hidden)
        self.opt_fc2 = nn.Linear(hidden, 1)
        self.log_temp = mx.zeros((1,))
        self.esc_fc1 = nn.Linear(3 + d, 64)
        self.esc_fc2 = nn.Linear(64, 1)

    def forward_with_state(
        self,
        ids: mx.array,
        tt: mx.array,
        attn_mask: mx.array,
        opt_pool: mx.array,
    ) -> tuple[mx.array, mx.array]:
        """ids, tt, attn_mask: [B, T]; opt_pool: [B, K, T] (valid rows sum to 1, padded rows 0)."""
        h = self.nli.encode(ids, tt, attn_mask)
        pooled = mx.tanh(self.nli.pooler(h[:, 0, :])).astype(mx.float32)  # [B, D]
        h_f32 = h.astype(mx.float32)
        h_cls = self.cls_norm(pooled)                                     # [B, D]
        h_opt = self.opt_norm(mx.matmul(opt_pool, h_f32))                 # [B, K, D]
        cls_exp = mx.broadcast_to(h_cls[:, None, :], h_opt.shape)
        opt_in = mx.concatenate([h_opt, cls_exp, h_opt * cls_exp], axis=-1)
        temp = mx.exp(mx.clip(self.log_temp, -2.0, 2.0))
        logits = self.opt_fc2(self.drop(nn.gelu(self.opt_fc1(opt_in)))).squeeze(-1) * temp  # [B, K]
        return logits, pooled

    def escalate_logit(self, logits: mx.array, option_mask: mx.array, pooled: mx.array) -> mx.array:
        masked = mx.where(option_mask > 0, logits, -1e9)
        p = mx.stop_gradient(mx.softmax(masked, axis=-1))
        n_opts = mx.maximum(option_mask.sum(-1, keepdims=True), 2.0)
        ent = -(p * mx.log(mx.maximum(p, 1e-6))).sum(-1, keepdims=True) / mx.log(n_opts)
        sp = mx.sort(p, axis=-1)
        max_p = sp[:, -1:]
        margin = max_p - sp[:, -2:-1]
        feat = mx.concatenate([ent, max_p, margin, mx.stop_gradient(pooled)], axis=-1)
        return self.esc_fc2(self.drop(nn.gelu(self.esc_fc1(feat)))).squeeze(-1)


def load_examples(
    req_paths: list[pathlib.Path],
    tgt_paths: list[pathlib.Path] | None,
    tok,
    max_tokens: int = 512,
    add_cues: bool = True,
    option_focus: bool = True,
) -> list[dict]:
    cls_id = tok.token_to_id("[CLS]")
    sep_id = tok.token_to_id("[SEP]")
    pad_id = tok.token_to_id("[PAD]")
    assert cls_id is not None and sep_id is not None and pad_id is not None

    tmap: dict[tuple[str, str], dict] = {}
    if tgt_paths:
        for tp in tgt_paths:
            for line in tp.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                for t in row["targets"]:
                    if t["eligible"] and t["distribution_bp"]:
                        tmap[(row["request_id"], t["key"])] = t

    out: list[dict] = []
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
                ids, tt, spans = build_single_pass_prompt(
                    tok, r, q, cls_id, sep_id,
                    max_tokens=max_tokens, add_cues=add_cues, option_focus=option_focus,
                )
                target = np.zeros(MAX_OPTIONS, np.float32)
                split = 0.0
                if t is not None:
                    assert t["options"] == [o for o, _ in opts], (r["request_id"], q["key"])
                    target[: len(opts)] = np.array(t["distribution_bp"], np.float32) / 10000.0
                    split = float(D.is_split_vote(t))
                out.append({
                    "request_id": r["request_id"],
                    "key": q["key"],
                    "primitive": D.PRIMITIVES[q["primitive"]],
                    "role": r.get("role") or ("character" if "game-of-mods" in str(r.get("consumer", {}).get("app", "")) else rp.stem.split("-")[0]),
                    "option_ids": [o for o, _ in opts],
                    "ids": ids,
                    "tt": tt,
                    "spans": spans,
                    "target": target,
                    "split": split,
                    "pad_id": pad_id,
                })
    return out


def permute_row_options(r: dict, perm: list[int]) -> tuple[list[int], list[tuple[int, int]], np.ndarray]:
    """Permute Choice/Noul option token slices in segment A and align spans & targets identically.

    Preserves exact sequence length `L`, `token_type_ids`, prefix, `[SEP]`, and segment B.
    """
    spans = r["spans"]
    opt_start = spans[0][0]
    opt_end = spans[-1][1]
    slices = [r["ids"][a:b] for a, b in spans]
    new_ids = list(r["ids"][:opt_start])
    new_spans: list[tuple[int, int]] = []
    for orig_k in perm:
        s0 = len(new_ids)
        new_ids.extend(slices[orig_k])
        new_spans.append((s0, len(new_ids)))
    new_ids.extend(r["ids"][opt_end:])
    new_tgt = np.zeros(MAX_OPTIONS, np.float32)
    for new_k, orig_k in enumerate(perm):
        new_tgt[new_k] = r["target"][orig_k]
    return new_ids, new_spans, new_tgt


def collate(
    rows: list[dict],
    fixed_len: int | None = None,
    shuffle_rng: np.random.Generator | None = None,
) -> dict[str, mx.array]:
    B_sz = len(rows)
    pad_id = rows[0]["pad_id"]
    T = fixed_len if fixed_len is not None else max(len(r["ids"]) for r in rows)
    ids = np.full((B_sz, T), pad_id, np.int32)
    tt = np.zeros((B_sz, T), np.int32)
    mask = np.zeros((B_sz, T), np.float32)
    opt_pool = np.zeros((B_sz, MAX_OPTIONS, T), np.float32)
    omask = np.zeros((B_sz, MAX_OPTIONS), np.float32)
    target = np.zeros((B_sz, MAX_OPTIONS), np.float32)
    prim = np.zeros(B_sz, np.int32)
    split = np.zeros(B_sz, np.float32)

    for i, r in enumerate(rows):
        r_ids = r["ids"]
        r_spans = r["spans"]
        r_tgt = r["target"]
        if shuffle_rng is not None and r["primitive"] in (0, 1) and len(r_spans) > 1:
            perm = [int(x) for x in shuffle_rng.permutation(len(r_spans))]
            r_ids, r_spans, r_tgt = permute_row_options(r, perm)
        L = len(r_ids)
        ids[i, :L] = r_ids
        tt[i, :L] = r["tt"]
        mask[i, :L] = 1.0
        for k, (a, b) in enumerate(r_spans):
            opt_pool[i, k, a:b] = 1.0 / max(1, b - a)
            omask[i, k] = 1.0
        target[i] = r_tgt
        prim[i] = r["primitive"]
        split[i] = r["split"]

    return {
        "ids": mx.array(ids),
        "tt": mx.array(tt),
        "mask": mx.array(mask),
        "opt_pool": mx.array(opt_pool),
        "omask": mx.array(omask),
        "target": mx.array(target),
        "prim": mx.array(prim),
        "split": mx.array(split),
    }


def collect_logits(model: SinglePassSystemOne, rows: list[dict], batch: int = 32) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    n = len(rows)
    logits_all = np.full((n, MAX_OPTIONS), -1e9, dtype=np.float64)
    tgts_all = np.zeros((n, MAX_OPTIONS), dtype=np.float64)
    for i in range(0, n, batch):
        sub = rows[i: i + batch]
        b = collate(sub)
        logits, _ = model.forward_with_state(b["ids"], b["tt"], b["mask"], b["opt_pool"])
        mx.eval(logits)
        l_np = np.array(logits, dtype=np.float64)
        m_np = np.array(b["omask"], dtype=np.float64)
        t_np = np.array(b["target"], dtype=np.float64)
        logits_all[i: i + len(sub)] = np.where(m_np > 0, l_np, -1e9)
        tgts_all[i: i + len(sub)] = t_np
    model.train()
    return logits_all, tgts_all


def score_from_logits(logits: np.ndarray, tgts: np.ndarray, rows: list[dict]) -> dict[str, Any]:
    n = len(rows)
    prims = np.array([r["primitive"] for r in rows])
    nll = np.zeros(n)
    agree = np.zeros(n)
    mae_med = np.zeros(n)
    mae_arg = np.zeros(n)
    for i, r in enumerate(rows):
        k = len(r["option_ids"])
        z = logits[i, :k]
        z = z - z.max()
        lp = z - np.log(np.exp(z).sum())
        p = np.exp(lp)
        nll[i] = -(tgts[i, :k] * lp).sum()
        pred_top = int(lp.argmax())
        tgt_top = int(tgts[i, :k].argmax())
        agree[i] = float(pred_top == tgt_top)
        if r["primitive"] == 2:
            med = int(np.searchsorted(np.cumsum(p), 0.5 - 1e-9))
            mae_med[i] = abs(med - tgt_top)
            mae_arg[i] = abs(pred_top - tgt_top)

    out: dict[str, Any] = {}
    for name, pid in D.PRIMITIVES.items():
        m = prims == pid
        out[f"{name}_nll"] = float(nll[m].mean()) if m.any() else 0.0
        out[f"{name}_agree"] = float(agree[m].mean()) if m.any() else 0.0
    if (prims == 2).any():
        out["score_mae"] = float(mae_med[prims == 2].mean())
        out["score_mae_argmax"] = float(mae_arg[prims == 2].mean())
    by_key: dict[str, list[int]] = collections.defaultdict(list)
    for idx, r in enumerate(rows):
        by_key[r["key"]].append(idx)
    out["by_key"] = {
        k: {
            "n": len(idxs),
            "agree": float(agree[idxs].mean()),
            "nll": float(nll[idxs].mean()),
            **({"mae": float(mae_med[idxs].mean())} if rows[idxs[0]]["primitive"] == 2 else {}),
        }
        for k, idxs in sorted(by_key.items())
    }
    by_role: dict[str, list[int]] = collections.defaultdict(list)
    for idx, r in enumerate(rows):
        by_role[r.get("role", "unknown")].append(idx)
    out["by_role"] = {
        rl: {"n": len(idxs), "agree": float(agree[idxs].mean()), "nll": float(nll[idxs].mean())}
        for rl, idxs in sorted(by_role.items())
    }
    out["macro_acc"] = float(np.mean([v["agree"] for v in out["by_role"].values()])) if out["by_role"] else 0.0
    out["nll"] = float(nll.mean())
    out["select"] = float(np.mean([out[f"{nm}_nll"] for nm in D.PRIMITIVES]))
    # Also compute character-only subset breakdown for clean in-distribution tracking
    char_idx = np.array([i for i, r in enumerate(rows) if r.get("role") == "character"], dtype=np.int64)
    if len(char_idx) > 0:
        c_out: dict[str, Any] = {"n": int(len(char_idx))}
        c_nlls = []
        for nm, pid in D.PRIMITIVES.items():
            m = char_idx[prims[char_idx] == pid]
            if len(m) > 0:
                c_out[f"{nm}_nll"] = float(nll[m].mean())
                c_out[f"{nm}_agree"] = float(agree[m].mean())
                c_nlls.append(float(nll[m].mean()))
        sm = char_idx[prims[char_idx] == 2]
        if len(sm) > 0:
            c_out["score_mae"] = float(mae_med[sm].mean())
            c_out["score_mae_argmax"] = float(mae_arg[sm].mean())
        c_out["nll"] = float(nll[char_idx].mean())
        c_out["agree"] = float(agree[char_idx].mean())
        c_out["select"] = float(np.mean(c_nlls)) if c_nlls else 0.0
        out["character_only"] = c_out
    return out


def fit_cv_temps(logits: np.ndarray, tgts: np.ndarray, rows: list[dict], folds: int = 5) -> dict[str, Any]:
    """5-fold situation-grouped CV per-primitive temperature scaling (§8.2 selection metric)."""
    rids = sorted({r["request_id"] for r in rows})
    rng = random.Random(42)
    rng.shuffle(rids)
    rid_to_fold = {rid: idx % folds for idx, rid in enumerate(rids)}
    fold_ids = np.array([rid_to_fold[r["request_id"]] for r in rows])
    prims = np.array([r["primitive"] for r in rows])
    grid = np.exp(np.linspace(math.log(0.4), math.log(3.0), 81))
    cal_logits = np.copy(logits)
    learned: dict[str, list[float]] = {nm: [] for nm in D.PRIMITIVES}

    for f in range(folds):
        tr = fold_ids != f
        va = fold_ids == f
        for nm, pid in D.PRIMITIVES.items():
            tr_idx = np.where(tr & (prims == pid))[0]
            va_idx = np.where(va & (prims == pid))[0]
            if len(tr_idx) == 0 or len(va_idx) == 0:
                continue
            best_t, best_n = 1.0, float("inf")
            for t in grid:
                tot = 0.0
                for idx in tr_idx:
                    k = len(rows[int(idx)]["option_ids"])
                    z = logits[int(idx), :k] / t
                    z = z - z.max()
                    lp = z - np.log(np.exp(z).sum())
                    tot += -(tgts[int(idx), :k] * lp).sum()
                m_n = tot / len(tr_idx)
                if m_n < best_n:
                    best_n, best_t = m_n, float(t)
            learned[nm].append(best_t)
            for idx in va_idx:
                k = len(rows[int(idx)]["option_ids"])
                cal_logits[int(idx), :k] = logits[int(idx), :k] / best_t

    m_cal = score_from_logits(cal_logits, tgts, rows)
    return {
        "temps": {nm: round(float(np.mean(v)), 3) for nm, v in learned.items() if v},
        "select": round(m_cal["select"], 4),
        "character_select": round(m_cal.get("character_only", {}).get("select", 0.0), 4),
        "choice_nll": round(m_cal["choice_nll"], 4),
        "noul_nll": round(m_cal["noul_nll"], 4),
        "score_nll": round(m_cal["score_nll"], 4),
        "score_mae": round(m_cal.get("score_mae", 0.0), 4),
        "character_choice_nll": round(m_cal.get("character_only", {}).get("choice_nll", 0.0), 4),
        "character_choice_agree": round(m_cal.get("character_only", {}).get("choice_agree", 0.0), 4),
        "character_score_mae": round(m_cal.get("character_only", {}).get("score_mae", 0.0), 4),
    }


def evaluate(model: SinglePassSystemOne, rows: list[dict], batch: int = 32, with_cv_temp: bool = False) -> dict[str, Any]:
    logits, tgts = collect_logits(model, rows, batch=batch)
    m = score_from_logits(logits, tgts, rows)
    if with_cv_temp:
        m["cv_temp_cal"] = fit_cv_temps(logits, tgts, rows)
    return m


def predict(model: SinglePassSystemOne, rows: list[dict], name: str, out_path: pathlib.Path, batch: int = 32) -> None:
    model.eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        f.write(json.dumps({"header": {"teacher": name, "use": "System One single-pass candidate"}}) + "\n")
        for i in range(0, len(rows), batch):
            sub = rows[i: i + batch]
            b = collate(sub)
            logits, pooled = model.forward_with_state(b["ids"], b["tt"], b["mask"], b["opt_pool"])
            masked = mx.where(b["omask"] > 0, logits, -1e9)
            lp = masked - mx.logsumexp(masked, axis=-1, keepdims=True)
            esc_p = mx.sigmoid(model.escalate_logit(logits, b["omask"], pooled))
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
    model.train()


def build_eval_schedule(total_steps: int, eval_checkpoints: int) -> set[int]:
    """Return exact sorted set of `min(total_steps, max(1, eval_checkpoints))` evenly spaced steps ending at `total_steps`."""
    n = min(max(1, int(total_steps)), max(1, int(eval_checkpoints)))
    return {int(round(i * total_steps / n)) for i in range(1, n + 1)}


def load_and_blend_soft_targets(
    train_rows: list[dict],
    soft_path: pathlib.Path,
    alpha: float,
    *,
    require_full_coverage: bool = True,
) -> int:
    """Validate and blend soft teacher probabilities into `train_rows` in place."""
    if not (0.0 <= alpha <= 1.0) or not math.isfinite(alpha):
        raise ValueError(f"soft_blend_alpha must be finite in [0, 1], got {alpha!r}")
    smap: dict[tuple[str, str], tuple[np.ndarray, list[str] | None]] = {}
    for lineno, line in enumerate(soft_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        sr = json.loads(line)
        key = (sr["request_id"], sr["key"])
        if key in smap:
            raise ValueError(f"Duplicate soft target for {key} at {soft_path}:{lineno}")
        sp = np.asarray(sr["probs"], dtype=np.float64)
        if sp.ndim != 1 or sp.size == 0 or not np.all(np.isfinite(sp)) or np.any(sp < 0.0) or float(sp.sum()) <= 0.0:
            raise ValueError(f"Invalid soft probability vector for {key} at {soft_path}:{lineno}")
        sp = (sp / float(sp.sum())).astype(np.float32)
        opt_ids = sr.get("option_ids")
        smap[key] = (sp, list(opt_ids) if opt_ids is not None else None)

    blended_cnt = 0
    missing: list[tuple[str, str]] = []
    for r in train_rows:
        key = (r["request_id"], r["key"])
        entry = smap.get(key)
        if entry is None:
            missing.append(key)
            continue
        sp, opt_ids = entry
        if len(sp) != len(r["option_ids"]):
            raise ValueError(f"Soft target length mismatch for {key}: got {len(sp)}, expected {len(r['option_ids'])}")
        if opt_ids is not None and opt_ids != r["option_ids"]:
            raise ValueError(f"Soft target option_ids order mismatch for {key}: got {opt_ids}, expected {r['option_ids']}")
        k = len(sp)
        r["target"][:k] = (1.0 - alpha) * r["target"][:k] + alpha * sp
        r["target"][:k] /= max(float(r["target"][:k].sum()), 1e-8)
        blended_cnt += 1
    if require_full_coverage and missing:
        raise ValueError(f"Incomplete soft-target coverage: missing {len(missing)}/{len(train_rows)} rows (first={missing[0]})")
    return blended_cnt


def parse_role_mult(items: list[str] | None) -> dict[str, int]:
    """Parse `role=N` pairs for `--role-mult` (N >= 1, no duplicates)."""
    out: dict[str, int] = {}
    for it in items or []:
        role, sep, val = it.partition("=")
        if not sep or not role or not val.isdigit() or int(val) < 1 or role in out:
            raise ValueError(f"--role-mult expects unique role=N pairs with N >= 1, got {it!r}")
        out[role] = int(val)
    return out


def repeat_roles(rows: list[dict], mult: dict[str, int]) -> list[dict]:
    """Repeat each role's rows by a fixed multiplier; every role present must be named."""
    by_r: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_r[r["role"]].append(r)
    if set(by_r) != set(mult):
        raise ValueError(f"--role-mult roles {sorted(mult)} do not match training roles {sorted(by_r)}")
    out: list[dict] = []
    for rl, v in sorted(by_r.items()):
        out.extend(v * mult[rl])
        print(f"  [role-mult] {rl}: {len(v)} x {mult[rl]} = {len(v) * mult[rl]}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="microsoft/xtremedistil-l6-h256-uncased")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--train-requests", type=pathlib.Path, nargs="+", required=True)
    ap.add_argument("--train-targets", type=pathlib.Path, nargs="+", required=True)
    ap.add_argument("--held-requests", type=pathlib.Path, nargs="+", required=True)
    ap.add_argument("--held-targets", type=pathlib.Path, nargs="+", required=True)
    ap.add_argument("--eval-roles", type=pathlib.Path, nargs="*", default=[])
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=0,
                    help="If >0, train for exact optimizer step budget (for step-matched learning curves; overrides --epochs)")
    ap.add_argument("--eval-checkpoints", type=int, default=6,
                    help="Number of validation checkpoints when --max-steps > 0 (default: 6)")
    ap.add_argument("--shuffle-options", action="store_true",
                    help="Randomly permute Choice & Noul option order in segment A each batch (Score kept ordinal)")
    ap.add_argument("--soft-blend-targets", type=pathlib.Path, default=None,
                    help="Optional JSONL of soft ensemble probabilities {request_id, key, probs} blended with training targets")
    ap.add_argument("--soft-blend-alpha", type=float, default=0.5,
                    help="Weight on --soft-blend-targets (0..1; default 0.5)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr-mult", type=float, default=3.0)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--score-weight", type=float, default=1.4)
    ap.add_argument("--noul-weight", type=float, default=1.0)
    ap.add_argument("--emd-weight", type=float, default=0.25)
    ap.add_argument("--cdf-loss", choices=["l1", "l2"], default="l1", help="Ordinal Score CDF loss (l1 = expected MAE)")
    ap.add_argument("--esc-weight", type=float, default=0.2)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--freeze-emb", action="store_true")
    ap.add_argument("--balance-roles", action="store_true")
    ap.add_argument("--role-max-mult", type=int, default=3)
    ap.add_argument("--role-mult", nargs="+", default=None, metavar="ROLE=N",
                    help="Fixed per-role repeat counts (keeps the role mix constant when one role is subsampled; "
                         "replaces --balance-roles)")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--quant-bits", type=int, choices=[0, 8, 48], default=8)
    ap.add_argument("--no-cues", dest="add_cues", action="store_false", default=True)
    ap.add_argument("--no-option-focus", dest="option_focus", action="store_false", default=True)
    ap.add_argument("--select-by", choices=["cv_temp_select", "cv_char_select", "raw_select"], default="cv_char_select",
                    help="Epoch selection criterion (default: character-only 5-fold CV temp-calibrated select NLL)")
    ap.add_argument("--predict-dev", action="store_true", default=False,
                    help="Opt-in: write character.requests.jsonl predictions (disabled by default to enforce dev freeze)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.role_mult and args.balance_roles:
        ap.error("--role-mult and --balance-roles are mutually exclusive")

    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    nli, _, snap = B.load(args.repo, dtype=mx.bfloat16 if args.bf16 else mx.float32)
    tok = B.tokenizer(snap)

    train_rows = load_examples(
        args.train_requests, args.train_targets, tok,
        max_tokens=args.max_tokens, add_cues=args.add_cues, option_focus=args.option_focus,
    )
    held_rows = load_examples(
        args.held_requests, args.held_targets, tok,
        max_tokens=args.max_tokens, add_cues=args.add_cues, option_focus=args.option_focus,
    )
    dev_rows = (
        load_examples(
            [E2B / "character.requests.jsonl"], None, tok,
            max_tokens=args.max_tokens, add_cues=args.add_cues, option_focus=args.option_focus,
        )
        if args.predict_dev
        else []
    )
    extra_roles = [
        (
            f"{p.parent.name}-{p.stem.replace('.requests', '')}",
            load_examples([p], None, tok, max_tokens=args.max_tokens, add_cues=args.add_cues, option_focus=args.option_focus),
        )
        for p in args.eval_roles
    ]

    if args.soft_blend_targets is not None:
        alpha = float(args.soft_blend_alpha)
        blended_cnt = load_and_blend_soft_targets(train_rows, args.soft_blend_targets, alpha, require_full_coverage=True)
        print(f"  [soft-blend] blended {blended_cnt}/{len(train_rows)} unique train rows (alpha={alpha:.2f})", flush=True)

    unique_train_rows = len(train_rows)
    if args.role_mult:
        train_rows = repeat_roles(train_rows, parse_role_mult(args.role_mult))
    if args.balance_roles:
        by_r = collections.defaultdict(list)
        for r in train_rows:
            by_r[r["role"]].append(r)
        if len(by_r) > 1:
            max_n = max(len(v) for v in by_r.values())
            balanced = []
            for rl, v in sorted(by_r.items()):
                mult = min(args.role_max_mult, max(1, round(math.sqrt(max_n / max(len(v), 1)))))
                balanced.extend(v * mult)
                print(f"  [balance-roles] {rl}: {len(v)} x {mult} = {len(v) * mult}", flush=True)
            train_rows = balanced

    model = SinglePassSystemOne(nli, hidden=args.hidden, dropout=args.dropout)
    if hasattr(model.nli, "classifier"):
        model.nli.classifier.freeze()
    if args.freeze_emb:
        model.nli.word.freeze()
        model.nli.position.freeze()
        model.nli.token_type.freeze()
        model.nli.emb_norm.freeze()

    total_params = sum(v.size for _, v in nn.utils.tree_flatten(model.parameters()))
    train_params = sum(v.size for _, v in nn.utils.tree_flatten(model.trainable_parameters()))

    n_pos = sum(r["split"] for r in train_rows)
    n_neg = max(len(train_rows) - n_pos, 1.0)
    esc_pos_w = float(np.clip(n_neg / max(n_pos, 1.0), 1.0, 5.0))

    def loss_fn(m: SinglePassSystemOne, b: dict) -> mx.array:
        logits, pooled = m.forward_with_state(b["ids"], b["tt"], b["mask"], b["opt_pool"])
        masked = mx.where(b["omask"] > 0, logits, -1e9)
        lp = masked - mx.logsumexp(masked, axis=-1, keepdims=True)
        w_prim = mx.where(
            b["prim"] == 2, args.score_weight,
            mx.where(b["prim"] == 0, args.noul_weight, 1.0),
        )
        tgt = b["target"]
        if args.label_smooth > 0.0:
            n_valid = mx.maximum(b["omask"].sum(axis=-1, keepdims=True), 1.0)
            tgt = (1.0 - args.label_smooth) * tgt + (args.label_smooth / n_valid) * b["omask"]
        loss = (-(tgt * lp).sum(axis=-1) * w_prim).mean()
        if args.emd_weight > 0:
            p = mx.softmax(masked, axis=-1) * b["omask"]
            cdf_p = mx.cumsum(p, axis=-1)
            cdf_t = mx.cumsum(b["target"], axis=-1)
            diff = cdf_p - cdf_t
            if args.cdf_loss == "l1":
                emd = (mx.abs(diff) * b["omask"]).sum(axis=-1)
            else:
                emd = ((diff ** 2) * b["omask"]).sum(axis=-1)
            is_score = (b["prim"] == 2).astype(mx.float32)
            loss = loss + args.emd_weight * (emd * is_score).sum() / mx.maximum(is_score.sum(), 1.0)
        if args.esc_weight > 0 and n_pos >= 10:
            esc_logit = m.escalate_logit(logits, b["omask"], pooled)
            bce = nn.losses.binary_cross_entropy(esc_logit, b["split"], with_logits=True, reduction="none")
            ew = mx.where(b["split"] > 0.5, esc_pos_w, 1.0)
            loss = loss + args.esc_weight * (bce * ew).mean()
        return loss

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    head_prefixes = ("opt_", "cls_norm", "log_temp", "esc_")
    opt_head = optim.AdamW(learning_rate=args.lr * args.head_lr_mult, weight_decay=args.weight_decay)
    opt_body = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)
    opt = optim.MultiOptimizer(
        [opt_head, opt_body],
        [lambda path, _: any(path.startswith(p) for p in head_prefixes)],
    )

    args.out.mkdir(parents=True, exist_ok=True)
    best, best_epoch, best_step, log = float("inf"), -1, 0, []
    started = time.time()
    steps_per_epoch = math.ceil(len(train_rows) / args.batch)
    if args.max_steps > 0:
        total_steps = int(args.max_steps)
        eval_steps = build_eval_schedule(total_steps, args.eval_checkpoints)
        n_epochs = math.ceil(total_steps / max(1, steps_per_epoch))
    else:
        total_steps = max(1, args.epochs * steps_per_epoch)
        eval_steps = set()
        n_epochs = args.epochs
    warmup_steps = max(1, int(0.1 * total_steps))
    step = 0
    eval_idx = 0

    def _run_eval(tag_idx: int, t_start: float) -> None:
        nonlocal best, best_epoch, best_step
        mx.clear_cache()
        h = evaluate(model, held_rows, with_cv_temp=True)
        if args.select_by == "cv_char_select":
            crit = h["cv_temp_cal"]["character_select"]
        elif args.select_by == "cv_temp_select":
            crit = h["cv_temp_cal"]["select"]
        else:
            crit = h["select"]
        log.append({"epoch": tag_idx, "step": step, "select_criterion": round(crit, 4), "heldout": h})
        c_only = h.get("character_only", {})
        print(
            f"ckpt {tag_idx:2d} step {step:4d} ({time.time() - t_start:.0f}s) | raw={h['select']:.4f} cvT={h['cv_temp_cal']['select']:.4f} "
            f"| ch={h['choice_agree']:.3f}({h['choice_nll']:.3f}) no={h['noul_agree']:.3f}({h['noul_nll']:.3f}) "
            f"sc={h['score_agree']:.3f} mae={h.get('score_mae', 0):.3f} | "
            f"char ch={c_only.get('choice_agree', 0):.3f}({c_only.get('choice_nll', 0):.3f}) no={c_only.get('noul_agree', 0):.3f} mae={c_only.get('score_mae', 0):.3f}",
            flush=True,
        )
        if crit < best:
            best, best_epoch, best_step = crit, tag_idx, step
            model.save_weights(str(args.out / "best.safetensors"))

    shuf_rng = np.random.default_rng(args.seed + 100_003) if args.shuffle_options else None
    print(f"SINGLE-PASS {args.repo} ({total_params:,} params, T={args.max_tokens}, unique={unique_train_rows}, train={len(train_rows)}, val={len(held_rows)}, shuf={args.shuffle_options}, total_steps={total_steps})", flush=True)
    t_ep = time.time()
    for epoch in range(n_epochs):
        if not eval_steps:
            t_ep = time.time()
        order = rng.permutation(len(train_rows))
        for i in range(0, len(order), args.batch):
            if step >= total_steps:
                break
            step += 1
            if step <= warmup_steps:
                lr = args.lr * (step / warmup_steps)
            else:
                prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
                lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            opt_body.learning_rate = lr
            opt_head.learning_rate = lr * args.head_lr_mult
            b = collate([train_rows[j] for j in order[i: i + args.batch]], shuffle_rng=shuf_rng)
            _, grads = loss_and_grad(model, b)
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state)
            if step % 25 == 0:
                mx.clear_cache()
            if eval_steps and step in eval_steps:
                _run_eval(eval_idx, t_ep)
                eval_idx += 1
                t_ep = time.time()
        if not eval_steps:
            _run_eval(epoch, t_ep)
        if step >= total_steps:
            break

    if best_epoch >= 0:
        model.load_weights(str(args.out / "best.safetensors"))
    fp32_h = evaluate(model, held_rows, with_cv_temp=True)
    short = args.repo.split("/")[-1]
    name = f"system-one:singlepass-{short}"
    if dev_rows:
        predict(model, dev_rows, name, args.out / "dev-predictions.jsonl")
    predict(model, held_rows, name, args.out / "heldout-predictions.jsonl")
    for rname, rrows in extra_roles:
        predict(model, rrows, name, args.out / f"eval-{rname}-predictions.jsonl")

    q_h = fp32_h
    if args.quant_bits:
        model.nli.set_dtype(mx.float16)
        B.quantize(model.nli, args.quant_bits)
        mx.eval(model.parameters())
        q_h = evaluate(model, held_rows, with_cv_temp=True)
        qtag = f"int{args.quant_bits}"
        if dev_rows:
            predict(model, dev_rows, f"{name}:{qtag}", args.out / f"dev-predictions-{qtag}.jsonl")
        predict(model, held_rows, f"{name}:{qtag}", args.out / f"heldout-predictions-{qtag}.jsonl")
        for rname, rrows in extra_roles:
            predict(model, rrows, f"{name}:{qtag}", args.out / f"eval-{rname}-predictions-{qtag}.jsonl")

    size_mib = sum(v.nbytes for _, v in nn.utils.tree_flatten(model.parameters())) / 2**20
    summary = {
        "model": "single-pass-bert",
        "repo": args.repo,
        "total_params": total_params,
        "trainable_params": train_params,
        "quant_bits": args.quant_bits,
        "quant_size_mib": round(size_mib, 2),
        "best_epoch": best_epoch,
        "best_step": best_step,
        "select_by": args.select_by,
        "heldout_select_criterion": round(best, 4),
        "heldout": fp32_h,
        "heldout_quant": q_h,
        "unique_train_rows": unique_train_rows,
        "train_rows": len(train_rows),
        "heldout_rows": len(held_rows),
        "dev_rows": len(dev_rows),
        "seconds": round(time.time() - started, 1),
        "trainer_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
        "args": {k: str(v) for k, v in vars(args).items()},
        "log": log,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    pre_tag = "BF16" if args.bf16 else "FP32"
    print(f"DONE {name} ({total_params:,} params, {size_mib:.2f} MiB int{args.quant_bits}, {summary['seconds']}s):")
    print(f"  {pre_tag:5s} raw={fp32_h['select']:.4f} cvT={fp32_h['cv_temp_cal']['select']:.4f} | ch={fp32_h['choice_agree']:.3f} no={fp32_h['noul_agree']:.3f} mae={fp32_h.get('score_mae', 0):.3f}")
    print(f"  INT{args.quant_bits:<2d} raw={q_h['select']:.4f} cvT={q_h['cv_temp_cal']['select']:.4f} | ch={q_h['choice_agree']:.3f} no={q_h['noul_agree']:.3f} mae={q_h.get('score_mae', 0):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
