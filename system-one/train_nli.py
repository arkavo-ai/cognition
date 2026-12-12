"""Zero-shot and fine-tuned pairwise NLI cross-encoder System One in MLX.

  uv run --with mlx --with tokenizers --with numpy --with huggingface-hub python system-one/train_nli.py \\
      --repo MoritzLaurer/xtremedistil-l6-h256-mnli-fever-anli-ling-binary \\
      --out experiments/system-one-2026-12-09/runs/nli-xdistil-stage2-s0

For each question:
  - Noul (yes/no): 1 NLI pair (Premise=situation, Hypothesis=question); score_yes = logit_entail - logit_not_entail.
  - Choice / Score: K NLI pairs (Premise=situation, Hypothesis="Question Answer"); softmax over entailment margins.
Zero key-id embeddings, permutation-equivariant over options, works zero-shot on unseen roles/keys/options.
Never reads development keys.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import pathlib
import re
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
import bert_nli_mlx as B  # noqa: E402
import data as D  # noqa: E402
import encoder_mlx as E  # noqa: E402
import modernbert_nli_mlx as MB  # noqa: E402
from train_cross import format_numeric_cues  # noqa: E402
from render import options_of  # noqa: E402

MAX_OPTIONS = 12


class GranitePairNLI(nn.Module):
    """Wraps Apache-2.0 granite-embedding-30m-english (RoBERTa) with the same interface as BertNLI."""

    def __init__(self, enc: E.Encoder):
        super().__init__()
        self.d = 384
        self.enc = enc
        self.pooler = nn.Linear(384, 384)
        self.classifier = nn.Linear(384, 2)

    def pooled(self, ids: mx.array, token_type_ids: mx.array, attention_mask: mx.array) -> mx.array:
        h = self.enc(ids, attention_mask)
        return mx.tanh(self.pooler(h[:, 0, :]))

    def __call__(self, ids: mx.array, token_type_ids: mx.array, attention_mask: mx.array) -> mx.array:
        return self.classifier(self.pooled(ids, token_type_ids, attention_mask))


class PairwiseNLISystemOne(nn.Module):
    """Pretrained BERT binary-NLI backbone + tiny learned escalation head (no random decision head)."""

    def __init__(self, nli: B.BertNLI, dropout: float = 0.1):
        super().__init__()
        self.nli = nli
        self.drop = nn.Dropout(dropout)
        # Learnable temperature (initialized to 1.0 so epoch 0 is exact zero-shot NLI; no shared noul_bias
        # so 100%-negative Noul keys like should_update_goals cannot drag balanced Noul keys down)
        self.log_temp = mx.array([0.0], dtype=mx.float32)
        # Escalation head: [norm_entropy, max_p, margin, stop_grad(mean_pooled)] -> 1 logit
        self.esc_fc1 = nn.Linear(3 + nli.d, 64)
        self.esc_fc2 = nn.Linear(64, 1)

    def score_pairs(self, ids: mx.array, tt: mx.array, mask: mx.array) -> tuple[mx.array, mx.array]:
        """Returns (entail_margin [N], pooled [N, D]) in float32."""
        pooled = self.nli.pooled(ids, tt, mask)
        logits = self.nli.classifier(self.drop(pooled)).astype(mx.float32)  # [N, 2] or [N, 3]
        if logits.shape[-1] == 3:
            # AllNLI 3-class: 0 = contradiction, 1 = entailment, 2 = neutral
            margin = logits[:, 1] - logits[:, 0]
        else:
            # Binary NLI: 0 = entailment, 1 = not_entailment
            margin = logits[:, 0] - logits[:, 1]
        return margin, pooled.astype(mx.float32)

    def escalate_logit(self, logits: mx.array, option_mask: mx.array, h_ctx: mx.array) -> mx.array:
        masked = mx.where(option_mask > 0, logits, -1e9)
        p = mx.stop_gradient(mx.softmax(masked, axis=-1))
        n_opts = mx.maximum(option_mask.sum(-1, keepdims=True), 2.0)
        ent = -(p * mx.log(mx.maximum(p, 1e-6))).sum(-1, keepdims=True) / mx.log(n_opts)
        sp = mx.sort(p, axis=-1)
        max_p = sp[:, -1:]
        margin = max_p - sp[:, -2:-1]
        feat = mx.concatenate([ent, max_p, margin, mx.stop_gradient(h_ctx)], axis=-1)
        return self.esc_fc2(self.drop(nn.gelu(self.esc_fc1(feat)))).squeeze(-1)


def _strip_special(ids: list[int], cls_id: int, sep_id: int) -> list[int]:
    if ids and ids[0] == cls_id:
        ids = ids[1:]
    if ids and ids[-1] == sep_id:
        ids = ids[:-1]
    return ids


def encode_option_hypothesis(
    tok,
    qtext: str,
    otext: str,
    cls_id: int,
    sep_id: int,
    max_hyp: int = 96,
) -> list[int]:
    """Encode `(qtext, otext)` within `max_hyp` tokens while always preserving the option/answer tokens."""
    opt_ids = _strip_special(tok.encode(otext).ids, cls_id, sep_id)[:max_hyp]
    q_budget = max(0, max_hyp - len(opt_ids))
    q_ids = _strip_special(tok.encode(qtext).ids, cls_id, sep_id)[:q_budget] if q_budget > 0 else []
    return q_ids + opt_ids


_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on", "at", "for", "with",
    "this", "that", "it", "or", "and", "as", "by", "from", "if", "now", "what", "which", "how", "does",
    "did", "would", "should", "can", "will", "not", "no", "yes", "any", "one", "into", "about", "they",
    "them", "their", "character", "player", "user", "agent", "visitor", "status", "goal", "question",
})


def _tok_set(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9_]{3,}", text.lower()) if w not in _STOPWORDS}


def extract_focus_lines(slots: dict[str, str], q: dict, max_lines: int = 2) -> list[str]:
    """Domain-general question-focused line retrieval (lightweight lexical counterpart to data.add_focus).

    Finds the 1-2 lines in journey/facts/memory/observation that share the most content tokens with the
    question (or option ids/texts) and surfaces them at the top of the premise so they are never drowned
    out or truncated. Zero domain/key-specific hardcoding.
    """
    q_toks = _tok_set(q.get("text") or "") | _tok_set(q["key"].replace(".", " ").replace("_", " "))
    if not q_toks or max_lines <= 0:
        return []
    scored: list[tuple[float, str]] = []
    for sname in ("journey", "facts", "observation", "memory"):
        txt = slots.get(sname)
        if not txt:
            continue
        for raw in txt.splitlines():
            ln = raw.strip()
            if len(ln) < 8 or ln.endswith(":"):
                continue
            lt = _tok_set(ln)
            if not lt:
                continue
            ov = len(q_toks & lt)
            if ov >= 2:
                score = ov / math.sqrt(len(lt) + 2.0)
                scored.append((score, ln))
    scored.sort(key=lambda x: -x[0])
    out: list[str] = []
    seen = set()
    for _, ln in scored:
        if ln not in seen:
            seen.add(ln)
            out.append(ln)
            if len(out) >= max_lines:
                break
    return out


def build_premise_str(req: dict, q: dict | None = None, add_cues: bool = True,
                      slot_order: tuple[str, ...] = ("context", "observation", "journey", "facts", "persona", "memory", "world")) -> str:
    slots = D.canonical_slots(req, multi_role=True)
    parts: list[str] = []
    if add_cues:
        cues = format_numeric_cues(req.get("observation") or {})
        if cues:
            parts.append("Checks: " + "; ".join(cues))
    if q is not None:
        flines = extract_focus_lines(slots, q)
        if flines:
            parts.append("Focus:\n" + "\n".join(flines))
    for sname in slot_order:
        if sname in slots:
            parts.append(f"{sname.capitalize()}: {slots[sname]}")
    return "\n".join(parts)


def build_premise_ids(tok, req: dict, cls_id: int, sep_id: int, add_cues: bool = True,
                      q: dict | None = None,
                      slot_order: tuple[str, ...] = ("context", "observation", "journey", "facts", "persona", "memory", "world")) -> list[int]:
    premise = build_premise_str(req, q=q, add_cues=add_cues, slot_order=slot_order)
    return _strip_special(tok.encode(premise).ids, cls_id, sep_id)


def load_examples(req_paths: list[pathlib.Path], tgt_paths: list[pathlib.Path] | None,
                  tok, max_tokens: int = 384, add_cues: bool = True,
                  slot_order: tuple[str, ...] = ("context", "observation", "journey", "facts", "persona", "memory", "world"),
                  noul_paired: bool = False) -> list[dict]:
    cls_id = tok.token_to_id("[CLS]")
    sep_id = tok.token_to_id("[SEP]")
    pad_id = tok.token_to_id("[PAD]")
    if cls_id is None:
        cls_id = tok.token_to_id("<s>")
        sep_id = tok.token_to_id("</s>")
        pad_id = tok.token_to_id("<pad>")
    assert cls_id is not None and sep_id is not None and pad_id is not None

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
                prem_full = build_premise_ids(tok, r, cls_id, sep_id, add_cues=add_cues, q=q, slot_order=slot_order)
                opts = options_of(q)
                qtext = q.get("text") or q["key"].replace("_", " ")
                prim = D.PRIMITIVES[q["primitive"]]
                pairs: list[tuple[list[int], list[int]]] = []
                if prim == 0 and not noul_paired:
                    hyp = _strip_special(tok.encode(qtext).ids, cls_id, sep_id)[:96]
                    prem = prem_full[: max(1, max_tokens - len(hyp) - 3)]
                    ids = [cls_id] + prem + [sep_id] + hyp + [sep_id]
                    tt = [0] * (len(prem) + 2) + [1] * (len(hyp) + 1)
                    pairs.append((ids, tt))
                else:
                    for oid, otext in opts:
                        hyp = encode_option_hypothesis(tok, qtext, otext, cls_id, sep_id, max_hyp=96)
                        prem = prem_full[: max(1, max_tokens - len(hyp) - 3)]
                        ids = [cls_id] + prem + [sep_id] + hyp + [sep_id]
                        tt = [0] * (len(prem) + 2) + [1] * (len(hyp) + 1)
                        pairs.append((ids, tt))
                target = np.zeros(MAX_OPTIONS, np.float32)
                split = 0.0
                if t is not None:
                    assert t["options"] == [o for o, _ in opts], (r["request_id"], q["key"])
                    target[: len(opts)] = np.array(t["distribution_bp"], np.float32) / 10000.0
                    split = float(D.is_split_vote(t))
                out.append({
                    "request_id": r["request_id"], "key": q["key"], "primitive": prim,
                    "role": r.get("role") or ("character" if "game-of-mods" in str(r.get("consumer", {}).get("app", "")) else rp.stem.split("-")[0]),
                    "option_ids": [o for o, _ in opts], "pairs": pairs,
                    "target": target, "split": split, "pad_id": pad_id,
                })
    return out


def collate_questions(rows: list[dict], pad_multiple: int = 64) -> dict:
    """Flatten all option pairs of B questions into one [N, T] batch, plus scatter matrix [B, MAX_OPTIONS, N]."""
    B_sz = len(rows)
    all_pairs = []
    offsets = []
    for r in rows:
        offsets.append((len(all_pairs), len(r["pairs"])))
        all_pairs.extend(r["pairs"])
    N = len(all_pairs)
    T_raw = max(len(ids) for ids, _ in all_pairs)
    T = ((T_raw + pad_multiple - 1) // pad_multiple) * pad_multiple if pad_multiple > 1 else T_raw
    pad_id = rows[0]["pad_id"]

    ids = np.full((N, T), pad_id, np.int32)
    tt = np.zeros((N, T), np.int32)
    mask = np.zeros((N, T), np.int32)
    for i, (seq, tseq) in enumerate(all_pairs):
        L = len(seq)
        ids[i, :L] = seq
        tt[i, :L] = tseq
        mask[i, :L] = 1

    # Gather indices [B, MAX_OPTIONS] into pair scores (with dummy index 0 for masked slots)
    gather_idx = np.zeros((B_sz, MAX_OPTIONS), np.int32)
    omask = np.zeros((B_sz, MAX_OPTIONS), np.float32)
    prim = np.zeros(B_sz, np.int32)
    noul_single = np.zeros(B_sz, np.bool_)
    target = np.zeros((B_sz, MAX_OPTIONS), np.float32)
    split = np.zeros(B_sz, np.float32)
    ctx_pool = np.zeros((B_sz, N), np.float32)

    for b, r in enumerate(rows):
        off, cnt = offsets[b]
        prim[b] = r["primitive"]
        target[b] = r["target"]
        split[b] = r["split"]
        ctx_pool[b, off: off + cnt] = 1.0 / cnt
        if r["primitive"] == 0 and cnt == 1:
            gather_idx[b, 0] = off
            omask[b, 0] = 1.0
            omask[b, 1] = 1.0
            noul_single[b] = True
        else:
            for k in range(cnt):
                gather_idx[b, k] = off + k
                omask[b, k] = 1.0

    return {
        "ids": mx.array(ids), "tt": mx.array(tt), "mask": mx.array(mask),
        "gather_idx": mx.array(gather_idx), "omask": mx.array(omask),
        "prim": mx.array(prim), "noul_single": mx.array(noul_single),
        "target": mx.array(target), "split": mx.array(split),
        "ctx_pool": mx.array(ctx_pool),
    }


def forward_questions(model: PairwiseNLISystemOne, batch: dict) -> tuple[mx.array, mx.array]:
    """Returns (logits [B, MAX_OPTIONS], h_ctx [B, D])."""
    margins, pooled = model.score_pairs(batch["ids"], batch["tt"], batch["mask"])  # [N], [N, D]
    temp = mx.exp(mx.clip(model.log_temp, -2.0, 2.0))
    scaled = margins * temp
    # Gather [B, MAX_OPTIONS]
    gathered = scaled[batch["gather_idx"]]  # [B, MAX_OPTIONS]
    # For single-pair Noul: slot 0 = entailment margin, slot 1 = 0.0; paired Noul uses gathered [yes, no] directly.
    B_sz = gathered.shape[0]
    yes = gathered[:, :1]
    noul_logits = mx.concatenate([yes, mx.zeros((B_sz, MAX_OPTIONS - 1), dtype=yes.dtype)], axis=1)
    noul_single = batch["noul_single"] if "noul_single" in batch else (batch["prim"] == 0)
    logits = mx.where(noul_single[:, None], noul_logits, gathered)
    h_ctx = mx.matmul(batch["ctx_pool"], pooled)  # [B, D]
    return logits, h_ctx


def evaluate(model: PairwiseNLISystemOne, rows: list[dict], batch: int = 16) -> dict:
    model.eval()
    n = len(rows)
    nll, agree, mae = np.zeros(n), np.zeros(n), np.zeros(n)
    prims = np.array([r["primitive"] for r in rows])
    for i in range(0, n, batch):
        sub = rows[i: i + batch]
        b = collate_questions(sub)
        logits, _ = forward_questions(model, b)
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
                med = int(np.searchsorted(np.cumsum(p), 0.5 - 1e-9))
                mae[i + j] = abs(med - int(tgt_np[j, :k].argmax()))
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
    by_role: dict[str, list[int]] = collections.defaultdict(list)
    for idx, r in enumerate(rows):
        by_role[r.get("role", "unknown")].append(idx)
    out["by_role"] = {
        rl: {"n": len(idxs), "agree": float(agree[idxs].mean()), "nll": float(nll[idxs].mean())}
        for rl, idxs in sorted(by_role.items())
    }
    out["nll"] = float(nll.mean())
    out["select"] = float(np.mean([out[f"{nm}_nll"] for nm in D.PRIMITIVES]))
    return out


def collect_logits(model: PairwiseNLISystemOne, rows: list[dict], batch: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Per-question option logits and targets, in the layout `train_single_pass.fit_cv_temps` expects."""
    model.eval()
    logits_all = np.full((len(rows), MAX_OPTIONS), -1e9, dtype=np.float64)
    tgts_all = np.zeros((len(rows), MAX_OPTIONS), dtype=np.float64)
    for i in range(0, len(rows), batch):
        sub = rows[i: i + batch]
        b = collate_questions(sub)
        logits, _ = forward_questions(model, b)
        logits = logits.astype(mx.float32)
        mx.eval(logits)
        m_np = np.array(b["omask"], dtype=np.float64)
        logits_all[i: i + len(sub)] = np.where(m_np > 0, np.array(logits, dtype=np.float64), -1e9)
        tgts_all[i: i + len(sub)] = np.array(b["target"], dtype=np.float64)
    model.train()
    return logits_all, tgts_all


def evaluate_cv(model: PairwiseNLISystemOne, rows: list[dict], batch: int = 16) -> dict:
    """`train_single_pass` scoring (raw + CV temperature-calibrated + character-only) on pairwise logits."""
    import train_single_pass as TSP  # deferred: train_single_pass imports this module

    logits, tgts = collect_logits(model, rows, batch=batch)
    m = TSP.score_from_logits(logits, tgts, rows)
    m["cv_temp_cal"] = TSP.fit_cv_temps(logits, tgts, rows)
    return m


def selection_value(metrics: dict, select_by: str) -> float:
    if select_by == "raw_select":
        return metrics["select"]
    return metrics["cv_temp_cal"]["character_select" if select_by == "cv_char_select" else "select"]


def predict(model: PairwiseNLISystemOne, rows: list[dict], name: str, out_path: pathlib.Path, batch: int = 16) -> None:
    model.eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        f.write(json.dumps({"header": {"teacher": name, "use": "System One pairwise NLI candidate"}}) + "\n")
        for i in range(0, len(rows), batch):
            sub = rows[i: i + batch]
            b = collate_questions(sub)
            logits, h_ctx = forward_questions(model, b)
            masked = mx.where(b["omask"] > 0, logits, -1e9)
            lp = masked - mx.logsumexp(masked, axis=-1, keepdims=True)
            esc_p = mx.sigmoid(model.escalate_logit(logits, b["omask"], h_ctx))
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
    ap.add_argument("--repo", default="MoritzLaurer/xtremedistil-l6-h256-mnli-fever-anli-ling-binary")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--train-requests", type=pathlib.Path, nargs="+")
    ap.add_argument("--train-targets", type=pathlib.Path, nargs="+")
    ap.add_argument("--held-requests", type=pathlib.Path, nargs="+")
    ap.add_argument("--held-targets", type=pathlib.Path, nargs="+")
    ap.add_argument("--eval-roles", type=pathlib.Path, nargs="*", default=[])
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--score-weight", type=float, default=1.5)
    ap.add_argument("--noul-weight", type=float, default=1.0, help="loss weight on Noul primitive")
    ap.add_argument("--noul-paired", action="store_true", help="score Noul with explicit paired Yes/No hypotheses like Choice")
    ap.add_argument("--label-smooth", type=float, default=0.0, help="uniform label smoothing over valid options on training CE")
    ap.add_argument("--head-lr-mult", type=float, default=1.0, help="LR multiplier for classifier/temp/escalation heads")
    ap.add_argument("--small-head-init", action="store_true", help="small zero-bias init on classifier head to avoid random-sign seed variance")
    ap.add_argument("--emd-weight", type=float, default=0.3, help="ordinal squared-CDF (EMD) loss weight on Score primitive")
    ap.add_argument("--esc-weight", type=float, default=0.2)
    ap.add_argument("--freeze-emb", action="store_true", help="freeze word/position/token_type embeddings")
    ap.add_argument("--balance-roles", action="store_true", help="upsample smaller roles in multi-role training")
    ap.add_argument("--role-max-mult", type=int, default=2, help="max upsampling multiplier for --balance-roles")
    ap.add_argument("--bf16", action="store_true", help="train backbone in bfloat16 for faster Apple Silicon matmuls")
    ap.add_argument("--quant-bits", type=int, choices=[0, 8, 48], default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-nli-weights", type=pathlib.Path, default=None,
                    help="Optional in-house pretrained BertNLI safetensors to load onto the base BERT repo")
    ap.add_argument("--no-cues", dest="add_cues", action="store_false", default=True,
                    help="Disable numeric Checks: cues in premises (recorded in summary.json)")
    ap.add_argument("--predict-dev", action="store_true", default=False,
                    help="Opt-in: write character.requests.jsonl dev predictions (disabled by default to enforce character dev freeze)")
    ap.add_argument("--select-by", choices=["raw_select", "cv_temp_select", "cv_char_select"], default="raw_select",
                    help="Checkpoint selection metric (raw_select = historical behaviour; cv_char_select = N1 protocol)")
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()

    if args.bench:
        B.bench(args.repo)
        return 0

    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    is_granite = args.repo == "granite-30m"
    is_modernbert = "ettin" in args.repo.lower() or "modernbert" in args.repo.lower()
    if is_granite:
        enc = E.load(mx.bfloat16 if args.bf16 else mx.float32)
        nli = GranitePairNLI(enc)
        if args.bf16:
            nli.pooler.set_dtype(mx.bfloat16)
            nli.classifier.set_dtype(mx.bfloat16)
        tok = E.tokenizer()
    elif is_modernbert:
        nli, cfg, snap = MB.load(args.repo, dtype=mx.bfloat16 if args.bf16 else mx.float32)
        tok = MB.tokenizer(snap)
    else:
        nli, cfg, snap = B.load(
            args.repo,
            dtype=mx.bfloat16 if args.bf16 else mx.float32,
            init_weights=args.init_nli_weights,
        )
        tok = B.tokenizer(snap)

    tr_reqs = args.train_requests or [E2B / "stage2-train.requests.jsonl"]
    tr_tgts = args.train_targets or [E2B / "stage2-train.targets.jsonl"]
    he_reqs = args.held_requests or [E2B / "stage2-heldout.requests.jsonl"]
    he_tgts = args.held_targets or [E2B / "stage2-heldout.targets.jsonl"]

    train_rows = load_examples(tr_reqs, tr_tgts, tok, max_tokens=args.max_tokens, add_cues=args.add_cues, noul_paired=args.noul_paired)
    held_rows = load_examples(he_reqs, he_tgts, tok, max_tokens=args.max_tokens, add_cues=args.add_cues, noul_paired=args.noul_paired)
    dev_rows = (
        load_examples([E2B / "character.requests.jsonl"], None, tok, max_tokens=args.max_tokens, add_cues=args.add_cues, noul_paired=args.noul_paired)
        if args.predict_dev
        else []
    )
    extra_roles = [(p.stem.replace(".requests", ""), load_examples([p], None, tok, max_tokens=args.max_tokens, add_cues=args.add_cues, noul_paired=args.noul_paired)) for p in args.eval_roles]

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
                print(f"  [balance-roles] {rl}: {len(v)} x {mult} = {len(v)*mult}", flush=True)
            train_rows = balanced

    model = PairwiseNLISystemOne(nli, dropout=args.dropout)
    if args.small_head_init and hasattr(model.nli, "classifier"):
        clf = model.nli.classifier
        clf.weight = (mx.random.normal(clf.weight.shape) * 0.01).astype(clf.weight.dtype)
        if hasattr(clf, "bias") and clf.bias is not None:
            clf.bias = mx.zeros_like(clf.bias)
        mx.eval(model.parameters())
    if args.freeze_emb:
        emb_host = getattr(model.nli, "enc", model.nli)
        emb_host.word.freeze()
        if hasattr(emb_host, "position"):
            emb_host.position.freeze()
        if hasattr(emb_host, "token_type"):
            emb_host.token_type.freeze()
        emb_host.emb_norm.freeze()

    total_params = sum(v.size for _, v in nn.utils.tree_flatten(model.parameters()))
    train_params = sum(v.size for _, v in nn.utils.tree_flatten(model.trainable_parameters()))

    # Evaluate ZERO-SHOT before any gradient step!
    zs = evaluate(model, held_rows)
    print(f"ZERO-SHOT {args.repo} ({total_params:,} params):", flush=True)
    print(f"  held select {zs['select']:.3f} | choice {zs['choice_agree']:.3f} ({zs['choice_nll']:.3f}) "
          f"noul {zs['noul_agree']:.3f} ({zs['noul_nll']:.3f}) score {zs['score_agree']:.3f} ({zs['score_nll']:.3f}) mae {zs.get('score_mae', 0):.3f}",
          flush=True)
    for k, m in zs["by_key"].items():
        if k in ("trust_shift", "dialogue_intent", "next_action", "should_speak", "ambient_topic", "commit_flag"):
            extra = f" mae {m['mae']:.3f}" if "mae" in m else ""
            print(f"    {k:20s} n={m['n']:3d} agree {m['agree']:.3f} nll {m['nll']:.3f}{extra}", flush=True)

    n_pos = sum(r["split"] for r in train_rows)
    n_neg = max(len(train_rows) - n_pos, 1.0)
    esc_pos_w = float(np.clip(n_neg / max(n_pos, 1.0), 1.0, 5.0))

    def loss_fn(m: PairwiseNLISystemOne, b: dict) -> mx.array:
        logits, h_ctx = forward_questions(m, b)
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
        dec_loss = (-(tgt * lp).sum(axis=-1) * w_prim).mean()
        loss = dec_loss
        # Ordinal squared-CDF (EMD) loss on Score items so distance from true rank is penalised directly
        if args.emd_weight > 0:
            p = mx.softmax(masked, axis=-1) * b["omask"]
            cdf_p = mx.cumsum(p, axis=-1)
            cdf_t = mx.cumsum(b["target"], axis=-1)
            emd = (((cdf_p - cdf_t) ** 2) * b["omask"]).sum(axis=-1)
            is_score = (b["prim"] == 2).astype(mx.float32)
            loss = loss + args.emd_weight * (emd * is_score).sum() / mx.maximum(is_score.sum(), 1.0)
        if args.esc_weight > 0 and n_pos >= 10:
            esc_logit = m.escalate_logit(logits, b["omask"], h_ctx)
            bce = nn.losses.binary_cross_entropy(esc_logit, b["split"], with_logits=True, reduction="none")
            ew = mx.where(b["split"] > 0.5, esc_pos_w, 1.0)
            loss = loss + args.esc_weight * (bce * ew).mean()
        return loss

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    if args.head_lr_mult != 1.0:
        opt_head = optim.AdamW(learning_rate=args.lr * args.head_lr_mult, weight_decay=args.weight_decay)
        opt_body = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)
        head_prefixes = ("nli.classifier", "log_temp", "esc_fc1", "esc_fc2")
        opt = optim.MultiOptimizer(
            [opt_head, opt_body],
            [lambda path, _: any(path.startswith(p) for p in head_prefixes)],
        )
    else:
        opt_head = None
        opt_body = optim.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)
        opt = opt_body

    args.out.mkdir(parents=True, exist_ok=True)
    best, best_epoch, log = float("inf"), -1, [{"epoch": -1, "heldout": zs}]
    started = time.time()
    steps_per_epoch = math.ceil(len(train_rows) / args.batch)
    total_steps = max(1, args.epochs * steps_per_epoch)
    warmup_steps = max(1, int(0.1 * total_steps))
    step = 0

    for epoch in range(args.epochs):
        t_ep = time.time()
        order = rng.permutation(len(train_rows))
        for i in range(0, len(order), args.batch):
            step += 1
            if step <= warmup_steps:
                lr = args.lr * (step / warmup_steps)
            else:
                prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
                lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            opt_body.learning_rate = lr
            if opt_head is not None:
                opt_head.learning_rate = lr * args.head_lr_mult
            b = collate_questions([train_rows[j] for j in order[i: i + args.batch]])
            _, grads = loss_and_grad(model, b)
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state)
            if step % 25 == 0:
                mx.clear_cache()
            if epoch == 0 and step in (5, 50, 150):
                print(f"  [ep0 step {step}/{steps_per_epoch} | {time.time() - t_ep:.1f}s]", flush=True)
        mx.clear_cache()
        h = evaluate(model, held_rows) if args.select_by == "raw_select" else evaluate_cv(model, held_rows)
        crit = selection_value(h, args.select_by)
        log.append({"epoch": epoch, "select_criterion": round(crit, 4), "heldout": h})
        print(f"epoch {epoch:2d} ({time.time() - t_ep:.0f}s) | held select {h['select']:.3f} | choice {h['choice_agree']:.3f} ({h['choice_nll']:.3f}) "
              f"noul {h['noul_agree']:.3f} ({h['noul_nll']:.3f}) score {h['score_agree']:.3f} ({h['score_nll']:.3f}) mae {h.get('score_mae', 0):.3f}",
              flush=True)
        if crit < best:
            best, best_epoch = crit, epoch
            model.save_weights(str(args.out / "best.safetensors"))

    if best_epoch >= 0:
        model.load_weights(str(args.out / "best.safetensors"))
    final_eval = evaluate if args.select_by == "raw_select" else evaluate_cv
    fp32_h = final_eval(model, held_rows)
    short = args.repo.split("/")[-1]
    name = f"system-one:nli-{short}"
    if dev_rows:
        predict(model, dev_rows, name, args.out / "dev-predictions.jsonl")
    predict(model, held_rows, name, args.out / "heldout-predictions.jsonl")
    for rname, rrows in extra_roles:
        predict(model, rrows, name, args.out / f"eval-{rname}-predictions.jsonl")

    q_h = fp32_h
    if args.quant_bits:
        model.nli.set_dtype(mx.float16)
        if is_granite:
            E.quantize(model.nli.enc, args.quant_bits)
        elif is_modernbert:
            MB.quantize(model.nli, args.quant_bits)
        else:
            B.quantize(model.nli, args.quant_bits)
        mx.eval(model.parameters())
        q_h = final_eval(model, held_rows)
        qtag = f"int{args.quant_bits}"
        if dev_rows:
            predict(model, dev_rows, f"{name}:{qtag}", args.out / f"dev-predictions-{qtag}.jsonl")
        predict(model, held_rows, f"{name}:{qtag}", args.out / f"heldout-predictions-{qtag}.jsonl")
        for rname, rrows in extra_roles:
            predict(model, rrows, f"{name}:{qtag}", args.out / f"eval-{rname}-predictions-{qtag}.jsonl")

    size_mib = sum(v.nbytes for _, v in nn.utils.tree_flatten(model.parameters())) / 2**20
    summary = {
        "model": "pairwise-nli", "repo": args.repo,
        "total_params": total_params, "trainable_params": train_params,
        "quant_bits": args.quant_bits, "quant_size_mib": round(size_mib, 2),
        "best_epoch": best_epoch, "select_by": args.select_by, "heldout_select": best, "zeroshot": zs,
        "heldout": fp32_h, "heldout_quant": q_h,
        "train_rows": len(train_rows), "heldout_rows": len(held_rows), "dev_rows": len(dev_rows),
        "seconds": round(time.time() - started, 1), "trainer_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
        "args": {k: str(v) for k, v in vars(args).items()}, "log": log,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"DONE {name} ({total_params:,} params, {size_mib:.2f} MiB int{args.quant_bits}, {summary['seconds']} s):")
    print(f"  FP32  held select {fp32_h['select']:.3f} | choice {fp32_h['choice_agree']:.3f} noul {fp32_h['noul_agree']:.3f} score {fp32_h['score_agree']:.3f} mae {fp32_h.get('score_mae', 0):.3f}")
    print(f"  INT{args.quant_bits:<2d} held select {q_h['select']:.3f} | choice {q_h['choice_agree']:.3f} noul {q_h['noul_agree']:.3f} score {q_h['score_agree']:.3f} mae {q_h.get('score_mae', 0):.3f}")
    if len(q_h.get("by_role", {})) > 1:
        print("  by_role:", " | ".join(f"{rl} {m['agree']:.3f} (n={m['n']})" for rl, m in q_h["by_role"].items()))
    for k, m in q_h["by_key"].items():
        extra = f" mae {m['mae']:.3f}" if "mae" in m else ""
        print(f"    {k:20s} n={m['n']:3d} agree {m['agree']:.3f} nll {m['nll']:.3f}{extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
