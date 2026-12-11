"""Priority 1 zero-dev-look diagnostics (N2, N3, N4, N5, N6).

Runs strictly on training/held-out/synthetic splits with ZERO reads of
`datasets/e2b-s1/character.key.jsonl`, `character.requests.jsonl`, or sealed
`datasets/e2b-s1/e2b-s1-data/acceptance.jsonl` (R11).

Subcommands:
  truncation       (N6) Token lengths, truncation rates, dropped evidence lines,
                        and heldout-validation accuracy by truncation bucket.
  split-agreement  (N5) On-disk Qwen vs Ergo split-vote agreement (Cohen's kappa)
                        + optional Ergo test-retest & logprobs sharpness analysis.
  soup             (N4) 3-seed uniform weight soup & pairwise midpoint basin check
                        + 5-fold CV per-primitive temperature calibration on frozen val.
  learning-curve   (N3) Situation-grouped 25% / 50% / 100% frozen-val learning curve
                        (3 seeds on H=256, zero dev reads).
  make-retest-reqs (N5) Build deterministic stratified 300-item stage2-heldout
                        single-question request JSONL for Wafer Ergo test-retest.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import pathlib
import random
import subprocess
import sys
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
E2B = ROOT / "datasets" / "e2b-s1"
SV0 = ROOT / "experiments" / "system-one-2026-12-09" / "runs" / "synth-v0"
SL1 = ROOT / "experiments" / "system-one-2026-12-09" / "runs" / "synth-llm-v1"
EV0 = ROOT / "datasets" / "eval-new-roles-v0"
EV1 = ROOT / "datasets" / "eval-new-roles-v1"
OUT_DIR = ROOT / "experiments" / "week3-p1-diagnostics-2026-12-12"
WEEK2_RUNS = ROOT / "experiments" / "week2-h256-2026-12-12" / "runs"

sys.path.insert(0, str(ROOT / "system-one"))
sys.path.insert(0, str(ROOT / "evaluation" / "decision_eval"))
import data as D  # noqa: E402
import run_h256_ergospeak as RHE  # noqa: E402


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(path: pathlib.Path) -> str:
    rp = path.resolve()
    return str(rp.relative_to(ROOT)) if rp.is_relative_to(ROOT) else str(path)


def _cohens_kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    if n == 0:
        return 0.0
    tp = sum(1 for x, y in zip(a, b) if x == 1 and y == 1)
    tn = sum(1 for x, y in zip(a, b) if x == 0 and y == 0)
    fp = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    fn = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n)
    if abs(1.0 - pe) < 1e-12:
        return 0.0
    return float((po - pe) / (1.0 - pe))


def _auroc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    # Mann-Whitney U with exact tie handling
    order = np.argsort(y_score)
    ranks = np.empty(len(y_score), dtype=np.float64)
    i = 0
    s_sorted = y_score[order]
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    r_pos = ranks[y_true == 1].sum()
    u = r_pos - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def _rate_at_recall(y_true: np.ndarray, y_score: np.ndarray, target_recall: float = 0.95) -> dict[str, float]:
    n = len(y_true)
    n_pos = int(y_true.sum())
    if n == 0 or n_pos == 0:
        return {"base_rate": 0.0, "esc_rate": 0.0, "mult_over_base": 0.0, "achieved_recall": 0.0, "precision": 0.0}
    order = np.argsort(-y_score, kind="mergesort")
    y_ord = y_true[order]
    cum_tp = np.cumsum(y_ord)
    need = math.ceil(target_recall * n_pos - 1e-12)
    idx = int(np.searchsorted(cum_tp, need))
    # Include any score ties at threshold
    thr = y_score[order[min(idx, n - 1)]]
    flagged = y_score >= thr
    tp = int((flagged & (y_true == 1)).sum())
    k = int(flagged.sum())
    base = n_pos / n
    esc_rate = k / n
    return {
        "base_rate": round(base, 4),
        "esc_rate": round(esc_rate, 4),
        "mult_over_base": round(esc_rate / base, 3) if base > 0 else 0.0,
        "achieved_recall": round(tp / n_pos, 4),
        "precision": round(tp / max(k, 1), 4),
    }


# ---------------------------------------------------------------------------
# N6: Truncation & dropped-evidence diagnostic
# ---------------------------------------------------------------------------

def cmd_truncation(args: argparse.Namespace) -> int:
    import bert_nli_mlx as B
    import train_nli as TN

    _, _, snap = B.load("microsoft/xtremedistil-l6-h256-uncased")
    tok = B.tokenizer(snap)
    cls_id = tok.token_to_id("[CLS]")
    sep_id = tok.token_to_id("[SEP]")

    def _encode_len(text: str) -> int:
        return len(TN._strip_special(tok.encode(text).ids, cls_id, sep_id))

    datasets = {
        "stage2_train": [E2B / "stage2-train.requests.jsonl"],
        "stage2_heldout": [E2B / "stage2-heldout.requests.jsonl"],
        "eval_v0": [EV0 / f"{r}.requests.jsonl" for r in ("companion", "business", "guardian", "guide")],
        "eval_v1": [EV1 / f"{r}.requests.jsonl" for r in ("companion", "business", "guardian", "guide")],
    }

    # Load heldout targets and existing predictions for truncation-bucket accuracy
    held_tgt_map = _load_target_map(E2B / "stage2-heldout-ergo-dat.targets.jsonl")

    arm_preds: dict[str, list[dict[tuple[str, str], dict]]] = {}
    for arm_name, prefix in [
        ("dat_h256_ergo_da", "dat_h256_ergo_da"),
        ("dat_xdistil384_lr1e4", "dat_xdistil384_lr1e4"),
    ]:
        seed_maps = []
        for s in (0, 1, 2):
            pfile = WEEK2_RUNS / f"{prefix}-s{s}" / "heldout-predictions-int8.jsonl"
            if pfile.exists():
                m: dict[tuple[str, str], dict] = {}
                for line in pfile.read_text().splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if "header" in rec:
                        continue
                    m[(rec["request_id"], rec["key"])] = rec
                seed_maps.append(m)
        arm_preds[arm_name] = seed_maps

    out: dict[str, Any] = {
        "tokenizer": "microsoft/xtremedistil-l6-h256-uncased (WordPiece)",
        "budgets_checked": [320, 448, 512],
        "zero_dev_reads": True,
        "datasets": {},
        "stage2_heldout_accuracy_by_truncation_bucket": {},
    }

    held_pair_len: dict[tuple[str, str], int] = {}
    held_evidence_lost_320: dict[tuple[str, str], bool] = {}

    for ds_name, paths in datasets.items():
        by_key_stats: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        all_stats: list[dict[str, Any]] = []
        slot_order = ("context", "observation", "journey", "facts", "persona", "memory", "world")
        slot_lens: dict[str, list[int]] = {s: [] for s in slot_order}
        slot_cum_end: dict[str, list[int]] = {s: [] for s in slot_order}
        n_situations = 0
        for p in paths:
            for line in p.read_text().splitlines():
                if not line.strip():
                    continue
                req = json.loads(line)
                n_situations += 1
                slots = D.canonical_slots(req, multi_role=True)
                cum = 0
                for sname in slot_order:
                    if sname in slots:
                        slen = _encode_len(f"{sname.capitalize()}: {slots[sname]}")
                        slot_lens[sname].append(slen)
                        cum += slen
                        slot_cum_end[sname].append(cum)
                    else:
                        slot_lens[sname].append(0)
                for q in req.get("questions", []):
                    key = q["key"]
                    base_key = key.split(".", 1)[0]
                    prim = q["primitive"]
                    prem_str = TN.build_premise_str(req, q=q, add_cues=True)
                    prem_len = _encode_len(prem_str)
                    flines = TN.extract_focus_lines(slots, q, max_lines=2)
                    flines_set = set(flines)

                    # Compute max option hypothesis length across all options for this question
                    qtext = q.get("text") or key.replace("_", " ")
                    opts = TN.options_of(q)
                    hyps = [
                        TN.encode_option_hypothesis(tok, qtext, otext, cls_id, sep_id, max_hyp=96)
                        for _, otext in opts
                    ]
                    max_hyp = max((len(h) for h in hyps), default=0)
                    full_len = 1 + prem_len + 1 + max_hyp + 1  # [CLS] prem [SEP] hyp [SEP]

                    # Check whether any question-overlapping slot line (>=2 token overlap) lies past
                    # the 320-token premise cutoff (320 - max_hyp - 3) AND was not promoted to Focus:
                    q_toks = TN._tok_set(q.get("text") or "") | TN._tok_set(key.replace(".", " ").replace("_", " "))
                    prem_budget_320 = max(0, 320 - max_hyp - 3)
                    prem_budget_512 = max(0, 512 - max_hyp - 3)

                    # Locate surviving premise prefix under 320 and 512 budgets
                    # Find which overlapping lines appear strictly after token cutoff in prem_str
                    overlapping_lines = []
                    for sname in ("context", "observation", "journey", "facts", "persona", "memory", "world"):
                        if sname not in slots:
                            continue
                        for raw_ln in slots[sname].splitlines():
                            ln = raw_ln.strip()
                            if len(ln) < 8:
                                continue
                            lt = TN._tok_set(ln)
                            if len(q_toks & lt) >= 2:
                                overlapping_lines.append(ln)
                    # Deduplicate overlapping lines preserving order
                    uniq_ov = list(dict.fromkeys(overlapping_lines))

                    # Count overlapping lines lost when truncating prem_str to prem_budget_320 / 512
                    lost_320 = 0
                    lost_512 = 0
                    if uniq_ov and full_len > 320:
                        prem_ids_full = TN._strip_special(tok.encode(prem_str).ids, cls_id, sep_id)
                        kept_320_str = tok.decode(prem_ids_full[:prem_budget_320]).lower()
                        kept_512_str = tok.decode(prem_ids_full[:prem_budget_512]).lower() if full_len > 512 else prem_str.lower()
                        for ln in uniq_ov:
                            if ln in flines_set:
                                continue  # promoted to Focus: at top of premise
                            ln_toks = TN._tok_set(ln)
                            if not ln_toks:
                                continue
                            # Check if <50% of this line's content tokens remain in kept prefix
                            if sum(1 for t in ln_toks if t in kept_320_str) < 0.5 * len(ln_toks):
                                lost_320 += 1
                            if full_len > 512 and sum(1 for t in ln_toks if t in kept_512_str) < 0.5 * len(ln_toks):
                                lost_512 += 1

                    row = {
                        "full_len": full_len,
                        "prem_len": prem_len,
                        "max_hyp": max_hyp,
                        "n_pairs": len(hyps),
                        "focus_n": len(flines),
                        "ov_lines": len(uniq_ov),
                        "lost_ov_320": lost_320,
                        "lost_ov_512": lost_512,
                    }
                    by_key_stats[base_key].append(row)
                    all_stats.append(row)
                    if ds_name == "stage2_heldout":
                        held_pair_len[(req["request_id"], key)] = full_len
                        held_evidence_lost_320[(req["request_id"], key)] = lost_320 > 0

        def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
            lens = np.array([r["full_len"] for r in rows], dtype=np.int64)
            ov_tot = sum(r["ov_lines"] for r in rows)
            lost320_tot = sum(r["lost_ov_320"] for r in rows)
            lost512_tot = sum(r["lost_ov_512"] for r in rows)
            return {
                "n_questions": len(rows),
                "mean_pairs": round(float(np.mean([r["n_pairs"] for r in rows])), 2),
                "tok_p50": int(np.percentile(lens, 50)),
                "tok_p90": int(np.percentile(lens, 90)),
                "tok_p95": int(np.percentile(lens, 95)),
                "tok_max": int(lens.max()),
                "trunc_rate_320": round(float((lens > 320).mean()), 4),
                "trunc_rate_448": round(float((lens > 448).mean()), 4),
                "trunc_rate_512": round(float((lens > 512).mean()), 4),
                "mean_dropped_320": round(float(np.maximum(lens - 320, 0).mean()), 1),
                "mean_dropped_512": round(float(np.maximum(lens - 512, 0).mean()), 1),
                "focus_hit_rate": round(float(np.mean([r["focus_n"] > 0 for r in rows])), 4),
                "ov_evidence_lines_total": ov_tot,
                "ov_evidence_lost_320_rate": round(lost320_tot / max(ov_tot, 1), 4),
                "ov_evidence_lost_512_rate": round(lost512_tot / max(ov_tot, 1), 4),
                "q_losing_evidence_320_rate": round(float(np.mean([r["lost_ov_320"] > 0 for r in rows])), 4),
            }

        slot_breakdown = {}
        for sname in slot_order:
            nz = np.array([x for x in slot_lens[sname] if x > 0], dtype=np.int64)
            ce = np.array(slot_cum_end[sname], dtype=np.int64)
            slot_breakdown[sname] = {
                "present_situations": int(len(nz)),
                "total_situations": n_situations,
                "mean_tokens_when_present": round(float(nz.mean()), 1) if len(nz) else 0.0,
                "p90_tokens_when_present": int(np.percentile(nz, 90)) if len(nz) else 0,
                "cum_end_p50": int(np.percentile(ce, 50)) if len(ce) else 0,
                "cum_end_gt_270_rate": round(float((ce > 270).mean()), 4) if len(ce) else 0.0,
                "cum_end_gt_460_rate": round(float((ce > 460).mean()), 4) if len(ce) else 0.0,
            }

        out["datasets"][ds_name] = {
            "overall": _summarize(all_stats),
            "slot_token_breakdown": slot_breakdown,
            "by_key": {k: _summarize(v) for k, v in sorted(by_key_stats.items())},
        }

    # Accuracy by truncation bucket on stage2_heldout-ergo-dat (ZERO dev reads)
    buckets = [
        ("le_320", lambda L: L <= 320),
        ("321_to_512", lambda L: 320 < L <= 512),
        ("gt_512", lambda L: L > 512),
    ]
    for arm_name, seed_maps in arm_preds.items():
        if not seed_maps:
            continue
        arm_res: dict[str, Any] = {"overall": {}, "by_key": {}}
        for bname, bfn in buckets:
            seed_accs = []
            n_items = 0
            for sm in seed_maps:
                hits = []
                for kpair, tgt in held_tgt_map.items():
                    if kpair not in sm or kpair not in held_pair_len:
                        continue
                    if not bfn(held_pair_len[kpair]):
                        continue
                    pred_bp = sm[kpair]["distribution_bp"]
                    pred_top = max(pred_bp.items(), key=lambda x: x[1])[0]
                    _, tgt_top = _target_is_split(tgt)
                    hits.append(1.0 if pred_top == tgt_top else 0.0)
                n_items = len(hits)
                if hits:
                    seed_accs.append(float(np.mean(hits)))
            arm_res["overall"][bname] = {
                "n": n_items,
                "mean_acc_3seed": round(float(np.mean(seed_accs)), 4) if seed_accs else None,
            }

        # Per base key on stage2_heldout (aggregates goal_status.*)
        all_keys = sorted({k.split(".", 1)[0] for _, k in held_tgt_map})
        for qk in all_keys:
            k_res = {}
            for bname, bfn in buckets:
                seed_accs = []
                n_items = 0
                for sm in seed_maps:
                    hits = []
                    for kpair, tgt in held_tgt_map.items():
                        if kpair[1].split(".", 1)[0] != qk or kpair not in sm or kpair not in held_pair_len:
                            continue
                        if not bfn(held_pair_len[kpair]):
                            continue
                        pred_top = max(sm[kpair]["distribution_bp"].items(), key=lambda x: x[1])[0]
                        _, tgt_top = _target_is_split(tgt)
                        hits.append(1.0 if pred_top == tgt_top else 0.0)
                    n_items = len(hits)
                    if hits:
                        seed_accs.append(float(np.mean(hits)))
                if n_items > 0:
                    k_res[bname] = {
                        "n": n_items,
                        "mean_acc_3seed": round(float(np.mean(seed_accs)), 4),
                    }
            # Also split by evidence_lost_320
            for flag_name, flag_val in [("evidence_kept_320", False), ("evidence_lost_320", True)]:
                seed_accs = []
                n_items = 0
                for sm in seed_maps:
                    hits = []
                    for kpair, tgt in held_tgt_map.items():
                        if kpair[1].split(".", 1)[0] != qk or kpair not in sm or kpair not in held_evidence_lost_320:
                            continue
                        if held_evidence_lost_320[kpair] != flag_val:
                            continue
                        pred_top = max(sm[kpair]["distribution_bp"].items(), key=lambda x: x[1])[0]
                        _, tgt_top = _target_is_split(tgt)
                        hits.append(1.0 if pred_top == tgt_top else 0.0)
                    n_items = len(hits)
                    if hits:
                        seed_accs.append(float(np.mean(hits)))
                if n_items > 0:
                    k_res[flag_name] = {
                        "n": n_items,
                        "mean_acc_3seed": round(float(np.mean(seed_accs)), 4),
                    }
            arm_res["by_key"][qk] = k_res
        out["stage2_heldout_accuracy_by_truncation_bucket"][arm_name] = arm_res

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "truncation_diagnostic.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_path}")
    for ds_name in ("stage2_train", "stage2_heldout", "eval_v1"):
        ov = out["datasets"][ds_name]["overall"]
        print(f"\n[{ds_name}] n={ov['n_questions']} p50={ov['tok_p50']} p90={ov['tok_p90']} p95={ov['tok_p95']} max={ov['tok_max']} | trunc@320={ov['trunc_rate_320']:.1%} @512={ov['trunc_rate_512']:.1%} | ev_lost@320={ov['ov_evidence_lost_320_rate']:.1%} @512={ov['ov_evidence_lost_512_rate']:.1%}")
        if ds_name == "stage2_heldout":
            for k, kv in out["datasets"][ds_name]["by_key"].items():
                print(f"  {k:22s} n={kv['n_questions']:3d} p50={kv['tok_p50']:4d} p90={kv['tok_p90']:4d} max={kv['tok_max']:4d} trunc@320={kv['trunc_rate_320']:5.1%} @512={kv['trunc_rate_512']:5.1%} ev_lost@320={kv['ov_evidence_lost_320_rate']:5.1%} focus={kv['focus_hit_rate']:5.1%}")
    print("\nHeldout accuracy by truncation bucket (dat_h256_ergo_da 3-seed mean):")
    for k, kv in out["stage2_heldout_accuracy_by_truncation_bucket"]["dat_h256_ergo_da"]["by_key"].items():
        parts = [f"{bn}={v['mean_acc_3seed']:.3f}(n={v['n']})" for bn, v in kv.items()]
        print(f"  {k:22s}: " + " | ".join(parts))
    return 0


# ---------------------------------------------------------------------------
# N5: Split-vote agreement & escalation ceiling diagnostic
# ---------------------------------------------------------------------------

def _load_target_map(path: pathlib.Path) -> dict[tuple[str, str], dict]:
    out = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if "targets" in rec:
            rid = rec["request_id"]
            for t in rec["targets"]:
                if t.get("eligible", True):
                    out[(rid, t["key"])] = t
        elif "key" in rec and rec.get("eligible", True):
            out[(rec["request_id"], rec["key"])] = rec
    return out


def _load_pred_map(paths: list[pathlib.Path]) -> dict[tuple[str, str], dict]:
    out = {}
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "header" in r:
                continue
            rid = r["request_id"]
            if "::" in rid:
                rid = rid.split("::", 1)[0]
            out[(rid, r["key"])] = r
    return out


def _pred_is_split(pred: dict) -> tuple[bool, str] | None:
    samples = [s for s in (pred.get("samples") or []) if isinstance(s, str) and s]
    if len(samples) < 2:
        return None
    counts = collections.Counter(samples)
    top = counts.most_common(1)[0][0]
    return (len(counts) > 1, top)


def _target_is_split(tgt: dict) -> tuple[bool, str]:
    votes = tgt.get("votes")
    if isinstance(votes, dict) and votes:
        is_sp = len([v for v in votes.values() if v > 0]) > 1
    elif isinstance(votes, list) and votes:
        is_sp = len([v for v in votes if v > 0]) > 1
    else:
        is_sp = bool(tgt.get("split_vote", False))
    bp = tgt["distribution_bp"]
    if isinstance(bp, dict):
        top = max(bp.items(), key=lambda x: x[1])[0]
    else:
        opts = tgt["options"]
        top = opts[int(np.argmax(bp))]
    return is_sp, top


def cmd_split_agreement(args: argparse.Namespace) -> int:
    ergo_preds = _load_pred_map([
        E2B / "rebalanced" / "stage2-train-should-speak.ergo.pred.jsonl",
        E2B / "rebalanced" / "stage2-heldout-should-speak.ergo.pred.jsonl",
        E2B / "rebalanced" / "stage2-all-choice3.ergo.pred.jsonl",
        E2B / "rebalanced" / "stage2-all-trust-shift.ergo.pred.jsonl",
    ])

    out: dict[str, Any] = {
        "zero_dev_reads": True,
        "qwen_vs_ergo_split_agreement": {},
        "stage2_heldout_model_escalation_audit": {},
    }

    for split_name, qwen_path in [
        ("stage2_train", E2B / "stage2-train.targets.jsonl"),
        ("stage2_heldout", E2B / "stage2-heldout.targets.jsonl"),
    ]:
        qmap = _load_target_map(qwen_path)
        by_key: dict[str, list[tuple[int, int, str, str]]] = collections.defaultdict(list)
        all_rows: list[tuple[int, int, str, str]] = []
        for kpair, qt in qmap.items():
            ep = ergo_preds.get(kpair)
            if ep is None:
                continue
            ep_res = _pred_is_split(ep)
            if ep_res is None:
                continue
            q_sp, q_top = _target_is_split(qt)
            e_sp, e_top = ep_res
            row = (int(q_sp), int(e_sp), q_top, e_top)
            by_key[kpair[1]].append(row)
            all_rows.append(row)

        def _agg(rows: list[tuple[int, int, str, str]]) -> dict[str, Any]:
            qa = [r[0] for r in rows]
            ea = [r[1] for r in rows]
            n = len(rows)
            if n == 0:
                return {"n": 0}
            tp = sum(1 for x, y in zip(qa, ea) if x == 1 and y == 1)
            both_unam = [r for r in rows if r[0] == 0 and r[1] == 0]
            either_sp = [r for r in rows if r[0] == 1 or r[1] == 1]
            return {
                "n_matched": n,
                "qwen_split_rate": round(sum(qa) / n, 4),
                "ergo_split_rate": round(sum(ea) / n, 4),
                "exact_split_agree": round(sum(1 for x, y in zip(qa, ea) if x == y) / n, 4),
                "cohens_kappa": round(_cohens_kappa(qa, ea), 4),
                "precision_qwen_on_ergo": round(tp / max(sum(qa), 1), 4),
                "recall_qwen_on_ergo": round(tp / max(sum(ea), 1), 4),
                "top1_answer_agree_all": round(sum(1 for r in rows if r[2] == r[3]) / n, 4),
                "top1_answer_agree_both_unanimous": round(
                    sum(1 for r in both_unam if r[2] == r[3]) / max(len(both_unam), 1), 4
                ),
                "top1_answer_agree_either_split": round(
                    sum(1 for r in either_sp if r[2] == r[3]) / max(len(either_sp), 1), 4
                ),
            }

        out["qwen_vs_ergo_split_agreement"][split_name] = {
            "overall": _agg(all_rows),
            "by_key": {k: _agg(v) for k, v in sorted(by_key.items())},
        }

    # Check existing model escalate_p on stage2-heldout-ergo-dat (zero dev reads)
    hmap = _load_target_map(E2B / "stage2-heldout-ergo-dat.targets.jsonl")
    for arm_dir in ["dat_h256_ergo_da-s0", "dat_xdistil384_lr1e4-s2"]:
        pfile = WEEK2_RUNS / arm_dir / "heldout-predictions-int8.jsonl"
        if not pfile.exists():
            continue
        pmap = _load_pred_map([pfile])
        y_split, s_esc, s_margin = [], [], []
        for kpair, tgt in hmap.items():
            pr = pmap.get(kpair)
            if pr is None:
                continue
            sp, _ = _target_is_split(tgt)
            bp = sorted(pr["distribution_bp"].values(), reverse=True)
            max_p = bp[0] / 10000.0 if bp else 0.0
            y_split.append(int(sp))
            s_esc.append(float(pr.get("escalate_p", 0.0)))
            s_margin.append(1.0 - max_p)
        yt = np.array(y_split, dtype=np.int64)
        se = np.array(s_esc, dtype=np.float64)
        sm = np.array(s_margin, dtype=np.float64)
        combo = 0.5 * se + 0.5 * sm
        out["stage2_heldout_model_escalation_audit"][arm_dir] = {
            "n": int(len(yt)),
            "split_base_rate": round(float(yt.mean()), 4),
            "escalate_head_auroc": round(_auroc_binary(yt, se), 4),
            "one_minus_max_p_auroc": round(_auroc_binary(yt, sm), 4),
            "combo_auroc": round(_auroc_binary(yt, combo), 4),
            "combo_at_95pct_recall": _rate_at_recall(yt, combo, 0.95),
            "escalate_head_at_95pct_recall": _rate_at_recall(yt, se, 0.95),
        }

    # Optional Part B: Ergo-vs-Ergo test-retest (strict K=3 vs K=3) + answer-token logprobs audit
    if args.retest_preds and args.retest_preds.exists():
        retest_map = _load_pred_map([args.retest_preds])
        by_key_rt: dict[str, list[tuple[int, int, str, str]]] = collections.defaultdict(list)
        all_rt: list[tuple[int, int, str, str]] = []
        lp_counts = []
        lp_answer_top1_probs = []
        lp_answer_entropies = []
        lp_answer_matched = 0
        total_cost_usd = 0.0
        for kpair, r2 in retest_map.items():
            u = r2.get("usage") or {}
            total_cost_usd += float(u.get("cost") or 0.0)
            if "logprobs_count" in u:
                lp_counts.append(int(u["logprobs_count"]))
            tail = u.get("logprobs_tail") or []
            opts_set = set((r2.get("distribution_bp") or {}).keys())
            samples2 = [s for s in (r2.get("samples") or []) if isinstance(s, str) and s]
            # Locate the actual option-ID answer token in logprobs_tail (ignoring JSON punctuation)
            if tail and samples2 and opts_set:
                last_ans = samples2[-1]
                # Walk backwards from end of tail to find the token emitting the start of last_ans
                ans_tok_rec = None
                for tok_rec in reversed(tail):
                    t_clean = (tok_rec.get("token") or "").strip().strip('"')
                    if t_clean and last_ans.startswith(t_clean) and len(t_clean) >= 2:
                        ans_tok_rec = tok_rec
                        break
                if ans_tok_rec is not None:
                    top_list = ans_tok_rec.get("top") or []
                    if top_list:
                        probs = [math.exp(float(lp)) for _, lp in top_list]
                        s_tot = sum(probs)
                        if s_tot > 0:
                            probs = [x / s_tot for x in probs]
                            ent = -sum(x * math.log(max(x, 1e-12)) for x in probs)
                            lp_answer_matched += 1
                            lp_answer_entropies.append(ent)
                            lp_answer_top1_probs.append(probs[0])

            r1 = ergo_preds.get(kpair)
            if r1 is None:
                continue
            # Require strict K=3 in BOTH runs so split-rate probabilities are apples-to-apples
            s1 = [s for s in (r1.get("samples") or []) if isinstance(s, str) and s]
            s2 = [s for s in (r2.get("samples") or []) if isinstance(s, str) and s]
            if len(s1) != 3 or len(s2) != 3:
                continue
            res1 = _pred_is_split(r1)
            res2 = _pred_is_split(r2)
            if res1 is None or res2 is None:
                continue
            row = (int(res1[0]), int(res2[0]), res1[1], res2[1])
            by_key_rt[kpair[1]].append(row)
            all_rt.append(row)

        def _agg_rt(rows: list[tuple[int, int, str, str]]) -> dict[str, Any]:
            a1 = [r[0] for r in rows]
            a2 = [r[1] for r in rows]
            n = len(rows)
            if n == 0:
                return {"n": 0}
            tp = sum(1 for x, y in zip(a1, a2) if x == 1 and y == 1)
            p_split = 0.5 * (sum(a1) + sum(a2)) / n
            # Empirical reliability of run1 split predicting run2 split:
            p_s2_given_s1 = tp / max(sum(a1), 1)
            fn = sum(1 for x, y in zip(a1, a2) if x == 0 and y == 1)
            p_s2_given_u1 = fn / max(n - sum(a1), 1)
            # Two-state oracle check: if run1's split indicator is the best observable signal,
            # recall = p(s1=1 | s2=1); to reach 95% recall you must flag all s1=1 plus fraction of s1=0
            recall_s1_alone = tp / max(sum(a2), 1)
            if recall_s1_alone >= 0.95:
                min_flag_rate = (0.95 / recall_s1_alone) * (sum(a1) / n)
            else:
                need_extra_pos = 0.95 * sum(a2) - tp
                extra_frac = min(1.0, need_extra_pos / max(fn, 1)) if fn > 0 else 1.0
                min_flag_rate = (sum(a1) + extra_frac * (n - sum(a1))) / n
            return {
                "n_matched": n,
                "run1_split_rate": round(sum(a1) / n, 4),
                "run2_split_rate": round(sum(a2) / n, 4),
                "mean_split_rate": round(p_split, 4),
                "exact_split_agree": round(sum(1 for x, y in zip(a1, a2) if x == y) / n, 4),
                "cohens_kappa": round(_cohens_kappa(a1, a2), 4),
                "p_split2_given_split1": round(p_s2_given_s1, 4),
                "p_split2_given_unam1": round(p_s2_given_u1, 4),
                "run1_split_recall_on_run2": round(recall_s1_alone, 4),
                "two_state_flag_rate_for_95pct_recall": round(min_flag_rate, 4),
                "two_state_mult_over_base": round(min_flag_rate / max(sum(a2) / n, 1e-6), 3),
                "top1_answer_agree": round(sum(1 for r in rows if r[2] == r[3]) / n, 4),
            }

        out["ergo_test_retest"] = {
            "retest_file": _rel(args.retest_preds),
            "retest_cost_usd": round(total_cost_usd, 4),
            "strict_k3_in_both_runs": True,
            "overall": _agg_rt(all_rt),
            "by_key": {k: _agg_rt(v) for k, v in sorted(by_key_rt.items())},
            "logprobs_probe": {
                "n_rows_with_logprobs_count": len(lp_counts),
                "n_rows_nonzero_logprobs": sum(1 for c in lp_counts if c > 0),
                "mean_logprobs_count": round(float(np.mean(lp_counts)), 1) if lp_counts else 0.0,
                "n_answer_tokens_matched": lp_answer_matched,
                "answer_token_entropy_p50": round(float(np.percentile(lp_answer_entropies, 50)), 4) if lp_answer_entropies else None,
                "answer_token_entropy_p90": round(float(np.percentile(lp_answer_entropies, 90)), 4) if lp_answer_entropies else None,
                "answer_token_top1_prob_p50": round(float(np.percentile(lp_answer_top1_probs, 50)), 4) if lp_answer_top1_probs else None,
                "answer_token_top1_prob_p10": round(float(np.percentile(lp_answer_top1_probs, 10)), 4) if lp_answer_top1_probs else None,
                "frac_answer_tokens_prob_lt_0_95": round(float(np.mean([p < 0.95 for p in lp_answer_top1_probs])), 4) if lp_answer_top1_probs else None,
                "frac_answer_tokens_prob_lt_0_99": round(float(np.mean([p < 0.99 for p in lp_answer_top1_probs])), 4) if lp_answer_top1_probs else None,
            },
        }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "split_vote_ceiling.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_path}")
    for sn, sv in out["qwen_vs_ergo_split_agreement"].items():
        ov = sv["overall"]
        print(f"\n[Qwen vs Ergo {sn}] n={ov['n_matched']} q_sp={ov['qwen_split_rate']:.3f} e_sp={ov['ergo_split_rate']:.3f} agree={ov['exact_split_agree']:.3f} kappa={ov['cohens_kappa']:.3f} top1_agree={ov['top1_answer_agree_all']:.3f}")
        for k, kv in sv["by_key"].items():
            print(f"  {k:20s} n={kv['n_matched']:3d} q_sp={kv['qwen_split_rate']:.3f} e_sp={kv['ergo_split_rate']:.3f} kappa={kv['cohens_kappa']:+.3f} top1={kv['top1_answer_agree_all']:.3f} (unam={kv['top1_answer_agree_both_unanimous']:.3f}, sp={kv['top1_answer_agree_either_split']:.3f})")
    if "ergo_test_retest" in out:
        rt = out["ergo_test_retest"]["overall"]
        print(f"\n[Ergo vs Ergo retest (strict K=3)] n={rt['n_matched']} sp1={rt['run1_split_rate']:.3f} sp2={rt['run2_split_rate']:.3f} kappa={rt['cohens_kappa']:+.3f} p(sp2|sp1)={rt['p_split2_given_split1']:.3f} p(sp2|u1)={rt['p_split2_given_unam1']:.3f} 2state@95%={rt['two_state_mult_over_base']:.2f}x top1={rt['top1_answer_agree']:.3f}")
        for k, kv in out["ergo_test_retest"]["by_key"].items():
            print(f"  {k:20s} n={kv['n_matched']:3d} sp1={kv['run1_split_rate']:.3f} sp2={kv['run2_split_rate']:.3f} kappa={kv['cohens_kappa']:+.3f} 2state@95%={kv['two_state_mult_over_base']:.2f}x top1={kv['top1_answer_agree']:.3f}")
        lp = out["ergo_test_retest"]["logprobs_probe"]
        print(f"[Answer-token logprobs probe] matched={lp['n_answer_tokens_matched']} p50_top1={lp['answer_token_top1_prob_p50']} p10_top1={lp['answer_token_top1_prob_p10']} frac<0.95={lp['frac_answer_tokens_prob_lt_0_95']} frac<0.99={lp['frac_answer_tokens_prob_lt_0_99']}")
    return 0


def cmd_make_retest_reqs(args: argparse.Namespace) -> int:
    rng = random.Random(args.seed)
    keys = ["should_speak", "dialogue_intent", "ambient_topic", "trust_shift"]
    per_key = args.per_key
    buckets: dict[str, list[dict]] = collections.defaultdict(list)

    # Pull from stage2-heldout requests matching keys that have prior Ergo predictions
    ergo_preds = _load_pred_map([
        E2B / "rebalanced" / "stage2-heldout-should-speak.ergo.pred.jsonl",
        E2B / "rebalanced" / "stage2-all-choice3.ergo.pred.jsonl",
        E2B / "rebalanced" / "stage2-all-trust-shift.ergo.pred.jsonl",
    ])

    for line in (E2B / "stage2-heldout.requests.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        req = json.loads(line)
        for q in req.get("questions", []):
            k = q["key"]
            if k not in keys:
                continue
            ep = ergo_preds.get((req["request_id"], k))
            if ep is None or _pred_is_split(ep) is None:
                continue
            single = dict(req)
            single["request_id"] = f"{req['request_id']}::{k}"
            single["questions"] = [q]
            buckets[k].append(single)

    chosen: list[dict] = []
    counts = {}
    for k in keys:
        items = buckets[k]
        rng.shuffle(items)
        sel = items[:per_key]
        counts[k] = len(sel)
        chosen.extend(sel)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for r in chosen:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(chosen)} single-question retest requests ({counts}) -> {args.out}")
    return 0


# ---------------------------------------------------------------------------
# N4: 3-Seed uniform weight soup & pairwise midpoint basin check + temp cal
# ---------------------------------------------------------------------------

def _collect_logits(model, rows: list[dict], batch: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import mlx.core as mx
    import train_nli as TN

    model.eval()
    n = len(rows)
    max_k = TN.MAX_OPTIONS
    logits_all = np.full((n, max_k), -1e9, dtype=np.float64)
    tgts_all = np.zeros((n, max_k), dtype=np.float64)
    masks_all = np.zeros((n, max_k), dtype=np.float64)
    for i in range(0, n, batch):
        sub = rows[i: i + batch]
        b = TN.collate_questions(sub)
        logits, _ = TN.forward_questions(model, b)
        mx.eval(logits)
        l_np = np.array(logits, dtype=np.float64)
        t_np = np.array(b["target"], dtype=np.float64)
        m_np = np.array(b["omask"], dtype=np.float64)
        k_sub = l_np.shape[1]
        logits_all[i: i + len(sub), :k_sub] = np.where(m_np > 0, l_np, -1e9)
        tgts_all[i: i + len(sub), :k_sub] = t_np
        masks_all[i: i + len(sub), :k_sub] = m_np
    return logits_all, tgts_all, masks_all


def _score_logits(logits: np.ndarray, tgts: np.ndarray, masks: np.ndarray, rows: list[dict], temps: dict[int, float] | None = None) -> dict[str, Any]:
    n = len(rows)
    prims = np.array([r["primitive"] for r in rows])
    nll = np.zeros(n)
    agree = np.zeros(n)
    mae_med = np.zeros(n)
    mae_arg = np.zeros(n)
    for i, r in enumerate(rows):
        k = len(r["option_ids"])
        t = temps.get(r["primitive"], 1.0) if temps else 1.0
        z = logits[i, :k] / t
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

    def _subset(idxs: np.ndarray) -> dict[str, Any]:
        out: dict[str, Any] = {"n": int(len(idxs))}
        p_nlls = []
        for nm, pid in D.PRIMITIVES.items():
            m = idxs[prims[idxs] == pid]
            if len(m) > 0:
                out[f"{nm}_nll"] = round(float(nll[m].mean()), 4)
                out[f"{nm}_agree"] = round(float(agree[m].mean()), 4)
                p_nlls.append(float(nll[m].mean()))
        s_m = idxs[prims[idxs] == 2]
        if len(s_m) > 0:
            out["score_mae_med"] = round(float(mae_med[s_m].mean()), 4)
            out["score_mae_argmax"] = round(float(mae_arg[s_m].mean()), 4)
        out["nll"] = round(float(nll[idxs].mean()), 4)
        out["select"] = round(float(np.mean(p_nlls)), 4) if p_nlls else 0.0
        # Macro acc over roles present
        by_role: dict[str, list[int]] = collections.defaultdict(list)
        for idx in idxs:
            by_role[rows[int(idx)].get("role", "unknown")].append(int(idx))
        out["macro_acc"] = round(float(np.mean([agree[v].mean() for v in by_role.values()])), 4)
        return out

    all_idx = np.arange(n)
    char_idx = np.array([i for i, r in enumerate(rows) if r.get("role") == "character"], dtype=np.int64)
    return {
        "all_5role": _subset(all_idx),
        "character_only": _subset(char_idx),
    }


def _fit_cv_temps(logits: np.ndarray, tgts: np.ndarray, masks: np.ndarray, rows: list[dict], folds: int = 5) -> dict[str, Any]:
    """5-fold situation-grouped CV per-primitive scalar temperature calibration on frozen val."""
    rids = sorted({r["request_id"] for r in rows})
    rng = random.Random(42)
    rng.shuffle(rids)
    rid_to_fold = {rid: idx % folds for idx, rid in enumerate(rids)}
    fold_ids = np.array([rid_to_fold[r["request_id"]] for r in rows])
    prims = np.array([r["primitive"] for r in rows])

    grid = np.exp(np.linspace(math.log(0.4), math.log(3.0), 81))
    cal_logits = np.copy(logits)
    learned_temps: dict[str, list[float]] = {nm: [] for nm in D.PRIMITIVES}

    for f in range(folds):
        tr = fold_ids != f
        va = fold_ids == f
        for nm, pid in D.PRIMITIVES.items():
            tr_idx = np.where(tr & (prims == pid))[0]
            va_idx = np.where(va & (prims == pid))[0]
            if len(tr_idx) == 0 or len(va_idx) == 0:
                continue
            best_t, best_nll = 1.0, float("inf")
            for t in grid:
                tot = 0.0
                for idx in tr_idx:
                    k = len(rows[int(idx)]["option_ids"])
                    z = logits[int(idx), :k] / t
                    z = z - z.max()
                    lp = z - np.log(np.exp(z).sum())
                    tot += -(tgts[int(idx), :k] * lp).sum()
                mean_n = tot / len(tr_idx)
                if mean_n < best_nll:
                    best_nll, best_t = mean_n, float(t)
            learned_temps[nm].append(best_t)
            for idx in va_idx:
                k = len(rows[int(idx)]["option_ids"])
                cal_logits[int(idx), :k] = logits[int(idx), :k] / best_t

    return {
        "mean_temps": {nm: round(float(np.mean(v)), 3) for nm, v in learned_temps.items() if v},
        "cv_metrics": _score_logits(cal_logits, tgts, masks, rows),
    }


def cmd_soup(args: argparse.Namespace) -> int:
    import bert_nli_mlx as B
    import mlx.core as mx
    import mlx.nn as nn
    import train_nli as TN

    held_tgts = [E2B / "stage2-heldout-ergo-dat.targets.jsonl", *RHE.HELD_TGTS[1:]]
    out: dict[str, Any] = {
        "zero_dev_reads": True,
        "frozen_val_sha256": {p.name: _sha256_file(p) for p in held_tgts},
        "families": {},
    }

    families = [
        ("dat_h256_ergo_da", "microsoft/xtremedistil-l6-h256-uncased"),
        ("dat_xdistil384_lr1e4", "microsoft/xtremedistil-l6-h384-uncased"),
    ]

    for fam_name, repo in families:
        print(f"\n=== Soup basin check: {fam_name} ({repo}) ===", flush=True)
        _, _, snap = B.load(repo, dtype=mx.float32)
        tok = B.tokenizer(snap)
        held_rows = TN.load_examples(RHE.HELD_REQS, held_tgts, tok, max_tokens=320, noul_paired=True)

        seed_weights: dict[int, dict[str, mx.array]] = {}
        seed_fp32_logits: dict[int, np.ndarray] = {}
        tgts_ref = masks_ref = None
        fam_res: dict[str, Any] = {"repo": repo, "seeds": {}, "midpoints": {}, "uniform_soup": {}, "prob_ensemble_3seed": {}}

        def _eval_weights(w_dict: dict[str, mx.array], do_int8: bool = False) -> tuple[dict[str, Any], np.ndarray, dict[str, Any] | None]:
            nonlocal tgts_ref, masks_ref
            nli, _, _ = B.load(repo, dtype=mx.float32)
            model = TN.PairwiseNLISystemOne(nli, dropout=0.0)
            model.load_weights(list(w_dict.items()))
            mx.eval(model.parameters())
            logits_fp32, tgts, masks = _collect_logits(model, held_rows)
            tgts_ref, masks_ref = tgts, masks
            fp32_m = _score_logits(logits_fp32, tgts, masks, held_rows)
            int8_m = None
            if do_int8:
                model.nli.set_dtype(mx.float16)
                B.quantize(model.nli, 8)
                mx.eval(model.parameters())
                logits_q, _, _ = _collect_logits(model, held_rows)
                int8_m = _score_logits(logits_q, tgts, masks, held_rows)
            mx.clear_cache()
            return fp32_m, logits_fp32, int8_m

        for s in (0, 1, 2):
            wpath = WEEK2_RUNS / f"{fam_name}-s{s}" / "best.safetensors"
            w = mx.load(str(wpath))
            w_f32 = {k: v.astype(mx.float32) for k, v in w.items()}
            seed_weights[s] = w_f32
            fp32_m, l_fp32, int8_m = _eval_weights(w_f32, do_int8=True)
            seed_fp32_logits[s] = l_fp32
            cv_cal = _fit_cv_temps(l_fp32, tgts_ref, masks_ref, held_rows)
            fam_res["seeds"][f"s{s}"] = {
                "fp32": fp32_m,
                "int8": int8_m,
                "fp32_temp_cal_5fold_cv": cv_cal,
            }
            print(
                f"  s{s} FP32 5-role select={fp32_m['all_5role']['select']:.4f} "
                f"(char select={fp32_m['character_only']['select']:.4f}, char choice={fp32_m['character_only']['choice_agree']:.4f}, "
                f"char mae={fp32_m['character_only']['score_mae_med']:.4f}) | "
                f"tempCV 5-role={cv_cal['cv_metrics']['all_5role']['select']:.4f} T={cv_cal['mean_temps']}",
                flush=True,
            )

        # Pairwise midpoints: barrier = mid_select - 0.5*(si_select + sj_select)
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            w_mid = {k: 0.5 * (seed_weights[i][k] + seed_weights[j][k]) for k in seed_weights[0]}
            mid_m, _, _ = _eval_weights(w_mid, do_int8=False)
            ep_5 = 0.5 * (fam_res["seeds"][f"s{i}"]["fp32"]["all_5role"]["select"] + fam_res["seeds"][f"s{j}"]["fp32"]["all_5role"]["select"])
            ep_c = 0.5 * (fam_res["seeds"][f"s{i}"]["fp32"]["character_only"]["select"] + fam_res["seeds"][f"s{j}"]["fp32"]["character_only"]["select"])
            barrier_5 = round(mid_m["all_5role"]["select"] - ep_5, 4)
            barrier_c = round(mid_m["character_only"]["select"] - ep_c, 4)
            fam_res["midpoints"][f"s{i}_s{j}"] = {
                "fp32": mid_m,
                "barrier_5role_select": barrier_5,
                "barrier_char_select": barrier_c,
                "same_basin_5role": barrier_5 <= 0.0,
            }
            print(
                f"  mid(s{i},s{j}) 5-role select={mid_m['all_5role']['select']:.4f} (barrier={barrier_5:+.4f}) | "
                f"char select={mid_m['character_only']['select']:.4f} (barrier={barrier_c:+.4f})",
                flush=True,
            )

        # 3-seed uniform weight soup
        w_soup = {k: (seed_weights[0][k] + seed_weights[1][k] + seed_weights[2][k]) / 3.0 for k in seed_weights[0]}
        soup_fp32, soup_logits, soup_int8 = _eval_weights(w_soup, do_int8=True)
        soup_cal = _fit_cv_temps(soup_logits, tgts_ref, masks_ref, held_rows)
        mean_ep_5 = float(np.mean([fam_res["seeds"][f"s{s}"]["fp32"]["all_5role"]["select"] for s in (0, 1, 2)]))
        mean_ep_c = float(np.mean([fam_res["seeds"][f"s{s}"]["fp32"]["character_only"]["select"] for s in (0, 1, 2)]))
        fam_res["uniform_soup"] = {
            "fp32": soup_fp32,
            "int8": soup_int8,
            "fp32_temp_cal_5fold_cv": soup_cal,
            "delta_vs_seed_mean_5role_select": round(soup_fp32["all_5role"]["select"] - mean_ep_5, 4),
            "delta_vs_seed_mean_char_select": round(soup_fp32["character_only"]["select"] - mean_ep_c, 4),
        }
        print(
            f"  SOUP FP32 5-role select={soup_fp32['all_5role']['select']:.4f} (delta={soup_fp32['all_5role']['select'] - mean_ep_5:+.4f}) "
            f"| INT8 5-role={soup_int8['all_5role']['select']:.4f} | char choice={soup_int8['character_only']['choice_agree']:.4f} "
            f"noul={soup_int8['character_only']['noul_agree']:.4f} mae={soup_int8['character_only']['score_mae_med']:.4f}",
            flush=True,
        )

        # Probability ensemble reference (average softmax probs -> log probs)
        ens_lp = np.full_like(seed_fp32_logits[0], -1e9)
        for idx, r in enumerate(held_rows):
            k = len(r["option_ids"])
            ps = []
            for s in (0, 1, 2):
                z = seed_fp32_logits[s][idx, :k]
                z = z - z.max()
                p = np.exp(z)
                ps.append(p / p.sum())
            p_avg = np.mean(ps, axis=0)
            ens_lp[idx, :k] = np.log(np.maximum(p_avg, 1e-12))
        ens_m = _score_logits(ens_lp, tgts_ref, masks_ref, held_rows)
        fam_res["prob_ensemble_3seed"] = {"fp32": ens_m}
        print(
            f"  PROB-ENS 5-role select={ens_m['all_5role']['select']:.4f} | char choice={ens_m['character_only']['choice_agree']:.4f} "
            f"noul={ens_m['character_only']['noul_agree']:.4f} mae={ens_m['character_only']['score_mae_med']:.4f}",
            flush=True,
        )

        out["families"][fam_name] = fam_res

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "soup_basin_check.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nWrote {out_path}")
    return 0


# ---------------------------------------------------------------------------
# N3: Free 25% / 50% / 100% situation-grouped frozen-val learning curve
# ---------------------------------------------------------------------------

def _write_situation_subset(
    req_paths: list[pathlib.Path],
    tgt_paths: list[pathlib.Path],
    frac: float,
    out_dir: pathlib.Path,
    seed: int = 2026,
) -> tuple[list[pathlib.Path], list[pathlib.Path], dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    sub_reqs: list[pathlib.Path] = []
    sub_tgts: list[pathlib.Path] = []
    stats: dict[str, Any] = {}

    for idx, (rp, tp) in enumerate(zip(req_paths, tgt_paths)):
        reqs = [json.loads(line) for line in rp.read_text().splitlines() if line.strip()]
        tgts = [json.loads(line) for line in tp.read_text().splitlines() if line.strip()]
        rids = [r["request_id"] for r in reqs]
        uniq_rids = list(dict.fromkeys(rids))
        shuffled = list(uniq_rids)
        rng.shuffle(shuffled)
        keep_n = max(1, int(round(len(shuffled) * frac)))
        keep_set = set(shuffled[:keep_n])

        k_reqs = [r for r in reqs if r["request_id"] in keep_set]
        k_tgts = [t for t in tgts if t["request_id"] in keep_set]

        # Preserve exact filename stem (e.g. companion-train.requests.jsonl) inside an indexed
        # subdirectory so train_nli.py's rp.stem.split('-')[0] role inference matches 100% identically.
        slot_dir = out_dir / f"src_{idx:02d}"
        slot_dir.mkdir(parents=True, exist_ok=True)
        out_r = slot_dir / rp.name
        out_t = slot_dir / tp.name
        out_r.write_text("".join(json.dumps(r) + "\n" for r in k_reqs))
        out_t.write_text("".join(json.dumps(t) + "\n" for t in k_tgts))
        sub_reqs.append(out_r)
        sub_tgts.append(out_t)
        stats[f"src_{idx:02d}/{rp.name}"] = {
            "situations_total": len(uniq_rids),
            "situations_kept": len(keep_set),
            "targets_kept": len(k_tgts),
        }
    return sub_reqs, sub_tgts, stats


def cmd_learning_curve(args: argparse.Namespace) -> int:
    stage2_tr_dat = E2B / "stage2-train-ergo-dat.targets.jsonl"
    stage2_he_dat = E2B / "stage2-heldout-ergo-dat.targets.jsonl"
    full_train_tgts = [stage2_tr_dat, *RHE.TRAIN_TGTS[1:]]
    held_tgts = [stage2_he_dat, *RHE.HELD_TGTS[1:]]

    runs_root = OUT_DIR / "runs"
    splits_root = runs_root / "lc_splits"
    fracs = [0.25, 0.50, 1.00]
    seeds = args.seeds

    out: dict[str, Any] = {
        "zero_dev_reads": True,
        "backbone": "microsoft/xtremedistil-l6-h256-uncased",
        "frozen_val_sha256": {p.name: _sha256_file(p) for p in held_tgts},
        "std_ddof": 1,
        "seeds": seeds,
        "fractions": {},
    }

    for frac in fracs:
        tag = f"f{int(round(frac * 100)):03d}"
        if frac < 1.0:
            tr_reqs, tr_tgts, split_stats = _write_situation_subset(
                RHE.TRAIN_REQS, full_train_tgts, frac, splits_root / tag, seed=2026
            )
        else:
            tr_reqs, tr_tgts, split_stats = RHE.TRAIN_REQS, full_train_tgts, {"source": "full_100pct_dat_h256_ergo_da"}

        seed_recs = []
        for sd in seeds:
            if frac == 1.0 and (WEEK2_RUNS / f"dat_h256_ergo_da-s{sd}" / "summary.json").exists():
                rdir = WEEK2_RUNS / f"dat_h256_ergo_da-s{sd}"
                print(f"[reuse 100%] {rdir}", flush=True)
            else:
                rdir = runs_root / f"lc_h256_{tag}-s{sd}"
                if not (rdir / "summary.json").exists():
                    cmd = [
                        sys.executable,
                        str(ROOT / "system-one" / "train_nli.py"),
                        "--repo", "microsoft/xtremedistil-l6-h256-uncased",
                        "--out", str(rdir),
                        "--train-requests", *[str(p) for p in tr_reqs],
                        "--train-targets", *[str(p) for p in tr_tgts],
                        "--held-requests", *[str(p) for p in RHE.HELD_REQS],
                        "--held-targets", *[str(p) for p in held_tgts],
                        "--max-tokens", "320",
                        "--epochs", "6",
                        "--batch", "16",
                        "--lr", "1e-4",
                        "--weight-decay", "0.05",
                        "--dropout", "0.1",
                        "--score-weight", "1.4",
                        "--emd-weight", "0.15",
                        "--esc-weight", "0.2",
                        "--label-smooth", "0.0",
                        "--noul-paired",
                        "--small-head-init",
                        "--freeze-emb",
                        "--balance-roles",
                        "--role-max-mult", "3",
                        "--bf16",
                        "--quant-bits", "8",
                        "--seed", str(sd),
                    ]
                    print(f"\n>>> LC frac={frac:.0%} seed={sd} -> {rdir}", flush=True)
                    subprocess.run(cmd, check=True)
                else:
                    print(f"[skip] {rdir}", flush=True)

            sj = json.loads((rdir / "summary.json").read_text())
            hq = sj["heldout_quant"]
            by_role = hq.get("by_role", {})
            macro_acc = float(np.mean([v["agree"] for v in by_role.values()])) if by_role else 0.0
            char_role = by_role.get("character", {})
            by_key = hq.get("by_key", {})
            rec = {
                "seed": sd,
                "train_rows": sj["train_rows"],
                "best_epoch": sj["best_epoch"],
                "val_5role_select_nll": round(hq["select"], 4),
                "val_5role_macro_acc": round(macro_acc, 4),
                "val_5role_choice_agree": round(hq["choice_agree"], 4),
                "val_5role_noul_agree": round(hq["noul_agree"], 4),
                "val_5role_score_mae": round(hq.get("score_mae", 0.0), 4),
                "val_char_agree": round(char_role.get("agree", 0.0), 4),
                "val_char_nll": round(char_role.get("nll", 0.0), 4),
                "key_agree": {
                    k: round(by_key[k]["agree"], 4)
                    for k in ("dialogue_intent", "ambient_topic", "commit_flag", "goal_status", "should_speak", "trust_shift", "next_action")
                    if k in by_key
                },
                "key_nll": {
                    k: round(by_key[k]["nll"], 4)
                    for k in ("dialogue_intent", "ambient_topic", "commit_flag", "goal_status", "should_speak", "trust_shift", "next_action")
                    if k in by_key
                },
            }
            seed_recs.append(rec)

        def _ms(vals: list[float]) -> dict[str, float]:
            arr = np.array(vals, dtype=np.float64)
            sd_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            return {"mean": round(float(arr.mean()), 4), "std": round(sd_v, 4)}

        key_summary = {}
        for k in ("dialogue_intent", "ambient_topic", "commit_flag", "goal_status", "should_speak", "trust_shift", "next_action"):
            vals = [r["key_agree"][k] for r in seed_recs if k in r["key_agree"]]
            if vals:
                key_summary[k] = _ms(vals)

        out["fractions"][tag] = {
            "frac": frac,
            "train_rows_per_run": seed_recs[0]["train_rows"],
            "split_stats": split_stats,
            "seeds": seed_recs,
            "summary": {
                "val_5role_select_nll": _ms([r["val_5role_select_nll"] for r in seed_recs]),
                "val_5role_macro_acc": _ms([r["val_5role_macro_acc"] for r in seed_recs]),
                "val_5role_choice_agree": _ms([r["val_5role_choice_agree"] for r in seed_recs]),
                "val_5role_noul_agree": _ms([r["val_5role_noul_agree"] for r in seed_recs]),
                "val_5role_score_mae": _ms([r["val_5role_score_mae"] for r in seed_recs]),
                "val_char_agree": _ms([r["val_char_agree"] for r in seed_recs]),
                "val_char_nll": _ms([r["val_char_nll"] for r in seed_recs]),
                "key_agree": key_summary,
            },
        }

    # Explicit kill-criterion check: 50% -> 100% NLL delta
    nll_25 = out["fractions"]["f025"]["summary"]["val_5role_select_nll"]["mean"]
    nll_50 = out["fractions"]["f050"]["summary"]["val_5role_select_nll"]["mean"]
    nll_100 = out["fractions"]["f100"]["summary"]["val_5role_select_nll"]["mean"]
    char_nll_50 = out["fractions"]["f050"]["summary"]["val_char_nll"]["mean"]
    char_nll_100 = out["fractions"]["f100"]["summary"]["val_char_nll"]["mean"]
    out["kill_criterion_check"] = {
        "delta_25_to_50_5role_select_nll": round(nll_50 - nll_25, 4),
        "delta_50_to_100_5role_select_nll": round(nll_100 - nll_50, 4),
        "delta_50_to_100_char_nll": round(char_nll_100 - char_nll_50, 4),
        "passes_0_01_nll_threshold": (nll_50 - nll_100) >= 0.01,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "learning_curve.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nWrote {out_path}")
    for tag in ("f025", "f050", "f100"):
        s = out["fractions"][tag]["summary"]
        print(
            f"  {tag} (train_rows={out['fractions'][tag]['train_rows_per_run']:4d}): "
            f"5-role select={s['val_5role_select_nll']['mean']:.4f}±{s['val_5role_select_nll']['std']:.4f} "
            f"macro={s['val_5role_macro_acc']['mean']:.4f} "
            f"choice={s['val_5role_choice_agree']['mean']:.4f} "
            f"noul={s['val_5role_noul_agree']['mean']:.4f} "
            f"mae={s['val_5role_score_mae']['mean']:.4f} | "
            f"char_acc={s['val_char_agree']['mean']:.4f} char_nll={s['val_char_nll']['mean']:.4f}"
        )
    print("Kill criterion:", out["kill_criterion_check"])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("truncation")
    sa = sub.add_parser("split-agreement")
    sa.add_argument("--retest-preds", type=pathlib.Path, default=None)
    mr = sub.add_parser("make-retest-reqs")
    mr.add_argument("--per-key", type=int, default=75)
    mr.add_argument("--seed", type=int, default=2026)
    mr.add_argument("--out", type=pathlib.Path, default=OUT_DIR / "runs" / "stage2-heldout-retest300.requests.jsonl")
    sub.add_parser("soup")
    lc = sub.add_parser("learning-curve")
    lc.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    if args.cmd == "truncation":
        return cmd_truncation(args)
    if args.cmd == "split-agreement":
        return cmd_split_agreement(args)
    if args.cmd == "make-retest-reqs":
        return cmd_make_retest_reqs(args)
    if args.cmd == "soup":
        return cmd_soup(args)
    if args.cmd == "learning-curve":
        return cmd_learning_curve(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
