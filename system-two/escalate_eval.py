"""System One -> Local System Two escalation evaluation via ArkavoMetalRuntime (plan §8 Friday, §8.2).

1. Evaluates System One (`multi-simattn-bal-s1`) escalation quality on the full 1,931-question
   character dev set (503 teacher split votes = 26.05% ambiguity base rate):
   - Escalation AUROC / AUPRC on ambiguity (`contested` split votes)
   - Escalation rate at >= 95% recall vs the <= 1.3x base-rate cap (~33.9%)
   - Selective accuracy vs coverage on the 1,428 unanimous items
2. Runs local offline System Two natively on Apple Silicon via `arkavo-agent --gguf`
   (receiving text-rendered structured state from `evaluation/decision_eval/render.py`) on
   the **exact unanimous items System One escalates**, measuring:
   - Escalation benefit: System Two accuracy vs System One accuracy on escalated unanimous items
     (paired bootstrap 95% CIs; nothing claimed on split-vote items)
   - Tiered System One + System Two accuracy across all 1,428 unanimous items
   - Real TTFT (ms) and whole-decision turn latency (ms) on ArkavoMetalRuntime.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import statistics
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation" / "decision_eval"))
sys.path.insert(0, str(ROOT / "world-model"))

import predictor as pr  # noqa: E402
import render as rdr  # noqa: E402

SCORE_LEVELS = {"much_less": -2, "less": -1, "same": 0, "more": 1, "much_more": 2}
TURN_RE = re.compile(r"turn\s+\d+:\s+(\d+)\s+tok\s+in\s+(\d+)\s+ms.*ttft=(\d+)\s+ms")


def compute_auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    n_pos = int((y == 1).sum())
    order = np.argsort(-scores)
    y_s = y[order]
    tp = np.cumsum(y_s == 1)
    fp = np.cumsum(y_s == 0)
    prec = tp / np.maximum(1, tp + fp)
    return round(float(np.sum(prec[y_s == 1]) / max(1, n_pos)), 4)


def recall_operating_point(y_true: np.ndarray, scores: np.ndarray, target_recall: float = 0.95) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    order = np.argsort(-s)
    y_s = y[order]
    s_s = s[order]
    tp = np.cumsum(y_s == 1)
    rec = tp / max(1, n_pos)
    idx = min(len(y) - 1, int(np.searchsorted(rec, target_recall)))
    esc_rate = float((idx + 1) / len(y))
    base_rate = float(n_pos / len(y))
    return {
        "target_recall": target_recall,
        "achieved_recall": round(float(rec[idx]), 4),
        "threshold": round(float(s_s[idx]), 5),
        "escalation_rate": round(esc_rate, 4),
        "base_rate": round(base_rate, 4),
        "ratio_to_base_rate": round(esc_rate / max(1e-9, base_rate), 3),
        "meets_1_3x_cap": esc_rate <= 1.3 * base_rate,
    }


def load_dev_items(
    req_path: pathlib.Path,
    key_path: pathlib.Path,
    pred_path: pathlib.Path,
) -> tuple[dict[str, dict], list[dict[str, Any]]]:
    reqs = {}
    for line in req_path.read_text().splitlines():
        if line.strip():
            obj = json.loads(line)
            reqs[obj["request_id"]] = obj

    keys: dict[tuple[str, str], dict] = {}
    for line in key_path.read_text().splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        rid = obj["request_id"]
        for q in obj["questions"]:
            keys[(rid, q["key"])] = q

    items: list[dict[str, Any]] = []
    for line in pred_path.read_text().splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if "header" in obj:
            continue
        rid, qk = obj["request_id"], obj["key"]
        k = keys[(rid, qk)]
        req = reqs[rid]
        q_spec = next(x for x in req["questions"] if x["key"] == qk)
        dist_bp = obj["distribution_bp"]
        top_opt = max(dist_bp.items(), key=lambda kv: (kv[1], kv[0]))[0]
        max_p = max(dist_bp.values()) / 10000.0
        probs = [v / 10000.0 for v in dist_bp.values() if v > 0]
        ent = -sum(p * math.log(p) for p in probs) / max(1e-9, math.log(max(2, len(dist_bp))))

        is_split = bool(k.get("unscored") or k.get("ambiguity") == "contested")
        best = k.get("best")
        acceptable = set(k.get("acceptable") or ([best] if best is not None else []))
        if is_split:
            correct = None
        elif q_spec["primitive"] == "choice":
            correct = top_opt in acceptable
        else:
            correct = top_opt == best
        mae = None
        if not is_split and q_spec["primitive"] == "score":
            mae = abs(SCORE_LEVELS[top_opt] - SCORE_LEVELS[best])

        items.append(
            {
                "request_id": rid,
                "key": qk,
                "primitive": q_spec["primitive"],
                "is_split": is_split,
                "best": best,
                "acceptable": sorted(acceptable),
                "s1_choice": top_opt,
                "s1_correct": correct,
                "s1_mae": mae,
                "s1_max_p": max_p,
                "s1_uncert": 1.0 - max_p,
                "s1_norm_entropy": ent,
                "s1_escalate_p": float(obj.get("escalate_p", 0.0)),
                "s1_dist_bp": dist_bp,
            }
        )
    return reqs, items


def make_single_line_prompt(req: dict[str, Any], q_keys: list[str], max_chars: int = 3800) -> str:
    sub_req = dict(req)
    sub_req["questions"] = [q for q in req["questions"] if q["key"] in set(q_keys)]
    text = rdr.render(sub_req)
    # Trim very long middle slots if needed so prompt stays comfortably under E2B's 1536-token stateCap
    if len(text) > max_chars:
        q_split = text.rfind("\nQuestions:\n")
        if q_split > 0:
            q_part = text[q_split:]
            ctx_budget = max(800, max_chars - len(q_part) - 20)
            text = text[:ctx_budget] + " ... " + q_part
    keys_hint = ", ".join(f'"{k}": "<option_id>"' for k in q_keys)
    instr = f' Reply ONLY with a single JSON object {{"answers": {{{keys_hint}}}}} using exact option ids. No markdown or explanation.'
    flat = " | ".join(line.strip() for line in text.splitlines() if line.strip())
    return flat + instr


def extract_json_answers(raw_text: str, q_keys: list[str], allowed_by_key: dict[str, set[str]]) -> dict[str, str]:
    # Strip <think>...</think> if present and find first JSON object
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.S)
    # Scan for outermost {...}
    out: dict[str, str] = {}
    for m in re.finditer(r"\{.*\}", cleaned, flags=re.S):
        try:
            obj = json.loads(m.group(0))
        except Exception:
            continue
        ans = obj.get("answers", obj) if isinstance(obj, dict) else {}
        if isinstance(ans, dict):
            for k in q_keys:
                if k in ans and str(ans[k]) in allowed_by_key[k]:
                    out[k] = str(ans[k])
            if out:
                return out
    # Fallback: key-value regex for partial JSON
    for k in q_keys:
        for opt in sorted(allowed_by_key[k], key=len, reverse=True):
            if re.search(rf'"{re.escape(k)}"\s*:\s*"{re.escape(opt)}"', cleaned):
                out[k] = opt
                break
    return out


def paired_diff_ci(s1_vals: np.ndarray, s2_vals: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    diff = s2_vals.astype(np.float64) - s1_vals.astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "s1_mean": round(float(s1_vals.mean()), 4),
        "s2_mean": round(float(s2_vals.mean()), 4),
        "delta": round(float(diff.mean()), 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "n": int(len(diff)),
    }


def eval_arkavo_agent_s2(
    arm_name: str,
    agent_bin: pathlib.Path,
    gguf_path: pathlib.Path,
    reqs: dict[str, dict],
    all_items: list[dict[str, Any]],
    escalated_items: list[dict[str, Any]],
    max_situations: int | None = None,
) -> dict[str, Any]:
    by_req: dict[str, list[dict[str, Any]]] = {}
    for it in escalated_items:
        by_req.setdefault(it["request_id"], []).append(it)

    req_entries = list(by_req.items())
    if max_situations is not None:
        req_entries = req_entries[:max_situations]
    evaluated_items = [it for _, qs in req_entries for it in qs]

    system_prompt = (
        "You are System Two making structured decisions from the given situation. "
        "Do NOT call any tools. Reply ONLY with compact JSON {\"answers\": {key: option_id}}."
    )
    cmd = [
        str(agent_bin),
        "--gguf", str(gguf_path),
        "--system", system_prompt,
    ]
    print(f"\nRunning local System Two ({arm_name}, {gguf_path.name}) on {len(req_entries)} situations ({len(evaluated_items)} escalated unanimous questions)...", flush=True)

    prompts = []
    allowed_maps = []
    for rid, q_items in req_entries:
        q_keys = [x["key"] for x in q_items]
        req = reqs[rid]
        prompts.append(make_single_line_prompt(req, q_keys))
        allowed_by_key = {
            q["key"]: {oid for oid, _ in rdr.options_of(q)}
            for q in req["questions"]
            if q["key"] in set(q_keys)
        }
        allowed_maps.append((rid, q_keys, allowed_by_key))

    # Feed all independent episodes to one resident arkavo-agent session (batch stdin -> zero model reload overhead!)
    stdin_blob = "\n".join(prompts) + "\n\n"
    t0 = time.perf_counter()
    timed_out = False
    try:
        proc = subprocess.run(
            cmd,
            input=stdin_blob,
            text=True,
            capture_output=True,
            timeout=300,
        )
        combined = proc.stdout + "\n" + proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        out_b = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_b = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        combined = out_b + "\n" + err_b
    wall_s = time.perf_counter() - t0

    # Split output by `episode:` markers
    chunks = combined.split("episode: ")
    episode_outputs = chunks[1:]  # skip startup banner

    # Only score items whose episode actually completed (handles partial timeout cleanly)
    n_completed_eps = min(len(allowed_maps), len(episode_outputs))
    evaluated_items = [it for _, qs in req_entries[:n_completed_eps] for it in qs]

    s2_answers: dict[tuple[str, str], str] = {}
    turn_ms_list: list[float] = []
    ttft_ms_list: list[float] = []
    valid_count = 0

    for (rid, q_keys, allowed_by_key), ep_out in zip(allowed_maps[:n_completed_eps], episode_outputs[:n_completed_eps]):
        # Remove the echoed prompt line (first line)
        body_lines = ep_out.splitlines()[1:]
        body = "\n".join(body_lines)
        m_turn = TURN_RE.search(body)
        if m_turn:
            turn_ms_list.append(float(m_turn.group(2)))
            ttft_ms_list.append(float(m_turn.group(3)))
        ans = extract_json_answers(body, q_keys, allowed_by_key)
        for qk in q_keys:
            if qk in ans:
                s2_answers[(rid, qk)] = ans[qk]
                valid_count += 1

    print(
        f"  [{arm_name}] finished in {wall_s:.1f}s (completed_eps={n_completed_eps}/{len(req_entries)}, timed_out={timed_out}): "
        f"valid={valid_count}/{len(evaluated_items)} "
        f"({100.0*valid_count/max(1,len(evaluated_items)):.1f}%) "
        f"ttft_p50={statistics.median(ttft_ms_list) if ttft_ms_list else 0:.0f} ms "
        f"turn_p50={statistics.median(turn_ms_list) if turn_ms_list else 0:.0f} ms",
        flush=True,
    )

    # Score escalation benefit strictly on evaluated unanimous escalated items
    esc_s1_acc, esc_s2_acc = [], []
    choice_s1, choice_s2 = [], []
    noul_s1, noul_s2 = [], []
    score_s1_mae, score_s2_mae = [], []
    valid_only_s1, valid_only_s2 = [], []

    for it in evaluated_items:
        k = (it["request_id"], it["key"])
        has_valid = k in s2_answers
        s2_ch = s2_answers.get(k, it["s1_choice"])  # fallback to System One if System Two emitted invalid output
        s1_ok = 1.0 if it["s1_correct"] else 0.0
        s2_is_ok = (s2_ch in it["acceptable"]) if it["primitive"] == "choice" else (s2_ch == it["best"])
        s2_ok = 1.0 if s2_is_ok else 0.0
        esc_s1_acc.append(s1_ok)
        esc_s2_acc.append(s2_ok)
        if has_valid:
            valid_only_s1.append(s1_ok)
            valid_only_s2.append(s2_ok)
        if it["primitive"] == "choice":
            choice_s1.append(s1_ok)
            choice_s2.append(s2_ok)
        elif it["primitive"] == "noul":
            noul_s1.append(s1_ok)
            noul_s2.append(s2_ok)
        elif it["primitive"] == "score":
            score_s1_mae.append(float(it["s1_mae"]))
            score_s2_mae.append(float(abs(SCORE_LEVELS.get(s2_ch, 0) - SCORE_LEVELS[it["best"]])))

    # Tiered full-dev combined score over ALL 1,428 unanimous items
    esc_set = {(it["request_id"], it["key"]) for it in evaluated_items}
    unanimous = [it for it in all_items if not it["is_split"]]
    tier_choice_s1, tier_choice_comb = [], []
    tier_noul_s1, tier_noul_comb = [], []
    tier_score_s1, tier_score_comb = [], []
    for it in unanimous:
        k = (it["request_id"], it["key"])
        ch = s2_answers.get(k, it["s1_choice"]) if k in esc_set else it["s1_choice"]
        s1_ok = 1.0 if it["s1_correct"] else 0.0
        c_is_ok = (ch in it["acceptable"]) if it["primitive"] == "choice" else (ch == it["best"])
        c_ok = 1.0 if c_is_ok else 0.0
        if it["primitive"] == "choice":
            tier_choice_s1.append(s1_ok)
            tier_choice_comb.append(c_ok)
        elif it["primitive"] == "noul":
            tier_noul_s1.append(s1_ok)
            tier_noul_comb.append(c_ok)
        elif it["primitive"] == "score":
            tier_score_s1.append(float(it["s1_mae"]))
            tier_score_comb.append(float(abs(SCORE_LEVELS.get(ch, 0) - SCORE_LEVELS[it["best"]])))

    def stats(xs: list[float]) -> dict[str, float | None]:
        if not xs:
            return {"p50": None, "p95": None, "mean": None}
        s = sorted(xs)
        return {
            "p50": round(statistics.median(s), 1),
            "p95": round(s[int(round(0.95 * (len(s) - 1)))], 1),
            "mean": round(float(np.mean(s)), 1),
        }

    return {
        "arm": arm_name,
        "gguf": gguf_path.name,
        "runtime": "arkavo-agent (ArkavoMetalRuntime)",
        "situations_queried": len(req_entries),
        "questions_escalated": len(evaluated_items),
        "valid_count": valid_count,
        "valid_rate": round(valid_count / max(1, len(evaluated_items)), 4),
        "wall_s": round(wall_s, 1),
        "ttft_ms": stats(ttft_ms_list),
        "turn_ms": stats(turn_ms_list),
        "escalated_unanimous_benefit": {
            "all_top1_with_s1_fallback": paired_diff_ci(np.array(esc_s1_acc), np.array(esc_s2_acc)),
            "all_top1_valid_only": paired_diff_ci(np.array(valid_only_s1), np.array(valid_only_s2)) if valid_only_s1 else None,
            "choice_top1": paired_diff_ci(np.array(choice_s1), np.array(choice_s2)) if choice_s1 else None,
            "noul_acc": paired_diff_ci(np.array(noul_s1), np.array(noul_s2)) if noul_s1 else None,
            "score_mae": paired_diff_ci(np.array(score_s1_mae), np.array(score_s2_mae)) if score_s1_mae else None,
        },
        "tiered_full_dev_1428": {
            "choice_top1": paired_diff_ci(np.array(tier_choice_s1), np.array(tier_choice_comb)),
            "noul_acc": paired_diff_ci(np.array(tier_noul_s1), np.array(tier_noul_comb)),
            "score_mae": paired_diff_ci(np.array(tier_score_s1), np.array(tier_score_comb)),
        },
    }


def eval_pred_file_s2(
    arm_name: str,
    pred_path: pathlib.Path,
    all_items: list[dict[str, Any]],
    escalated_items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Score an existing on-disk predictions.jsonl (e.g. E2B-S1 probes) as an escalation target."""
    s2_answers: dict[tuple[str, str], str] = {}
    for line in pred_path.read_text().splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if "header" in obj:
            continue
        dist_bp = obj.get("distribution_bp", {})
        if dist_bp:
            top_opt = max(dist_bp.items(), key=lambda kv: (kv[1], kv[0]))[0]
            s2_answers[(obj["request_id"], obj["key"])] = top_opt

    esc_s1_acc, esc_s2_acc = [], []
    choice_s1, choice_s2 = [], []
    noul_s1, noul_s2 = [], []
    score_s1_mae, score_s2_mae = [], []
    valid_count = 0

    for it in escalated_items:
        k = (it["request_id"], it["key"])
        if k in s2_answers:
            valid_count += 1
        s2_ch = s2_answers.get(k, it["s1_choice"])
        s1_ok = 1.0 if it["s1_correct"] else 0.0
        s2_is_ok = (s2_ch in it["acceptable"]) if it["primitive"] == "choice" else (s2_ch == it["best"])
        s2_ok = 1.0 if s2_is_ok else 0.0
        esc_s1_acc.append(s1_ok)
        esc_s2_acc.append(s2_ok)
        if it["primitive"] == "choice":
            choice_s1.append(s1_ok)
            choice_s2.append(s2_ok)
        elif it["primitive"] == "noul":
            noul_s1.append(s1_ok)
            noul_s2.append(s2_ok)
        elif it["primitive"] == "score":
            score_s1_mae.append(float(it["s1_mae"]))
            score_s2_mae.append(float(abs(SCORE_LEVELS.get(s2_ch, 0) - SCORE_LEVELS[it["best"]])))

    esc_set = {(it["request_id"], it["key"]) for it in escalated_items}
    unanimous = [it for it in all_items if not it["is_split"]]
    tier_choice_s1, tier_choice_comb = [], []
    tier_noul_s1, tier_noul_comb = [], []
    tier_score_s1, tier_score_comb = [], []
    for it in unanimous:
        k = (it["request_id"], it["key"])
        ch = s2_answers.get(k, it["s1_choice"]) if k in esc_set else it["s1_choice"]
        s1_ok = 1.0 if it["s1_correct"] else 0.0
        c_is_ok = (ch in it["acceptable"]) if it["primitive"] == "choice" else (ch == it["best"])
        c_ok = 1.0 if c_is_ok else 0.0
        if it["primitive"] == "choice":
            tier_choice_s1.append(s1_ok)
            tier_choice_comb.append(c_ok)
        elif it["primitive"] == "noul":
            tier_noul_s1.append(s1_ok)
            tier_noul_comb.append(c_ok)
        elif it["primitive"] == "score":
            tier_score_s1.append(float(it["s1_mae"]))
            tier_score_comb.append(float(abs(SCORE_LEVELS.get(ch, 0) - SCORE_LEVELS[it["best"]])))

    return {
        "arm": arm_name,
        "source": str(pred_path),
        "runtime": "E2B-S1 probes (on-disk dev predictions; ~41 ms p50 per probe on M4 Max)",
        "questions_escalated": len(escalated_items),
        "valid_count": valid_count,
        "valid_rate": round(valid_count / max(1, len(escalated_items)), 4),
        "escalated_unanimous_benefit": {
            "all_top1_with_s1_fallback": paired_diff_ci(np.array(esc_s1_acc), np.array(esc_s2_acc)),
            "choice_top1": paired_diff_ci(np.array(choice_s1), np.array(choice_s2)) if choice_s1 else None,
            "noul_acc": paired_diff_ci(np.array(noul_s1), np.array(noul_s2)) if noul_s1 else None,
            "score_mae": paired_diff_ci(np.array(score_s1_mae), np.array(score_s2_mae)) if score_s1_mae else None,
        },
        "tiered_full_dev_1428": {
            "choice_top1": paired_diff_ci(np.array(tier_choice_s1), np.array(tier_choice_comb)),
            "noul_acc": paired_diff_ci(np.array(tier_noul_s1), np.array(tier_noul_comb)),
            "score_mae": paired_diff_ci(np.array(tier_score_s1), np.array(tier_score_comb)),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", default="datasets/e2b-s1/character.requests.jsonl")
    ap.add_argument("--key", default="datasets/e2b-s1/character.key.jsonl")
    ap.add_argument("--s1-preds", default="experiments/system-one-2026-12-09/runs/multi-simattn-bal-s1/dev-predictions.jsonl")
    ap.add_argument("--s1-label", default=None, help="Label recorded in report['s1_model']; defaults to parent dir name of --s1-preds")
    ap.add_argument("--e2b-s1-preds", default="experiments/baselines/e2b-s1-dev-rescored-2026-12-07/runs/e2b-s1-dev.jsonl")
    ap.add_argument("--arkavo-agent", default="/Users/arkavo/Projects/intelligence/arkavo-agent/.build/release/arkavo-agent")
    ap.add_argument("--e2b-gguf", default="/Users/arkavo/Library/Application Support/com.arkavo.GameOfMods/Models/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q4_K_M.gguf")
    ap.add_argument("--qwen4-gguf", default=str(pathlib.Path.home() / ".cache/huggingface/hub/models--ggml-org--Qwen4-35B-A3B-GGUF/snapshots/139730111990ae9f6dee8c4660d15a3b7a127c95/Qwen4-35B-A3B-Q4_K_M.gguf"))
    ap.add_argument("--escalate-frac", type=float, default=0.15)
    ap.add_argument("--max-s2-large", type=int, default=35, help="Cap situations for large 35B comparison arm")
    ap.add_argument("--only-e2b-s1-merge", action="store_true", help="Only score on-disk E2B-S1 and merge into existing --out JSON")
    ap.add_argument("--skip-s2-llm", action="store_true", help="Skip running local GGUF LLM System Two arms (score escalation signals + E2B-S1 probes only)")
    ap.add_argument("--no-log-dev-look", action="store_true", help="Skip appending an entry to dev-looks.jsonl")
    ap.add_argument("--out", default="experiments/week-one-go-nogo-2026-12-11/escalation_benefit.json")
    args = ap.parse_args()

    reqs, items = load_dev_items(pathlib.Path(args.requests), pathlib.Path(args.key), pathlib.Path(args.s1_preds))

    y_split = np.array([1 if it["is_split"] else 0 for it in items], dtype=np.int32)
    s_esc_head = np.array([it["s1_escalate_p"] for it in items], dtype=np.float64)
    s_uncert = np.array([it["s1_uncert"] for it in items], dtype=np.float64)
    s_ent = np.array([it["s1_norm_entropy"] for it in items], dtype=np.float64)
    s_combo = 0.5 * s_esc_head + 0.5 * s_uncert

    signals = {
        "escalate_head": s_esc_head,
        "uncertainty_1_minus_max_p": s_uncert,
        "norm_entropy": s_ent,
        "combo_head_plus_uncert": s_combo,
    }
    esc_quality = {
        name: {
            "auroc": pr.roc_auc_score(y_split, sc),
            "auprc": compute_auprc(y_split, sc),
            "at_95_recall": recall_operating_point(y_split, sc, 0.95),
        }
        for name, sc in signals.items()
    }

    unanimous = [it for it in items if not it["is_split"]]
    order_conf = sorted(
        range(len(unanimous)),
        key=lambda i: 0.5 * unanimous[i]["s1_escalate_p"] + 0.5 * unanimous[i]["s1_uncert"],
    )
    selective_curve = []
    for cov in (0.50, 0.65, 0.75, 0.85, 0.90, 1.00):
        k = max(1, int(round(cov * len(unanimous))))
        kept = [unanimous[i] for i in order_conf[:k]]
        ch_kept = [x for x in kept if x["primitive"] == "choice"]
        selective_curve.append({
            "coverage": cov,
            "n_kept": k,
            "all_acc": round(sum(1 for x in kept if x["s1_correct"]) / k, 4),
            "choice_acc": round(sum(1 for x in ch_kept if x["s1_correct"]) / max(1, len(ch_kept)), 4),
        })

    n_esc = max(1, int(round(args.escalate_frac * len(unanimous))))
    escalated_items = [unanimous[i] for i in order_conf[-n_esc:]]

    print(f"Loaded {len(items)} dev items ({int(y_split.sum())} split votes = {y_split.mean()*100:.1f}%, {len(unanimous)} unanimous)")
    for name, q in esc_quality.items():
        op = q["at_95_recall"]
        print(
            f"  Escalation [{name:24s}]: AUROC={q['auroc']:.4f} AUPRC={q['auprc']:.4f} "
            f"@95%rec esc_rate={op['escalation_rate']*100:.1f}% ({op['ratio_to_base_rate']:.2f}x base, cap<=1.3x: {op['meets_1_3x_cap']})"
        )

    out = pathlib.Path(args.out)
    s2_results: dict[str, Any] = {}
    if args.only_e2b_s1_merge and out.exists():
        prev = json.loads(out.read_text())
        s2_results.update(prev.get("system_two_arms", {}))
    elif not args.skip_s2_llm:
        agent_bin = pathlib.Path(args.arkavo_agent)
        for arm_name, gguf_str, cap in [
            ("e2b_s2", args.e2b_gguf, None),
            ("qwen4_35b_a3b", args.qwen4_gguf, args.max_s2_large),
        ]:
            gp = pathlib.Path(gguf_str)
            if gp.exists():
                s2_results[arm_name] = eval_arkavo_agent_s2(
                    arm_name, agent_bin, gp, reqs, items, escalated_items, max_situations=cap
                )
            else:
                s2_results[arm_name] = {"available": False, "path": str(gp)}

    e2b_s1_path = pathlib.Path(args.e2b_s1_preds)
    if e2b_s1_path.exists():
        s2_results["e2b_s1_probes"] = eval_pred_file_s2("e2b_s1_probes", e2b_s1_path, items, escalated_items)

    s1_label = args.s1_label or pathlib.Path(args.s1_preds).parent.name
    report = {
        "s1_model": s1_label,
        "s1_preds": str(args.s1_preds),
        "dev_counts": {
            "total": len(items),
            "unanimous": len(unanimous),
            "split_votes": int(y_split.sum()),
            "ambiguity_base_rate": round(float(y_split.mean()), 4),
        },
        "escalation_signal_quality": esc_quality,
        "selective_accuracy_vs_coverage": selective_curve,
        "escalate_frac": args.escalate_frac,
        "escalated_unanimous_count": n_esc,
        "system_two_arms": s2_results,
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")

    if not args.no_log_dev_look and pathlib.Path(args.key).name == "character.key.jsonl":
        dev_looks = ROOT / "experiments" / "system-one-2026-12-09" / "dev-looks.jsonl"
        dev_looks.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "run": f"escalate_eval:{s1_label}",
            "why": f"system-two/escalate_eval.py on {args.key} ({args.s1_preds}) -> {out}",
            "escalation": {
                "combo_auroc": round(esc_quality["combo_head_plus_uncert"]["auroc"], 4),
                "combo_auprc": round(esc_quality["combo_head_plus_uncert"]["auprc"], 4),
                "head_auroc": round(esc_quality["escalate_head"]["auroc"], 4),
                "arms": sorted(s2_results.keys()),
            },
        }
        with dev_looks.open("a") as f:
            f.write(json.dumps(entry) + "\n")

    print("\n=== Escalation Benefit on Escalated Unanimous Items ===")
    for arm_name, r in s2_results.items():
        if not r.get("escalated_unanimous_benefit"):
            continue
        b = r["escalated_unanimous_benefit"]
        t = r["tiered_full_dev_1428"]
        ttft = r.get("ttft_ms", {}).get("p50")
        turn = r.get("turn_ms", {}).get("p50")
        print(
            f"  {arm_name:14s} (ttft p50={ttft} ms, turn p50={turn} ms, valid={r['valid_rate']*100:.1f}%):"
        )
        a = b["all_top1_with_s1_fallback"]
        print(f"    Escalated All:    S1={a['s1_mean']:.4f} -> S2={a['s2_mean']:.4f} (delta={a['delta']:+.4f} [{a['ci95_lo']:+.4f}, {a['ci95_hi']:+.4f}])")
        if b["choice_top1"]:
            c = b["choice_top1"]
            print(f"    Escalated Choice: S1={c['s1_mean']:.4f} -> S2={c['s2_mean']:.4f} (delta={c['delta']:+.4f} [{c['ci95_lo']:+.4f}, {c['ci95_hi']:+.4f}])")
        print(f"    Full-dev Tiered Choice: S1={t['choice_top1']['s1_mean']:.4f} -> Tiered={t['choice_top1']['s2_mean']:.4f} (delta={t['choice_top1']['delta']:+.4f})")
        print(f"    Full-dev Tiered Score MAE: S1={t['score_mae']['s1_mean']:.4f} -> Tiered={t['score_mae']['s2_mean']:.4f} (delta={t['score_mae']['delta']:+.4f})")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
