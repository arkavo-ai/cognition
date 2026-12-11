"""Extract & merge Amazon Ergo (`wafer`) single-question labels for selected `stage2` keys.

Addresses teacher base-rate skews between Qwen3.8-27B (`stage2-train`) and Kimi/Ergo (`character` dev,
`gom-llm-v1`) on `should_speak`, `dialogue_intent`, `ambient_topic`, and `commit_flag`.

Single-question extraction avoids multi-question reasoning truncation (`max_tokens=4096`) and emits
unique `request_id`s (`f"{rid}::{key}"` with `origin_request_id` recorded) whenever multiple keys are
extracted so `evaluation/decision_eval/run.py --resume` can never collide across keys of the same
situation. `merge` handles both composite `rid::key` and legacy unprefixed `rid` prediction files.

Usage:
  # 1. Extract single-question requests for one or more keys
  python3 datasets/relabel_should_speak.py extract \\
      --requests datasets/e2b-s1/stage2-train.requests.jsonl \\
      --keys dialogue_intent ambient_topic commit_flag \\
      --out datasets/e2b-s1/rebalanced/stage2-train-choice3.requests.jsonl

  # 2. Label via ToS-verified Amazon Ergo on Wafer (HF Router)
  python3 evaluation/decision_eval/run.py \\
      --teacher hf-router --model-id Amazon-FMR/Ergo --provider wafer --provider-tos-verified \\
      --reasoning-effort low --samples 3 --temperature 0.7 --max-tokens 4096 --workers 8 \\
      --requests datasets/e2b-s1/rebalanced/stage2-train-choice3.requests.jsonl \\
      --out datasets/e2b-s1/rebalanced/stage2-train-choice3.ergo.pred.jsonl

  # 3. Merge Ergo targets back into stage2 targets (all non-selected keys untouched)
  python3 datasets/relabel_should_speak.py merge \\
      --base-targets datasets/e2b-s1/stage2-train-ergo-speak.targets.jsonl \\
      --pred datasets/e2b-s1/rebalanced/stage2-train-choice3.ergo.pred.jsonl \\
      --keys dialogue_intent ambient_topic commit_flag --min-samples 2 \\
      --out datasets/e2b-s1/stage2-train-ergo-dac.targets.jsonl \\
      --stats-json experiments/week2-h256-2026-12-12/ergo_choice3_merge_stats.json \\
      --stats-section train_ergo_dac
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
from typing import Any


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _origin_rid(row: dict[str, Any], key: str) -> str:
    if row.get("origin_request_id"):
        return str(row["origin_request_id"])
    rid = str(row["request_id"])
    suffix = f"::{key}"
    return rid[: -len(suffix)] if rid.endswith(suffix) else rid


def cmd_extract(request_paths: list[pathlib.Path], out_path: pathlib.Path, keys: list[str]) -> int:
    key_set = set(keys)
    multi_key = len(key_set) > 1
    rows = []
    per_key: collections.Counter[str] = collections.Counter()
    for rp in request_paths:
        for ln in rp.read_text().splitlines():
            if not ln.strip():
                continue
            req = json.loads(ln)
            for q in req.get("questions", []):
                k = q.get("key")
                if k in key_set:
                    sub = dict(req)
                    if multi_key:
                        sub["origin_request_id"] = req["request_id"]
                        sub["request_id"] = f"{req['request_id']}::{k}"
                    sub["questions"] = [q]
                    rows.append(sub)
                    per_key[k] += 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"Extracted {len(rows)} single-question requests for {sorted(key_set)} -> {out_path}")
    for k, cnt in sorted(per_key.items()):
        print(f"  {k:20s}: {cnt}")
    return 0


def cmd_merge(
    base_targets: pathlib.Path,
    pred_paths: list[pathlib.Path],
    out_path: pathlib.Path,
    keys: list[str],
    min_samples: int = 3,
    allow_duplicate_preds: bool = False,
    stats_json: pathlib.Path | None = None,
    stats_section: str | None = None,
) -> int:
    key_set = set(keys)
    preds: dict[tuple[str, str], dict[str, Any]] = {}
    pred_sample_counts: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    pred_headers: list[dict[str, Any]] = []
    pred_cost_usd = 0.0
    for pp in pred_paths:
        for ln in pp.read_text().splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if "header" in row:
                hdr = row["header"]
                use = str(hdr.get("use", ""))
                if "evaluation-only" in use.lower():
                    raise SystemExit(f"REFUSING evaluation-only predictions: {pp} ({use})")
                pred_headers.append(
                    {
                        k: hdr[k]
                        for k in ("teacher", "use", "samples", "temperature", "reasoning_effort", "started")
                        if k in hdr
                    }
                )
                continue
            k = row.get("key")
            if k not in key_set:
                continue
            pred_cost_usd += float((row.get("usage") or {}).get("cost") or 0.0)
            is_valid = bool(row.get("valid"))
            ns = len(row.get("samples") or [])
            if is_valid and ns >= 3:
                bucket = "3_of_3_valid"
            elif ns >= 3:
                bucket = "ge3_invalid"
            elif ns == 2:
                bucket = "2_of_3_partial"
            else:
                bucket = "lt2_invalid"
            pred_sample_counts[k][bucket] += 1
            # Require run.py's valid=True whenever min_samples >= 3 or ns >= 3; when min_samples < 3,
            # allow 2/3 partial rows (where run.py sets valid=False only because <3 samples succeeded)
            # provided distribution_bp is populated.
            if min_samples >= 3 or ns >= 3:
                passes = is_valid and ns >= min_samples
            else:
                passes = ns >= min_samples and bool(row.get("distribution_bp"))
            if passes:
                ident = (_origin_rid(row, k), k)
                if ident in preds and not allow_duplicate_preds:
                    raise SystemExit(
                        f"Duplicate prediction for {ident} in {pp}; pass --allow-duplicate-preds to override"
                    )
                preds[ident] = row

    out_rows = []
    replaced_by_k: collections.Counter[str] = collections.Counter()
    rescued_by_k: collections.Counter[str] = collections.Counter()
    missing_by_k: collections.Counter[str] = collections.Counter()
    split_by_k: collections.Counter[str] = collections.Counter()
    tie_by_k: collections.Counter[str] = collections.Counter()
    # Matched-population before/after counters (only items that were eligible before AND replaced now)
    matched_old_top: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    matched_old_split: collections.Counter[str] = collections.Counter()
    matched_new_top: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    all_new_top: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)

    for ln in base_targets.read_text().splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        rid = row["request_id"]
        new_tgts = []
        for t in row["targets"]:
            k = t["key"]
            if k not in key_set:
                new_tgts.append(t)
                continue
            opts = list(t["options"])
            bp_old = t.get("distribution_bp")
            was_eligible = bool(t.get("eligible") and bp_old and len(bp_old) == len(opts) and sum(bp_old) > 0)
            pr = preds.get((rid, k))
            if pr is None or not pr.get("samples"):
                missing_by_k[k] += 1
                new_tgts.append(t)
                continue
            bp_map = pr.get("distribution_bp") or {}
            bp = [int(bp_map.get(o, 0)) for o in opts]
            if sum(bp) <= 0:
                missing_by_k[k] += 1
                new_tgts.append(t)
                continue
            samples = [s for s in pr["samples"] if s in opts]
            if len(samples) < min_samples:
                missing_by_k[k] += 1
                new_tgts.append(t)
                continue
            split = len(set(samples)) > 1
            max_bp = max(bp)
            is_tie = sum(1 for v in bp if v == max_bp) > 1
            top_new = opts[bp.index(max_bp)]
            replaced_by_k[k] += 1
            if not was_eligible:
                rescued_by_k[k] += 1
            else:
                top_old = opts[bp_old.index(max(bp_old))]
                matched_old_top[k][top_old] += 1
                matched_new_top[k][top_new] += 1
                old_votes = t.get("votes")
                if "split_vote" in t:
                    old_is_split = bool(t["split_vote"])
                elif isinstance(old_votes, dict):
                    old_is_split = sum(1 for v in old_votes.values() if v > 0) > 1
                elif isinstance(old_votes, list):
                    old_is_split = len(set(old_votes)) > 1
                else:
                    old_is_split = sum(1 for v in bp_old if v > 0) > 1
                if old_is_split:
                    matched_old_split[k] += 1
            all_new_top[k][top_new] += 1
            if split:
                split_by_k[k] += 1
            if is_tie:
                tie_by_k[k] += 1
            new_tgts.append(
                {
                    "key": k,
                    "options": opts,
                    "distribution_bp": bp,
                    # Match stage2-train.targets.jsonl schema: dict with all offered option keys
                    "votes": {o: sum(1 for s in samples if s == o) for o in opts},
                    "eligible": True,
                    "split_vote": split,
                    "teacher": pr.get("teacher", "hf-router:Amazon-FMR/Ergo:wafer"),
                }
            )
        row_out = dict(row)
        row_out["targets"] = new_tgts
        out_rows.append(row_out)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows))

    stats_payload: dict[str, Any] = {
        "base_targets": str(base_targets),
        "out_targets": str(out_path),
        "out_sha256": _sha256_file(out_path),
        "min_samples": min_samples,
        "pred_files": [str(p) for p in pred_paths],
        "pred_headers": pred_headers,
        "pred_total_cost_usd": round(pred_cost_usd, 4),
        "keys": {},
    }
    print(f"Merged {sum(replaced_by_k.values())} targets ({sum(missing_by_k.values())} fallback/missing) -> {out_path}")
    for k in sorted(key_set):
        nr = replaced_by_k[k]
        nm = missing_by_k[k]
        ns = split_by_k[k]
        n_matched = sum(matched_old_top[k].values())
        stats_payload["keys"][k] = {
            "pred_sample_buckets": dict(pred_sample_counts[k]),
            "replaced": nr,
            "matched_previously_eligible": n_matched,
            "rescued_previously_ineligible": rescued_by_k[k],
            "missing_fallback": nm,
            "split_votes": ns,
            "split_rate": round(ns / max(1, nr), 4),
            "matched_old_split_votes": matched_old_split[k],
            "matched_old_split_rate": round(matched_old_split[k] / max(1, n_matched), 4),
            "ties_broken_first_opt": tie_by_k[k],
            "matched_old_dist": dict(matched_old_top[k].most_common()),
            "matched_new_dist": dict(matched_new_top[k].most_common()),
            "all_new_dist": dict(all_new_top[k].most_common()),
        }
        print(
            f"  {k:20s}: replaced={nr} (matched={n_matched}, rescued={rescued_by_k[k]}) missing={nm} "
            f"split={ns} ({100.0 * ns / max(1, nr):.1f}%) ties={tie_by_k[k]}\n"
            f"    matched old top3={matched_old_top[k].most_common(3)}\n"
            f"    matched new top3={matched_new_top[k].most_common(3)}"
        )
    if stats_json:
        stats_json.parent.mkdir(parents=True, exist_ok=True)
        if stats_section:
            existing: dict[str, Any] = {}
            if stats_json.exists():
                existing = json.loads(stats_json.read_text())
            existing.setdefault("provider", "hf-router:Amazon-FMR/Ergo:wafer")
            existing["min_samples"] = min_samples
            existing[stats_section] = stats_payload
            stats_json.write_text(json.dumps(existing, indent=2) + "\n")
            print(f"Updated merge stats section '{stats_section}' -> {stats_json}")
        else:
            stats_json.write_text(json.dumps(stats_payload, indent=2) + "\n")
            print(f"Wrote merge stats -> {stats_json}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ex = sub.add_parser("extract")
    p_ex.add_argument("--requests", type=pathlib.Path, nargs="+", required=True)
    p_ex.add_argument("--out", type=pathlib.Path, required=True)
    p_ex.add_argument("--key", default=None)
    p_ex.add_argument("--keys", nargs="+", default=None)

    p_mg = sub.add_parser("merge")
    p_mg.add_argument("--base-targets", type=pathlib.Path, required=True)
    p_mg.add_argument("--pred", type=pathlib.Path, nargs="+", required=True)
    p_mg.add_argument("--out", type=pathlib.Path, required=True)
    p_mg.add_argument("--key", default=None)
    p_mg.add_argument("--keys", nargs="+", default=None)
    p_mg.add_argument("--min-samples", type=int, default=3,
                      help="Minimum valid samples required to accept a relabelled target (default 3; pass 2 to include 2/3 partial rows)")
    p_mg.add_argument("--allow-duplicate-preds", action="store_true",
                      help="Allow later --pred files to overwrite earlier entries for the same (request_id, key)")
    p_mg.add_argument("--stats-json", type=pathlib.Path, default=None,
                      help="Optional JSON path to write verifiable merge statistics and output SHA-256")
    p_mg.add_argument("--stats-section", default=None,
                      help="Optional section key to update inside --stats-json instead of overwriting the file")

    args = ap.parse_args()
    keys = args.keys or ([args.key] if args.key else ["should_speak"])
    if args.cmd == "extract":
        return cmd_extract(args.requests, args.out, keys)
    return cmd_merge(
        args.base_targets,
        args.pred,
        args.out,
        keys,
        min_samples=args.min_samples,
        allow_duplicate_preds=args.allow_duplicate_preds,
        stats_json=args.stats_json,
        stats_section=args.stats_section,
    )


if __name__ == "__main__":
    raise SystemExit(main())
