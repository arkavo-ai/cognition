"""Extract & merge Amazon Ergo (`wafer`) labels for `stage2-train` / `stage2-heldout` `should_speak`.

Addresses the 4.5x teacher base-rate mismatch between Qwen3.8-27B (`stage2-train`: 10.6% yes)
and Kimi/Ergo (`character` dev: 50.3% yes, `gom-llm-v1`: 51.2% yes) identified in Week Two §5.

Usage:
  # 1. Extract single-question should_speak requests
  python3 datasets/relabel_should_speak.py extract \\
      --requests datasets/e2b-s1/stage2-train.requests.jsonl \\
      --out datasets/e2b-s1/rebalanced/stage2-train-should-speak.requests.jsonl

  # 2. Label via ToS-verified Amazon Ergo on Wafer (HF Router)
  python3 evaluation/decision_eval/run.py \\
      --teacher hf-router --model-id Amazon-FMR/Ergo --provider wafer --provider-tos-verified \\
      --reasoning-effort low --samples 3 --temperature 0.7 --max-tokens 4096 --workers 10 \\
      --requests datasets/e2b-s1/rebalanced/stage2-train-should-speak.requests.jsonl \\
      --out datasets/e2b-s1/rebalanced/stage2-train-should-speak.ergo.pred.jsonl

  # 3. Merge Ergo should_speak targets back into stage2 targets (all other keys untouched)
  python3 datasets/relabel_should_speak.py merge \\
      --base-targets datasets/e2b-s1/stage2-train.targets.jsonl \\
      --pred datasets/e2b-s1/rebalanced/stage2-train-should-speak.ergo.pred.jsonl \\
      --out datasets/e2b-s1/stage2-train-ergo-speak.targets.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib


def cmd_extract(requests_path: pathlib.Path, out_path: pathlib.Path, key: str = "should_speak") -> int:
    rows = []
    for ln in requests_path.read_text().splitlines():
        if not ln.strip():
            continue
        req = json.loads(ln)
        qs = [q for q in req.get("questions", []) if q.get("key") == key]
        if not qs:
            continue
        sub = dict(req)
        sub["questions"] = qs
        rows.append(sub)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"Extracted {len(rows)} '{key}' requests from {requests_path} -> {out_path}")
    return 0


def cmd_merge(base_targets: pathlib.Path, pred_path: pathlib.Path, out_path: pathlib.Path, key: str = "should_speak") -> int:
    preds: dict[str, dict] = {}
    for ln in pred_path.read_text().splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        if "header" in row:
            use = str(row["header"].get("use", ""))
            if "evaluation-only" in use.lower():
                raise SystemExit(f"REFUSING evaluation-only predictions: {pred_path} ({use})")
            continue
        if row.get("key") == key:
            preds[row["request_id"]] = row

    out_rows = []
    n_replaced = 0
    n_missing = 0
    old_yes = new_yes = new_split = 0
    for ln in base_targets.read_text().splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        rid = row["request_id"]
        new_tgts = []
        for t in row["targets"]:
            if t["key"] != key:
                new_tgts.append(t)
                continue
            bp_old = t.get("distribution_bp")
            if bp_old and len(bp_old) == 2 and bp_old[0] > bp_old[1]:
                old_yes += 1
            pr = preds.get(rid)
            if pr is None or not pr.get("samples"):
                n_missing += 1
                new_tgts.append(t)
                continue
            bp_map = pr["distribution_bp"]
            bp = [int(bp_map.get("yes", 0)), int(bp_map.get("no", 0))]
            if sum(bp) <= 0:
                n_missing += 1
                new_tgts.append(t)
                continue
            samples = pr["samples"]
            split = len(set(samples)) > 1
            elig = bool(pr.get("valid")) or len(samples) >= 2
            n_replaced += 1
            if bp[0] > bp[1]:
                new_yes += 1
            if split:
                new_split += 1
            new_tgts.append(
                {
                    "key": key,
                    "options": ["yes", "no"],
                    "distribution_bp": bp,
                    "votes": {"yes": sum(1 for s in samples if s == "yes"), "no": sum(1 for s in samples if s == "no")},
                    "eligible": elig,
                    "split_vote": split,
                    "teacher": pr.get("teacher", "hf-router:Amazon-FMR/Ergo:wafer"),
                }
            )
        row_out = dict(row)
        row_out["targets"] = new_tgts
        out_rows.append(row_out)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows))
    print(
        f"Merged {n_replaced} '{key}' targets ({n_missing} fallback/missing) -> {out_path}\n"
        f"  old yes={old_yes}/{n_replaced + n_missing} ({100.0 * old_yes / max(1, n_replaced + n_missing):.1f}%)\n"
        f"  new yes={new_yes}/{n_replaced} ({100.0 * new_yes / max(1, n_replaced):.1f}%), "
        f"split_votes={new_split}/{n_replaced} ({100.0 * new_split / max(1, n_replaced):.1f}%)"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ex = sub.add_parser("extract")
    p_ex.add_argument("--requests", type=pathlib.Path, required=True)
    p_ex.add_argument("--out", type=pathlib.Path, required=True)
    p_ex.add_argument("--key", default="should_speak")

    p_mg = sub.add_parser("merge")
    p_mg.add_argument("--base-targets", type=pathlib.Path, required=True)
    p_mg.add_argument("--pred", type=pathlib.Path, required=True)
    p_mg.add_argument("--out", type=pathlib.Path, required=True)
    p_mg.add_argument("--key", default="should_speak")

    args = ap.parse_args()
    if args.cmd == "extract":
        return cmd_extract(args.requests, args.out, args.key)
    return cmd_merge(args.base_targets, args.pred, args.out, args.key)


if __name__ == "__main__":
    raise SystemExit(main())
