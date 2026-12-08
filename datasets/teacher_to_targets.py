"""Convert evaluation/decision_eval/run.py teacher predictions into System One training targets.

  python3 datasets/teacher_to_targets.py \\
      --requests datasets/e2b-s1/rebalanced/gom-train.requests.jsonl \\
      --pred datasets/e2b-s1/rebalanced/gom-train.ergo.pred.jsonl \\
      --out datasets/e2b-s1/rebalanced/gom-train.targets.jsonl

Refuses any prediction file whose header is marked evaluation-only (Bedrock, Gemini, Reka, Relace, etc.).
Records teacher vote unanimity (`split_vote`: True when K>1 votes disagreed) for escalation head training.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "evaluation" / "decision_eval"))
from render import options_of  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=pathlib.Path, required=True, nargs="+")
    ap.add_argument("--pred", type=pathlib.Path, required=True, nargs="+")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    preds: dict[tuple[str, str], dict] = {}
    for p in args.pred:
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "header" in row:
                use = str(row["header"].get("use", ""))
                if "evaluation-only" in use.lower():
                    raise SystemExit(f"REFUSING evaluation-only teacher predictions for training: {p} ({use})")
                continue
            preds[(row["request_id"], row["key"])] = row

    out_rows = []
    n_elig = n_total = n_split = 0
    key_top = collections.defaultdict(collections.Counter)
    for rp in args.requests:
        for line in rp.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rid = r["request_id"]
            targets = []
            for q in r["questions"]:
                n_total += 1
                opts = [oid for oid, _ in options_of(q)]
                pr = preds.get((rid, q["key"]))
                if pr is None or not pr.get("samples"):
                    targets.append({"key": q["key"], "options": opts, "distribution_bp": None,
                                    "votes": [], "eligible": False, "split_vote": False})
                    continue
                bp_map = pr["distribution_bp"]
                bp = [int(bp_map.get(o, 0)) for o in opts]
                if sum(bp) <= 0:
                    targets.append({"key": q["key"], "options": opts, "distribution_bp": None,
                                    "votes": pr["samples"], "eligible": False, "split_vote": False})
                    continue
                samples = pr["samples"]
                split = len(set(samples)) > 1
                eligible = bool(pr.get("valid")) or len(samples) >= 2
                if eligible:
                    n_elig += 1
                    n_split += int(split)
                    best = opts[max(range(len(opts)), key=lambda i: bp[i])]
                    key_top[q["key"].split(".")[0]][best] += 1
                targets.append({
                    "key": q["key"], "options": opts, "distribution_bp": bp,
                    "votes": samples, "eligible": eligible, "split_vote": split,
                })
            out_rows.append({"request_id": rid, "principal": r["subject"]["id"], "targets": targets})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out_rows))
    split_pct = 100.0 * n_split / max(n_elig, 1)
    print(f"wrote {len(out_rows)} requests ({n_elig}/{n_total} eligible, {n_split} split votes = {split_pct:.1f}%) -> {args.out}")
    for k, c in sorted(key_top.items()):
        print(f"  {k:24s}: {dict(c.most_common(6))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
