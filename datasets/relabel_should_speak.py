"""Extract & merge Amazon Ergo (`wafer`) single-question labels for selected `stage2` keys.

Addresses teacher base-rate skews between Qwen3.8-27B (`stage2-train`) and Kimi/Ergo (`character` dev,
`gom-llm-v1`) on `should_speak`, `dialogue_intent`, `ambient_topic`, and `commit_flag`.

Single-question extraction avoids multi-question reasoning truncation (`max_tokens=4096`) and preserves
100% valid JSON rates on HF Router `--provider wafer`.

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
      --keys dialogue_intent ambient_topic commit_flag \\
      --out datasets/e2b-s1/stage2-train-ergo-dac.targets.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib


def cmd_extract(request_paths: list[pathlib.Path], out_path: pathlib.Path, keys: list[str]) -> int:
    key_set = set(keys)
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
) -> int:
    key_set = set(keys)
    preds: dict[tuple[str, str], dict] = {}
    for pp in pred_paths:
        for ln in pp.read_text().splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if "header" in row:
                use = str(row["header"].get("use", ""))
                if "evaluation-only" in use.lower():
                    raise SystemExit(f"REFUSING evaluation-only predictions: {pp} ({use})")
                continue
            k = row.get("key")
            if k in key_set and len(row.get("samples") or []) >= 2:
                preds[(row["request_id"], k)] = row

    out_rows = []
    replaced_by_k: collections.Counter[str] = collections.Counter()
    missing_by_k: collections.Counter[str] = collections.Counter()
    split_by_k: collections.Counter[str] = collections.Counter()
    old_top_by_k: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    new_top_by_k: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)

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
            if bp_old and len(bp_old) == len(opts) and sum(bp_old) > 0:
                old_top_by_k[k][opts[max(range(len(opts)), key=lambda i: bp_old[i])]] += 1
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
            if not samples:
                missing_by_k[k] += 1
                new_tgts.append(t)
                continue
            split = len(set(samples)) > 1
            elig = bool(pr.get("valid")) or len(samples) >= 2
            replaced_by_k[k] += 1
            if split:
                split_by_k[k] += 1
            new_top_by_k[k][opts[max(range(len(opts)), key=lambda i: bp[i])]] += 1
            new_tgts.append(
                {
                    "key": k,
                    "options": opts,
                    "distribution_bp": bp,
                    "votes": {o: sum(1 for s in samples if s == o) for o in opts if any(s == o for s in samples)},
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
    print(f"Merged {sum(replaced_by_k.values())} targets ({sum(missing_by_k.values())} fallback/missing) -> {out_path}")
    for k in sorted(key_set):
        nr = replaced_by_k[k]
        nm = missing_by_k[k]
        ns = split_by_k[k]
        top_old = old_top_by_k[k].most_common(3)
        top_new = new_top_by_k[k].most_common(3)
        print(
            f"  {k:20s}: replaced={nr} missing={nm} split={ns} ({100.0 * ns / max(1, nr):.1f}%)\n"
            f"    old top3={top_old}\n"
            f"    new top3={top_new}"
        )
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

    args = ap.parse_args()
    keys = args.keys or ([args.key] if args.key else ["should_speak"])
    if args.cmd == "extract":
        return cmd_extract(args.requests, args.out, keys)
    return cmd_merge(args.base_targets, args.pred, args.out, keys)


if __name__ == "__main__":
    raise SystemExit(main())
