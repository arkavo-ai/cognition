"""Label-prior baseline: every question answered with its catalog key's average training distribution.

  python3 evaluation/decision_eval/label_prior.py --targets datasets/e2b-s1/stage2-train.targets.jsonl \\
      --requests datasets/e2b-s1/character.requests.jsonl --out <predictions.jsonl>

The prior for a key averages the eligible stage-2 training targets per option id. Options the prior has never seen
(such as NPC-specific flags) share what is left over, so every option keeps some probability. This is the "label
prior" that E2B-S1's "reads the situation" margins are measured against (plan §8.2).

With --by-principal the prior is kept per (character, key) and falls back to the key's prior for an unseen pair.
Training, held-out and development data share one cast, so this is the stronger floor for "reads the situation".
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from render import options_of  # noqa: E402
from run import largest_remainder_bp  # noqa: E402


def catalog_key(question_key: str) -> str:
    return question_key.split(".")[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=pathlib.Path, required=True)
    ap.add_argument("--requests", type=pathlib.Path, nargs="+", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--by-principal", action="store_true")
    args = ap.parse_args()

    mass = collections.defaultdict(lambda: collections.defaultdict(float))
    n = collections.Counter()
    for line in args.targets.read_text().splitlines():
        row = json.loads(line)
        for t in row["targets"]:
            if not t["eligible"] or not t["distribution_bp"]:
                continue
            for k in (catalog_key(t["key"]), (row["principal"], catalog_key(t["key"]))):
                n[k] += 1
                for opt, bp in zip(t["options"], t["distribution_bp"]):
                    mass[k][opt] += bp / 10000

    with args.out.open("w") as out:
        name = "label-prior-by-principal" if args.by_principal else "label-prior"
        out.write(json.dumps({"header": {"teacher": name, "use": "baseline from stage-2 training targets",
                                         "samples": 0, "targets": str(args.targets)}}) + "\n")
        for path in args.requests:
            for line in path.read_text().splitlines():
                r = json.loads(line)
                for q in r["questions"]:
                    k = catalog_key(q["key"])
                    if args.by_principal and n[(r["subject"]["id"], k)]:
                        k = (r["subject"]["id"], k)
                    opts = [oid for oid, _ in options_of(q)]
                    seen = {o: mass[k][o] / n[k] for o in opts if n[k] and o in mass[k]}
                    left = max(0.0, 1.0 - sum(seen.values()))
                    unseen = [o for o in opts if o not in seen]
                    probs = {o: seen.get(o, left / len(unseen) if unseen else 0.0) for o in opts}
                    probs = {o: v + 1e-3 for o, v in probs.items()}  # floor: no option is ever impossible
                    total = sum(probs.values())
                    counts = {o: round(probs[o] / total * 1_000_000) for o in opts}
                    out.write(json.dumps({"request_id": r["request_id"], "key": q["key"], "teacher": name,
                                          "samples": [], "distribution_bp": largest_remainder_bp(counts, opts),
                                          "valid": True, "usage": {}}) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
