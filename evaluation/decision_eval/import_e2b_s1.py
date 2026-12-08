"""Import E2B-S1's per-item development predictions into decision_eval's prediction format.

  python3 evaluation/decision_eval/import_e2b_s1.py \\
      --predictions ../arkavo-agent/experiments/e2b-s1/runs/stage2-v4-20261013/development-evaluation/predictions.jsonl \\
      --out <e2b-s1-dev.jsonl>

Request ids follow datasets/e2b_s1_convert.py (uuid5 of the situation id), so the output scores directly against
datasets/e2b-s1/character.*. Probabilities are the probes' argmax-ready distributions; E2B-S1's pack cutoffs
(fitted on development predictions for three keys) are not applied here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import uuid

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "datasets"))
from e2b_s1_convert import NAMESPACE  # noqa: E402


def to_bp(probs: list[float]) -> list[int]:
    total = sum(probs) or 1.0
    raw = [p / total * 10000 for p in probs]
    bp = [int(x) for x in raw]
    for i in sorted(range(len(raw)), key=lambda i: raw[i] - bp[i], reverse=True)[: 10000 - sum(bp)]:
        bp[i] += 1
    return bp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    raw = args.predictions.read_bytes()
    with args.out.open("w") as f:
        f.write(json.dumps({"header": {"teacher": "e2b-s1:stage2-v4-20261013", "use": "comparison arm (E2B-S1 probes)",
                                       "source": str(args.predictions), "sha256": hashlib.sha256(raw).hexdigest()}}) + "\n")
        for line in raw.decode().splitlines():
            p = json.loads(line)
            f.write(json.dumps({"request_id": str(uuid.uuid5(NAMESPACE, p["situation"])), "key": p["question"],
                                "teacher": "e2b-s1", "samples": [],
                                "distribution_bp": dict(zip(p["optionIds"], to_bp(p["probabilities"]))),
                                "valid": True, "usage": {}}) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
