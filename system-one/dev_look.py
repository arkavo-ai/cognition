"""Score System One candidates on the development set, and log every look.

  python3 system-one/dev_look.py experiments/system-one-2026-12-09/runs/<run> [...] --why "<reason>"

Checkpoints are chosen on the stage-2 held-out split. The development set is looked at only through this script, and
each look is appended to experiments/system-one-2026-12-09/dev-looks.jsonl with the run, the time and the reason, so
the number of looks behind any reported result can be counted.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOG = ROOT / "experiments" / "system-one-2026-12-09" / "dev-looks.jsonl"
E2B = ROOT / "datasets" / "e2b-s1"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=pathlib.Path, nargs="+")
    ap.add_argument("--why", required=True)
    args = ap.parse_args()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    for run in args.runs:
        metrics = run / "dev-metrics.json"
        out = subprocess.run([sys.executable, str(ROOT / "evaluation" / "decision_eval" / "score.py"),
                              "--pred", str(run / "dev-predictions.jsonl"),
                              "--requests", str(E2B / "character.requests.jsonl"),
                              "--key", str(E2B / "character.key.jsonl"), "--json", str(metrics)],
                             capture_output=True, text=True, check=True)
        g = json.loads(metrics.read_text())["groups"]["all/any"]
        summary = json.loads((run / "summary.json").read_text())
        entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "run": str(run.resolve().relative_to(ROOT)), "why": args.why,
                 "heldout": summary.get("heldout") or {"nll": summary.get("heldout_nll")},
                 **{k: g[k] for k in ("choice_top1", "noul_acc", "noul_brier", "score_mae_median", "brier", "nll")}}
        with LOG.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        print(f"{run.name:<16} | choice {g['choice_top1']:.3f} "
              f"noul {g['noul_acc']:.3f} brier {g['noul_brier']:.3f} score-MAE(median) {g['score_mae_median']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
