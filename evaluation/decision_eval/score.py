"""Score teacher (or System One) answers against the answer keys, with E2B-S1's metrics.

  python evaluation/decision_eval/score.py --pred <predictions.jsonl> \\
      --requests datasets/eval-new-roles-v0/*.requests.jsonl --key datasets/eval-new-roles-v0/*.key.jsonl

Metrics, per role and pooled, split by clear and contested items:
  Choice  top-1-in-acceptable (argmax of the distribution is in the key's acceptable set)
  Noul    accuracy, and Brier score on P(yes)
  Score   MAE in levels (argmax level against the key's best), and the within-acceptable rate
  All     structured-output validity, and multiclass Brier and NLL of the distribution
The key drives scoring: a keyed question with no prediction counts as an invalid answer, and a duplicate prediction is
an error. Groups are per role, pooled, and per catalog key ("key:<name>"). Pooled metrics get 95% intervals from a
bootstrap over requests, and top-1 confidence gets an ECE over Choice and Noul.
A question with no valid answer scores as wrong everywhere: no top-1 credit, Brier at its maximum, Score error at
the farthest level. Items marked `unscored` in the key (split votes) are skipped. Ties in the argmax are broken toward the first option in the question's order, so a uniform
distribution scores as "always the first option".
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from render import options_of  # noqa: E402


def load_jsonl(paths):
    rows = []
    for p in paths:
        rows += [json.loads(l) for l in pathlib.Path(p).read_text().splitlines() if l.strip()]
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=pathlib.Path, required=True)
    ap.add_argument("--requests", nargs="+", required=True)
    ap.add_argument("--key", nargs="+", required=True)
    ap.add_argument("--json", type=pathlib.Path, help="write the summary here")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=131)
    args = ap.parse_args()

    questions = {}
    for r in load_jsonl(args.requests):
        for q in r["questions"]:
            questions[(r["request_id"], q["key"])] = q
    keys = {}
    for k in load_jsonl(args.key):
        for q in k["questions"]:
            keys[(k["request_id"], q["key"])] = dict(q, role=k["role"])
    preds = {}
    for p in load_jsonl([args.pred]):
        if "header" in p:
            continue
        ident = (p["request_id"], p["key"])
        if ident in preds:
            raise SystemExit(f"duplicate prediction for {ident}")
        preds[ident] = p
    header = next((p["header"] for p in load_jsonl([args.pred]) if "header" in p), {})
    extra = sum(1 for ident in preds if ident not in keys or ident not in questions)

    # Iterate over the key, not the predictions: a question with no prediction scores as an invalid answer.
    items, unscored, absent = [], 0, 0
    for ident, k in keys.items():
        if ident not in questions:
            raise SystemExit(f"key names {ident}, which is not in the requests")
        q = questions[ident]
        opts = [oid for oid, _ in options_of(q)]
        if k.get("unscored"):
            # Split-vote items have no trustworthy answer key; they serve escalation analysis only.
            unscored += 1
            continue
        if k["best"] not in opts:
            raise SystemExit(f"key for {ident} names {k['best']!r}, not an option")
        p = preds.get(ident)
        if p is None:
            absent += 1
            p = {"distribution_bp": {}, "valid": False}
        dist = p["distribution_bp"]
        answered = sum(dist.get(o, 0) for o in opts) > 0
        # No valid answer (failed call, unparseable output, missing line) scores as wrong on every metric: no option,
        # maximal Brier, and the NLL floor. Otherwise the argmax tie-break would credit option one.
        top = max(opts, key=lambda o: (dist.get(o, 0), -opts.index(o))) if answered else None
        total = sum(dist.get(o, 0) for o in opts) or 1
        probs = [dist.get(o, 0) / 10000 for o in opts]
        target = [1.0 if o == k["best"] else 0.0 for o in opts]
        m = {"valid": 1.0 if p.get("valid") else 0.0,
             "brier": sum((a - b) ** 2 for a, b in zip(probs, target)) if answered else 2.0,
             "nll": -math.log(max(dist.get(k["best"], 0) / 10000, 1e-4))}
        prim = q["primitive"]
        conf, correct = (dist.get(top, 0) / total if answered else 0.0), None
        if prim == "choice":
            m["choice_top1"] = correct = 1.0 if top in k["acceptable"] else 0.0
        elif prim == "noul":
            m["noul_acc"] = correct = 1.0 if top == k["best"] else 0.0
            m["noul_brier"] = (dist.get("yes", 0) / 10000 - (1.0 if k["best"] == "yes" else 0.0)) ** 2 if answered else 1.0
        else:
            b = opts.index(k["best"])
            worst = max(b, len(opts) - 1 - b)
            m["score_mae"] = abs(opts.index(top) - b) if answered else worst
            m["score_within"] = 1.0 if top in k["acceptable"] else 0.0
            # E2B-S1 reports Score error at the median and at the expected level of the distribution.
            if answered:
                w = [dist.get(o, 0) / total for o in opts]
                cdf = [sum(w[: i + 1]) for i in range(len(w))]
                m["score_mae_median"] = abs(next(i for i, c in enumerate(cdf) if c >= 0.5 - 1e-9) - b)
                m["score_mae_expected"] = abs(sum(i * x for i, x in enumerate(w)) - b)
            else:
                m["score_mae_median"] = m["score_mae_expected"] = worst
        items.append({"request_id": ident[0], "role": k["role"], "ambiguity": k["ambiguity"],
                      "ckey": ident[1].split(".")[0], "m": m, "conf": conf, "correct": correct})

    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for it in items:
        groups = [(it["role"], it["ambiguity"]), (it["role"], "any"), ("all", it["ambiguity"]), ("all", "any"),
                  ("key:" + it["ckey"], "any")]
        for g in groups:
            for name, v in it["m"].items():
                acc[g][name].append(v)
    missing = extra

    summary = {"teacher": header.get("teacher"), "use": header.get("use"), "unmatched_predictions": missing,
               "groups": {}}
    print(f"teacher {header.get('teacher')}  ({header.get('use')})")
    cols = ["choice_top1", "noul_acc", "noul_brier", "score_mae", "score_mae_median", "score_mae_expected",
            "score_within", "brier", "nll", "valid"]
    print(f"{'group':<24}{'items':<10}" + "".join(f"{c:>14}" for c in cols))
    for (group, amb), m in sorted(acc.items()):
        row = {c: (sum(m[c]) / len(m[c]) if m[c] else None) for c in cols}
        row["n"] = {c: len(m[c]) for c in cols}
        summary["groups"][f"{group}/{amb}"] = row
        print(f"{group:<24}{amb:<10}" + "".join(
            f"{row[c]:>14.3f}" if row[c] is not None else f"{'-':>14}" for c in cols))
    # 95% intervals for the pooled metrics, resampling whole requests (situations), and top-1 calibration.
    rng = random.Random(args.seed)
    by_req = collections.defaultdict(list)
    for it in items:
        by_req[it["request_id"]].append(it)
    reqs = sorted(by_req)
    # Per-request sums and counts, so each bootstrap replicate samples requests once for every metric.
    sums = {r: collections.Counter() for r in reqs}
    cnts = {r: collections.Counter() for r in reqs}
    for r in reqs:
        for it in by_req[r]:
            for n, v in it["m"].items():
                sums[r][n] += v
                cnts[r][n] += 1
    reps = collections.defaultdict(list)
    for _ in range(args.bootstrap):
        S, N = collections.Counter(), collections.Counter()
        for r in (rng.choice(reqs) for _ in reqs):
            S.update(sums[r])
            N.update(cnts[r])
        for c in cols:
            if N[c]:
                reps[c].append(S[c] / N[c])
    ci = {}
    for c, stats in reps.items():
        stats.sort()
        ci[c] = [stats[int(0.025 * len(stats))], stats[int(0.975 * len(stats)) - 1]]
    summary["ci95_all_any"] = ci
    print("95% CI (all/any, by request):", ", ".join(f"{c} [{lo:.3f}, {hi:.3f}]" for c, (lo, hi) in ci.items()
                                                    if c in ("choice_top1", "noul_acc", "score_mae_median")))
    rated = [it for it in items if it["correct"] is not None]
    bins = collections.defaultdict(list)
    for it in rated:
        bins[min(int(it["conf"] * 10), 9)].append(it)
    ece = sum(len(b) / len(rated) * abs(sum(i["conf"] for i in b) / len(b) - sum(i["correct"] for i in b) / len(b))
              for b in bins.values()) if rated else None
    summary["ece_top1_choice_noul"] = ece
    if ece is not None:
        print(f"top-1 ECE (Choice and Noul, 10 bins): {ece:.3f}")
    summary["missing_predictions"] = absent
    if absent:
        print(f"warning: {absent} keyed questions had no prediction; scored as invalid")
    summary["unscored_items"] = unscored
    print(f"unscored (split-vote) items skipped: {unscored}")
    if missing:
        print(f"warning: {missing} predictions had no matching question or key (ignored)")
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
