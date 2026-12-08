"""Paired bootstrap comparison on the development set (resampling by situation), logged to dev-looks.jsonl.

  python3 system-one/dev_paired.py <pred-a.jsonl> <pred-b.jsonl> --why "<reason>"

Reports A minus B for Choice top-1, Noul accuracy, Noul Brier, and Score MAE (median level) with 95%
bootstrap confidence intervals resampled over whole situations (request_id), matching score.py's exact
definitions. Appends one logged entry to experiments/system-one-2026-12-09/dev-looks.jsonl.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
E2B = ROOT / "datasets" / "e2b-s1"
LOG = ROOT / "experiments" / "system-one-2026-12-09" / "dev-looks.jsonl"
sys.path.insert(0, str(ROOT / "evaluation" / "decision_eval"))
from render import options_of  # noqa: E402


def load_preds(path: pathlib.Path) -> dict[tuple[str, str], dict]:
    out = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "header" in r:
            continue
        out[(r["request_id"], r["key"])] = r
    return out


def item_metrics(p: dict | None, q: dict, k: dict) -> dict[str, float]:
    opts = [oid for oid, _ in options_of(q)]
    dist = (p or {}).get("distribution_bp") or {}
    total = sum(dist.get(o, 0) for o in opts)
    answered = total > 0
    top = max(opts, key=lambda o: (dist.get(o, 0), -opts.index(o))) if answered else None
    prim = q["primitive"]
    if prim == "choice":
        return {"choice_top1": 1.0 if top in k["acceptable"] else 0.0}
    if prim == "noul":
        return {
            "noul_acc": 1.0 if top == k["best"] else 0.0,
            "noul_brier": (dist.get("yes", 0) / 10000 - (1.0 if k["best"] == "yes" else 0.0)) ** 2 if answered else 1.0,
        }
    b = opts.index(k["best"])
    worst = float(max(b, len(opts) - 1 - b))
    if not answered:
        return {"score_mae_median": worst}
    w = [dist.get(o, 0) / total for o in opts]
    cdf = [sum(w[: i + 1]) for i in range(len(w))]
    med = next(i for i, c in enumerate(cdf) if c >= 0.5 - 1e-9)
    return {"score_mae_median": float(abs(med - b))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=pathlib.Path)
    ap.add_argument("b", type=pathlib.Path)
    ap.add_argument("--why", required=True)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=131)
    ap.add_argument("--json", type=pathlib.Path)
    args = ap.parse_args()

    questions = {}
    for line in (E2B / "character.requests.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            for q in r["questions"]:
                questions[(r["request_id"], q["key"])] = q
    keys = {}
    for line in (E2B / "character.key.jsonl").read_text().splitlines():
        if line.strip():
            k = json.loads(line)
            for q in k["questions"]:
                if not q.get("unscored"):
                    keys[(k["request_id"], q["key"])] = q

    pa, pb = load_preds(args.a), load_preds(args.b)
    by_metric: dict[str, dict[str, list[tuple[float, float]]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for ident, k in keys.items():
        q = questions[ident]
        ma = item_metrics(pa.get(ident), q, k)
        mb = item_metrics(pb.get(ident), q, k)
        for mname in ma:
            by_metric[mname][ident[0]].append((ma[mname], mb[mname]))

    rng = random.Random(args.seed)
    results = {}
    for mname in ("choice_top1", "noul_acc", "noul_brier", "score_mae_median"):
        by_req = by_metric[mname]
        reqs = sorted(by_req)
        n_items = sum(len(v) for v in by_req.values())
        a_mean = sum(x for v in by_req.values() for x, _ in v) / n_items
        b_mean = sum(y for v in by_req.values() for _, y in v) / n_items
        diff = a_mean - b_mean
        boots = []
        for _ in range(args.bootstrap):
            sa = sb = cnt = 0.0
            for r in rng.choices(reqs, k=len(reqs)):
                for x, y in by_req[r]:
                    sa += x
                    sb += y
                    cnt += 1.0
            boots.append((sa - sb) / cnt)
        boots.sort()
        lo = boots[int(0.025 * len(boots))]
        hi = boots[min(int(0.975 * len(boots)), len(boots) - 1)]
        results[mname] = {"n": n_items, "situations": len(reqs), "a": a_mean, "b": b_mean,
                          "diff": diff, "ci95": [lo, hi]}
        print(f"{mname:<18} n={n_items:<4} (sit={len(reqs):<3}) | A {a_mean:.3f} vs B {b_mean:.3f} | A-B {diff:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    def rel(p: pathlib.Path) -> str:
        try:
            return str(p.resolve().relative_to(ROOT))
        except ValueError:
            return str(p)

    entry = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "run": f"paired({rel(args.a)} vs {rel(args.b)})",
        "why": args.why,
        "paired": results,
    }
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    if args.json:
        args.json.write_text(json.dumps(entry, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
