"""Paired comparison of two arms on the stage-2 held-out split, per primitive, with a bootstrap over situations.

  python3 system-one/paired_heldout.py <run-a or prior-a.jsonl> <run-b or prior-b.jsonl>

Each argument is a run directory (with heldout-predictions.jsonl) or a predictions file. Reports A minus B for
agreement with the teacher's top answer (higher is better) and soft NLL against the teacher (lower is better).
"""
import collections, json, math, pathlib, random, sys

E2B = pathlib.Path(__file__).resolve().parents[1] / "datasets" / "e2b-s1"


def load(arg):
    p = pathlib.Path(arg)
    p = p / "heldout-predictions.jsonl" if p.is_dir() else p
    return {(r["request_id"], r["key"]): r["distribution_bp"] for r in map(json.loads, p.read_text().splitlines()) if "header" not in r}


import argparse
ap = argparse.ArgumentParser()
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--unanimous", action="store_true", help="only targets whose teacher votes were unanimous (as the dev key)")
ap.add_argument("--by-key", action="store_true", help="report each Choice catalog key separately")
args = ap.parse_args()
A, B = load(args.a), load(args.b)
prim = {(r["request_id"], q["key"]): q["primitive"] for r in map(json.loads, open(E2B / "stage2-heldout.requests.jsonl")) for q in r["questions"]}
items = collections.defaultdict(lambda: collections.defaultdict(list))  # primitive -> request -> [(dagree, dnll)]
for r in map(json.loads, open(E2B / "stage2-heldout.targets.jsonl")):
    for t in r["targets"]:
        if not (t["eligible"] and t["distribution_bp"]):
            continue
        if args.unanimous and sum(1 for v in t["votes"].values() if v) != 1:
            continue
        ident = (r["request_id"], t["key"])
        best = t["options"][max(range(len(t["options"])), key=lambda i: t["distribution_bp"][i])]
        out = []
        for P in (A, B):
            d = P[ident]
            top = max(t["options"], key=lambda o: d[o])
            nll = -sum(b / 1e4 * math.log(max(d[o] / 1e4, 1e-4)) for o, b in zip(t["options"], t["distribution_bp"]))
            out.append((float(top == best), nll))
        group = prim[ident]
        if args.by_key and group == "choice":
            group = "choice:" + t["key"].split(".")[0]
        items[group][r["request_id"]].append((out[0][0] - out[1][0], out[0][1] - out[1][1]))
rng = random.Random(7)
for pr, by_req in sorted(items.items()):
    reqs = sorted(by_req)
    def stat(sample):
        v = [x for r in sample for x in by_req[r]]
        return sum(a for a, _ in v) / len(v), sum(b for _, b in v) / len(v)
    point = stat(reqs)
    boots = [stat([rng.choice(reqs) for _ in reqs]) for _ in range(2000)]
    ci = lambda i: sorted(b[i] for b in boots)
    lo_a, hi_a = ci(0)[50], ci(0)[1949]
    lo_n, hi_n = ci(1)[50], ci(1)[1949]
    n = sum(len(v) for v in by_req.values())
    print(f"{pr:<22} n={n:<5} agree A-B {point[0]:+.3f} [{lo_a:+.3f}, {hi_a:+.3f}]   nll A-B {point[1]:+.3f} [{lo_n:+.3f}, {hi_n:+.3f}]")
