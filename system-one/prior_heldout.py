"""Held-out teacher agreement and NLL for the two label priors, per primitive, for comparison with train.py."""
import json, math, pathlib, subprocess, sys, tempfile, collections
ROOT = pathlib.Path(__file__).resolve().parents[1]
E2B = ROOT / "datasets" / "e2b-s1"
prim = {}
for l in (E2B / "stage2-heldout.requests.jsonl").read_text().splitlines():
    r = json.loads(l)
    for q in r["questions"]:
        prim[(r["request_id"], q["key"])] = q["primitive"]
for flag in ([], ["--by-principal"]):
    with tempfile.NamedTemporaryFile(suffix=".jsonl") as f:
        subprocess.run([sys.executable, str(ROOT / "evaluation/decision_eval/label_prior.py"), *flag, "--targets",
                        str(E2B / "stage2-train.targets.jsonl"), "--requests", str(E2B / "stage2-heldout.requests.jsonl"),
                        "--out", f.name], check=True, capture_output=True)
        P = {(p["request_id"], p["key"]): p["distribution_bp"] for p in map(json.loads, open(f.name).readlines()[1:])}
    acc = collections.defaultdict(list)
    for l in (E2B / "stage2-heldout.targets.jsonl").read_text().splitlines():
        r = json.loads(l)
        for t in r["targets"]:
            if not (t["eligible"] and t["distribution_bp"]):
                continue
            d = P[(r["request_id"], t["key"])]
            pr = prim[(r["request_id"], t["key"])]
            pred = max(t["options"], key=lambda o: d[o])
            best = t["options"][max(range(len(t["options"])), key=lambda i: t["distribution_bp"][i])]
            acc[pr + "_agree"].append(pred == best)
            acc[pr + "_nll"].append(-sum(b / 1e4 * math.log(max(d[o] / 1e4, 1e-4)) for o, b in zip(t["options"], t["distribution_bp"])))
    m = {k: sum(v) / len(v) for k, v in acc.items()}
    sel = (m["choice_nll"] + m["noul_nll"] + m["score_nll"]) / 3
    print(f"prior{''.join(flag) or ' per key'}: select {sel:.3f} | agree choice {m['choice_agree']:.3f} noul {m['noul_agree']:.3f} score {m['score_agree']:.3f}")
