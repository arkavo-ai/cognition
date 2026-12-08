"""Uncertainty and escalation for a System One run, on the stage-2 held-out split (no development data).

  python3 system-one/heads_eval.py <run-dir>

Uncertainty: one temperature per primitive, fitted by soft NLL against the teacher. It is cross-fitted, two folds by
situation, so each half is scored with a temperature fitted on the other half.
Escalation: the baseline signal is predictive entropy after temperature. An item "needs escalation" when System One's
top answer differs from the teacher's. Reports AUROC and AUPRC of entropy for those items, and agreement with the
teacher at 70/80/90% coverage when the most uncertain items escalate.
Attention has no label source this week (plan §8, Wednesday) and is not evaluated.
"""
import collections, json, math, pathlib, sys

E2B = pathlib.Path(__file__).resolve().parents[1] / "datasets" / "e2b-s1"


def softmax_t(bp, t):
    logs = [math.log(max(b / 1e4, 1e-6)) / t for b in bp]
    m = max(logs)
    e = [math.exp(l - m) for l in logs]
    z = sum(e)
    return [x / z for x in e]


def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):  # average ranks for ties
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + j + 1) / 2
        rank_sum += sum(r for k in range(i, j) if allv[k][1])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def auprc(scores, labels):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    tp = fp = 0
    total = sum(labels)
    ap, prev_recall = 0.0, 0.0
    for i in order:
        tp += labels[i]
        fp += 1 - labels[i]
        recall = tp / total if total else 0
        ap += (recall - prev_recall) * (tp / (tp + fp))
        prev_recall = recall
    return ap


def recall_at_rate(scores, labels, target_recall: float = 0.95):
    """Minimum escalation rate (fraction flagged) to achieve at least target_recall on positive labels."""
    total_pos = sum(labels)
    if total_pos == 0 or not scores:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    tp = 0
    for n, i in enumerate(order, 1):
        tp += labels[i]
        if tp / total_pos >= target_recall:
            return n / len(scores)
    return 1.0


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=pathlib.Path)
    ap.add_argument("--requests", type=pathlib.Path, nargs="+", default=[E2B / "stage2-heldout.requests.jsonl"])
    ap.add_argument("--targets", type=pathlib.Path, nargs="+", default=[E2B / "stage2-heldout.targets.jsonl"])
    ap.add_argument("--pred", type=pathlib.Path, help="default: <run>/heldout-predictions.jsonl")
    args = ap.parse_args()

    run = args.run
    pred_path = args.pred or (run / "heldout-predictions.jsonl")
    pred = {(r["request_id"], r["key"]): r for r in map(json.loads, pred_path.read_text().splitlines()) if "header" not in r}
    prim = {}
    for rp in args.requests:
        for line in rp.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                for q in r["questions"]:
                    prim[(r["request_id"], q["key"])] = q["primitive"]
    items = []
    for tp in args.targets:
        for line in tp.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            for t in r["targets"]:
                if t["eligible"] and t["distribution_bp"] and (r["request_id"], t["key"]) in pred:
                    pr_row = pred[(r["request_id"], t["key"])]
                    p = pr_row["distribution_bp"]
                    votes = t.get("votes")
                    if "split_vote" in t:
                        split = int(bool(t["split_vote"]))
                    elif isinstance(votes, dict):
                        split = int(sum(1 for c in votes.values() if c > 0) > 1)
                    elif isinstance(votes, list):
                        split = int(len(set(votes)) > 1)
                    else:
                        split = int(sum(1 for b in t["distribution_bp"] if b > 0) > 1)
                    items.append({"req": r["request_id"], "prim": prim[(r["request_id"], t["key"])],
                                  "bp": [p[o] for o in t["options"]], "target": [b / 1e4 for b in t["distribution_bp"]],
                                  "esc_p": pr_row.get("escalate_p"), "split": split})
    reqs = sorted({i["req"] for i in items})
    fold = {r: n % 2 for n, r in enumerate(reqs)}
    grid = [0.5 + 0.05 * k for k in range(51)]
    out = collections.defaultdict(list)
    temps = {}
    for pr in ("choice", "noul", "score"):
        for f in (0, 1):
            fit = [i for i in items if i["prim"] == pr and fold[i["req"]] != f]
            if not fit:
                temps[(pr, f)] = 1.0
                continue
            nll = lambda t: sum(-sum(y * math.log(max(p, 1e-6)) for y, p in zip(i["target"], softmax_t(i["bp"], t))) for i in fit)
            t = min(grid, key=nll)
            temps[(pr, f)] = t
            for i in items:
                if i["prim"] == pr and fold[i["req"]] == f:
                    p = softmax_t(i["bp"], t)
                    top = max(range(len(p)), key=lambda k: p[k])
                    best = max(range(len(i["target"])), key=lambda k: i["target"][k])
                    ent = -sum(x * math.log(max(x, 1e-12)) for x in p)
                    raw = softmax_t(i["bp"], 1.0)
                    out[pr].append({"wrong": int(top != best), "split": i["split"], "entropy": ent,
                                    "esc_p": i["esc_p"], "conf": p[top], "raw_conf": max(raw),
                                    "nll_t": -sum(y * math.log(max(q, 1e-6)) for y, q in zip(i["target"], p)),
                                    "nll_1": -sum(y * math.log(max(q, 1e-6)) for y, q in zip(i["target"], raw))})
    print(f"run {run.name}; temperatures (fold 0, fold 1): " + ", ".join(f"{pr} {temps[(pr, 0)]:.2f}/{temps[(pr, 1)]:.2f}" for pr in ("choice", "noul", "score")))
    summary = {}
    for pr, rows in out.items():
        if not rows:
            continue
        def ece(key):
            bins = collections.defaultdict(list)
            for r in rows:
                bins[min(int(r[key] * 10), 9)].append(r)
            return sum(len(b) / len(rows) * abs(sum(r[key] for r in b) / len(b) - sum(1 - r["wrong"] for r in b) / len(b)) for b in bins.values())
        wrong = [r["entropy"] for r in rows if r["wrong"]]
        right = [r["entropy"] for r in rows if not r["wrong"]]
        ranked = sorted(rows, key=lambda r: r["entropy"])
        cov = {c: 1 - sum(r["wrong"] for r in ranked[: int(c * len(ranked))]) / max(int(c * len(ranked)), 1) for c in (0.7, 0.8, 0.9, 1.0)}
        s = {"n": len(rows), "error_rate": len(wrong) / len(rows), "nll_T1": sum(r["nll_1"] for r in rows) / len(rows),
             "nll_fitted": sum(r["nll_t"] for r in rows) / len(rows), "ece_T1": ece("raw_conf"), "ece_fitted": ece("conf"),
             "escalation_auroc": auroc(wrong, right), "escalation_auprc": auprc([r["entropy"] for r in rows], [r["wrong"] for r in rows]),
             "agreement_at_coverage": cov}
        if any(r["esc_p"] is not None for r in rows) and any(r["split"] for r in rows):
            sp_pos = [r["esc_p"] for r in rows if r["split"]]
            sp_neg = [r["esc_p"] for r in rows if not r["split"]]
            s["split_base_rate"] = len(sp_pos) / len(rows)
            s["learned_esc_split_auroc"] = auroc(sp_pos, sp_neg)
            s["learned_esc_split_auprc"] = auprc([r["esc_p"] for r in rows], [r["split"] for r in rows])
            s["learned_esc_rate_at_95_recall"] = recall_at_rate([r["esc_p"] for r in rows], [r["split"] for r in rows], 0.95)
            ew_pos = [r["esc_p"] for r in rows if r["wrong"]]
            ew_neg = [r["esc_p"] for r in rows if not r["wrong"]]
            s["learned_esc_err_auroc"] = auroc(ew_pos, ew_neg)
        summary[pr] = s
        extra_str = ""
        if "learned_esc_split_auroc" in s:
            extra_str = f" | learned-esc split AUROC {s['learned_esc_split_auroc']:.3f} err AUROC {s['learned_esc_err_auroc']:.3f}"
        print(f"{pr:<7} n={s['n']:<4} errors {s['error_rate']:.3f} | NLL {s['nll_T1']:.3f} -> {s['nll_fitted']:.3f} | ECE {s['ece_T1']:.3f} -> {s['ece_fitted']:.3f} "
              f"| escalation AUROC {s['escalation_auroc']:.3f} AUPRC {s['escalation_auprc']:.3f} (base {s['error_rate']:.3f}) | agreement at 70/80/90/100% coverage "
              + "/".join(f"{v:.3f}" for v in cov.values()) + extra_str)
    (run / "heads-heldout.json").write_text(json.dumps({"temperatures": {f"{k[0]}/{k[1]}": v for k, v in temps.items()}, **summary}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
