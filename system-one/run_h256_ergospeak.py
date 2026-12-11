"""3-seed Ergo-aligned `should_speak` & Choice alignment experiments for clean-MIT H=256.

Runs controlled 3-seed arms on `microsoft/xtremedistil-l6-h256-uncased` (MIT, zero third-party NLI data)
using Amazon Ergo (`wafer`) relabelled `stage2` targets:

  1. h256_ergospeak_lr1e4 : exact PR #12 `h256_noulpaired_lr1e4` hyperparams (`should_speak` relabelled)
  2. h256_ergospeak_stab  : `lr=7e-5`, `label_smooth=0.03`, `emd_weight=0.30`, `score_weight=1.5`
  3. h256_ergo_da         : Ergo `should_speak + dialogue_intent + ambient_topic` (`lr=1e-4`)
  4. h256_ergo_dac        : Ergo `should_speak + dialogue_intent + ambient_topic + commit_flag` (`lr=1e-4`)

Scores every seed on 5-role held-out (FP32 & INT8), `character` dev (logged to `dev-looks.jsonl`,
reporting separate `should_speak` accuracy/Brier/AUROC/yes-rate per Plan §8.2, plus argmax & CDF-median
Score MAE), `eval-new-roles-v0`, `eval-new-roles-v1`, and tiered 15% escalation -> E2B-S1.
Reports sample std (`ddof=1`) across seeds. Never touches sealed `e2b-s1-data/acceptance.jsonl` (R11).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
E2B = ROOT / "datasets" / "e2b-s1"
SV0 = ROOT / "experiments" / "system-one-2026-12-09" / "runs" / "synth-v0"
SL1 = ROOT / "experiments" / "system-one-2026-12-09" / "runs" / "synth-llm-v1"
EV0 = ROOT / "datasets" / "eval-new-roles-v0"
EV1 = ROOT / "datasets" / "eval-new-roles-v1"

TRAIN_REQS = [
    E2B / "stage2-train.requests.jsonl",
    E2B / "rebalanced" / "gom-train200.requests.jsonl",
    E2B / "rebalanced" / "gom-llm-v1.requests.jsonl",
    SV0 / "companion-train.requests.jsonl",
    SV0 / "business-train.requests.jsonl",
    SV0 / "guardian-train.requests.jsonl",
    SV0 / "guide-train.requests.jsonl",
    SL1 / "companion-train.requests.jsonl",
    SL1 / "business-train.requests.jsonl",
    SL1 / "guardian-train.requests.jsonl",
    SL1 / "guide-train.requests.jsonl",
]
TRAIN_TGTS = [
    E2B / "stage2-train-ergo-speak.targets.jsonl",
    E2B / "rebalanced" / "gom-train.targets.jsonl",
    E2B / "rebalanced" / "gom-llm-v1-clean.targets.jsonl",
    SV0 / "companion-train.targets.jsonl",
    SV0 / "business-train.targets.jsonl",
    SV0 / "guardian-train.targets.jsonl",
    SV0 / "guide-train.targets.jsonl",
    SL1 / "companion-train.targets.jsonl",
    SL1 / "business-train.targets.jsonl",
    SL1 / "guardian-train.targets.jsonl",
    SL1 / "guide-train.targets.jsonl",
]
HELD_REQS = [
    E2B / "stage2-heldout.requests.jsonl",
    SV0 / "companion-heldout.requests.jsonl",
    SV0 / "business-heldout.requests.jsonl",
    SV0 / "guardian-heldout.requests.jsonl",
    SV0 / "guide-heldout.requests.jsonl",
]
HELD_TGTS = [
    E2B / "stage2-heldout-ergo-speak.targets.jsonl",
    SV0 / "companion-heldout.targets.jsonl",
    SV0 / "business-heldout.targets.jsonl",
    SV0 / "guardian-heldout.targets.jsonl",
    SV0 / "guide-heldout.targets.jsonl",
]

ARM_CONFIGS: dict[str, dict[str, Any]] = {
    "h256_ergospeak_lr1e4": {
        "desc": "Exact PR #12 h256_noulpaired_lr1e4 hyperparams on Ergo-aligned should_speak targets",
        "lr": 1e-4,
        "label_smooth": 0.0,
        "score_weight": 1.4,
        "emd_weight": 0.15,
        "epochs": 6,
        "stage2_train_targets": "stage2-train-ergo-speak.targets.jsonl",
        "stage2_held_targets": "stage2-heldout-ergo-speak.targets.jsonl",
    },
    "h256_ergospeak_stab": {
        "desc": "Stabilized lr=7e-5 + label_smooth=0.03 + emd_weight=0.30 + score_weight=1.5 on Ergo-aligned targets",
        "lr": 7e-5,
        "label_smooth": 0.03,
        "score_weight": 1.5,
        "emd_weight": 0.30,
        "epochs": 6,
        "stage2_train_targets": "stage2-train-ergo-speak.targets.jsonl",
        "stage2_held_targets": "stage2-heldout-ergo-speak.targets.jsonl",
    },
    "h256_ergo_da": {
        "desc": "Ergo-aligned should_speak + dialogue_intent + ambient_topic (exact PR #12 lr=1e-4 hyperparams)",
        "lr": 1e-4,
        "label_smooth": 0.0,
        "score_weight": 1.4,
        "emd_weight": 0.15,
        "epochs": 6,
        "stage2_train_targets": "stage2-train-ergo-da.targets.jsonl",
        "stage2_held_targets": "stage2-heldout-ergo-da.targets.jsonl",
    },
    "h256_ergo_dac": {
        "desc": "Ergo-aligned should_speak + dialogue_intent + ambient_topic + commit_flag (all 4 skewed keys + split-vote supervision)",
        "lr": 1e-4,
        "label_smooth": 0.0,
        "score_weight": 1.4,
        "emd_weight": 0.15,
        "epochs": 6,
        "stage2_train_targets": "stage2-train-ergo-dac.targets.jsonl",
        "stage2_held_targets": "stage2-heldout-ergo-dac.targets.jsonl",
    },
}


def run_train(arm: str, cfg: dict[str, Any], seed: int, out_dir: pathlib.Path, repo: str) -> pathlib.Path:
    if (out_dir / "summary.json").exists() and (out_dir / "dev-predictions-int8.jsonl").exists():
        print(f"[skip] {arm} seed={seed} already finished in {out_dir}", flush=True)
        return out_dir

    train_tgts = [E2B / cfg["stage2_train_targets"], *TRAIN_TGTS[1:]]
    held_tgts = [E2B / cfg["stage2_held_targets"], *HELD_TGTS[1:]]

    cmd = [
        sys.executable,
        str(ROOT / "system-one" / "train_nli.py"),
        "--repo", repo,
        "--out", str(out_dir),
        "--train-requests", *[str(p) for p in TRAIN_REQS],
        "--train-targets", *[str(p) for p in train_tgts],
        "--held-requests", *[str(p) for p in HELD_REQS],
        "--held-targets", *[str(p) for p in held_tgts],
        "--eval-roles",
        str(EV0 / "companion.requests.jsonl"),
        str(EV0 / "business.requests.jsonl"),
        str(EV0 / "guardian.requests.jsonl"),
        str(EV0 / "guide.requests.jsonl"),
        "--max-tokens", "320",
        "--epochs", str(cfg["epochs"]),
        "--batch", "16",
        "--lr", str(cfg["lr"]),
        "--weight-decay", "0.05",
        "--dropout", "0.1",
        "--score-weight", str(cfg["score_weight"]),
        "--emd-weight", str(cfg["emd_weight"]),
        "--esc-weight", "0.2",
        "--label-smooth", str(cfg["label_smooth"]),
        "--noul-paired",
        "--small-head-init",
        "--freeze-emb",
        "--balance-roles",
        "--role-max-mult", "3",
        "--bf16",
        "--quant-bits", "8",
        "--seed", str(seed),
        "--predict-dev",  # legacy Week-2 runner opens dev-predictions-int8.jsonl below
    ]
    print(f"\n>>> Training {arm} seed={seed} -> {out_dir}", flush=True)
    subprocess.run(cmd, check=True)
    return out_dir


def score_jsonl(req_paths: list[pathlib.Path], key_paths: list[pathlib.Path], pred_path: pathlib.Path, out_json: pathlib.Path) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(ROOT / "evaluation" / "decision_eval" / "score.py"),
        "--requests", *[str(p) for p in req_paths],
        "--key", *[str(p) for p in key_paths],
        "--pred", str(pred_path),
        "--json", str(out_json),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return json.loads(out_json.read_text())


def combine_pred_files(paths: list[pathlib.Path], out_path: pathlib.Path) -> pathlib.Path:
    lines: list[str] = []
    header_done = False
    for p in paths:
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if "header" in obj:
                if not header_done:
                    lines.append(line)
                    header_done = True
                continue
            lines.append(line)
    out_path.write_text("\n".join(lines) + "\n")
    return out_path


def score_v1_from_checkpoint(run_dir: pathlib.Path, repo: str) -> dict[str, Any]:
    import mlx.core as mx
    sys.path.insert(0, str(ROOT / "system-one"))
    import bert_nli_mlx as B
    import train_nli as TN

    pred_v1 = run_dir / "eval-v1-combined-int8.jsonl"
    met_v1 = run_dir / "eval-v1-combined-int8-metrics.json"
    v1_reqs = [EV1 / f"{r}.requests.jsonl" for r in ("companion", "business", "guardian", "guide")]
    v1_keys = [EV1 / f"{r}.key.jsonl" for r in ("companion", "business", "guardian", "guide")]

    if not pred_v1.exists():
        nli, _, snap = B.load(repo, dtype=mx.bfloat16)
        tok = B.tokenizer(snap)
        model = TN.PairwiseNLISystemOne(nli, dropout=0.0)
        model.load_weights(str(run_dir / "best.safetensors"))
        model.nli.set_dtype(mx.float16)
        B.quantize(model.nli, 8)
        mx.eval(model.parameters())
        rows = TN.load_examples(v1_reqs, None, tok, max_tokens=320, noul_paired=True)
        TN.predict(model, rows, f"system-one:{run_dir.name}:int8", pred_v1)

    return score_jsonl(v1_reqs, v1_keys, pred_v1, met_v1)


def score_dev_diagnostics(pred_path: pathlib.Path) -> dict[str, Any]:
    """Compute separate should_speak metrics (Plan §8.2) + CDF-median Score MAE on character dev."""
    sys.path.insert(0, str(ROOT / "evaluation" / "decision_eval"))
    sys.path.insert(0, str(ROOT / "world-model"))
    from render import options_of
    import predictor as pr

    questions = {}
    for ln in (E2B / "character.requests.jsonl").read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            for q in r["questions"]:
                questions[(r["request_id"], q["key"])] = q
    keys = {}
    for ln in (E2B / "character.key.jsonl").read_text().splitlines():
        if ln.strip():
            k = json.loads(ln)
            for q in k["questions"]:
                if not q.get("unscored"):
                    keys[(k["request_id"], q["key"])] = q
    preds = {}
    for ln in pred_path.read_text().splitlines():
        if ln.strip():
            p = json.loads(ln)
            if "header" not in p:
                preds[(p["request_id"], p["key"])] = p

    ss_y, ss_p, ss_acc, ss_brier = [], [], [], []
    med_maes = []
    for ident, k in keys.items():
        q = questions[ident]
        p = preds.get(ident) or {}
        dist = p.get("distribution_bp") or {}
        opts = [oid for oid, _ in options_of(q)]
        if ident[1] == "should_speak":
            py = dist.get("yes", 0) / 10000.0
            y = 1.0 if k["best"] == "yes" else 0.0
            top = "yes" if dist.get("yes", 0) >= dist.get("no", 0) else "no"
            ss_y.append(int(y))
            ss_p.append(py)
            ss_acc.append(1.0 if top == k["best"] else 0.0)
            ss_brier.append((py - y) ** 2)
        if q["primitive"] == "score":
            total = sum(dist.get(o, 0) for o in opts)
            b = opts.index(k["best"])
            if total > 0:
                w = [dist.get(o, 0) / total for o in opts]
                cdf = [sum(w[: i + 1]) for i in range(len(w))]
                med = next(i for i, c in enumerate(cdf) if c >= 0.5 - 1e-9)
                med_maes.append(float(abs(med - b)))
            else:
                med_maes.append(float(max(b, len(opts) - 1 - b)))

    y_arr = np.array(ss_y, dtype=np.int32)
    p_arr = np.array(ss_p, dtype=np.float64)
    return {
        "should_speak_n": int(len(ss_y)),
        "should_speak_gt_yes_rate": round(float(y_arr.mean()), 4),
        "should_speak_pred_yes_rate": round(float((p_arr >= 0.5).mean()), 4),
        "should_speak_mean_p_yes": round(float(p_arr.mean()), 4),
        "should_speak_acc": round(float(np.mean(ss_acc)), 4),
        "should_speak_brier": round(float(np.mean(ss_brier)), 4),
        "should_speak_auroc": round(float(pr.roc_auc_score(y_arr, p_arr)), 4),
        "score_mae_median": round(float(np.mean(med_maes)), 4),
    }


def score_tiered_e2b_s1(pred_path: pathlib.Path, escalate_frac: float = 0.15) -> dict[str, Any]:
    sys.path.insert(0, str(ROOT / "system-two"))
    sys.path.insert(0, str(ROOT / "world-model"))
    import escalate_eval as EE
    import predictor as pr

    _, items = EE.load_dev_items(E2B / "character.requests.jsonl", E2B / "character.key.jsonl", pred_path)
    unanimous = [it for it in items if not it["is_split"]]
    order_conf = sorted(
        range(len(unanimous)),
        key=lambda i: 0.5 * unanimous[i]["s1_escalate_p"] + 0.5 * unanimous[i]["s1_uncert"],
    )
    n_esc = max(1, int(round(escalate_frac * len(unanimous))))
    escalated_items = [unanimous[i] for i in order_conf[-n_esc:]]
    e2b_s1_path = ROOT / "experiments/baselines/e2b-s1-dev-rescored-2026-12-07/runs/e2b-s1-dev.jsonl"
    res = EE.eval_pred_file_s2("e2b_s1_probes", e2b_s1_path, items, escalated_items)
    y_split = np.array([1 if it["is_split"] else 0 for it in items], dtype=np.int32)
    s_combo = np.array([0.5 * it["s1_escalate_p"] + 0.5 * it["s1_uncert"] for it in items], dtype=np.float64)
    return {
        "esc_auroc": round(float(pr.roc_auc_score(y_split, s_combo)), 4),
        "esc_auprc": round(float(EE.compute_auprc(y_split, s_combo)), 4),
        "tiered_15pct_choice": res["tiered_full_dev_1428"]["choice_top1"]["s2_mean"],
        "tiered_15pct_noul": res["tiered_full_dev_1428"]["noul_acc"]["s2_mean"],
        "tiered_15pct_score_mae": res["tiered_full_dev_1428"]["score_mae"]["s2_mean"],
        "escalated_gain_all": res["escalated_unanimous_benefit"]["all_top1_with_s1_fallback"]["delta"],
    }


DEV_LOOKS_LOG = ROOT / "experiments" / "system-one-2026-12-09" / "dev-looks.jsonl"


def mean_std(vals: list[float]) -> list[float]:
    ddof = 1 if len(vals) > 1 else 0
    return [round(float(np.mean(vals)), 4), round(float(np.std(vals, ddof=ddof)), 4)]


def log_dev_look(run_label: str, why: str, metrics: dict[str, Any]) -> None:
    DEV_LOOKS_LOG.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "run": run_label,
        "why": why,
        "dev_int8": metrics,
    }
    with DEV_LOOKS_LOG.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="experiments/week2-h256-2026-12-12")
    ap.add_argument("--repo", default="microsoft/xtremedistil-l6-h256-uncased")
    ap.add_argument("--arms", nargs="+", default=["h256_ergo_da", "h256_ergo_dac"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--summary-out", default=None, help="Output JSON path (default derives from --arms so prior summaries are never overwritten)")
    ap.add_argument("--eval-dev", action="store_true", help="Required opt-in: this legacy Week-2 runner predicts and scores frozen character.key.jsonl")
    ap.add_argument("--no-log-dev-look", action="store_true", help="Skip appending to dev-looks.jsonl when re-aggregating already-logged runs")
    args = ap.parse_args()
    if not args.eval_dev:
        ap.error("Legacy Week-2 dev-scoring script refuses to run without explicit --eval-dev (character dev is frozen; use run_encoder_scale.py or run_n1_benchmark.py for val-only runs).")

    out_root = pathlib.Path(args.out_root)
    runs_root = out_root / "runs"
    v0_reqs = [EV0 / f"{r}.requests.jsonl" for r in ("companion", "business", "guardian", "guide")]
    v0_keys = [EV0 / f"{r}.key.jsonl" for r in ("companion", "business", "guardian", "guide")]

    summary: dict[str, Any] = {
        "repo": args.repo,
        "licence": "MIT (clean)",
        "std_ddof": 1,
        "teacher_relabel": "Amazon-FMR/Ergo via HF Router --provider wafer (see per-arm stage2_train_targets / stage2_held_targets)",
        "selection_bias_note": (
            "best_epoch is selected by minimizing select NLL on each arm's 5-role validation split "
            "(with Ergo-relabelled stage2-heldout keys per arm), so heldout_* columns are epoch-selection-biased "
            "and differ in label set/size across arms. character dev has prior logged looks in dev-looks.jsonl; "
            "eval_v0_int8 and eval_v1_int8 are never used for epoch selection; sealed e2b-s1-data/acceptance.jsonl (R11) remains untouched."
        ),
        "seeds": args.seeds,
        "arms": {},
    }

    for arm in args.arms:
        cfg = ARM_CONFIGS[arm]
        seed_records = []
        for sd in args.seeds:
            rdir = runs_root / f"{arm}-s{sd}"
            run_train(arm, cfg, sd, rdir, args.repo)
            s_json = json.loads((rdir / "summary.json").read_text())

            dev_m = score_jsonl(
                [E2B / "character.requests.jsonl"],
                [E2B / "character.key.jsonl"],
                rdir / "dev-predictions-int8.jsonl",
                rdir / "dev-int8-metrics.json",
            )
            dev_diag = score_dev_diagnostics(rdir / "dev-predictions-int8.jsonl")
            if not args.no_log_dev_look:
                dg0 = dev_m["groups"]["all/any"]
                log_dev_look(
                    str(rdir / "dev-predictions-int8.jsonl"),
                    f"run_h256_ergospeak.py: {arm} seed={sd} dev + tiered evaluation",
                    {
                        "choice": round(dg0["choice_top1"], 4),
                        "noul": round(dg0["noul_acc"], 4),
                        "noul_brier": round(dg0["noul_brier"], 4),
                        "score_mae": round(dg0["score_mae"], 4),
                        "score_mae_median": dev_diag["score_mae_median"],
                        "nll": round(dg0["nll"], 4),
                    },
                )
            v0_comb = combine_pred_files(
                [rdir / f"eval-{r}-predictions-int8.jsonl" for r in ("companion", "business", "guardian", "guide")],
                rdir / "eval-v0-combined-int8.jsonl",
            )
            v0_m = score_jsonl(v0_reqs, v0_keys, v0_comb, rdir / "eval-v0-combined-int8-metrics.json")
            v1_m = score_v1_from_checkpoint(rdir, args.repo)
            tier = score_tiered_e2b_s1(rdir / "dev-predictions-int8.jsonl", escalate_frac=0.15)

            hq = s_json["heldout_quant"]
            role_agrees = [v["agree"] for v in hq.get("by_role", {}).values()]
            macro_acc = float(np.mean(role_agrees)) if role_agrees else 0.0
            dg = dev_m["groups"]["all/any"]
            v0g = v0_m["groups"]["all/any"]
            v1g = v1_m["groups"]["all/any"]

            seed_records.append({
                "seed": sd,
                "best_epoch": s_json["best_epoch"],
                "size_mib_int8": s_json["quant_size_mib"],
                "heldout_fp32_select_nll": round(s_json["heldout"]["select"], 4),
                "heldout_int8_select_nll": round(hq["select"], 4),
                "heldout_int8_noul_nll": round(hq["noul_nll"], 4),
                "heldout_int8_noul_agree": round(hq["noul_agree"], 4),
                "heldout_int8_macro_acc": round(macro_acc, 4),
                "heldout_int8_by_role": {k: round(v["agree"], 4) for k, v in hq.get("by_role", {}).items()},
                "heldout_int8_should_speak": hq.get("by_key", {}).get("should_speak"),
                "dev_int8": {
                    "choice": round(dg["choice_top1"], 4),
                    "noul": round(dg["noul_acc"], 4),
                    "noul_brier": round(dg["noul_brier"], 4),
                    "score_mae": round(dg["score_mae"], 4),
                    "score_mae_median": dev_diag["score_mae_median"],
                    "nll": round(dg["nll"], 4),
                    "ece_top1": round(dev_m["ece_top1_choice_noul"], 4),
                    **{k: v for k, v in dev_diag.items() if k.startswith("should_speak_")},
                },
                "eval_v0_int8": {
                    "choice": round(v0g["choice_top1"], 4),
                    "noul": round(v0g["noul_acc"], 4),
                    "noul_brier": round(v0g["noul_brier"], 4),
                    "score_mae": round(v0g["score_mae"], 4),
                    "nll": round(v0g["nll"], 4),
                },
                "eval_v1_int8": {
                    "choice": round(v1g["choice_top1"], 4),
                    "noul": round(v1g["noul_acc"], 4),
                    "noul_brier": round(v1g["noul_brier"], 4),
                    "score_mae": round(v1g["score_mae"], 4),
                    "nll": round(v1g["nll"], 4),
                },
                "tiered_e2b_s1": tier,
            })

        agg = {
            "heldout_int8_select_nll": mean_std([r["heldout_int8_select_nll"] for r in seed_records]),
            "heldout_int8_noul_nll": mean_std([r["heldout_int8_noul_nll"] for r in seed_records]),
            "heldout_int8_noul_agree": mean_std([r["heldout_int8_noul_agree"] for r in seed_records]),
            "heldout_int8_macro_acc": mean_std([r["heldout_int8_macro_acc"] for r in seed_records]),
            "dev_choice": mean_std([r["dev_int8"]["choice"] for r in seed_records]),
            "dev_noul": mean_std([r["dev_int8"]["noul"] for r in seed_records]),
            "dev_noul_brier": mean_std([r["dev_int8"]["noul_brier"] for r in seed_records]),
            "dev_should_speak_acc": mean_std([r["dev_int8"]["should_speak_acc"] for r in seed_records]),
            "dev_should_speak_brier": mean_std([r["dev_int8"]["should_speak_brier"] for r in seed_records]),
            "dev_should_speak_auroc": mean_std([r["dev_int8"]["should_speak_auroc"] for r in seed_records]),
            "dev_should_speak_pred_yes_rate": mean_std([r["dev_int8"]["should_speak_pred_yes_rate"] for r in seed_records]),
            "dev_score_mae": mean_std([r["dev_int8"]["score_mae"] for r in seed_records]),
            "dev_score_mae_median": mean_std([r["dev_int8"]["score_mae_median"] for r in seed_records]),
            "dev_nll": mean_std([r["dev_int8"]["nll"] for r in seed_records]),
            "v0_choice": mean_std([r["eval_v0_int8"]["choice"] for r in seed_records]),
            "v0_noul": mean_std([r["eval_v0_int8"]["noul"] for r in seed_records]),
            "v0_nll": mean_std([r["eval_v0_int8"]["nll"] for r in seed_records]),
            "v1_choice": mean_std([r["eval_v1_int8"]["choice"] for r in seed_records]),
            "v1_noul": mean_std([r["eval_v1_int8"]["noul"] for r in seed_records]),
            "v1_score_mae": mean_std([r["eval_v1_int8"]["score_mae"] for r in seed_records]),
            "v1_nll": mean_std([r["eval_v1_int8"]["nll"] for r in seed_records]),
            "tiered_15pct_choice": mean_std([r["tiered_e2b_s1"]["tiered_15pct_choice"] for r in seed_records]),
            "tiered_15pct_noul": mean_std([r["tiered_e2b_s1"]["tiered_15pct_noul"] for r in seed_records]),
            "tiered_15pct_score_mae": mean_std([r["tiered_e2b_s1"]["tiered_15pct_score_mae"] for r in seed_records]),
            "esc_auroc": mean_std([r["tiered_e2b_s1"]["esc_auroc"] for r in seed_records]),
        }
        summary["arms"][arm] = {
            "config": cfg,
            "size_mib_int8": seed_records[0]["size_mib_int8"],
            "mean_std_3seeds": agg,
            "seeds": seed_records,
        }

    if args.summary_out:
        out_path = pathlib.Path(args.summary_out)
    elif set(args.arms) == {"h256_ergo_da", "h256_ergo_dac"}:
        out_path = out_root / "h256_ergo_choice_summary.json"
    else:
        slug = "_".join(a[5:] if a.startswith("h256_") else a for a in args.arms)
        out_path = out_root / f"h256_{slug}_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== 3-Seed Ergo-Aligned H=256 Summary (INT8, 13.0 MiB) ===")
    for arm, info in summary["arms"].items():
        m = info["mean_std_3seeds"]
        print(
            f"{arm:22s} | held NLL {m['heldout_int8_select_nll'][0]:.3f}±{m['heldout_int8_select_nll'][1]:.3f} "
            f"macro {m['heldout_int8_macro_acc'][0]:.3f}±{m['heldout_int8_macro_acc'][1]:.3f} | "
            f"dev Ch {m['dev_choice'][0]:.3f}±{m['dev_choice'][1]:.3f} "
            f"Noul {m['dev_noul'][0]:.3f}±{m['dev_noul'][1]:.3f} (Brier {m['dev_noul_brier'][0]:.3f}) "
            f"Speak {m['dev_should_speak_acc'][0]:.3f} (AUC {m['dev_should_speak_auroc'][0]:.3f}, yes {m['dev_should_speak_pred_yes_rate'][0]:.2f}) "
            f"MAE {m['dev_score_mae'][0]:.3f}±{m['dev_score_mae'][1]:.3f} (med {m['dev_score_mae_median'][0]:.3f}) | "
            f"v0 Ch {m['v0_choice'][0]:.3f} NLL {m['v0_nll'][0]:.3f} | "
            f"v1 Ch {m['v1_choice'][0]:.3f} Noul {m['v1_noul'][0]:.3f} NLL {m['v1_nll'][0]:.3f} | "
            f"Tier15 Ch {m['tiered_15pct_choice'][0]:.3f} Noul {m['tiered_15pct_noul'][0]:.3f} MAE {m['tiered_15pct_score_mae'][0]:.3f}"
        )
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
