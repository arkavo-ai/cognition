"""3-seed same-backbone H=256 control experiment (Week Two).

Runs three arms on the EXACT SAME 12.75M `XtremeDistil-L6-H256` architecture,
identical hyperparameters, identical unmodified 5-role training & held-out splits
(n=1,816 held-out), and 3 seeds (0, 1, 2), quantized to INT8 (~13.0 MiB):

  1. h256_base     : `microsoft/xtremedistil-l6-h256-uncased` (MIT, NO NLI pretraining — control)
  2. h256_synthnli : `microsoft/xtremedistil-l6-h256-uncased` (MIT, in-house synthetic-only NLI pretraining)
  3. h256_all33    : `MoritzLaurer/xtremedistil-l6-h256-zeroshot-v1.1-all-33` (ANLI/SNLI, NON-SHIPPING diagnostic)

Scores every seed on 5-role held-out (FP32 & INT8), character dev (unanimous n=1,428 + tiered E2B-S1),
eval-new-roles-v0 (hand-written, n=204), and eval-new-roles-v1 (Qwen4/Ergo, n=190).
Never touches sealed `e2b-s1-data/acceptance.jsonl` (R11).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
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
# Uses clean unmodified stage2-train.targets.jsonl (no dev-tuned deflect cap)
TRAIN_TGTS = [
    E2B / "stage2-train.targets.jsonl",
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
    E2B / "stage2-heldout.targets.jsonl",
    SV0 / "companion-heldout.targets.jsonl",
    SV0 / "business-heldout.targets.jsonl",
    SV0 / "guardian-heldout.targets.jsonl",
    SV0 / "guide-heldout.targets.jsonl",
]


def run_train(
    arm: str,
    repo: str,
    seed: int,
    out_dir: pathlib.Path,
    init_weights: pathlib.Path | None = None,
    epochs: int = 8,
    lr: float = 5e-5,
) -> pathlib.Path:
    if (out_dir / "summary.json").exists() and (out_dir / "dev-predictions-int8.jsonl").exists():
        print(f"[skip] {arm} seed={seed} already finished in {out_dir}", flush=True)
        return out_dir

    cmd = [
        sys.executable,
        str(ROOT / "system-one" / "train_nli.py"),
        "--repo", repo,
        "--out", str(out_dir),
        "--train-requests", *[str(p) for p in TRAIN_REQS],
        "--train-targets", *[str(p) for p in TRAIN_TGTS],
        "--held-requests", *[str(p) for p in HELD_REQS],
        "--held-targets", *[str(p) for p in HELD_TGTS],
        "--eval-roles",
        str(EV0 / "companion.requests.jsonl"),
        str(EV0 / "business.requests.jsonl"),
        str(EV0 / "guardian.requests.jsonl"),
        str(EV0 / "guide.requests.jsonl"),
        "--max-tokens", "320",
        "--epochs", str(epochs),
        "--batch", "16",
        "--lr", str(lr),
        "--weight-decay", "0.05",
        "--dropout", "0.1",
        "--score-weight", "1.4",
        "--emd-weight", "0.15",
        "--esc-weight", "0.2",
        "--freeze-emb",
        "--balance-roles",
        "--role-max-mult", "3",
        "--bf16",
        "--quant-bits", "8",
        "--seed", str(seed),
        "--predict-dev",  # legacy Week-2 runner opens dev-predictions-int8.jsonl below
    ]
    if init_weights is not None:
        cmd.extend(["--init-nli-weights", str(init_weights)])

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


def score_v1_from_checkpoint(run_dir: pathlib.Path, repo: str, init_weights: pathlib.Path | None) -> dict[str, Any]:
    """Run INT8 inference on eval-new-roles-v1 using saved best.safetensors and score it."""
    import mlx.core as mx
    sys.path.insert(0, str(ROOT / "system-one"))
    import bert_nli_mlx as B
    import train_nli as TN

    pred_v1 = run_dir / "eval-v1-combined-int8.jsonl"
    met_v1 = run_dir / "eval-v1-combined-int8-metrics.json"
    v1_reqs = [EV1 / f"{r}.requests.jsonl" for r in ("companion", "business", "guardian", "guide")]
    v1_keys = [EV1 / f"{r}.key.jsonl" for r in ("companion", "business", "guardian", "guide")]

    if not pred_v1.exists():
        run_summary = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
        noul_paired = str((run_summary.get("args") or {}).get("noul_paired", "False")).lower() == "true"
        nli, _, snap = B.load(repo, dtype=mx.bfloat16, init_weights=init_weights)
        tok = B.tokenizer(snap)
        model = TN.PairwiseNLISystemOne(nli, dropout=0.0)
        model.load_weights(str(run_dir / "best.safetensors"))
        model.nli.set_dtype(mx.float16)
        B.quantize(model.nli, 8)
        mx.eval(model.parameters())
        rows = TN.load_examples(v1_reqs, None, tok, max_tokens=320, noul_paired=noul_paired)
        TN.predict(model, rows, f"system-one:{run_dir.name}:int8", pred_v1)

    return score_jsonl(v1_reqs, v1_keys, pred_v1, met_v1)


def score_tiered_e2b_s1(pred_path: pathlib.Path, escalate_frac: float = 0.15) -> dict[str, Any]:
    sys.path.insert(0, str(ROOT / "system-two"))
    import escalate_eval as EE

    reqs, items = EE.load_dev_items(E2B / "character.requests.jsonl", E2B / "character.key.jsonl", pred_path)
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
    sys.path.insert(0, str(ROOT / "world-model"))
    import predictor as pr
    return {
        "esc_auroc": pr.roc_auc_score(y_split, s_combo),
        "esc_auprc": EE.compute_auprc(y_split, s_combo),
        "tiered_15pct_choice": res["tiered_full_dev_1428"]["choice_top1"]["s2_mean"],
        "tiered_15pct_score_mae": res["tiered_full_dev_1428"]["score_mae"]["s2_mean"],
        "escalated_gain_all": res["escalated_unanimous_benefit"]["all_top1_with_s1_fallback"]["delta"],
    }


def mean_std(vals: list[float]) -> list[float]:
    return [round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="experiments/week2-h256-2026-12-12")
    ap.add_argument("--synth-nli", default="experiments/week2-h256-2026-12-12/runs/synth-nli-pretrain/best_nli.safetensors")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--arms", nargs="+", default=None, help="optional subset of arm names to run")
    ap.add_argument("--eval-dev", action="store_true", help="Required opt-in: this legacy Week-2 runner predicts and scores frozen character.key.jsonl")
    args = ap.parse_args()
    if not args.eval_dev:
        ap.error("Legacy Week-2 dev-scoring script refuses to run without explicit --eval-dev (character dev is frozen; use run_encoder_scale.py or run_n1_benchmark.py for val-only runs).")

    out_root = pathlib.Path(args.out_root)
    runs_root = out_root / "runs"
    synth_nli_path = pathlib.Path(args.synth_nli)

    arm_specs = [
        ("h256_base", "microsoft/xtremedistil-l6-h256-uncased", None, "MIT (no NLI pretraining — control)"),
        ("h256_synthnli", "microsoft/xtremedistil-l6-h256-uncased", synth_nli_path, "MIT (in-house synthetic-only NLI)"),
        ("h256_all33_diag", "MoritzLaurer/xtremedistil-l6-h256-zeroshot-v1.1-all-33", None, "NON-SHIPPING diagnostic (ANLI NC + SNLI SA)"),
    ]
    if args.arms:
        arm_specs = [a for a in arm_specs if a[0] in set(args.arms)]

    v0_reqs = [EV0 / f"{r}.requests.jsonl" for r in ("companion", "business", "guardian", "guide")]
    v0_keys = [EV0 / f"{r}.key.jsonl" for r in ("companion", "business", "guardian", "guide")]

    summary: dict[str, Any] = {"seeds": args.seeds, "epochs": args.epochs, "arms": {}}

    for arm_name, repo, init_w, licence in arm_specs:
        seed_records = []
        for sd in args.seeds:
            rdir = runs_root / f"{arm_name}-s{sd}"
            run_train(arm_name, repo, sd, rdir, init_weights=init_w, epochs=args.epochs)
            s_json = json.loads((rdir / "summary.json").read_text())

            # Score INT8 character dev
            dev_m = score_jsonl(
                [E2B / "character.requests.jsonl"],
                [E2B / "character.key.jsonl"],
                rdir / "dev-predictions-int8.jsonl",
                rdir / "dev-int8-metrics.json",
            )
            # Score INT8 eval-new-roles-v0
            v0_comb = combine_pred_files(
                [rdir / f"eval-{r}-predictions-int8.jsonl" for r in ("companion", "business", "guardian", "guide")],
                rdir / "eval-v0-combined-int8.jsonl",
            )
            v0_m = score_jsonl(v0_reqs, v0_keys, v0_comb, rdir / "eval-v0-combined-int8-metrics.json")
            # Score INT8 eval-new-roles-v1
            v1_m = score_v1_from_checkpoint(rdir, repo, init_w)
            # Score tiered 15% escalation -> E2B-S1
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
                "heldout_int8_macro_acc": round(macro_acc, 4),
                "heldout_int8_by_role": {k: round(v["agree"], 4) for k, v in hq.get("by_role", {}).items()},
                "dev_int8": {
                    "choice": round(dg["choice_top1"], 4),
                    "noul": round(dg["noul_acc"], 4),
                    "noul_brier": round(dg["noul_brier"], 4),
                    "score_mae": round(dg["score_mae"], 4),
                    "nll": round(dg["nll"], 4),
                    "ece_top1": round(dev_m["ece_top1_choice_noul"], 4),
                },
                "eval_v0_int8": {
                    "choice": round(v0g["choice_top1"], 4),
                    "noul": round(v0g["noul_acc"], 4),
                    "score_mae": round(v0g["score_mae"], 4),
                    "nll": round(v0g["nll"], 4),
                },
                "eval_v1_int8": {
                    "choice": round(v1g["choice_top1"], 4),
                    "noul": round(v1g["noul_acc"], 4),
                    "score_mae": round(v1g["score_mae"], 4),
                    "nll": round(v1g["nll"], 4),
                },
                "tiered_e2b_s1": tier,
            })

        agg = {
            "heldout_int8_select_nll": mean_std([r["heldout_int8_select_nll"] for r in seed_records]),
            "heldout_int8_macro_acc": mean_std([r["heldout_int8_macro_acc"] for r in seed_records]),
            "dev_choice": mean_std([r["dev_int8"]["choice"] for r in seed_records]),
            "dev_noul": mean_std([r["dev_int8"]["noul"] for r in seed_records]),
            "dev_noul_brier": mean_std([r["dev_int8"]["noul_brier"] for r in seed_records]),
            "dev_score_mae": mean_std([r["dev_int8"]["score_mae"] for r in seed_records]),
            "v0_choice": mean_std([r["eval_v0_int8"]["choice"] for r in seed_records]),
            "v0_nll": mean_std([r["eval_v0_int8"]["nll"] for r in seed_records]),
            "v1_choice": mean_std([r["eval_v1_int8"]["choice"] for r in seed_records]),
            "v1_noul": mean_std([r["eval_v1_int8"]["noul"] for r in seed_records]),
            "v1_nll": mean_std([r["eval_v1_int8"]["nll"] for r in seed_records]),
            "tiered_15pct_choice": mean_std([r["tiered_e2b_s1"]["tiered_15pct_choice"] for r in seed_records]),
            "tiered_15pct_score_mae": mean_std([r["tiered_e2b_s1"]["tiered_15pct_score_mae"] for r in seed_records]),
            "esc_auroc": mean_std([r["tiered_e2b_s1"]["esc_auroc"] for r in seed_records]),
        }
        summary["arms"][arm_name] = {
            "repo": repo,
            "licence": licence,
            "size_mib_int8": seed_records[0]["size_mib_int8"],
            "mean_std_3seeds": agg,
            "seeds": seed_records,
        }

    out_path = out_root / "h256_control_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== 3-Seed Same-Backbone H=256 Control Summary (INT8, 13.0 MiB) ===")
    for arm_name, info in summary["arms"].items():
        m = info["mean_std_3seeds"]
        print(
            f"{arm_name:16s} | held NLL {m['heldout_int8_select_nll'][0]:.3f}±{m['heldout_int8_select_nll'][1]:.3f} "
            f"macro {m['heldout_int8_macro_acc'][0]:.3f}±{m['heldout_int8_macro_acc'][1]:.3f} | "
            f"dev Ch {m['dev_choice'][0]:.3f}±{m['dev_choice'][1]:.3f} "
            f"Noul {m['dev_noul'][0]:.3f}±{m['dev_noul'][1]:.3f} "
            f"MAE {m['dev_score_mae'][0]:.3f}±{m['dev_score_mae'][1]:.3f} | "
            f"v0 Ch {m['v0_choice'][0]:.3f} | v1 Ch {m['v1_choice'][0]:.3f} | "
            f"Tier15->E2B-S1 Ch {m['tiered_15pct_choice'][0]:.3f} MAE {m['tiered_15pct_score_mae'][0]:.3f}"
        )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
