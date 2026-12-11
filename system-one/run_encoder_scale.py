"""Controlled encoder-scaling benchmark on a SINGLE FROZEN validation split (`<= 50M` / `<= 25 MiB` INT8).

Compares clean-licence BERT encoders head-to-head on identical training targets and an identical,
SHA-256-verified frozen 5-role validation split so `heldout_int8_select_nll` and `heldout_int8_macro_acc`
are directly apples-to-apples across every arm (eliminating PR #15's cross-arm split drift).

Supports `--val-only` for zero-dev-look hyperparameter calibration (e.g. choosing LR for a new H=384
backbone strictly by frozen validation select NLL before ever touching `character` dev).
Reports sample std (`ddof=1`) across seeds. Never touches sealed `e2b-s1-data/acceptance.jsonl` (R11).
"""
from __future__ import annotations

import argparse
import hashlib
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
DEV_LOOKS_LOG = ROOT / "experiments" / "system-one-2026-12-09" / "dev-looks.jsonl"

sys.path.insert(0, str(ROOT / "system-one"))
import run_h256_ergospeak as RHE  # noqa: E402


ENCODER_ARMS: dict[str, dict[str, Any]] = {
    "h256_ergo_da": {
        "repo": "microsoft/xtremedistil-l6-h256-uncased",
        "licence": "MIT (LICENSE file; XtremeDistilTransformers MNLI task-transfer caveat — see datasets/licences.md)",
        "lr": 1e-4,
        "epochs": 6,
        "batch": 16,
        "score_weight": 1.4,
        "emd_weight": 0.15,
        "label_smooth": 0.0,
        "desc": "MIT XtremeDistil-L6-H256 (12.77M, 13.00 MiB MLX INT8 / 12.30 MiB Core ML INT8)",
    },
    "minilm384_lr5e5": {
        "repo": "nreimers/MiniLM-L6-H384-uncased",
        "licence": "MIT (card; pure Wiki+BookCorpus MiniLM distillation)",
        "lr": 5e-5,
        "epochs": 6,
        "batch": 16,
        "score_weight": 1.4,
        "emd_weight": 0.15,
        "label_smooth": 0.0,
        "desc": "MIT MiniLM-L6-H384 (22.74M, 23.14 MiB MLX INT8) lr=5e-5",
    },
    "minilm384_lr1e4": {
        "repo": "nreimers/MiniLM-L6-H384-uncased",
        "licence": "MIT (card; pure Wiki+BookCorpus MiniLM distillation)",
        "lr": 1e-4,
        "epochs": 6,
        "batch": 16,
        "score_weight": 1.4,
        "emd_weight": 0.15,
        "label_smooth": 0.0,
        "desc": "MIT MiniLM-L6-H384 (22.74M, 23.14 MiB MLX INT8) lr=1e-4",
    },
    "xdistil384_lr5e5": {
        "repo": "microsoft/xtremedistil-l6-h384-uncased",
        "licence": "MIT (LICENSE file; XtremeDistilTransformers MNLI task-transfer caveat — see datasets/licences.md)",
        "lr": 5e-5,
        "epochs": 6,
        "batch": 16,
        "score_weight": 1.4,
        "emd_weight": 0.15,
        "label_smooth": 0.0,
        "desc": "MIT XtremeDistil-L6-H384 (22.74M, 23.14 MiB MLX INT8) lr=5e-5",
    },
    "xdistil384_lr1e4": {
        "repo": "microsoft/xtremedistil-l6-h384-uncased",
        "licence": "MIT (LICENSE file; XtremeDistilTransformers MNLI task-transfer caveat — see datasets/licences.md)",
        "lr": 1e-4,
        "epochs": 6,
        "batch": 16,
        "score_weight": 1.4,
        "emd_weight": 0.15,
        "label_smooth": 0.0,
        "desc": "MIT XtremeDistil-L6-H384 (22.74M, 23.14 MiB MLX INT8) lr=1e-4",
    },
}


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_train_arm(
    arm: str,
    cfg: dict[str, Any],
    seed: int,
    out_dir: pathlib.Path,
    stage2_train_targets: pathlib.Path,
    stage2_held_targets: pathlib.Path,
    predict_dev: bool = False,
) -> pathlib.Path:
    expected_pred = "dev-predictions-int8.jsonl" if predict_dev else "heldout-predictions-int8.jsonl"
    if (out_dir / "summary.json").exists() and (out_dir / expected_pred).exists():
        print(f"[skip] {arm} seed={seed} already finished in {out_dir}", flush=True)
        return out_dir

    train_tgts = [stage2_train_targets, *RHE.TRAIN_TGTS[1:]]
    held_tgts = [stage2_held_targets, *RHE.HELD_TGTS[1:]]

    cmd = [
        sys.executable,
        str(ROOT / "system-one" / "train_nli.py"),
        "--repo", cfg["repo"],
        "--out", str(out_dir),
        "--train-requests", *[str(p) for p in RHE.TRAIN_REQS],
        "--train-targets", *[str(p) for p in train_tgts],
        "--held-requests", *[str(p) for p in RHE.HELD_REQS],
        "--held-targets", *[str(p) for p in held_tgts],
        "--eval-roles",
        str(EV0 / "companion.requests.jsonl"),
        str(EV0 / "business.requests.jsonl"),
        str(EV0 / "guardian.requests.jsonl"),
        str(EV0 / "guide.requests.jsonl"),
        "--max-tokens", "320",
        "--epochs", str(cfg["epochs"]),
        "--batch", str(cfg["batch"]),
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
    ]
    if predict_dev:
        cmd.append("--predict-dev")
    print(f"\n>>> Training {arm} ({cfg['repo']}, lr={cfg['lr']}) seed={seed} -> {out_dir}", flush=True)
    subprocess.run(cmd, check=True)
    return out_dir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="experiments/week2-h256-2026-12-12")
    ap.add_argument("--arms", nargs="+", required=True, choices=sorted(ENCODER_ARMS.keys()))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--stage2-train-targets", type=pathlib.Path, default=E2B / "stage2-train-ergo-da.targets.jsonl")
    ap.add_argument("--stage2-held-targets", type=pathlib.Path, default=E2B / "stage2-heldout-ergo-da.targets.jsonl")
    ap.add_argument("--run-prefix", default="", help="Optional prefix for run directories (e.g. dat_ when training on ergo-dat)")
    ap.add_argument("--val-only", action="store_true", help="Default (kept as backward-compatible alias): report ONLY frozen 5-role validation metrics (0 character dev looks)")
    ap.add_argument("--eval-dev", action="store_true", help="Opt-in: predict and score frozen character.key.jsonl dev split (disabled by default to enforce character dev freeze)")
    ap.add_argument("--no-log-dev-look", action="store_true", help="Skip appending to dev-looks.jsonl when re-aggregating already-logged runs")
    ap.add_argument("--summary-out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    if args.val_only and args.eval_dev:
        ap.error("Cannot specify both --val-only and --eval-dev")
    val_only = not args.eval_dev

    out_root = pathlib.Path(args.out_root)
    runs_root = out_root / "runs"
    v0_reqs = [EV0 / f"{r}.requests.jsonl" for r in ("companion", "business", "guardian", "guide")]
    v0_keys = [EV0 / f"{r}.key.jsonl" for r in ("companion", "business", "guardian", "guide")]

    held_tgts = [args.stage2_held_targets, *RHE.HELD_TGTS[1:]]
    train_tgts = [args.stage2_train_targets, *RHE.TRAIN_TGTS[1:]]

    def _rel(p: pathlib.Path) -> str:
        rp = p.resolve()
        return str(rp.relative_to(ROOT)) if rp.is_relative_to(ROOT) else str(p)

    summary: dict[str, Any] = {
        "std_ddof": 1,
        "val_only": bool(val_only),
        "frozen_validation_split": {
            "files": [_rel(p) for p in held_tgts],
            "sha256": {p.name: _sha256_file(p) for p in held_tgts},
        },
        "train_split": {
            "stage2_train_targets": _rel(args.stage2_train_targets),
            "stage2_train_sha256": _sha256_file(args.stage2_train_targets),
            "num_target_files": len(train_tgts),
        },
        "selection_bias_note": (
            "All arms in this summary are trained on the exact same training targets and evaluated on the "
            "exact same single frozen 5-role validation split (verified by SHA-256 above). best_epoch is "
            "selected by minimizing select NLL on that frozen validation split for every arm, so heldout_* "
            "columns are epoch-selection-biased in absolute terms while directly comparable across arms. "
            "eval_v0_int8 and eval_v1_int8 are never used for epoch selection; sealed e2b-s1-data/acceptance.jsonl (R11) remains untouched."
        ),
        "seeds": args.seeds,
        "arms": {},
    }

    for arm in args.arms:
        cfg = ENCODER_ARMS[arm]
        seed_records = []
        for sd in args.seeds:
            rname = f"{args.run_prefix}{arm}-s{sd}"
            rdir = runs_root / rname
            run_train_arm(
                arm, cfg, sd, rdir, args.stage2_train_targets, args.stage2_held_targets,
                predict_dev=not val_only,
            )
            s_json = json.loads((rdir / "summary.json").read_text())
            hq = s_json["heldout_quant"]
            role_agrees = [v["agree"] for v in hq.get("by_role", {}).values()]
            macro_acc = float(np.mean(role_agrees)) if role_agrees else 0.0

            rec: dict[str, Any] = {
                "seed": sd,
                "run_dir": str(rdir),
                "total_params": s_json["total_params"],
                "best_epoch": s_json["best_epoch"],
                "heldout_rows": s_json["heldout_rows"],
                "size_mib_int8": s_json["quant_size_mib"],
                "heldout_fp32_select_nll": round(s_json["heldout"]["select"], 4),
                "heldout_int8_select_nll": round(hq["select"], 4),
                "heldout_int8_choice_agree": round(hq["choice_agree"], 4),
                "heldout_int8_choice_nll": round(hq["choice_nll"], 4),
                "heldout_int8_noul_agree": round(hq["noul_agree"], 4),
                "heldout_int8_noul_nll": round(hq["noul_nll"], 4),
                "heldout_int8_score_mae": round(hq.get("score_mae", 0.0), 4),
                "heldout_int8_score_nll": round(hq["score_nll"], 4),
                "heldout_int8_macro_acc": round(macro_acc, 4),
                "heldout_int8_by_role": {k: round(v["agree"], 4) for k, v in hq.get("by_role", {}).items()},
            }

            if not val_only:
                dev_m = RHE.score_jsonl(
                    [E2B / "character.requests.jsonl"],
                    [E2B / "character.key.jsonl"],
                    rdir / "dev-predictions-int8.jsonl",
                    rdir / "dev-int8-metrics.json",
                )
                dev_diag = RHE.score_dev_diagnostics(rdir / "dev-predictions-int8.jsonl")
                dg = dev_m["groups"]["all/any"]
                if not args.no_log_dev_look:
                    RHE.log_dev_look(
                        str(rdir / "dev-predictions-int8.jsonl"),
                        f"run_encoder_scale.py: {rname} dev + tiered evaluation (frozen split)",
                        {
                            "choice": round(dg["choice_top1"], 4),
                            "noul": round(dg["noul_acc"], 4),
                            "noul_brier": round(dg["noul_brier"], 4),
                            "score_mae": round(dg["score_mae"], 4),
                            "score_mae_median": dev_diag["score_mae_median"],
                            "nll": round(dg["nll"], 4),
                        },
                    )
                v0_comb = RHE.combine_pred_files(
                    [rdir / f"eval-{r}-predictions-int8.jsonl" for r in ("companion", "business", "guardian", "guide")],
                    rdir / "eval-v0-combined-int8.jsonl",
                )
                v0_m = RHE.score_jsonl(v0_reqs, v0_keys, v0_comb, rdir / "eval-v0-combined-int8-metrics.json")
                v1_m = RHE.score_v1_from_checkpoint(rdir, cfg["repo"])
                tier = RHE.score_tiered_e2b_s1(rdir / "dev-predictions-int8.jsonl", escalate_frac=0.15)
                v0g = v0_m["groups"]["all/any"]
                v1g = v1_m["groups"]["all/any"]
                rec["dev_int8"] = {
                    "choice": round(dg["choice_top1"], 4),
                    "noul": round(dg["noul_acc"], 4),
                    "noul_brier": round(dg["noul_brier"], 4),
                    "score_mae": round(dg["score_mae"], 4),
                    "score_mae_median": dev_diag["score_mae_median"],
                    "nll": round(dg["nll"], 4),
                    "ece_top1": round(dev_m["ece_top1_choice_noul"], 4),
                    **{k: v for k, v in dev_diag.items() if k.startswith("should_speak_")},
                }
                rec["eval_v0_int8"] = {
                    "choice": round(v0g["choice_top1"], 4),
                    "noul": round(v0g["noul_acc"], 4),
                    "noul_brier": round(v0g["noul_brier"], 4),
                    "score_mae": round(v0g["score_mae"], 4),
                    "nll": round(v0g["nll"], 4),
                }
                rec["eval_v1_int8"] = {
                    "choice": round(v1g["choice_top1"], 4),
                    "noul": round(v1g["noul_acc"], 4),
                    "noul_brier": round(v1g["noul_brier"], 4),
                    "score_mae": round(v1g["score_mae"], 4),
                    "nll": round(v1g["nll"], 4),
                }
                rec["tiered_e2b_s1"] = tier

            seed_records.append(rec)

        agg: dict[str, Any] = {
            "heldout_int8_select_nll": RHE.mean_std([r["heldout_int8_select_nll"] for r in seed_records]),
            "heldout_int8_choice_agree": RHE.mean_std([r["heldout_int8_choice_agree"] for r in seed_records]),
            "heldout_int8_noul_agree": RHE.mean_std([r["heldout_int8_noul_agree"] for r in seed_records]),
            "heldout_int8_score_mae": RHE.mean_std([r["heldout_int8_score_mae"] for r in seed_records]),
            "heldout_int8_macro_acc": RHE.mean_std([r["heldout_int8_macro_acc"] for r in seed_records]),
        }
        if not val_only:
            agg.update({
                "dev_choice": RHE.mean_std([r["dev_int8"]["choice"] for r in seed_records]),
                "dev_noul": RHE.mean_std([r["dev_int8"]["noul"] for r in seed_records]),
                "dev_noul_brier": RHE.mean_std([r["dev_int8"]["noul_brier"] for r in seed_records]),
                "dev_should_speak_acc": RHE.mean_std([r["dev_int8"]["should_speak_acc"] for r in seed_records]),
                "dev_should_speak_auroc": RHE.mean_std([r["dev_int8"]["should_speak_auroc"] for r in seed_records]),
                "dev_score_mae": RHE.mean_std([r["dev_int8"]["score_mae"] for r in seed_records]),
                "dev_score_mae_median": RHE.mean_std([r["dev_int8"]["score_mae_median"] for r in seed_records]),
                "dev_ece_top1": RHE.mean_std([r["dev_int8"]["ece_top1"] for r in seed_records]),
                "dev_nll": RHE.mean_std([r["dev_int8"]["nll"] for r in seed_records]),
                "v0_choice": RHE.mean_std([r["eval_v0_int8"]["choice"] for r in seed_records]),
                "v0_nll": RHE.mean_std([r["eval_v0_int8"]["nll"] for r in seed_records]),
                "v1_choice": RHE.mean_std([r["eval_v1_int8"]["choice"] for r in seed_records]),
                "v1_noul": RHE.mean_std([r["eval_v1_int8"]["noul"] for r in seed_records]),
                "v1_score_mae": RHE.mean_std([r["eval_v1_int8"]["score_mae"] for r in seed_records]),
                "v1_nll": RHE.mean_std([r["eval_v1_int8"]["nll"] for r in seed_records]),
                "tiered_15pct_choice": RHE.mean_std([r["tiered_e2b_s1"]["tiered_15pct_choice"] for r in seed_records]),
                "tiered_15pct_noul": RHE.mean_std([r["tiered_e2b_s1"]["tiered_15pct_noul"] for r in seed_records]),
                "tiered_15pct_score_mae": RHE.mean_std([r["tiered_e2b_s1"]["tiered_15pct_score_mae"] for r in seed_records]),
                "esc_auroc": RHE.mean_std([r["tiered_e2b_s1"]["esc_auroc"] for r in seed_records]),
                "esc_auprc": RHE.mean_std([r["tiered_e2b_s1"]["esc_auprc"] for r in seed_records]),
            })
        summary["arms"][arm] = {
            "config": cfg,
            "total_params": seed_records[0]["total_params"],
            "size_mib_int8": seed_records[0]["size_mib_int8"],
            "heldout_rows": seed_records[0]["heldout_rows"],
            "mean_std": agg,
            "seeds": seed_records,
        }

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== Frozen-Validation-Split Encoder Scaling Summary ({'VAL-ONLY' if val_only else 'FULL'}) ===")
    for arm, info in summary["arms"].items():
        m = info["mean_std"]
        line = (
            f"{arm:18s} ({info['size_mib_int8']:5.2f} MiB, n_val={info['heldout_rows']}) | "
            f"val NLL {m['heldout_int8_select_nll'][0]:.4f}±{m['heldout_int8_select_nll'][1]:.4f} "
            f"macro {m['heldout_int8_macro_acc'][0]:.4f} "
            f"Ch {m['heldout_int8_choice_agree'][0]:.4f} Noul {m['heldout_int8_noul_agree'][0]:.4f} MAE {m['heldout_int8_score_mae'][0]:.4f}"
        )
        if not val_only:
            line += (
                f" || dev Ch {m['dev_choice'][0]:.4f}±{m['dev_choice'][1]:.4f} "
                f"Noul {m['dev_noul'][0]:.4f}±{m['dev_noul'][1]:.4f} "
                f"MAE {m['dev_score_mae'][0]:.4f} (med {m['dev_score_mae_median'][0]:.4f}) "
                f"v0 {m['v0_choice'][0]:.4f} v1 {m['v1_choice'][0]:.4f}/{m['v1_noul'][0]:.4f}"
            )
        print(line)
    print(f"Wrote {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
