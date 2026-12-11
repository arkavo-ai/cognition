"""Controlled zero-dev-look benchmark for N1 Single-Pass Decision Encoder (`H=256`, `T=320` vs `T=512`).

Trains on the EXACT same `stage2-train-ergo-dat` + 4 synthetic roles split and evaluates on the
EXACT same frozen 5-role validation split (`n=1,889`, SHA-256 verified) as pairwise
`dat_h256_ergo_da` and `dat_xdistil384_lr1e4`. Scores out-of-selection `eval-new-roles-v0` and
`eval-new-roles-v1`. ZERO reads of `character.key.jsonl` or sealed `acceptance.jsonl` (R11).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
E2B = ROOT / "datasets" / "e2b-s1"
EV0 = ROOT / "datasets" / "eval-new-roles-v0"
EV1 = ROOT / "datasets" / "eval-new-roles-v1"
OUT_ROOT = ROOT / "experiments" / "week3-n1-singlepass-2026-12-12"

sys.path.insert(0, str(ROOT / "system-one"))
sys.path.insert(0, str(ROOT / "evaluation" / "decision_eval"))
import run_h256_ergospeak as RHE  # noqa: E402
import score as S  # noqa: E402

ARMS: dict[str, dict[str, Any]] = {
    "sp_h256_t320_lr1e4": {
        "repo": "microsoft/xtremedistil-l6-h256-uncased",
        "max_tokens": 320,
        "lr": 1e-4,
        "head_lr_mult": 3.0,
        "epochs": 6,
        "batch": 16,
        "cdf_loss": "l1",
        "desc": "N1 single-pass H=256 T=320 lr=1e-4 (context ablation vs T=512)",
    },
    "sp_h256_t512_lr1e4": {
        "repo": "microsoft/xtremedistil-l6-h256-uncased",
        "max_tokens": 512,
        "lr": 1e-4,
        "head_lr_mult": 3.0,
        "epochs": 6,
        "batch": 16,
        "cdf_loss": "l1",
        "desc": "N1 single-pass H=256 T=512 lr=1e-4",
    },
    "sp_h256_t512_lr2e4": {
        "repo": "microsoft/xtremedistil-l6-h256-uncased",
        "max_tokens": 512,
        "lr": 2e-4,
        "head_lr_mult": 2.0,
        "epochs": 6,
        "batch": 16,
        "cdf_loss": "l1",
        "desc": "N1 single-pass H=256 T=512 lr=2e-4",
    },
    "sp_h256_t320_lr2e4": {
        "repo": "microsoft/xtremedistil-l6-h256-uncased",
        "max_tokens": 320,
        "lr": 2e-4,
        "head_lr_mult": 2.0,
        "epochs": 6,
        "batch": 16,
        "cdf_loss": "l1",
        "desc": "N1 single-pass H=256 T=320 lr=2e-4 (A18 Pro 8.7ms b=5 ANE-SRAM sweet spot)",
    },
    "sp_h256_t448_lr2e4": {
        "repo": "microsoft/xtremedistil-l6-h256-uncased",
        "max_tokens": 448,
        "lr": 2e-4,
        "head_lr_mult": 2.0,
        "epochs": 6,
        "batch": 16,
        "cdf_loss": "l1",
        "desc": "N1 single-pass H=256 T=448 lr=2e-4",
    },
    "sp_h384_t512_lr1e4": {
        "repo": "microsoft/xtremedistil-l6-h384-uncased",
        "max_tokens": 512,
        "lr": 1e-4,
        "head_lr_mult": 3.0,
        "epochs": 6,
        "batch": 16,
        "cdf_loss": "l1",
        "desc": "N1 single-pass H=384 T=512 lr=1e-4",
    },
}


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(path: pathlib.Path) -> str:
    rp = path.resolve()
    return str(rp.relative_to(ROOT)) if rp.is_relative_to(ROOT) else str(path)


def _score_eval_split(
    pred_files: list[pathlib.Path],
    req_files: list[pathlib.Path],
    key_files: list[pathlib.Path],
    run_dir: pathlib.Path,
    tag: str,
) -> dict[str, Any]:
    comb = RHE.combine_pred_files(pred_files, run_dir / f"eval-{tag}-combined-int8.jsonl")
    res = RHE.score_jsonl(req_files, key_files, comb, run_dir / f"eval-{tag}-combined-int8-metrics.json")
    g = (res.get("groups") or {}).get("all/any") or {}
    return {
        "choice": round(g["choice_top1"], 4) if "choice_top1" in g else None,
        "noul": round(g["noul_acc"], 4) if "noul_acc" in g else None,
        "score_mae": round(g.get("score_mae_median", g.get("score_mae")), 4) if ("score_mae_median" in g or "score_mae" in g) else None,
        "nll": round(g["nll"], 4) if "nll" in g else None,
    }


def run_arm_seed(arm: str, cfg: dict[str, Any], seed: int, out_dir: pathlib.Path) -> pathlib.Path:
    if (out_dir / "summary.json").exists() and (out_dir / "heldout-predictions-int8.jsonl").exists():
        print(f"[skip] {arm} s{seed} already complete in {out_dir}", flush=True)
        return out_dir

    tr_tgts = [E2B / "stage2-train-ergo-dat.targets.jsonl", *RHE.TRAIN_TGTS[1:]]
    he_tgts = [E2B / "stage2-heldout-ergo-dat.targets.jsonl", *RHE.HELD_TGTS[1:]]
    eval_roles = [
        *[EV0 / f"{r}.requests.jsonl" for r in ("companion", "business", "guardian", "guide")],
        *[EV1 / f"{r}.requests.jsonl" for r in ("companion", "business", "guardian", "guide")],
    ]
    cmd = [
        sys.executable,
        str(ROOT / "system-one" / "train_single_pass.py"),
        "--repo", cfg["repo"],
        "--out", str(out_dir),
        "--train-requests", *[str(p) for p in RHE.TRAIN_REQS],
        "--train-targets", *[str(p) for p in tr_tgts],
        "--held-requests", *[str(p) for p in RHE.HELD_REQS],
        "--held-targets", *[str(p) for p in he_tgts],
        "--eval-roles", *[str(p) for p in eval_roles],
        "--max-tokens", str(cfg["max_tokens"]),
        "--epochs", str(cfg["epochs"]),
        "--batch", str(cfg["batch"]),
        "--lr", str(cfg["lr"]),
        "--head-lr-mult", str(cfg["head_lr_mult"]),
        "--weight-decay", "0.05",
        "--dropout", "0.1",
        "--score-weight", "1.4",
        "--emd-weight", "0.25",
        "--cdf-loss", cfg["cdf_loss"],
        "--esc-weight", "0.2",
        "--freeze-emb",
        "--balance-roles",
        "--role-max-mult", "3",
        "--bf16",
        "--quant-bits", "8",
        "--select-by", "cv_char_select",
        "--seed", str(seed),
    ]
    print(f"\n>>> Training {arm} seed={seed} -> {out_dir}", flush=True)
    subprocess.run(cmd, check=True)
    return out_dir


def _load_pairwise_reference(soup_path: pathlib.Path, family: str) -> dict[str, Any]:
    """Load 3-seed pairwise baseline means/stds dynamically from soup_basin_check.json."""
    sb = json.loads(soup_path.read_text())
    seeds = sb["families"][family]["seeds"]
    snames = ("s0", "s1", "s2")
    def _mean(vals: list[float]) -> float:
        return round(float(np.mean(vals)), 4)
    return {
        "source": _rel(soup_path),
        "family": family,
        "val_5role_raw_select_int8": _mean([seeds[s]["int8"]["all_5role"]["select"] for s in snames]),
        "val_5role_cvT_select_fp32": _mean([seeds[s]["fp32_temp_cal_5fold_cv"]["cv_metrics"]["all_5role"]["select"] for s in snames]),
        "val_5role_choice_nll_int8": _mean([seeds[s]["int8"]["all_5role"]["choice_nll"] for s in snames]),
        "val_5role_cvT_choice_nll_fp32": _mean([seeds[s]["fp32_temp_cal_5fold_cv"]["cv_metrics"]["all_5role"]["choice_nll"] for s in snames]),
        "val_5role_choice_agree_int8": _mean([seeds[s]["int8"]["all_5role"]["choice_agree"] for s in snames]),
        "val_5role_noul_agree_int8": _mean([seeds[s]["int8"]["all_5role"]["noul_agree"] for s in snames]),
        "val_5role_score_mae_med_int8": _mean([seeds[s]["int8"]["all_5role"]["score_mae_med"] for s in snames]),
        "val_char_raw_select_int8": _mean([seeds[s]["int8"]["character_only"]["select"] for s in snames]),
        "val_char_cvT_select_fp32": _mean([seeds[s]["fp32_temp_cal_5fold_cv"]["cv_metrics"]["character_only"]["select"] for s in snames]),
        "val_char_choice_nll_int8": _mean([seeds[s]["int8"]["character_only"]["choice_nll"] for s in snames]),
        "val_char_choice_agree_int8": _mean([seeds[s]["int8"]["character_only"]["choice_agree"] for s in snames]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True, choices=sorted(ARMS.keys()))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--summary-out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    he_tgts = [E2B / "stage2-heldout-ergo-dat.targets.jsonl", *RHE.HELD_TGTS[1:]]
    v0_reqs = [EV0 / f"{r}.requests.jsonl" for r in ("companion", "business", "guardian", "guide")]
    v0_keys = [EV0 / f"{r}.key.jsonl" for r in ("companion", "business", "guardian", "guide")]
    v1_reqs = [EV1 / f"{r}.requests.jsonl" for r in ("companion", "business", "guardian", "guide")]
    v1_keys = [EV1 / f"{r}.key.jsonl" for r in ("companion", "business", "guardian", "guide")]

    soup_path = ROOT / "experiments" / "week3-p1-diagnostics-2026-12-12" / "soup_basin_check.json"
    summary: dict[str, Any] = {
        "zero_dev_reads": True,
        "std_ddof": 1,
        "frozen_validation_split": {
            "files": [_rel(p) for p in he_tgts],
            "sha256": {p.name: _sha256_file(p) for p in he_tgts},
        },
        "pairwise_h256_reference_3seed": _load_pairwise_reference(soup_path, "dat_h256_ergo_da"),
        "pairwise_h384_reference_3seed": _load_pairwise_reference(soup_path, "dat_xdistil384_lr1e4"),
        "seeds": args.seeds,
        "arms": {},
    }

    runs_root = OUT_ROOT / "runs"
    for arm in args.arms:
        cfg = ARMS[arm]
        seed_recs = []
        for sd in args.seeds:
            rdir = runs_root / f"{arm}-s{sd}"
            run_arm_seed(arm, cfg, sd, rdir)
            sj = json.loads((rdir / "summary.json").read_text())
            hq = sj["heldout_quant"]
            co = hq.get("character_only", {})
            cv = hq.get("cv_temp_cal", {})
            v0_preds = [rdir / f"eval-eval-new-roles-v0-{r}-predictions-int8.jsonl" for r in ("companion", "business", "guardian", "guide")]
            v1_preds = [rdir / f"eval-eval-new-roles-v1-{r}-predictions-int8.jsonl" for r in ("companion", "business", "guardian", "guide")]
            v0_m = _score_eval_split(v0_preds, v0_reqs, v0_keys, rdir, "v0") if all(p.exists() for p in v0_preds) else None
            v1_m = _score_eval_split(v1_preds, v1_reqs, v1_keys, rdir, "v1") if all(p.exists() for p in v1_preds) else None

            by_key = hq.get("by_key", {})
            # Aggregate goal_status.* keys
            gs_n = sum(v["n"] for k, v in by_key.items() if k.startswith("goal_status"))
            gs_acc = (
                sum(v["agree"] * v["n"] for k, v in by_key.items() if k.startswith("goal_status")) / gs_n
                if gs_n > 0 else None
            )

            rec = {
                "seed": sd,
                "total_params": sj["total_params"],
                "size_mib_int8": sj["quant_size_mib"],
                "best_epoch": sj["best_epoch"],
                "seconds": sj["seconds"],
                "val_5role_raw_select": round(hq["select"], 4),
                "val_5role_cvT_select": round(cv.get("select", 0.0), 4),
                "val_5role_macro_acc": round(hq["macro_acc"], 4),
                "val_5role_choice_nll": round(hq["choice_nll"], 4),
                "val_5role_cvT_choice_nll": round(cv.get("choice_nll", 0.0), 4),
                "val_5role_choice_agree": round(hq["choice_agree"], 4),
                "val_5role_noul_agree": round(hq["noul_agree"], 4),
                "val_5role_score_mae_med": round(hq.get("score_mae", 0.0), 4),
                "val_5role_cvT_score_mae_med": round(cv.get("score_mae", 0.0), 4),
                "val_char_raw_select": round(co.get("select", 0.0), 4),
                "val_char_cvT_select": round(cv.get("character_select", 0.0), 4),
                "val_char_choice_nll": round(co.get("choice_nll", 0.0), 4),
                "val_char_cvT_choice_nll": round(cv.get("character_choice_nll", 0.0), 4),
                "val_char_choice_agree": round(co.get("choice_agree", 0.0), 4),
                "val_char_noul_agree": round(co.get("noul_agree", 0.0), 4),
                "val_char_score_mae_med": round(co.get("score_mae", 0.0), 4),
                "val_char_cvT_score_mae_med": round(cv.get("character_score_mae", 0.0), 4),
                "cv_temps": cv.get("temps"),
                "key_agree": {
                    "goal_status": round(gs_acc, 4) if gs_acc is not None else None,
                    **{
                        k: round(by_key[k]["agree"], 4)
                        for k in ("commit_flag", "dialogue_intent", "ambient_topic", "should_speak", "should_update_goals", "trust_shift", "next_action")
                        if k in by_key
                    },
                },
                "eval_v0_int8": v0_m,
                "eval_v1_int8": v1_m,
            }
            seed_recs.append(rec)

        def _ms(key: str) -> dict[str, float]:
            vals = [r[key] for r in seed_recs if r.get(key) is not None]
            arr = np.array(vals, dtype=np.float64)
            sd_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            return {"mean": round(float(arr.mean()), 4), "std": round(sd_v, 4)}

        summary["arms"][arm] = {
            "config": cfg,
            "seeds": seed_recs,
            "mean_std": {
                k: _ms(k)
                for k in (
                    "val_5role_raw_select", "val_5role_cvT_select", "val_5role_macro_acc",
                    "val_5role_choice_nll", "val_5role_cvT_choice_nll",
                    "val_5role_choice_agree", "val_5role_noul_agree",
                    "val_5role_score_mae_med", "val_5role_cvT_score_mae_med",
                    "val_char_raw_select", "val_char_cvT_select",
                    "val_char_choice_nll", "val_char_cvT_choice_nll",
                    "val_char_choice_agree", "val_char_noul_agree",
                    "val_char_score_mae_med", "val_char_cvT_score_mae_med",
                )
            },
            "eval_v0_choice_mean": round(float(np.mean([r["eval_v0_int8"]["choice"] for r in seed_recs if r["eval_v0_int8"]])), 4),
            "eval_v1_choice_mean": round(float(np.mean([r["eval_v1_int8"]["choice"] for r in seed_recs if r["eval_v1_int8"]])), 4),
            "eval_v1_noul_mean": round(float(np.mean([r["eval_v1_int8"]["noul"] for r in seed_recs if r["eval_v1_int8"]])), 4),
            "eval_v1_mae_mean": round(float(np.mean([r["eval_v1_int8"]["score_mae"] for r in seed_recs if r["eval_v1_int8"]])), 4),
            "key_agree_mean": {
                k: round(float(np.mean([r["key_agree"][k] for r in seed_recs if r["key_agree"].get(k) is not None])), 4)
                for k in ("goal_status", "commit_flag", "dialogue_intent", "ambient_topic", "should_speak", "should_update_goals", "trust_shift", "next_action")
            },
        }

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWrote {args.summary_out}")
    for arm, av in summary["arms"].items():
        ms = av["mean_std"]
        print(
            f"  {arm:22s}: cvT={ms['val_5role_cvT_select']['mean']:.4f}±{ms['val_5role_cvT_select']['std']:.4f} "
            f"raw={ms['val_5role_raw_select']['mean']:.4f} macro={ms['val_5role_macro_acc']['mean']:.4f} "
            f"ch_nll={ms['val_5role_choice_nll']['mean']:.4f} ch={ms['val_5role_choice_agree']['mean']:.4f} "
            f"no={ms['val_5role_noul_agree']['mean']:.4f} mae={ms['val_5role_score_mae_med']['mean']:.4f} | "
            f"char_ch={ms['val_char_choice_agree']['mean']:.4f}({ms['val_char_choice_nll']['mean']:.4f}) "
            f"| v0_ch={av['eval_v0_choice_mean']:.4f} v1_ch={av['eval_v1_choice_mean']:.4f} | keys={av['key_agree_mean']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
