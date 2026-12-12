"""Week 4 Steps 4-5 for the N1 single-pass encoder ($0, local MLX, zero character dev reads).

Design is fixed in `experiments/week4-n1-steps4-6-2026-12-11/ADDENDUM.md`.

Subcommands:
  - `ci`    (Step 5): 5-seed comparison of the N1 arms against the pairwise H=256 baseline, every arm
            selecting checkpoints by `cv_char_select`.
  - `curve` (Step 4): 25/50/100% character-data learning curve with optimizer steps and role mix held fixed.

Both are resumable (finished runs are skipped) and refuse to aggregate runs from different trainer versions.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import subprocess
import sys
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_ROOT = ROOT / "experiments" / "week4-n1-steps4-6-2026-12-11"
RUNS = OUT_ROOT / "runs"

sys.path.insert(0, str(HERE))
import run_h256_ergospeak as RHE  # noqa: E402
import run_n1_preflight as RNP  # noqa: E402
import train_single_pass as TSP  # noqa: E402

TEACHER_SEEDS = [0, 1, 2]
PAIRWISE = "pw_h256_ergo_dat"
CI_ARMS = [
    "sp_h256_t320_shuf",
    "sp_h256_t320_shuf_distill",
    "sp_minilm384_t320_shuf_lr1e4",
    "sp_minilm384_t320_shuf_distill",
    PAIRWISE,
]
TRAIN_TGTS = [RNP.E2B / "stage2-train-ergo-dat.targets.jsonl", *RHE.TRAIN_TGTS[1:]]
HELD_TGTS = [RNP.E2B / "stage2-heldout-ergo-dat.targets.jsonl", *RHE.HELD_TGTS[1:]]

CURVE_ARM = "sp_h256_t320_shuf"
CURVE_STEPS = 3456
# The multipliers --balance-roles picks on the full data; character is scaled by 1/fraction.
FULL_ROLE_MULT = {"business": 3, "character": 1, "companion": 3, "guardian": 2, "guide": 3}

METRICS = {
    "cvT_select": ("cv_temp_cal", "select"),
    "char_cvT_select": ("cv_temp_cal", "character_select"),
    "cvT_choice_nll": ("cv_temp_cal", "choice_nll"),
    "char_cvT_choice_nll": ("cv_temp_cal", "character_choice_nll"),
    "raw_select": (None, "select"),
    "choice_agree": (None, "choice_agree"),
    "noul_agree": (None, "noul_agree"),
    "score_mae": (None, "score_mae"),
    "char_nll": ("character_only", "nll"),
    "char_choice_agree": ("character_only", "choice_agree"),
    "char_noul_agree": ("character_only", "noul_agree"),
    "char_score_mae": ("character_only", "score_mae"),
}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 500):
        for num in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-14:
            break
    return h


def t_cdf(t: float, df: float) -> float:
    """Student-t CDF for real-valued df (no SciPy dependency)."""
    x = df / (df + t * t)
    a, b = df / 2.0, 0.5
    if x >= 1.0:
        return 0.5
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    inc = front * _betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1.0 - front * _betacf(b, a, 1 - x) / b
    return 1.0 - inc / 2.0 if t > 0 else inc / 2.0


def t_crit(df: float, conf: float = 0.95) -> float:
    target = 0.5 + conf / 2.0
    lo, hi = 0.0, 1e4
    for _ in range(200):
        mid = (lo + hi) / 2.0
        lo, hi = (mid, hi) if t_cdf(mid, df) < target else (lo, mid)
    return (lo + hi) / 2.0


def mean_ci(vals: list[float]) -> dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    sd = float(a.std(ddof=1))
    half = t_crit(len(a) - 1) * sd / math.sqrt(len(a))
    return {"n": len(a), "mean": float(a.mean()), "std": sd, "ci95": [float(a.mean()) - half, float(a.mean()) + half]}


def welch(a: list[float], b: list[float]) -> dict[str, Any]:
    """Mean difference `a - b` with a two-sided 95% Welch CI."""
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    diff, se = float(x.mean() - y.mean()), math.sqrt(vx + vy)
    if se == 0.0:
        return {"diff": diff, "ci95": [diff, diff], "df": None}
    df = (vx + vy) ** 2 / (vx**2 / (len(x) - 1) + vy**2 / (len(y) - 1))
    half = t_crit(df) * se
    return {"diff": diff, "ci95": [diff - half, diff + half], "df": df}


def tidy(o: Any, key: str = "") -> Any:
    """Round for the report. Gates are decided on unrounded values, so call this only when writing."""
    if isinstance(o, dict):
        return {k: tidy(v, str(k)) for k, v in o.items()}
    if isinstance(o, list):
        return [tidy(v, key) for v in o]
    return round(o, 2 if key == "df" else 4) if isinstance(o, float) else o


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def family_agree(by_key: dict[str, dict[str, float]]) -> dict[str, float]:
    """Top-1 agreement per question family. `goal_status.<goal>` ids come from a private repo, so they are merged."""
    hits: dict[str, float] = {}
    ns: dict[str, int] = {}
    for key, v in by_key.items():
        family = key.split(".")[0]
        hits[family] = hits.get(family, 0.0) + v["agree"] * v["n"]
        ns[family] = ns.get(family, 0) + v["n"]
    return {k: round(hits[k] / ns[k], 4) for k in ns}


def _record(rdir: pathlib.Path, seed: int) -> dict[str, Any]:
    sj = json.loads((rdir / "summary.json").read_text())
    if sj["select_by"] != "cv_char_select":
        raise ValueError(f"{rdir} was selected by {sj['select_by']}, expected cv_char_select")
    hq = sj["heldout_quant"]
    rec: dict[str, Any] = {
        "seed": seed,
        "best_epoch": sj["best_epoch"],
        "train_rows": sj["train_rows"],
        "trainer_sha256": sj["trainer_sha256"],
        "weights_sha256": RNP._sha256_file(rdir / "best.safetensors"),
        "cv_temps": hq["cv_temp_cal"]["temps"],
        "key_agree": family_agree(hq["by_key"]),
    }
    for name, (group, key) in METRICS.items():
        rec[name] = round(float((hq[group] if group else hq)[key]), 4)
    return rec


def _one_trainer(recs: list[dict[str, Any]], label: str) -> None:
    shas = {r["trainer_sha256"] for r in recs}
    if len(shas) != 1:
        raise ValueError(f"{label}: runs come from {len(shas)} trainer versions; delete the stale ones and rerun")


def _train_pairwise(seed: int, rdir: pathlib.Path) -> None:
    if (rdir / "summary.json").exists():
        print(f"[skip] {rdir.name}", flush=True)
        return
    import run_encoder_scale as RES

    cfg = RES.ENCODER_ARMS["h256_ergo_da"]
    cmd = [
        sys.executable, str(HERE / "train_nli.py"),
        "--repo", cfg["repo"], "--out", str(rdir),
        "--train-requests", *map(str, RHE.TRAIN_REQS), "--train-targets", *map(str, TRAIN_TGTS),
        "--held-requests", *map(str, RHE.HELD_REQS), "--held-targets", *map(str, HELD_TGTS),
        "--max-tokens", "320", "--epochs", str(cfg["epochs"]), "--batch", str(cfg["batch"]), "--lr", str(cfg["lr"]),
        "--weight-decay", "0.05", "--dropout", "0.1", "--score-weight", str(cfg["score_weight"]),
        "--emd-weight", str(cfg["emd_weight"]), "--esc-weight", "0.2", "--label-smooth", str(cfg["label_smooth"]),
        "--noul-paired", "--small-head-init", "--freeze-emb", "--balance-roles", "--role-max-mult", "3",
        "--bf16", "--quant-bits", "8", "--select-by", "cv_char_select", "--seed", str(seed),
    ]
    print(f"\n>>> Training {rdir.name}", flush=True)
    subprocess.run(cmd, check=True)


def cmd_ci(args: argparse.Namespace) -> int:
    recs: dict[str, list[dict[str, Any]]] = {}
    for arm in CI_ARMS:
        soft = None
        cfg = RNP.SPRINT_ARMS.get(arm, {})
        if "distill_from_arm" in cfg:
            soft = RNP._build_ensemble_soft_targets(
                cfg["distill_from_arm"], TEACHER_SEEDS, cfg["max_tokens"], cfg["distill_temp"], RUNS, runs_root=RUNS)
        recs[arm] = []
        for sd in args.seeds:
            rdir = RUNS / f"{arm}-s{sd}"
            if arm == PAIRWISE:
                _train_pairwise(sd, rdir)
            else:
                RNP._train_single_run(arm, cfg, sd, rdir, soft_targets=soft)
            rec = _record(rdir, sd)
            if arm != PAIRWISE:
                rec["order_eval"] = RNP._eval_order_single(rdir)
            recs[arm].append(rec)
        _one_trainer(recs[arm], arm)
    _one_trainer([r for a in CI_ARMS if a != PAIRWISE for r in recs[a]], "single-pass arms")

    def vals(arm: str, metric: str) -> list[float]:
        return [r[metric] for r in recs[arm]]

    gate: dict[str, Any] = {}
    for arm in CI_ARMS[:-1]:
        res: dict[str, Any] = {}
        for m in ("cvT_choice_nll", "char_cvT_choice_nll"):
            w = welch(vals(arm, m), vals(PAIRWISE, m))
            n1 = mean_ci(vals(arm, m))
            res[m] = {"welch_vs_pairwise": w, "pass": w["ci95"][1] <= 0.02,
                      "literal_prereg_pass": n1["ci95"][1] <= mean_ci(vals(PAIRWISE, m))["mean"] + 0.02}
        res["pass"] = all(v["pass"] for v in res.values())
        gate[arm] = res

    distill = {}
    for base, dist in (("sp_h256_t320_shuf", "sp_h256_t320_shuf_distill"),
                       ("sp_minilm384_t320_shuf_lr1e4", "sp_minilm384_t320_shuf_distill")):
        nll = welch(vals(dist, "cvT_select"), vals(base, "cvT_select"))
        acc = welch(vals(dist, "char_choice_agree"), vals(base, "char_choice_agree"))
        distill[dist] = {"cvT_select": nll, "char_cvT_select": welch(vals(dist, "char_cvT_select"), vals(base, "char_cvT_select")),
                         "char_choice_agree": acc, "step2_rule_pass": nll["diff"] <= -0.02 or acc["diff"] >= 0.01}

    h, m = (mean_ci(vals(a, "char_cvT_select")) for a in ("sp_h256_t320_shuf_distill", "sp_minilm384_t320_shuf_distill"))
    sigma = max(h["std"], m["std"])
    # Per-epoch pairwise log is BF16 (pre-quantization); INT8 exists only for the selected checkpoint.
    raw_sel = []
    for sd in args.seeds:
        log = json.loads((RUNS / f"{PAIRWISE}-s{sd}" / "summary.json").read_text())["log"]
        best = min((e for e in log if e["epoch"] >= 0), key=lambda e: e["heldout"]["select"])["heldout"]
        raw_sel.append({"seed": sd, "cvT_choice_nll": best["cv_temp_cal"]["choice_nll"],
                        "char_cvT_choice_nll": best["cv_temp_cal"]["character_choice_nll"]})

    out = {
        "zero_dev_reads": True, "std_ddof": 1, "seeds": args.seeds, "teacher_seeds": TEACHER_SEEDS,
        "select_by": "cv_char_select", "held_sha256": {p.name: RNP._sha256_file(p) for p in HELD_TGTS},
        "arms": {a: {"summary": {k: mean_ci(vals(a, k)) for k in METRICS}, "seeds": recs[a]} for a in CI_ARMS},
        "step5_gate": gate,
        "distillation_recheck": distill,
        "minilm_1sigma_recheck": {"h256": h, "minilm384": m, "sigma_used": sigma, "diff": m["mean"] - h["mean"],
                                  "pass": m["mean"] - h["mean"] <= sigma},
        "pairwise_raw_select_bf16": raw_sel,
    }
    registered = sorted(args.seeds) == [0, 1, 2, 3, 4]  # ADDENDUM.md; any other choice gets its own file
    path = OUT_ROOT / ("step5_ci.json" if registered else f"step5_ci_seeds{'-'.join(map(str, sorted(args.seeds)))}.json")
    out = tidy(out)
    path.write_text(json.dumps(out, indent=2) + "\n")
    for a in CI_ARMS:
        s = out["arms"][a]["summary"]
        print(f"{a:32s} " + "  ".join(f"{k}={s[k]['mean']:.4f}±{s[k]['std']:.4f}" for k in
              ("char_cvT_select", "cvT_select", "cvT_choice_nll", "char_cvT_choice_nll", "char_choice_agree", "noul_agree", "char_score_mae")))
    print(json.dumps({k: out[k] for k in ("step5_gate", "distillation_recheck", "minilm_1sigma_recheck")}, indent=1))
    return 0


def write_character_subset(frac: float, draw: int, out_dir: pathlib.Path) -> tuple[list[pathlib.Path], dict[str, Any]]:
    """Subsample character situations per source file; synthetic-role files are passed through unchanged.

    The shuffle depends only on (draw, file), and a subset is a prefix of it, so smaller fractions nest.
    """
    reqs_out, stats = [], {}
    for idx, rp in enumerate(RHE.TRAIN_REQS):
        lines = [ln for ln in rp.read_text().splitlines() if ln.strip()]
        rows = [json.loads(ln) for ln in lines]
        roles = {_role_of(r, rp) for r in rows}
        if roles != {"character"}:
            if "character" in roles:
                raise ValueError(f"{rp} mixes character with {roles}")
            reqs_out.append(rp)
            continue
        rids = sorted({r["request_id"] for r in rows})
        random.Random(f"{draw}:{rp.name}").shuffle(rids)
        keep = set(rids[: round(len(rids) * frac)])
        dst = out_dir / f"src_{idx:02d}" / rp.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("".join(ln + "\n" for ln, r in zip(lines, rows) if r["request_id"] in keep))
        reqs_out.append(dst)
        stats[rp.name] = {"situations_total": len(rids), "situations_kept": len(keep)}
    return reqs_out, stats


def _role_of(r: dict[str, Any], rp: pathlib.Path) -> str:
    """Role inference exactly as `train_single_pass.load_examples` does it."""
    return r.get("role") or ("character" if "game-of-mods" in str(r.get("consumer", {}).get("app", "")) else rp.stem.split("-")[0])


def cmd_curve(args: argparse.Namespace) -> int:
    cfg = RNP.SPRINT_ARMS[CURVE_ARM]
    plan = [(0.50, d, s) for d in range(5) for s in (0, 1)] + [(0.25, d, s) for d in range(3) for s in (0, 1)]
    by_frac: dict[float, dict[int, list[dict[str, Any]]]] = {0.50: {}, 0.25: {}}
    split_stats: dict[str, Any] = {}
    for frac, draw, seed in plan:
        tag = f"lc_f{int(frac * 100):03d}_d{draw}"
        rdir = RUNS / f"{tag}-s{seed}"
        reqs, split_stats[tag] = write_character_subset(frac, draw, RUNS / "lc_splits" / tag)
        if not (rdir / "summary.json").exists():
            mult = FULL_ROLE_MULT | {"character": round(1 / frac)}
            cmd = [
                sys.executable, str(HERE / "train_single_pass.py"), "--repo", cfg["repo"], "--out", str(rdir),
                "--train-requests", *map(str, reqs), "--train-targets", *map(str, TRAIN_TGTS),
                "--held-requests", *map(str, RHE.HELD_REQS), "--held-targets", *map(str, HELD_TGTS),
                "--max-tokens", str(cfg["max_tokens"]), "--max-steps", str(CURVE_STEPS), "--eval-checkpoints", "6",
                "--batch", str(cfg["batch"]), "--lr", str(cfg["lr"]), "--head-lr-mult", str(cfg["head_lr_mult"]),
                "--weight-decay", "0.05", "--dropout", "0.1", "--score-weight", "1.4", "--emd-weight", "0.25",
                "--cdf-loss", "l1", "--esc-weight", "0.2", "--freeze-emb", "--bf16", "--quant-bits", "8",
                "--role-mult", *[f"{k}={v}" for k, v in mult.items()],
                "--select-by", "cv_char_select", "--shuffle-options", "--seed", str(seed),
            ]
            print(f"\n>>> {rdir.name}", flush=True)
            subprocess.run(cmd, check=True)
        by_frac[frac].setdefault(draw, []).append(_record(rdir, seed))
    full = [_record(RUNS / f"{CURVE_ARM}-s{s}", s) for s in range(5)]
    _one_trainer([r for d in by_frac.values() for v in d.values() for r in v] + full, "learning curve")

    def draw_means(frac: float, metric: str) -> list[float]:
        return [float(np.mean([r[metric] for r in v])) for _, v in sorted(by_frac[frac].items())]

    tests = {}
    for m in ("char_cvT_select", "char_nll", "char_cvT_choice_nll", "char_choice_agree", "cvT_select"):
        f100 = [r[m] for r in full]
        tests[m] = {"f025": mean_ci(draw_means(0.25, m)), "f050": mean_ci(draw_means(0.50, m)), "f100": mean_ci(f100),
                    "f050_minus_f100": welch(draw_means(0.50, m), f100),
                    "f025_minus_f050": welch(draw_means(0.25, m), draw_means(0.50, m))}
    w = tests["char_cvT_select"]["f050_minus_f100"]
    passed = w["diff"] >= 0.01 and w["ci95"][0] > 0.0
    keys = sorted(full[0]["key_agree"])
    out = {
        "zero_dev_reads": True, "arm": CURVE_ARM, "max_steps": CURVE_STEPS, "unit_of_replication": "draw (seed-averaged)",
        "split_stats": split_stats, "tests": tests,
        "kill_rule": {"metric": "char_cvT_select", "drop_50_to_100": w["diff"], "ci95": w["ci95"],
                      "verdict": "PASS: data scaling still helps" if passed else "CANCEL Priority 3 data spend"},
        "key_agree_mean": {f: {k: round(float(np.mean([r["key_agree"][k] for r in rs])), 4) for k in keys} for f, rs in (
            ("f025", [r for v in by_frac[0.25].values() for r in v]), ("f050", [r for v in by_frac[0.50].values() for r in v]), ("f100", full))},
        "runs": {"f025": by_frac[0.25], "f050": by_frac[0.50], "f100": full},
    }
    path = OUT_ROOT / "step4_learning_curve.json"
    out = tidy(out)
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"tests": out["tests"], "kill_rule": out["kill_rule"]}, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ci")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.set_defaults(fn=cmd_ci)
    p = sub.add_parser("curve")
    p.set_defaults(fn=cmd_curve)
    args = ap.parse_args()
    if args.cmd == "ci" and (len(set(args.seeds)) != len(args.seeds) or not set(TEACHER_SEEDS) <= set(args.seeds)):
        ap.error(f"--seeds must not repeat and must include the teacher seeds {TEACHER_SEEDS}")
    RUNS.mkdir(parents=True, exist_ok=True)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
