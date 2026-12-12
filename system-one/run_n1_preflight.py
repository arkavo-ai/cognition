"""Week 4 N1 Pre-Flight Diagnostics ($0 local MLX, ZERO character dev reads).

Subcommands:
  - `order-eval`: Step 1 — evaluate prompt option-order sensitivity on existing trained N1 seeds
    (reverse + 3 random permutations of Choice & Noul options; Score kept ordinal).
  - `error-analysis`: Step 2A — per-key Choice error analysis on `dialogue_intent` and `trust_shift`
    plus strictly out-of-fold 3-seed N1 raw-probability ensemble headroom check on frozen 5-role val.
  - `train-suite`: Steps 1–3 — train & evaluate shuffled, fixed-T self-distilled, and clean-MIT
    MiniLM-L6-H384 3-seed arms with provenance-validated soft-target caching.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import pathlib
import random
import subprocess
import sys
from typing import Any

import mlx.core as mx
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
E2B = ROOT / "datasets" / "e2b-s1"
N1_RUNS = ROOT / "experiments" / "week3-n1-singlepass-2026-12-12" / "runs"
OUT_ROOT = ROOT / "experiments" / "week4-n1-preflight-2026-12-12"

sys.path.insert(0, str(HERE))
import bert_nli_mlx as B  # noqa: E402
import data as D  # noqa: E402
import run_h256_ergospeak as RHE  # noqa: E402
import train_single_pass as TSP  # noqa: E402


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_n1_model(run_dir: pathlib.Path, quant_bits: int = 8) -> tuple[TSP.SinglePassSystemOne, Any, dict[str, Any]]:
    from huggingface_hub import snapshot_download

    sj = json.loads((run_dir / "summary.json").read_text())
    repo = sj["repo"]
    hidden = int((sj.get("args") or {}).get("hidden", 128))
    snap = pathlib.Path(snapshot_download(repo, allow_patterns=["config.json", "vocab.txt", "tokenizer.json"]))
    cfg = json.loads((snap / "config.json").read_text())
    tok = B.tokenizer(snap)
    nli = B.BertNLI(cfg)
    model = TSP.SinglePassSystemOne(nli, hidden=hidden, dropout=0.0)
    model.load_weights(str(run_dir / "best.safetensors"))
    if quant_bits:
        model.nli.set_dtype(mx.float16)
        B.quantize(model.nli, quant_bits)
        mx.eval(model.parameters())
    model.eval()
    return model, tok, sj


def _load_permuted_examples(
    req_path: pathlib.Path,
    tgt_path: pathlib.Path,
    tok,
    max_tokens: int,
    perm_mode: str,
    perm_seed: int = 0,
    add_cues: bool = True,
    option_focus: bool = True,
) -> tuple[list[dict], list[list[int]]]:
    """Load examples with Choice & Noul options permuted (Score stays ordinal!).

    Returns `(rows, orig_to_new_order)` where `perm[new_idx] = orig_idx` so unpermuting
    logits back to canonical option order is `orig_logits[perm[new_i]] = new_logits[new_i]`.
    """
    cls_id = tok.token_to_id("[CLS]")
    sep_id = tok.token_to_id("[SEP]")
    pad_id = tok.token_to_id("[PAD]")
    assert cls_id is not None and sep_id is not None and pad_id is not None

    tmap: dict[tuple[str, str], dict] = {}
    for line in tgt_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for t in row["targets"]:
            if t["eligible"] and t["distribution_bp"]:
                tmap[(row["request_id"], t["key"])] = t

    rng = random.Random(perm_seed)
    out: list[dict] = []
    perms: list[list[int]] = []
    for line in req_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        for q in r["questions"]:
            t = tmap.get((r["request_id"], q["key"]))
            if t is None:
                continue
            orig_opts = TSP.options_of(q)
            k = len(orig_opts)
            prim = D.PRIMITIVES[q["primitive"]]
            if prim == 2 or perm_mode == "orig":
                perm = list(range(k))
            elif perm_mode == "rev":
                perm = list(reversed(range(k)))
            elif perm_mode == "rand":
                perm = list(range(k))
                if k > 1:
                    # Ensure at least one option moves when k > 1
                    for _ in range(16):
                        rng.shuffle(perm)
                        if perm != list(range(k)):
                            break
            else:
                raise ValueError(f"Unknown perm_mode: {perm_mode}")

            # Build permuted question dict for Choice/Noul
            q_perm = dict(q)
            if prim == 0:
                # For Noul, `options_of` uses fixed [("yes","Yes"),("no","No")] unless explicit options are present;
                # pass explicit options in permuted order and temporarily encode with custom option list.
                q_perm["options"] = [{"id": orig_opts[i][0], "text": orig_opts[i][1]} for i in perm]
                q_perm["primitive"] = "choice"  # so TSP.options_of reads the permuted options!
            elif prim == 1:
                raw_opts = q["options"]
                q_perm["options"] = [raw_opts[i] for i in perm]

            ids, tt, spans = TSP.build_single_pass_prompt(
                tok, r, q_perm, cls_id, sep_id,
                max_tokens=max_tokens, add_cues=add_cues, option_focus=option_focus,
            )
            target = np.zeros(TSP.MAX_OPTIONS, np.float32)
            assert t["options"] == [o for o, _ in orig_opts]
            orig_bp = np.array(t["distribution_bp"], np.float32) / 10000.0
            target[:k] = orig_bp  # keep canonical target order; we unpermute logits before scoring!
            out.append({
                "request_id": r["request_id"],
                "key": q["key"],
                "primitive": prim,
                "role": r.get("role") or "character",
                "option_ids": [o for o, _ in orig_opts],
                "ids": ids,
                "tt": tt,
                "spans": spans,
                "target": target,
                "split": float(D.is_split_vote(t)),
                "pad_id": pad_id,
            })
            perms.append(perm)
    return out, perms


def _unpermute_logits(logits: np.ndarray, perms: list[list[int]]) -> np.ndarray:
    out = np.full_like(logits, -1e9)
    for i, perm in enumerate(perms):
        for new_idx, orig_idx in enumerate(perm):
            out[i, orig_idx] = logits[i, new_idx]
    return out


def cmd_order_eval(args: argparse.Namespace) -> int:
    held_req = E2B / "stage2-heldout.requests.jsonl"
    held_tgt = E2B / "stage2-heldout-ergo-dat.targets.jsonl"

    results: dict[str, Any] = {
        "zero_dev_reads": True,
        "split": "stage2-heldout-ergo-dat (n=1,458; Choice & Noul permuted, Score kept ordinal)",
        "split_sha256": _sha256_file(held_tgt),
        "kill_criterion": "mean top-1 flip rate <= 0.02 -> skip shuffle; > 0.02 -> add Choice/Noul shuffle augmentation",
        "arms": {},
    }

    for arm in args.arms:
        arm_seeds = []
        for sd in args.seeds:
            rdir = N1_RUNS / f"{arm}-s{sd}"
            model, tok, sj = _load_n1_model(rdir, quant_bits=8)
            max_tokens = int((sj.get("args") or {}).get("max_tokens", 512))
            rows_orig, perms_orig = _load_permuted_examples(held_req, held_tgt, tok, max_tokens, "orig")
            lg_orig, tgts = TSP.collect_logits(model, rows_orig, batch=32)
            m_orig = TSP.score_from_logits(lg_orig, tgts, rows_orig)

            prims = np.array([r["primitive"] for r in rows_orig])
            non_score = prims != 2
            choice_mask = prims == 1
            noul_mask = prims == 0
            top_orig = np.array([int(lg_orig[i, :len(r["option_ids"])].argmax()) for i, r in enumerate(rows_orig)])

            def _eval_perm(mode: str, pseed: int) -> dict[str, Any]:
                rows_p, perms_p = _load_permuted_examples(held_req, held_tgt, tok, max_tokens, mode, perm_seed=pseed)
                lg_p_raw, _ = TSP.collect_logits(model, rows_p, batch=32)
                lg_p = _unpermute_logits(lg_p_raw, perms_p)
                m_p = TSP.score_from_logits(lg_p, tgts, rows_orig)
                top_p = np.array([int(lg_p[i, :len(r["option_ids"])].argmax()) for i, r in enumerate(rows_orig)])
                flips = (top_p != top_orig)
                prob_diffs = []
                for i, r in enumerate(rows_orig):
                    if r["primitive"] == 2:
                        continue
                    k = len(r["option_ids"])
                    z0 = lg_orig[i, :k] - lg_orig[i, :k].max()
                    p0 = np.exp(z0) / np.exp(z0).sum()
                    z1 = lg_p[i, :k] - lg_p[i, :k].max()
                    p1 = np.exp(z1) / np.exp(z1).sum()
                    prob_diffs.append(float(np.abs(p0 - p1).max()))
                by_key_flip: dict[str, float] = {}
                key_idxs: dict[str, list[int]] = collections.defaultdict(list)
                for i, r in enumerate(rows_orig):
                    if r["primitive"] == 2:
                        continue
                    bk = "goal_status" if r["key"].startswith("goal_status") else r["key"]
                    key_idxs[bk].append(i)
                for bk, idxs in sorted(key_idxs.items()):
                    by_key_flip[bk] = round(float(flips[idxs].mean()), 4)
                return {
                    "flip_rate_choice_and_noul": round(float(flips[non_score].mean()), 4),
                    "flip_rate_choice": round(float(flips[choice_mask].mean()), 4),
                    "flip_rate_noul": round(float(flips[noul_mask].mean()), 4),
                    "mean_max_prob_diff": round(float(np.mean(prob_diffs)), 4),
                    "choice_agree": round(m_p["choice_agree"], 4),
                    "choice_nll": round(m_p["choice_nll"], 4),
                    "noul_agree": round(m_p["noul_agree"], 4),
                    "noul_nll": round(m_p["noul_nll"], 4),
                    "by_key_flip": by_key_flip,
                }

            rev_res = _eval_perm("rev", 0)
            rand_runs = [_eval_perm("rand", 100 + k) for k in range(3)]
            srec = {
                "seed": sd,
                "max_tokens": max_tokens,
                "orig": {
                    "choice_agree": round(m_orig["choice_agree"], 4),
                    "choice_nll": round(m_orig["choice_nll"], 4),
                    "noul_agree": round(m_orig["noul_agree"], 4),
                    "noul_nll": round(m_orig["noul_nll"], 4),
                },
                "reversed": rev_res,
                "random_3perms_mean": {
                    "flip_rate_choice_and_noul": round(float(np.mean([x["flip_rate_choice_and_noul"] for x in rand_runs])), 4),
                    "flip_rate_choice": round(float(np.mean([x["flip_rate_choice"] for x in rand_runs])), 4),
                    "flip_rate_noul": round(float(np.mean([x["flip_rate_noul"] for x in rand_runs])), 4),
                    "mean_max_prob_diff": round(float(np.mean([x["mean_max_prob_diff"] for x in rand_runs])), 4),
                    "choice_agree": round(float(np.mean([x["choice_agree"] for x in rand_runs])), 4),
                    "choice_nll": round(float(np.mean([x["choice_nll"] for x in rand_runs])), 4),
                    "noul_agree": round(float(np.mean([x["noul_agree"] for x in rand_runs])), 4),
                    "by_key_flip": {
                        k: round(float(np.mean([x["by_key_flip"][k] for x in rand_runs])), 4)
                        for k in rand_runs[0]["by_key_flip"]
                    },
                },
            }
            arm_seeds.append(srec)
            print(
                f"  {arm}-s{sd}: rev_flip={rev_res['flip_rate_choice_and_noul']:.4f} "
                f"(ch={rev_res['flip_rate_choice']:.4f}, no={rev_res['flip_rate_noul']:.4f}) | "
                f"rand3_flip={srec['random_3perms_mean']['flip_rate_choice_and_noul']:.4f} "
                f"(ch={srec['random_3perms_mean']['flip_rate_choice']:.4f}, no={srec['random_3perms_mean']['flip_rate_noul']:.4f}) | "
                f"ch_acc {srec['orig']['choice_agree']:.4f}->{rev_res['choice_agree']:.4f}(rev)/{srec['random_3perms_mean']['choice_agree']:.4f}(rand)",
                flush=True,
            )

        mean_rev = round(float(np.mean([x["reversed"]["flip_rate_choice_and_noul"] for x in arm_seeds])), 4)
        mean_rand = round(float(np.mean([x["random_3perms_mean"]["flip_rate_choice_and_noul"] for x in arm_seeds])), 4)
        mean_rand_ch = round(float(np.mean([x["random_3perms_mean"]["flip_rate_choice"] for x in arm_seeds])), 4)
        mean_rand_no = round(float(np.mean([x["random_3perms_mean"]["flip_rate_noul"] for x in arm_seeds])), 4)
        results["arms"][arm] = {
            "seeds": arm_seeds,
            "summary": {
                "mean_rev_flip_choice_and_noul": mean_rev,
                "mean_rand_flip_choice_and_noul": mean_rand,
                "mean_rand_flip_choice": mean_rand_ch,
                "mean_rand_flip_noul": mean_rand_no,
                "mean_orig_choice_agree": round(float(np.mean([x["orig"]["choice_agree"] for x in arm_seeds])), 4),
                "mean_rev_choice_agree": round(float(np.mean([x["reversed"]["choice_agree"] for x in arm_seeds])), 4),
                "mean_rand_choice_agree": round(float(np.mean([x["random_3perms_mean"]["choice_agree"] for x in arm_seeds])), 4),
                "mean_orig_noul_agree": round(float(np.mean([x["orig"]["noul_agree"] for x in arm_seeds])), 4),
                "mean_rev_noul_agree": round(float(np.mean([x["reversed"]["noul_agree"] for x in arm_seeds])), 4),
                "by_key_rand_flip_mean": {
                    k: round(float(np.mean([x["random_3perms_mean"]["by_key_flip"][k] for x in arm_seeds])), 4)
                    for k in arm_seeds[0]["random_3perms_mean"]["by_key_flip"]
                },
                "needs_shuffle_augmentation": bool(mean_rand > 0.02 or mean_rev > 0.02),
            },
        }

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_path = OUT_ROOT / "order_sensitivity.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {out_path}")
    return 0


def cmd_error_analysis(args: argparse.Namespace) -> int:
    he_reqs = list(RHE.HELD_REQS)
    he_tgts = [E2B / "stage2-heldout-ergo-dat.targets.jsonl", *RHE.HELD_TGTS[1:]]

    out: dict[str, Any] = {
        "zero_dev_reads": True,
        "frozen_val_sha256": {p.name: _sha256_file(p) for p in he_tgts},
        "arms": {},
    }

    for arm in args.arms:
        seed_probs = []
        rows_ref = None
        tgts_ref = None
        raw_lens = None
        single_metrics = []

        for sd in args.seeds:
            rdir = N1_RUNS / f"{arm}-s{sd}"
            model, tok, sj = _load_n1_model(rdir, quant_bits=8)
            max_tokens = int((sj.get("args") or {}).get("max_tokens", 512))
            if rows_ref is None:
                rows_ref = TSP.load_examples(he_reqs, he_tgts, tok, max_tokens=max_tokens, add_cues=True, option_focus=True)
                rows_untrunc = TSP.load_examples(he_reqs, he_tgts, tok, max_tokens=2048, add_cues=True, option_focus=True)
                raw_lens = np.array([len(r["ids"]) for r in rows_untrunc])
            lg, tgts = TSP.collect_logits(model, rows_ref, batch=32)
            tgts_ref = tgts
            m = TSP.score_from_logits(lg, tgts, rows_ref)
            cv = TSP.fit_cv_temps(lg, tgts, rows_ref)
            p_raw = np.zeros_like(lg)
            for i, r in enumerate(rows_ref):
                k = len(r["option_ids"])
                z = lg[i, :k] - lg[i, :k].max()
                p_raw[i, :k] = np.exp(z) / np.exp(z).sum()
            seed_probs.append(p_raw)
            single_metrics.append({
                "seed": sd,
                "raw_select": round(m["select"], 4),
                "cvT_select": round(cv["select"], 4),
                "cvT_char_select": round(cv["character_select"], 4),
                "choice_agree": round(m["choice_agree"], 4),
                "char_choice_agree": round(m["character_only"]["choice_agree"], 4),
                "cvT_choice_nll": round(cv["choice_nll"], 4),
            })

        assert rows_ref is not None and tgts_ref is not None and raw_lens is not None
        # Strictly out-of-fold ensemble evaluation: average raw seed probabilities first,
        # then apply a single 5-fold situation-grouped CV temperature calibration.
        ens_p = np.mean(seed_probs, axis=0)
        ens_lg = np.where(ens_p > 0, np.log(np.maximum(ens_p, 1e-12)), -1e9)
        m_ens = TSP.score_from_logits(ens_lg, tgts_ref, rows_ref)
        cv_ens = TSP.fit_cv_temps(ens_lg, tgts_ref, rows_ref)

        # Detailed per-key Choice error analysis on character stage2-heldout (using 3-seed avg probs + single-seed avg)
        focus_keys = ("dialogue_intent", "trust_shift", "commit_flag", "ambient_topic", "next_action", "goal_status")
        key_diag: dict[str, Any] = {}
        for fk in focus_keys:
            idxs = [
                i for i, r in enumerate(rows_ref)
                if r.get("role") == "character" and (r["key"].startswith("goal_status") if fk == "goal_status" else r["key"] == fk)
            ]
            if not idxs:
                continue
            # Single-seed mean accuracy & ensemble accuracy
            s_accs = []
            for p_m in seed_probs:
                ok = [int(p_m[i, :len(rows_ref[i]["option_ids"])].argmax()) == int(tgts_ref[i, :len(rows_ref[i]["option_ids"])].argmax()) for i in idxs]
                s_accs.append(float(np.mean(ok)))

            conf = collections.Counter()
            unam_ok, split_ok = [], []
            top2_hits = []
            maxp_ok, maxp_err = [], []
            by_len: dict[str, list[int]] = {"le_320": [], "321_448": [], "449_512": [], "gt_512": []}
            ens_ok_all = []
            for i in idxs:
                r = rows_ref[i]
                k = len(r["option_ids"])
                p = ens_p[i, :k]
                pred = int(p.argmax())
                tgt = int(tgts_ref[i, :k].argmax())
                hit = int(pred == tgt)
                ens_ok_all.append(hit)
                if r["split"] > 0.5:
                    split_ok.append(hit)
                else:
                    unam_ok.append(hit)
                order = np.argsort(-p)
                top2_hits.append(int(tgt in order[:2]))
                if hit:
                    maxp_ok.append(float(p[pred]))
                else:
                    maxp_err.append(float(p[pred]))
                    conf[f"{r['option_ids'][tgt]} -> {r['option_ids'][pred]}"] += 1
                L = int(raw_lens[i])
                if L <= 320:
                    by_len["le_320"].append(hit)
                elif L <= 448:
                    by_len["321_448"].append(hit)
                elif L <= 512:
                    by_len["449_512"].append(hit)
                else:
                    by_len["gt_512"].append(hit)

            # Score MAE specifically for trust_shift
            mae_extra = {}
            if fk == "trust_shift":
                mae_single = []
                for p_m in seed_probs:
                    ms = []
                    for i in idxs:
                        k = len(rows_ref[i]["option_ids"])
                        med = int(np.searchsorted(np.cumsum(p_m[i, :k]), 0.5 - 1e-9))
                        tgt = int(tgts_ref[i, :k].argmax())
                        ms.append(abs(med - tgt))
                    mae_single.append(float(np.mean(ms)))
                mae_ens = float(np.mean([
                    abs(int(np.searchsorted(np.cumsum(ens_p[i, :len(rows_ref[i]["option_ids"])]), 0.5 - 1e-9)) - int(tgts_ref[i, :len(rows_ref[i]["option_ids"])].argmax()))
                    for i in idxs
                ]))
                mae_extra = {"single_seed_mae_mean": round(float(np.mean(mae_single)), 4), "ensemble_raw_mae": round(mae_ens, 4)}

            key_diag[fk] = {
                "n": len(idxs),
                "single_seed_acc_mean": round(float(np.mean(s_accs)), 4),
                "ensemble_acc": round(float(np.mean(ens_ok_all)), 4),
                "ensemble_gain_pp": round((float(np.mean(ens_ok_all)) - float(np.mean(s_accs))) * 100.0, 2),
                "top2_recall_ens": round(float(np.mean(top2_hits)), 4),
                "unanimous_n": len(unam_ok),
                "unanimous_acc": round(float(np.mean(unam_ok)), 4) if unam_ok else None,
                "split_n": len(split_ok),
                "split_acc": round(float(np.mean(split_ok)), 4) if split_ok else None,
                "mean_max_p_correct": round(float(np.mean(maxp_ok)), 4) if maxp_ok else None,
                "mean_max_p_error": round(float(np.mean(maxp_err)), 4) if maxp_err else None,
                "acc_by_untrunc_len": {
                    b: {"n": len(v), "acc": round(float(np.mean(v)), 4) if v else None}
                    for b, v in by_len.items()
                },
                "top10_confusions": [{"pair": k, "count": c} for k, c in conf.most_common(10)],
                **mae_extra,
            }

        out["arms"][arm] = {
            "single_seeds": single_metrics,
            "single_seed_means": {
                "cvT_select": round(float(np.mean([x["cvT_select"] for x in single_metrics])), 4),
                "cvT_char_select": round(float(np.mean([x["cvT_char_select"] for x in single_metrics])), 4),
                "cvT_choice_nll": round(float(np.mean([x["cvT_choice_nll"] for x in single_metrics])), 4),
                "choice_agree": round(float(np.mean([x["choice_agree"] for x in single_metrics])), 4),
                "char_choice_agree": round(float(np.mean([x["char_choice_agree"] for x in single_metrics])), 4),
            },
            "ensemble_3seed_raw_probs": {
                "raw_select": round(m_ens["select"], 4),
                "cvT_select": round(cv_ens["select"], 4),
                "cvT_char_select": round(cv_ens["character_select"], 4),
                "choice_nll": round(m_ens["choice_nll"], 4),
                "cvT_choice_nll": round(cv_ens["choice_nll"], 4),
                "choice_agree": round(m_ens["choice_agree"], 4),
                "char_choice_agree": round(m_ens["character_only"]["choice_agree"], 4),
                "noul_agree": round(m_ens["noul_agree"], 4),
                "macro_acc": round(m_ens["macro_acc"], 4),
                "score_mae": round(m_ens["score_mae"], 4),
            },
            "per_key_diagnostics": key_diag,
        }
        sm = out["arms"][arm]["single_seed_means"]
        em = out["arms"][arm]["ensemble_3seed_raw_probs"]
        print(
            f"=== {arm} ===\n"
            f"  single mean: cvT={sm['cvT_select']:.4f} char_cvT={sm['cvT_char_select']:.4f} "
            f"cvT_ch_nll={sm['cvT_choice_nll']:.4f} ch={sm['choice_agree']:.4f} char_ch={sm['char_choice_agree']:.4f}\n"
            f"  3-seed ens : cvT={em['cvT_select']:.4f} char_cvT={em['cvT_char_select']:.4f} "
            f"cvT_ch_nll={em['cvT_choice_nll']:.4f} ch={em['choice_agree']:.4f} char_ch={em['char_choice_agree']:.4f} "
            f"(delta cvT={em['cvT_select'] - sm['cvT_select']:+.4f}, delta char_ch={(em['char_choice_agree'] - sm['char_choice_agree'])*100:+.2f} pp)",
            flush=True,
        )
        for fk in ("dialogue_intent", "trust_shift"):
            kd = key_diag[fk]
            print(
                f"  [{fk:16s}] single={kd['single_seed_acc_mean']:.4f} ens={kd['ensemble_acc']:.4f} ({kd['ensemble_gain_pp']:+.2f}pp) "
                f"top2={kd['top2_recall_ens']:.4f} | unam={kd['unanimous_acc']}({kd['unanimous_n']}) split={kd['split_acc']}({kd['split_n']}) "
                f"| top3_conf={kd['top10_confusions'][:3]}",
                flush=True,
            )

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_path = OUT_ROOT / "error_analysis_and_ensemble.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_path}")
    return 0


EV0 = ROOT / "datasets" / "eval-new-roles-v0"
EV1 = ROOT / "datasets" / "eval-new-roles-v1"
W4_RUNS = OUT_ROOT / "runs"

SPRINT_ARMS: dict[str, dict[str, Any]] = {
    "sp_h256_t320_shuf": {
        "repo": "microsoft/xtremedistil-l6-h256-uncased",
        "max_tokens": 320,
        "lr": 2e-4,
        "head_lr_mult": 2.0,
        "epochs": 6,
        "batch": 16,
        "shuffle_options": True,
        "desc": "XtremeDistil-H256 T=320 with Choice/Noul option-order shuffle augmentation",
    },
    "sp_minilm384_t320_shuf_lr1e4": {
        "repo": "nreimers/MiniLM-L6-H384-uncased",
        "max_tokens": 320,
        "lr": 1e-4,
        "head_lr_mult": 3.0,
        "epochs": 6,
        "batch": 16,
        "shuffle_options": True,
        "desc": "Clean-MIT MiniLM-L6-H384 (22.71M, 0 MNLI) T=320 lr=1e-4 with option-shuffle",
    },
    "sp_minilm384_t320_shuf_lr2e4": {
        "repo": "nreimers/MiniLM-L6-H384-uncased",
        "max_tokens": 320,
        "lr": 2e-4,
        "head_lr_mult": 2.0,
        "epochs": 6,
        "batch": 16,
        "shuffle_options": True,
        "desc": "Clean-MIT MiniLM-L6-H384 (22.71M, 0 MNLI) T=320 lr=2e-4 with option-shuffle",
    },
    "sp_h256_t320_shuf_distill": {
        "repo": "microsoft/xtremedistil-l6-h256-uncased",
        "max_tokens": 320,
        "lr": 2e-4,
        "head_lr_mult": 2.0,
        "epochs": 6,
        "batch": 16,
        "shuffle_options": True,
        "distill_from_arm": "sp_h256_t320_shuf",
        "distill_alpha": 0.5,
        "distill_temp": 2.5,
        "desc": "XtremeDistil-H256 T=320 self-distilled from 3-seed sp_h256_t320_shuf ensemble (alpha=0.5, fixed T=2.5, zero heldout info)",
    },
    "sp_minilm384_t320_shuf_distill": {
        "repo": "nreimers/MiniLM-L6-H384-uncased",
        "max_tokens": 320,
        "lr": 1e-4,
        "head_lr_mult": 3.0,
        "epochs": 6,
        "batch": 16,
        "shuffle_options": True,
        "distill_from_arm": "sp_minilm384_t320_shuf_lr1e4",
        "distill_alpha": 0.5,
        "distill_temp": 2.5,
        "desc": "Clean-MIT MiniLM-L6-H384 (22.71M, 0 MNLI) T=320 self-distilled from its own 3-seed clean-MIT ensemble (alpha=0.5, fixed T=2.5)",
    },
}


def _train_single_run(
    arm: str,
    cfg: dict[str, Any],
    seed: int,
    out_dir: pathlib.Path,
    soft_targets: pathlib.Path | None = None,
) -> pathlib.Path:
    if (out_dir / "summary.json").exists() and (out_dir / "heldout-predictions-int8.jsonl").exists():
        print(f"[skip] {arm} s{seed} already complete in {out_dir}", flush=True)
        return out_dir
    tr_reqs = list(RHE.TRAIN_REQS)
    tr_tgts = [E2B / "stage2-train-ergo-dat.targets.jsonl", *RHE.TRAIN_TGTS[1:]]
    he_reqs = list(RHE.HELD_REQS)
    he_tgts = [E2B / "stage2-heldout-ergo-dat.targets.jsonl", *RHE.HELD_TGTS[1:]]
    cmd = [
        sys.executable, str(HERE / "train_single_pass.py"),
        "--repo", cfg["repo"],
        "--out", str(out_dir),
        "--train-requests", *[str(p) for p in tr_reqs],
        "--train-targets", *[str(p) for p in tr_tgts],
        "--held-requests", *[str(p) for p in he_reqs],
        "--held-targets", *[str(p) for p in he_tgts],
        "--eval-roles",
        str(EV0 / "companion.requests.jsonl"), str(EV0 / "business.requests.jsonl"),
        str(EV0 / "guardian.requests.jsonl"), str(EV0 / "guide.requests.jsonl"),
        str(EV1 / "companion.requests.jsonl"), str(EV1 / "business.requests.jsonl"),
        str(EV1 / "guardian.requests.jsonl"), str(EV1 / "guide.requests.jsonl"),
        "--max-tokens", str(cfg["max_tokens"]),
        "--epochs", str(cfg["epochs"]),
        "--batch", str(cfg["batch"]),
        "--lr", str(cfg["lr"]),
        "--head-lr-mult", str(cfg["head_lr_mult"]),
        "--weight-decay", "0.05",
        "--dropout", "0.1",
        "--score-weight", "1.4",
        "--emd-weight", "0.25",
        "--cdf-loss", "l1",
        "--esc-weight", "0.2",
        "--freeze-emb",
        "--balance-roles",
        "--role-max-mult", "3",
        "--bf16",
        "--quant-bits", "8",
        "--select-by", "cv_char_select",
        "--seed", str(seed),
    ]
    if cfg.get("shuffle_options"):
        cmd.append("--shuffle-options")
    if soft_targets is not None:
        cmd.extend(["--soft-blend-targets", str(soft_targets), "--soft-blend-alpha", str(cfg.get("distill_alpha", 0.5))])
    print(f"\n>>> Training {arm} s{seed} -> {out_dir}", flush=True)
    subprocess.run(cmd, check=True)
    return out_dir


def _build_ensemble_soft_targets(
    teacher_arm: str,
    seeds: list[int],
    max_tokens: int,
    distill_temp: float,
    out_dir: pathlib.Path,
    runs_root: pathlib.Path = W4_RUNS,
) -> pathlib.Path:
    """Compute fixed-T ensemble soft probabilities on the unique training split with provenance-checked caching."""
    tr_reqs = list(RHE.TRAIN_REQS)
    tr_tgts = [E2B / "stage2-train-ergo-dat.targets.jsonl", *RHE.TRAIN_TGTS[1:]]
    teacher_ckpts = {
        f"s{sd}": _sha256_file(runs_root / f"{teacher_arm}-s{sd}" / "best.safetensors")
        for sd in seeds
    }
    manifest = {
        "teacher_arm": teacher_arm,
        "seeds": list(seeds),
        "teacher_ckpts_sha256": teacher_ckpts,
        "max_tokens": int(max_tokens),
        "distill_temp": float(distill_temp),
        "train_targets_sha256": {p.name: _sha256_file(p) for p in tr_tgts},
    }
    prov_digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    seeds_tag = "_".join(str(s) for s in seeds)
    out_jsonl = out_dir / f"{teacher_arm}_s{seeds_tag}_T{distill_temp:.2f}_{prov_digest}_soft_targets.jsonl"
    manifest_path = out_jsonl.with_suffix(".manifest.json")
    if out_jsonl.exists() and manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) == manifest:
            print(f"[skip] verified soft targets already exist at {out_jsonl}", flush=True)
            return out_jsonl
    all_probs = []
    rows_ref = None
    for sd in seeds:
        rdir = runs_root / f"{teacher_arm}-s{sd}"
        model, tok, _ = _load_n1_model(rdir, quant_bits=8)
        if rows_ref is None:
            rows_ref = TSP.load_examples(tr_reqs, tr_tgts, tok, max_tokens=max_tokens, add_cues=True, option_focus=True)
        lg, _ = TSP.collect_logits(model, rows_ref, batch=32)
        t_eff = float(distill_temp)
        p_mat = np.zeros_like(lg)
        for i, r in enumerate(rows_ref):
            k = len(r["option_ids"])
            z = lg[i, :k] / t_eff
            z = z - z.max()
            p_mat[i, :k] = np.exp(z) / np.exp(z).sum()
        all_probs.append(p_mat)
    assert rows_ref is not None
    ens_p = np.mean(all_probs, axis=0)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp_jsonl = out_jsonl.with_suffix(".jsonl.tmp")
    with tmp_jsonl.open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows_ref):
            k = len(r["option_ids"])
            probs = ens_p[i, :k]
            probs = probs / max(float(probs.sum()), 1e-8)
            f.write(json.dumps({
                "request_id": r["request_id"],
                "key": r["key"],
                "option_ids": r["option_ids"],
                "probs": [round(float(x), 6) for x in probs],
            }) + "\n")
    os.replace(tmp_jsonl, out_jsonl)
    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)
    print(f"Wrote {len(rows_ref)} ensemble soft targets -> {out_jsonl}", flush=True)
    return out_jsonl


def _eval_order_single(run_dir: pathlib.Path) -> dict[str, Any]:
    held_req = E2B / "stage2-heldout.requests.jsonl"
    held_tgt = E2B / "stage2-heldout-ergo-dat.targets.jsonl"
    model, tok, sj = _load_n1_model(run_dir, quant_bits=8)
    max_tokens = int((sj.get("args") or {}).get("max_tokens", 512))
    rows_orig, _ = _load_permuted_examples(held_req, held_tgt, tok, max_tokens, "orig")
    lg_orig, tgts = TSP.collect_logits(model, rows_orig, batch=32)
    prims = np.array([r["primitive"] for r in rows_orig])
    non_score = prims != 2
    choice_m = prims == 1
    noul_m = prims == 0
    top_orig = np.array([int(lg_orig[i, :len(r["option_ids"])].argmax()) for i, r in enumerate(rows_orig)])

    def _one(mode: str, pseed: int) -> tuple[float, float, float, float]:
        rp, pp = _load_permuted_examples(held_req, held_tgt, tok, max_tokens, mode, perm_seed=pseed)
        lg_raw, _ = TSP.collect_logits(model, rp, batch=32)
        lg_p = _unpermute_logits(lg_raw, pp)
        m_p = TSP.score_from_logits(lg_p, tgts, rows_orig)
        top_p = np.array([int(lg_p[i, :len(r["option_ids"])].argmax()) for i, r in enumerate(rows_orig)])
        fl = top_p != top_orig
        return float(fl[non_score].mean()), float(fl[choice_m].mean()), float(fl[noul_m].mean()), float(m_p["choice_agree"])

    rev = _one("rev", 0)
    rands = [_one("rand", 100 + k) for k in range(3)]
    return {
        "rev_flip_all": round(rev[0], 4),
        "rev_flip_choice": round(rev[1], 4),
        "rev_flip_noul": round(rev[2], 4),
        "rev_choice_agree": round(rev[3], 4),
        "rand3_flip_all": round(float(np.mean([x[0] for x in rands])), 4),
        "rand3_flip_choice": round(float(np.mean([x[1] for x in rands])), 4),
        "rand3_flip_noul": round(float(np.mean([x[2] for x in rands])), 4),
        "rand3_choice_agree": round(float(np.mean([x[3] for x in rands])), 4),
    }


def cmd_train_suite(args: argparse.Namespace) -> int:
    import run_n1_benchmark as RNB

    he_tgts = [E2B / "stage2-heldout-ergo-dat.targets.jsonl", *RHE.HELD_TGTS[1:]]
    v0_reqs = [EV0 / f"{r}.requests.jsonl" for r in ("companion", "business", "guardian", "guide")]
    v0_keys = [EV0 / f"{r}.key.jsonl" for r in ("companion", "business", "guardian", "guide")]
    v1_reqs = [EV1 / f"{r}.requests.jsonl" for r in ("companion", "business", "guardian", "guide")]
    v1_keys = [EV1 / f"{r}.key.jsonl" for r in ("companion", "business", "guardian", "guide")]

    summary: dict[str, Any] = {
        "zero_dev_reads": True,
        "std_ddof": 1,
        "frozen_validation_split": {"sha256": {p.name: _sha256_file(p) for p in he_tgts}},
        "seeds": args.seeds,
        "arms": {},
    }

    for arm in args.arms:
        cfg = SPRINT_ARMS[arm]
        soft_path = None
        if "distill_from_arm" in cfg:
            t_arm = cfg["distill_from_arm"]
            soft_path = _build_ensemble_soft_targets(
                t_arm, args.teacher_seeds, cfg["max_tokens"], cfg.get("distill_temp", 2.5), W4_RUNS,
            )
        seed_recs = []
        for sd in args.seeds:
            rdir = W4_RUNS / f"{arm}-s{sd}"
            _train_single_run(arm, cfg, sd, rdir, soft_targets=soft_path)
            sj = json.loads((rdir / "summary.json").read_text())
            hq = sj["heldout_quant"]
            co = hq.get("character_only", {})
            cv = hq.get("cv_temp_cal", {})
            by_key = hq.get("by_key", {})
            gs_n = sum(v["n"] for k, v in by_key.items() if k.startswith("goal_status"))
            gs_acc = sum(v["agree"] * v["n"] for k, v in by_key.items() if k.startswith("goal_status")) / gs_n if gs_n else None
            v0_preds = [rdir / f"eval-eval-new-roles-v0-{r}-predictions-int8.jsonl" for r in ("companion", "business", "guardian", "guide")]
            v1_preds = [rdir / f"eval-eval-new-roles-v1-{r}-predictions-int8.jsonl" for r in ("companion", "business", "guardian", "guide")]
            v0_m = RNB._score_eval_split(v0_preds, v0_reqs, v0_keys, rdir, "v0") if all(p.exists() for p in v0_preds) else None
            v1_m = RNB._score_eval_split(v1_preds, v1_reqs, v1_keys, rdir, "v1") if all(p.exists() for p in v1_preds) else None
            ord_m = _eval_order_single(rdir) if args.with_order_eval else None
            seed_recs.append({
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
                "cv_temps": cv.get("temps"),
                "key_agree": {
                    "goal_status": round(gs_acc, 4) if gs_acc is not None else None,
                    **{k: round(by_key[k]["agree"], 4) for k in ("commit_flag", "dialogue_intent", "ambient_topic", "should_speak", "should_update_goals", "trust_shift", "next_action") if k in by_key},
                },
                "eval_v0_int8": v0_m,
                "eval_v1_int8": v1_m,
                "order_eval": ord_m,
            })

        def _ms(key: str) -> dict[str, float]:
            vals = [r[key] for r in seed_recs if r.get(key) is not None]
            arr = np.array(vals, dtype=np.float64)
            return {"mean": round(float(arr.mean()), 4), "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4)}

        v0_vals = [r["eval_v0_int8"]["choice"] for r in seed_recs if r.get("eval_v0_int8")]
        v1_vals = [r["eval_v1_int8"]["choice"] for r in seed_recs if r.get("eval_v1_int8")]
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
                    "val_char_choice_agree", "val_char_noul_agree", "val_char_score_mae_med",
                )
            },
            "eval_v0_choice_mean": round(float(np.mean(v0_vals)), 4) if v0_vals else None,
            "eval_v1_choice_mean": round(float(np.mean(v1_vals)), 4) if v1_vals else None,
            "key_agree_mean": {
                k: (
                    round(float(np.mean(kvals)), 4)
                    if (kvals := [r["key_agree"][k] for r in seed_recs if r["key_agree"].get(k) is not None])
                    else None
                )
                for k in ("goal_status", "commit_flag", "dialogue_intent", "ambient_topic", "should_speak", "should_update_goals", "trust_shift", "next_action")
            },
            "order_eval_mean": (
                {k: round(float(np.mean([r["order_eval"][k] for r in seed_recs])), 4) for k in seed_recs[0]["order_eval"]}
                if args.with_order_eval and seed_recs and seed_recs[0]["order_eval"] else None
            ),
        }

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWrote {args.summary_out}", flush=True)
    for arm, av in summary["arms"].items():
        ms = av["mean_std"]
        om = av.get("order_eval_mean") or {}
        print(
            f"  {arm:30s}: cvT={ms['val_5role_cvT_select']['mean']:.4f}±{ms['val_5role_cvT_select']['std']:.4f} "
            f"char_cvT={ms['val_char_cvT_select']['mean']:.4f}±{ms['val_char_cvT_select']['std']:.4f} "
            f"cvT_ch_nll={ms['val_5role_cvT_choice_nll']['mean']:.4f} ch={ms['val_5role_choice_agree']['mean']:.4f} "
            f"char_ch={ms['val_char_choice_agree']['mean']:.4f} no={ms['val_5role_noul_agree']['mean']:.4f} "
            f"mae={ms['val_5role_score_mae_med']['mean']:.4f} | rand_flip={om.get('rand3_flip_all')} rev_flip={om.get('rev_flip_all')}",
            flush=True,
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("order-eval")
    p1.add_argument("--arms", nargs="+", default=["sp_h256_t320_lr2e4", "sp_h256_t448_lr2e4"])
    p1.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])

    p2 = sub.add_parser("error-analysis")
    p2.add_argument("--arms", nargs="+", default=["sp_h256_t320_lr2e4", "sp_h256_t448_lr2e4"])
    p2.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])

    p3 = sub.add_parser("train-suite")
    p3.add_argument("--arms", nargs="+", required=True, choices=sorted(SPRINT_ARMS.keys()))
    p3.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p3.add_argument("--teacher-seeds", nargs="+", type=int, default=[0, 1, 2],
                    help="Teacher ensemble seeds for distilled arms (fixed, so adding student seeds keeps one teacher)")
    p3.add_argument("--with-order-eval", action="store_true")
    p3.add_argument("--summary-out", type=pathlib.Path, required=True)

    args = ap.parse_args()
    if args.cmd == "order-eval":
        return cmd_order_eval(args)
    if args.cmd == "error-analysis":
        return cmd_error_analysis(args)
    if args.cmd == "train-suite":
        return cmd_train_suite(args)
    raise AssertionError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
