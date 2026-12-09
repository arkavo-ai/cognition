"""Verify held-out decision parity of Core ML System One (.mlpackage) vs MLX reference predictions.

Runs the exported Core ML `h256_base_int8.mlpackage` with the requested Core ML compute-unit
preference (default `CPU_AND_NE`, avoiding GPU contention while allowing Core ML CPU fallback
for ops unsupported on ANE) over `datasets/e2b-s1/stage2-heldout.requests.jsonl` and compares
top-1 agreement and max probability diff against the MLX reference predictions JSONL.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import coremltools as ct
import numpy as np
from tokenizers import Tokenizer

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "evaluation" / "decision_eval"))
import train_nli as TN  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", type=pathlib.Path, required=True)
    ap.add_argument("--requests", type=pathlib.Path, required=True)
    ap.add_argument("--targets", type=pathlib.Path, default=None, help="Optional targets JSONL to filter eligible held-out questions")
    ap.add_argument("--ref", type=pathlib.Path, required=True)
    ap.add_argument("--compute-unit", choices=["ALL", "CPU_AND_NE", "CPU_AND_GPU"], default="CPU_AND_NE")
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--limit", type=int, default=0, help="0 = evaluate all questions")
    ap.add_argument("--allow-missing-ref", action="store_true", help="Do not fail if some rows lack MLX reference entries")
    ap.add_argument("--out-json", type=pathlib.Path, default=None)
    args = ap.parse_args()

    manifest = json.loads((args.pack / "manifest.json").read_text())
    seq_len = int(manifest["seq_len"])
    noul_paired = bool(manifest.get("noul_paired", False))
    pkg_path = args.pack / manifest["package"]
    tok_json = args.pack / "tokenizer.json"
    if tok_json.exists():
        tok = Tokenizer.from_file(str(tok_json))
    else:
        from tokenizers.implementations import BertWordPieceTokenizer

        tok = BertWordPieceTokenizer(str(args.pack / "vocab.txt"), lowercase=True)
    pad_id = tok.token_to_id("[PAD]")

    cu = getattr(ct.ComputeUnit, args.compute_unit)
    mlmodel = ct.models.MLModel(str(pkg_path), compute_units=cu)

    ref_map: dict[tuple[str, str], dict[str, int]] = {}
    for ln in args.ref.read_text().splitlines()[1:]:
        if ln.strip():
            o = json.loads(ln)
            ref_map[(o["request_id"], o["key"])] = o["distribution_bp"]

    tgt_paths = [args.targets] if args.targets is not None else None
    rows = TN.load_examples([args.requests], tgt_paths, tok, max_tokens=min(args.max_tokens, seq_len), noul_paired=noul_paired)

    total = 0
    missing_ref = 0
    agree = 0
    max_diffs: list[float] = []
    latencies_ms: list[float] = []

    for r in rows:
        ref = ref_map.get((r["request_id"], r["key"]))
        if ref is None:
            missing_ref += 1
            continue
        pairs = r["pairs"]
        b = len(pairs)
        arr_ids = np.full((b, seq_len), pad_id, dtype=np.int32)
        arr_tt = np.zeros((b, seq_len), dtype=np.int32)
        arr_mask = np.zeros((b, seq_len), dtype=np.float32)
        for i, (ids, tt) in enumerate(pairs):
            n = min(len(ids), seq_len)
            arr_ids[i, :n] = ids[:n]
            arr_tt[i, :n] = tt[:n]
            arr_mask[i, :n] = 1.0

        t0 = time.perf_counter()
        out = mlmodel.predict(
            {"input_ids": arr_ids, "token_type_ids": arr_tt, "attention_mask": arr_mask}
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        margins = out["scaled_margin"].reshape(-1)

        if r["primitive"] == 0 and not noul_paired:
            logits = np.array([margins[0], 0.0], dtype=np.float64)
        else:
            logits = margins.astype(np.float64)
        logits -= logits.max()
        p = np.exp(logits)
        p /= p.sum()

        rv = np.array([ref[o] / 10000.0 for o in r["option_ids"]], dtype=np.float64)
        max_diffs.append(float(np.abs(p - rv).max()))
        agree += int(int(p.argmax()) == int(rv.argmax()))
        total += 1
        if args.limit and total >= args.limit:
            break

    if missing_ref and not args.allow_missing_ref:
        raise SystemExit(f"ERROR: {missing_ref} held-out rows had no MLX reference entry; parity check is incomplete")
    if total == 0:
        raise SystemExit("ERROR: 0 held-out questions evaluated")

    latencies_ms.sort()
    summary = {
        "package": manifest["package"],
        "compute_unit_preference": args.compute_unit,
        "questions_evaluated": total,
        "missing_reference_rows": missing_ref,
        "top1_agreement": round(agree / total, 4),
        "mean_max_prob_diff": round(float(np.mean(max_diffs)), 4),
        "median_max_prob_diff": round(float(np.median(max_diffs)), 4),
        "p50_ms": round(latencies_ms[len(latencies_ms) // 2], 2),
        "p95_ms": round(latencies_ms[int(0.95 * len(latencies_ms))], 2),
    }
    print(json.dumps(summary, indent=2), flush=True)
    if args.out_json:
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
