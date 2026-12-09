"""Export a trained PairwiseNLISystemOne run as a portable packed v2 pack (BertNLI or ModernBertNLI).

  uv run --offline --with mlx --with tokenizers --with numpy --with huggingface-hub \\
      python system-one/export_nli_pack.py \\
      --run experiments/system-one-2026-12-09/runs/nli-ettinx-ce-t384-s0 \\
      --out experiments/system-one-2026-12-09/packs/nli-v2 --quant-bits 48

Outputs (self-contained, zero HF Hub dependency at runtime):
  manifest.json         schema "cognition/system-one-pack/v2", backbone_type, config, quant_bits, max_tokens
  model.safetensors     packed 4/8-bit backbone + fp32 temp/bias/escalation head
  tokenizer.json        exact Hugging Face tokenizer.json
  parity-fixtures.jsonl 20 held-out questions with exact expected probabilities & escalate_p
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "evaluation" / "decision_eval"))
import bert_nli_mlx as B  # noqa: E402
import modernbert_nli_mlx as MB  # noqa: E402
import train_nli as TN  # noqa: E402


def export_pack(run_dir: pathlib.Path, out_dir: pathlib.Path, quant_bits: int | None = None,
                fixtures_req: pathlib.Path | None = None) -> dict:
    summary = json.loads((run_dir / "summary.json").read_text())
    repo = summary["repo"]
    args_map = summary.get("args") or {}
    max_tokens = int(args_map.get("max_tokens", 384))
    noul_paired = str(args_map.get("noul_paired", "False")).lower() == "true"
    qbits = int(quant_bits if quant_bits is not None else summary.get("quant_bits", 48))
    is_modernbert = "ettin" in repo.lower() or "modernbert" in repo.lower()

    if is_modernbert:
        nli, cfg, snap = MB.load(repo, dtype=mx.float32)
        tok = MB.tokenizer(snap)
        backbone_type = "modernbert"
    else:
        nli, cfg, snap = B.load(repo, dtype=mx.float32)
        tok = B.tokenizer(snap)
        backbone_type = "bert"

    model = TN.PairwiseNLISystemOne(nli, dropout=0.0)
    model.load_weights(str(run_dir / "best.safetensors"))
    model.eval()

    if qbits:
        model.nli.set_dtype(mx.float16)
        if is_modernbert:
            MB.quantize(model.nli, qbits)
        else:
            B.quantize(model.nli, qbits)
        mx.eval(model.parameters())

    out_dir.mkdir(parents=True, exist_ok=True)
    weights = dict(nn.utils.tree_flatten(model.parameters()))
    mx.save_safetensors(str(out_dir / "model.safetensors"), weights)
    tok_src = snap / "tokenizer.json"
    if tok_src.exists():
        shutil.copy2(tok_src, out_dir / "tokenizer.json")
    else:
        inner = getattr(tok, "_tokenizer", tok)
        inner.save(str(out_dir / "tokenizer.json"))

    model_mib = (out_dir / "model.safetensors").stat().st_size / 2**20
    tok_mib = (out_dir / "tokenizer.json").stat().st_size / 2**20

    # Write 20 held-out parity fixtures for ArkavoAgent / runtime verification
    fx_req = fixtures_req or (ROOT / "datasets/e2b-s1/stage2-heldout.requests.jsonl")
    n_fixtures = 0
    if fx_req.exists():
        rows = TN.load_examples([fx_req], None, tok, max_tokens=max_tokens, noul_paired=noul_paired)[:20]
        b = TN.collate_questions(rows)
        logits, h_ctx = TN.forward_questions(model, b)
        masked = mx.where(b["omask"] > 0, logits, -1e9)
        probs = mx.softmax(masked, axis=-1)
        esc_p = mx.sigmoid(model.escalate_logit(logits, b["omask"], h_ctx))
        mx.eval(probs, esc_p)
        p_np, e_np = np.array(probs), np.array(esc_p)
        with (out_dir / "parity-fixtures.jsonl").open("w") as f:
            for j, r in enumerate(rows):
                opts = r["option_ids"]
                f.write(json.dumps({
                    "request_id": r["request_id"], "key": r["key"], "primitive": r["primitive"],
                    "options": opts,
                    "probs": [round(float(x), 6) for x in p_np[j, : len(opts)]],
                    "escalate_p": round(float(e_np[j]), 6),
                }) + "\n")
                n_fixtures += 1

    schema = "cognition/system-one-pack/v3" if noul_paired else "cognition/system-one-pack/v2"
    manifest = {
        "schema": schema,
        "model": "pairwise-nli",
        "backbone_type": backbone_type,
        "repo": repo,
        "quant_bits": qbits,
        "group_size": 64,
        "max_tokens": max_tokens,
        "add_cues": True,
        "noul_paired": noul_paired,
        "total_params": summary["total_params"],
        "model_size_mib": round(model_mib, 2),
        "pack_size_mib": round(model_mib + tok_mib, 2),
        "parity_fixtures": n_fixtures,
        "config": cfg,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"exported v2 pack -> {out_dir} ({backbone_type}, int{qbits}, model {model_mib:.2f} MiB, total {model_mib+tok_mib:.2f} MiB, {n_fixtures} fixtures)")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--quant-bits", type=int, choices=[0, 8, 48])
    args = ap.parse_args()
    export_pack(args.run, args.out, quant_bits=args.quant_bits)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
