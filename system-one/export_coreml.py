"""Export PairwiseNLISystemOne (XtremeDistil-L6-H256 / L6-H384) to Core ML (.mlpackage) for Apple Neural Engine.

Produces a self-contained Apple-native pack directory containing:
  - `<model_prefix>_int8.mlpackage` (Core ML MLProgram, FP16 compute + INT8 linear weight quantization)
  - `vocab.txt` (WordPiece vocabulary for zero-dependency Swift tokenization)
  - `esc_head.json` (tiny 2-layer escalation MLP weights, ~65 KB)
  - `manifest.json` (parity & latency provenance)

Usage:
    uv run --python 3.12 --with coremltools --with torch==2.7.0 --with numpy \\
      --with safetensors --with huggingface-hub \\
      python3 system-one/export_coreml.py \\
      --run experiments/week2-h256-2026-12-12/runs/h256_base-s0 \\
      --out experiments/week2-h256-2026-12-12/packs/h256-base-coreml
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import time
from typing import Any

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
import safetensors.torch as st_torch
import torch
import torch.nn as nn
import torch.nn.functional as F


class TorchBertLayer(nn.Module):
    def __init__(self, d: int, heads: int, ff: int, eps: float = 1e-12) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = d // heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(d, d)
        self.value = nn.Linear(d, d)
        self.attn_out = nn.Linear(d, d)
        self.attn_norm = nn.LayerNorm(d, eps=eps)
        self.ff_in = nn.Linear(d, ff)
        self.ff_out = nn.Linear(ff, d)
        self.ff_norm = nn.LayerNorm(d, eps=eps)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q = self.query(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias
        probs = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(b, t, d)
        x = self.attn_norm(x + self.attn_out(ctx))
        return self.ff_norm(x + self.ff_out(F.gelu(self.ff_in(x))))


class TorchPairwiseNLIBert(nn.Module):
    """Exact 1:1 PyTorch mirror of `bert_nli_mlx.BertNLI` + `PairwiseNLISystemOne.score_pairs`."""

    def __init__(self, cfg: dict[str, Any], seq_len: int = 256) -> None:
        super().__init__()
        d = int(cfg["hidden_size"])
        layers = int(cfg["num_hidden_layers"])
        heads = int(cfg["num_attention_heads"])
        ff = int(cfg["intermediate_size"])
        vocab = int(cfg["vocab_size"])
        max_pos = int(cfg.get("max_position_embeddings", 512))
        eps = float(cfg.get("layer_norm_eps", 1e-12))
        n_labels = len(cfg.get("id2label", {"0": "entailment", "1": "not_entailment"}))

        self.n_labels = n_labels
        self.word = nn.Embedding(vocab, d)
        self.position = nn.Embedding(max_pos, d)
        self.token_type = nn.Embedding(int(cfg.get("type_vocab_size", 2)), d)
        self.emb_norm = nn.LayerNorm(d, eps=eps)
        self.layers = nn.ModuleList([TorchBertLayer(d, heads, ff, eps=eps) for _ in range(layers)])
        self.pooler = nn.Linear(d, d)
        self.classifier = nn.Linear(d, n_labels)
        self.register_buffer("pos_ids", torch.arange(seq_len, dtype=torch.long).unsqueeze(0))
        self.register_buffer("temp", torch.tensor(1.0, dtype=torch.float32))

    def forward(
        self,
        input_ids: torch.Tensor,
        token_type_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.word(input_ids) + self.position(self.pos_ids) + self.token_type(token_type_ids)
        x = self.emb_norm(x)
        attn_bias = (1.0 - attention_mask.to(x.dtype)) * (-1e4)
        attn_bias = attn_bias.unsqueeze(1).unsqueeze(2)
        for layer in self.layers:
            x = layer(x, attn_bias)
        pooled = torch.tanh(self.pooler(x[:, 0, :]))
        logits = self.classifier(pooled)
        if self.n_labels == 3:
            margin = (logits[:, 1] - logits[:, 0]) * self.temp
        else:
            margin = (logits[:, 0] - logits[:, 1]) * self.temp
        return margin, pooled


def dir_size_mib(path: pathlib.Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024 * 1024)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--seq-len", type=int, default=320)
    ap.add_argument("--max-batch", type=int, default=12)
    ap.add_argument("--no-int8", action="store_true", help="Keep FP16 weights instead of INT8 linear quantization")
    ap.add_argument("--pkg-prefix", default=None, help="Output .mlpackage filename prefix (default: h256_base for L=6/H=256 else l{L}_h{H})")
    ap.add_argument("--licence", required=True, help="Verified SPDX/licence provenance string to record in manifest.json (from datasets/licences.md)")
    args = ap.parse_args()

    summary = json.loads((args.run / "summary.json").read_text())
    repo = summary["repo"]
    from huggingface_hub import snapshot_download

    snap = pathlib.Path(
        snapshot_download(repo, allow_patterns=["config.json", "vocab.txt", "tokenizer.json"])
    )
    cfg = json.loads((snap / "config.json").read_text())
    weights = st_torch.load_file(str(args.run / "best.safetensors"))

    model = TorchPairwiseNLIBert(cfg, seq_len=args.seq_len)
    sd = model.state_dict()
    mapped = {}
    for k, v in weights.items():
        if k.startswith("nli."):
            nk = k[4:]
            if nk in sd:
                mapped[nk] = v.float()
    log_temp = float(weights["log_temp"].float().item())
    temp_val = math.exp(max(-2.0, min(2.0, log_temp)))
    mapped["temp"] = torch.tensor(temp_val, dtype=torch.float32)
    mapped["pos_ids"] = sd["pos_ids"]
    missing = set(sd.keys()) - set(mapped.keys())
    if missing:
        raise RuntimeError(f"Missing keys for Core ML export: {sorted(missing)}")
    model.load_state_dict(mapped, strict=True)
    model.eval()

    # Trace on representative batch=4, fixed seq_len for optimal ANE execution
    rng = np.random.default_rng(0)
    ex_ids = torch.tensor(rng.integers(100, 5000, size=(4, args.seq_len)), dtype=torch.int32)
    ex_tt = torch.zeros((4, args.seq_len), dtype=torch.int32)
    ex_tt[:, args.seq_len // 2 :] = 1
    ex_mask = torch.ones((4, args.seq_len), dtype=torch.float32)

    with torch.no_grad():
        ref_margin, ref_pooled = model(ex_ids.long(), ex_tt.long(), ex_mask)
        traced = torch.jit.trace(model, (ex_ids.long(), ex_tt.long(), ex_mask))

    batch_dim = ct.RangeDim(lower_bound=1, upper_bound=args.max_batch, default=4)
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="input_ids", shape=(batch_dim, args.seq_len), dtype=np.int32),
            ct.TensorType(name="token_type_ids", shape=(batch_dim, args.seq_len), dtype=np.int32),
            ct.TensorType(name="attention_mask", shape=(batch_dim, args.seq_len), dtype=np.float32),
        ],
        outputs=[
            ct.TensorType(name="scaled_margin", dtype=np.float32),
            ct.TensorType(name="pooled", dtype=np.float32),
        ],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
    )

    if not args.no_int8:
        op_cfg = cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel")
        mlmodel = cto.linear_quantize_weights(mlmodel, config=cto.OptimizationConfig(global_config=op_cfg))

    args.out.mkdir(parents=True, exist_ok=True)
    d = int(cfg["hidden_size"])
    layers = int(cfg["num_hidden_layers"])
    default_prefix = "h256_base" if (layers == 6 and d == 256) else f"l{layers}_h{d}"
    prefix = args.pkg_prefix or default_prefix
    pkg_name = f"{prefix}_fp16.mlpackage" if args.no_int8 else f"{prefix}_int8.mlpackage"
    pkg_path = args.out / pkg_name
    if pkg_path.exists():
        shutil.rmtree(pkg_path)
    mlmodel.save(str(pkg_path))

    # Export tiny escalation MLP head (~65 KB) for pure Swift inference
    esc_head = {
        "log_temp": log_temp,
        "temp": temp_val,
        "esc_fc1_weight": weights["esc_fc1.weight"].float().tolist(),
        "esc_fc1_bias": weights["esc_fc1.bias"].float().tolist(),
        "esc_fc2_weight": weights["esc_fc2.weight"].float().tolist(),
        "esc_fc2_bias": weights["esc_fc2.bias"].float().tolist(),
    }
    (args.out / "esc_head.json").write_text(json.dumps(esc_head))
    if (snap / "vocab.txt").exists():
        shutil.copy2(snap / "vocab.txt", args.out / "vocab.txt")

    # Verify numerical parity & measure Core ML latency for ALL vs CPU_AND_NE compute-unit preference
    bench_results: dict[str, Any] = {}
    inp = {
        "input_ids": ex_ids.numpy().astype(np.int32),
        "token_type_ids": ex_tt.numpy().astype(np.int32),
        "attention_mask": ex_mask.numpy().astype(np.float32),
    }
    for cu_name, cu in [("ALL", ct.ComputeUnit.ALL), ("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE)]:
        loaded = ct.models.MLModel(str(pkg_path), compute_units=cu)
        for _ in range(5):
            out = loaded.predict(inp)
        times = []
        for _ in range(30):
            t0 = time.perf_counter()
            out = loaded.predict(inp)
            times.append((time.perf_counter() - t0) * 1000.0)
        times.sort()
        margin_diff = float(np.max(np.abs(out["scaled_margin"] - ref_margin.numpy())))
        pooled_cos = float(
            np.mean(
                np.sum(out["pooled"] * ref_pooled.numpy(), axis=-1)
                / (np.linalg.norm(out["pooled"], axis=-1) * np.linalg.norm(ref_pooled.numpy(), axis=-1) + 1e-8)
            )
        )
        bench_results[cu_name] = {
            "p50_ms": round(times[len(times) // 2], 2),
            "p95_ms": round(times[int(0.95 * len(times))], 2),
            "max_margin_abs_diff": round(margin_diff, 5),
            "pooled_cosine": round(pooled_cos, 6),
        }
        print(
            f"CoreML [{cu_name:10s}] batch=4 seq={args.seq_len}: "
            f"p50={bench_results[cu_name]['p50_ms']}ms p95={bench_results[cu_name]['p95_ms']}ms | "
            f"max|margin_diff|={margin_diff:.5f} pooled_cos={pooled_cos:.6f}",
            flush=True,
        )

    size_mib = round(dir_size_mib(pkg_path), 2)
    run_args = summary.get("args") or {}
    noul_paired = str(run_args.get("noul_paired", "False")).lower() == "true"
    add_cues = str(run_args.get("add_cues", "True")).lower() == "true"
    manifest = {
        "schema": "cognition/system-one-coreml/v2" if noul_paired else "cognition/system-one-coreml/v1",
        "repo": repo,
        "licence": args.licence,
        "hidden_size": d,
        "num_hidden_layers": layers,
        "total_params": summary.get("total_params"),
        "package": pkg_name,
        "size_mib": size_mib,
        "seq_len": args.seq_len,
        "max_batch": args.max_batch,
        "quantized": not args.no_int8,
        "noul_paired": noul_paired,
        "add_cues": add_cues,
        "bench_mac_batch4": bench_results,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported {pkg_path} ({size_mib} MiB)", flush=True)


if __name__ == "__main__":
    main()
