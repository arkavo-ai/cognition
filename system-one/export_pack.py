"""Export a System One run as a pack for the ArkavoAgent runtime, plus parity fixtures.

  uv run --with mlx --with tokenizers --with numpy python system-one/export_pack.py <run-dir> [--out <run-dir>/pack]

MLX is the training framework only; ArkavoAgent runs System One on device. The pack holds:
- encoder.safetensors: granite-embedding-30m-english at the pinned revision, quantised exactly as the run's cache was
  (4-bit embedding table, 8-bit layers, group size 64) and then dequantised to float16, so the runtime computes with
  the same weight values the head was trained on. (Shipping the packed form is a size step for later.)
- head.safetensors: the head's weights and the input statistics from training data (norm.npz).
- tokenizer.json, manifest.json (feature layout, key ids, sha256 of every file).

Fixtures (in <out>/fixtures):
- tokens.jsonl: token ids and line ids for every text the parity and bench requests use.
- hidden.safetensors + hidden.json: last hidden states for a few texts, from the MLX int4/8 encoder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import sys

import mlx.core as mx
import mlx.nn as nn
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "evaluation" / "decision_eval"))
import encoder_mlx as E  # noqa: E402
from data import FOCUS_SLOTS, FOCUS_SLOTS_V2, MAX_OPTIONS, SLOTS, SLOTS_V2, SOFT_FOCUS_BETA, canonical_slots, line_ids  # noqa: E402
from render import options_of  # noqa: E402

GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dequantised(model: E.Encoder) -> dict[str, mx.array]:
    out = {}
    for name, m in model.named_modules():
        if isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            out[f"{name}.weight"] = mx.dequantize(m.weight, m.scales, m.biases, group_size=m.group_size, bits=m.bits)
            if "bias" in m:
                out[f"{name}.bias"] = m.bias
        elif isinstance(m, (nn.Linear, nn.Embedding, nn.LayerNorm)):
            for k, v in m.items():
                if isinstance(v, mx.array):
                    out[f"{name}.{k}"] = v
    return {k: v.astype(mx.float16) for k, v in out.items()}


def packed_weights(model: E.Encoder) -> dict[str, mx.array]:
    out = {}
    for name, m in model.named_modules():
        if isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            out[f"{name}.weight"] = m.weight
            out[f"{name}.scales"] = m.scales.astype(mx.float16)
            out[f"{name}.biases"] = m.biases.astype(mx.float16)
            if "bias" in m:
                out[f"{name}.bias"] = m.bias.astype(mx.float16)
        elif isinstance(m, (nn.Linear, nn.Embedding, nn.LayerNorm)):
            for k, v in m.items():
                if isinstance(v, mx.array):
                    out[f"{name}.{k}"] = v.astype(mx.float16)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--bits", type=int, default=48)
    ap.add_argument("--packed", action="store_true", help="export packed 4/8-bit weights + scales/biases (~22 MB instead of 57.5 MB fp16)")
    args = ap.parse_args()
    out = args.out or args.run / "pack"
    fx = out / "fixtures"
    fx.mkdir(parents=True, exist_ok=True)
    summary = json.loads((args.run / "summary.json").read_text())
    if summary["model"] not in ("sim", "simq", "simattn"):
        raise SystemExit(f"unsupported head model for pack export: {summary['model']}")

    enc = E.load(mx.float16)
    E.quantize(enc, args.bits)
    if args.packed:
        w = packed_weights(enc)
    else:
        w = dequantised(enc)
        expected = 5 + 6 * 16
        if len(w) != expected:
            raise SystemExit(f"expected {expected} encoder tensors, got {len(w)}: {sorted(w)[:8]}")
    mx.save_safetensors(str(out / "encoder.safetensors"), w)

    head = dict(mx.load(str(args.run / "best.safetensors")))
    n = np.load(args.run / "norm.npz")
    for k in ("mu", "sd", "fm", "fs", "qm", "qs"):
        head[f"norm.{k}"] = mx.array(n[k].astype(np.float32))
    mx.save_safetensors(str(out / "head.safetensors"), {k: v.astype(mx.float32) for k, v in head.items()})
    shutil.copy(E.SNAPSHOT / "tokenizer.json", out / "tokenizer.json")

    multi_role = bool(summary.get("multi_role", False))
    soft_focus = bool(summary.get("soft_focus", False))
    slot_names = SLOTS_V2 if multi_role else SLOTS
    focus_slots = FOCUS_SLOTS_V2 if multi_role else FOCUS_SLOTS
    dyn_slots = ["journey", "memory", "context", "observation", "facts"] if multi_role else ["journey", "memory", "context"]
    focus = n["fm"].shape[-1] > len(slot_names) * 3 + 1
    is_v1 = args.packed or summary["model"] != "sim" or multi_role or soft_focus
    manifest = {
        "schema": "cognition/system-one-pack/v1" if is_v1 else "cognition/system-one-pack/v0",
        "source_run": str(args.run),
        "model": summary["model"],
        "multi_role": multi_role,
        "soft_focus": soft_focus,
        "soft_focus_beta": SOFT_FOCUS_BETA if soft_focus else None,
        "sem_dim": summary.get("sem_dim"),
        "encoder": {"name": "ibm-granite/granite-embedding-30m-english", "revision": E.REVISION, "layers": 6, "dim": 384,
                    "heads": 12, "ff": 1536, "vocab": 50265, "positions": 514, "layer_norm_eps": 1e-12, "pad_id": 1,
                    "bos_id": 0, "eos_id": 2, "max_tokens": 512, "pooling": "cls, l2-normalised",
                    "packed": args.packed, "group_size": 64, "bits": args.bits,
                    "weights": (f"packed int{args.bits if args.bits != 48 else '4 word embedding, int8 layers'} (group 64)"
                                if args.packed else
                                f"int{args.bits if args.bits != 48 else '4 embedding table, int8 layers'} (group 64), "
                                "dequantised to float16; MLX computed with float16 activations")},
        "tokenizer": {"pretokenizer_pattern": GPT2_PATTERN, "ignore_merges": False,
                      "line_ids": "per token: count of '\\n' before its start; -1 for <s>, </s> and tokens of only spaces"},
        "slots": slot_names, "dynamic_slots": dyn_slots, "focus_slots": focus_slots if focus else [],
        "max_options": MAX_OPTIONS, "keys": summary["keys"], "unknown_key_id": 0,
        "features": {"f_opt": int(n["fm"].shape[-1]), "f_q": int(n["qm"].shape[-1]), "clip": 8.0},
        "files": {},
    }
    for f in ("encoder.safetensors", "head.safetensors", "tokenizer.json"):
        manifest["files"][f] = {"sha256": sha(out / f), "bytes": (out / f).stat().st_size}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # Fixtures: every text used by the parity requests (first 60 held-out) and the bench requests (first 300 dev).
    e2b = HERE.parent / "datasets" / "e2b-s1"
    texts: dict[str, None] = {}
    for f, k in (("stage2-heldout.requests.jsonl", 60), ("character.requests.jsonl", 300)):
        for line in (e2b / f).read_text().splitlines()[:k]:
            r = json.loads(line)
            for s in r["observation"]["slots"]:
                texts[s["text"]] = None
            for q in r["questions"]:
                texts[q["text"]] = None
                for _, t in options_of(q):
                    texts[t] = None
    tok = E.tokenizer()
    with (fx / "tokens.jsonl").open("w") as fh:
        for t in texts:
            e = tok.encode(t)
            fh.write(json.dumps({"text": t, "ids": e.ids, "lines": [int(x) for x in line_ids(t)]}, ensure_ascii=False) + "\n")
    sample = [json.loads((e2b / "stage2-heldout.requests.jsonl").read_text().splitlines()[0])]
    probe = [s["text"] for s in sample[0]["observation"]["slots"]] + [sample[0]["questions"][0]["text"], "Yes"]
    h, m = E.encode(enc, tok, probe)
    hid = {f"hidden.{i}": h[i, : int(m[i].sum().item())].astype(mx.float32) for i in range(len(probe))}
    mx.save_safetensors(str(fx / "hidden.safetensors"), hid)
    (fx / "hidden.json").write_text(json.dumps(probe, ensure_ascii=False) + "\n")
    print(f"pack: {out} ({sum(v['bytes'] for v in manifest['files'].values()) / (1024 ** 2):.2f} MiB, schema={manifest['schema']}); "
          f"fixtures: {len(texts)} texts, {len(probe)} hidden-state probes; focus={focus}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
