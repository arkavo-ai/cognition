"""Standard BERT binary-NLI cross-encoder in MLX (supports XtremeDistil-L6-H256 12.8M, MiniLM-L6-H384 22.7M, etc.).

Loads any Hugging Face BertForSequenceClassification checkpoint (safetensors or pytorch_model.bin cached locally),
runs zero-shot or fine-tuned pairwise entailment scoring, and supports INT8 / INT48 quantization + latency benchmarking.
"""
from __future__ import annotations

import json
import math
import pathlib
import time

import mlx.core as mx
import mlx.nn as nn


class BertLayer(nn.Module):
    def __init__(self, d: int, heads: int, ff: int, eps: float = 1e-12):
        super().__init__()
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(d, d)
        self.value = nn.Linear(d, d)
        self.attn_out = nn.Linear(d, d)
        self.attn_norm = nn.LayerNorm(d, eps=eps)
        self.ff_in = nn.Linear(d, ff)
        self.ff_out = nn.Linear(ff, d)
        self.ff_norm = nn.LayerNorm(d, eps=eps)
        self.heads = heads

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        b, t, d = x.shape
        split = lambda y: y.reshape(b, t, self.heads, d // self.heads).transpose(0, 2, 1, 3)
        q, k, v = split(self.query(x)), split(self.key(x)), split(self.value(x))
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(d // self.heads), mask=mask)
        x = self.attn_norm(x + self.attn_out(a.transpose(0, 2, 1, 3).reshape(b, t, d)))
        return self.ff_norm(x + self.ff_out(nn.gelu(self.ff_in(x))))


class BertNLI(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        d = int(cfg["hidden_size"])
        layers = int(cfg["num_hidden_layers"])
        heads = int(cfg["num_attention_heads"])
        ff = int(cfg["intermediate_size"])
        vocab = int(cfg["vocab_size"])
        max_pos = int(cfg.get("max_position_embeddings", 512))
        eps = float(cfg.get("layer_norm_eps", 1e-12))
        n_labels = len(cfg.get("id2label", {"0": "entailment", "1": "not_entailment"}))
        self.d = d
        self.num_layers = layers

        self.word = nn.Embedding(vocab, d)
        self.position = nn.Embedding(max_pos, d)
        self.token_type = nn.Embedding(int(cfg.get("type_vocab_size", 2)), d)
        self.emb_norm = nn.LayerNorm(d, eps=eps)
        self.layers = [BertLayer(d, heads, ff, eps=eps) for _ in range(layers)]
        self.pooler = nn.Linear(d, d)
        self.classifier = nn.Linear(d, n_labels)

    def encode(self, ids: mx.array, token_type_ids: mx.array, attention_mask: mx.array) -> mx.array:
        b, t = ids.shape
        pos = mx.broadcast_to(mx.arange(t, dtype=mx.int32)[None, :], (b, t))
        x = self.word(ids) + self.position(pos) + self.token_type(token_type_ids)
        x = self.emb_norm(x)
        mask = mx.where(attention_mask[:, None, None, :] > 0, 0.0, -1e4).astype(x.dtype)
        for layer in self.layers:
            x = layer(x, mask)
        return x

    def pooled(self, ids: mx.array, token_type_ids: mx.array, attention_mask: mx.array) -> mx.array:
        h = self.encode(ids, token_type_ids, attention_mask)
        return mx.tanh(self.pooler(h[:, 0, :]))

    def __call__(self, ids: mx.array, token_type_ids: mx.array, attention_mask: mx.array) -> mx.array:
        """Returns [B, 2] NLI logits (index 0 = entailment, index 1 = not_entailment)."""
        return self.classifier(self.pooled(ids, token_type_ids, attention_mask))


def snapshot_dir(repo_id: str) -> pathlib.Path:
    from huggingface_hub import snapshot_download
    return pathlib.Path(snapshot_download(
        repo_id,
        allow_patterns=["config.json", "tokenizer.json", "vocab.txt", "model.safetensors", "pytorch_model.bin"],
    ))


def _load_raw_weights(snap: pathlib.Path) -> dict[str, mx.array]:
    st = snap / "model.safetensors"
    if st.exists():
        return mx.load(str(st))
    cached = snap / "model.converted.safetensors"
    if cached.exists():
        return mx.load(str(cached))
    pt = snap / "pytorch_model.bin"
    if not pt.exists():
        raise FileNotFoundError(f"neither model.safetensors nor pytorch_model.bin in {snap}")
    import torch
    state = torch.load(str(pt), map_location="cpu", weights_only=True)
    arrs = {k: mx.array(v.detach().cpu().numpy()) for k, v in state.items()}
    mx.save_safetensors(str(cached), arrs)
    return arrs


def load_from_dir(snap: pathlib.Path, dtype=mx.float32, init_weights: pathlib.Path | None = None) -> tuple[BertNLI, dict, pathlib.Path]:
    cfg = json.loads((snap / "config.json").read_text())
    w = _load_raw_weights(snap)

    # Support both BertForSequenceClassification ("bert.*") and base BertModel (unprefixed)
    def _strip_bert(k: str) -> str:
        return k[5:] if k.startswith("bert.") else k

    names = {
        "embeddings.word_embeddings.weight": "word.weight",
        "embeddings.position_embeddings.weight": "position.weight",
        "embeddings.token_type_embeddings.weight": "token_type.weight",
        "embeddings.LayerNorm.weight": "emb_norm.weight",
        "embeddings.LayerNorm.bias": "emb_norm.bias",
        "pooler.dense.weight": "pooler.weight",
        "pooler.dense.bias": "pooler.bias",
        "classifier.weight": "classifier.weight",
        "classifier.bias": "classifier.bias",
    }
    parts = {
        "attention.self.query": "query",
        "attention.self.key": "key",
        "attention.self.value": "value",
        "attention.output.dense": "attn_out",
        "attention.output.LayerNorm": "attn_norm",
        "intermediate.dense": "ff_in",
        "output.dense": "ff_out",
        "output.LayerNorm": "ff_norm",
    }
    for i in range(int(cfg["num_hidden_layers"])):
        for src, dst in parts.items():
            for p in ("weight", "bias"):
                names[f"encoder.layer.{i}.{src}.{p}"] = f"layers.{i}.{dst}.{p}"

    model = BertNLI(cfg)
    loaded = []
    loaded_dsts = set()
    for k, v in w.items():
        nk = _strip_bert(k)
        if nk in names:
            dst = names[nk]
            loaded.append((dst, v.astype(dtype)))
            loaded_dsts.add(dst)

    # Every encoder & pooler weight must load; only classifier.* may be absent on a base BERT checkpoint
    required = {dst for dst in names.values() if not dst.startswith("classifier.")}
    missing = required - loaded_dsts
    if missing:
        raise ValueError(f"Missing required BERT weights from {snap}: {sorted(missing)[:5]}")

    model.load_weights(loaded, strict=False)
    if "classifier.weight" not in loaded_dsts:
        model.classifier.set_dtype(dtype)

    if init_weights is not None:
        iw = mx.load(str(init_weights))
        model.load_weights([(k, v.astype(dtype)) for k, v in iw.items()], strict=True)

    mx.eval(model.parameters())
    return model, cfg, snap


def load(repo_id: str, dtype=mx.float32, init_weights: pathlib.Path | None = None) -> tuple[BertNLI, dict, pathlib.Path]:
    return load_from_dir(snapshot_dir(repo_id), dtype=dtype, init_weights=init_weights)


def tokenizer(snap: pathlib.Path):
    from tokenizers import Tokenizer
    tok_json = snap / "tokenizer.json"
    if tok_json.exists():
        return Tokenizer.from_file(str(tok_json))
    vocab = snap / "vocab.txt"
    if vocab.exists():
        from tokenizers.implementations import BertWordPieceTokenizer
        return BertWordPieceTokenizer(str(vocab), lowercase=True)
    raise FileNotFoundError(f"Neither tokenizer.json nor vocab.txt found in {snap}")


def quantize(model: BertNLI, bits: int) -> None:
    if bits == 48:
        nn.quantize(model, class_predicate=lambda path, m: (
            {"group_size": 64, "bits": 4} if isinstance(m, nn.Embedding) and path == "word"
            else {"group_size": 64, "bits": 8} if hasattr(m, "to_quantized") else False))
    elif bits:
        nn.quantize(model, group_size=64, bits=bits)


def bench(repo_id: str) -> None:
    for label, dtype, bits in (("fp16", mx.float16, 0), ("int8", mx.float16, 8), ("emb4+layers8", mx.float16, 48)):
        model, _, _ = load(repo_id, dtype=dtype)
        quantize(model, bits)
        mx.eval(model.parameters())
        size = sum(v.nbytes for _, v in nn.utils.tree_flatten(model.parameters())) / 2**20
        row = []
        for shape in ((1, 256), (5, 256), (12, 256), (16, 256), (16, 320)):
            ids = mx.random.randint(4, 29000, shape).astype(mx.int32)
            tt = mx.zeros(shape, dtype=mx.int32)
            m = mx.ones(shape, dtype=mx.int32)
            for _ in range(5):
                mx.eval(model(ids, tt, m))
            times = []
            for _ in range(30):
                t0 = time.perf_counter()
                mx.eval(model(ids, tt, m))
                times.append((time.perf_counter() - t0) * 1000)
            times.sort()
            row.append(f"{shape[0]}x{shape[1]}: p50 {times[15]:.2f} p95 {times[28]:.2f} ms")
        print(f"{repo_id} {label} ({size:.2f} MiB): " + " | ".join(row))
