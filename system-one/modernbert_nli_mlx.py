"""ModernBERT / EttinX NLI cross-encoder in MLX (e.g. dleemiller/EttinX-nli-xs, 32.0M params, MIT).

Exact ModernBERT implementation:
- Pre-norm bias-free LayerNorm (layer 0 skips attn_norm, reading embeddings.norm directly)
- Fused Wqkv + RoPE (traditional=False, theta=160000)
- Alternating global attention (layer % global_attn_every_n_layers == 0) and local sliding-window attention (|i-j| <= local_attention // 2)
- GeGLU MLP: Wo(gelu(gate) * val) where [gate, val] = split(Wi(x), 2)
- Mean pooling over non-pad tokens -> head.norm(gelu(head.dense(pooled))) -> classifier (3 logits: 0=contradiction, 1=entailment, 2=neutral)
"""
from __future__ import annotations

import json
import math
import pathlib
import time

import mlx.core as mx
import mlx.nn as nn


class ModernBertLayer(nn.Module):
    def __init__(self, d: int, heads: int, ff: int, eps: float, rope_theta: float,
                 is_global: bool, local_window: int, has_attn_norm: bool):
        super().__init__()
        self.d = d
        self.heads = heads
        self.head_dim = d // heads
        self.is_global = is_global
        self.local_window = local_window
        self.has_attn_norm = has_attn_norm
        if has_attn_norm:
            self.attn_norm = nn.LayerNorm(d, eps=eps, bias=False)
        self.Wqkv = nn.Linear(d, 3 * d, bias=False)
        self.Wo = nn.Linear(d, d, bias=False)
        self.mlp_norm = nn.LayerNorm(d, eps=eps, bias=False)
        self.Wi = nn.Linear(d, 2 * ff, bias=False)
        self.mlp_Wo = nn.Linear(ff, d, bias=False)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=rope_theta)

    def __call__(self, x: mx.array, global_mask: mx.array, local_mask: mx.array) -> mx.array:
        b, t, d = x.shape
        h = self.attn_norm(x) if self.has_attn_norm else x
        qkv = self.Wqkv(h).reshape(b, t, 3, self.heads, self.head_dim)
        q = self.rope(qkv[:, :, 0].transpose(0, 2, 1, 3))
        k = self.rope(qkv[:, :, 1].transpose(0, 2, 1, 3))
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        mask = global_mask if self.is_global else local_mask
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(self.head_dim), mask=mask)
        x = x + self.Wo(a.transpose(0, 2, 1, 3).reshape(b, t, d))
        m = self.Wi(self.mlp_norm(x))
        gate, val = mx.split(m, 2, axis=-1)
        return x + self.mlp_Wo(nn.gelu(gate) * val)


class ModernBertNLI(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        d = int(cfg["hidden_size"])
        n_layers = int(cfg["num_hidden_layers"])
        heads = int(cfg["num_attention_heads"])
        ff = int(cfg["intermediate_size"])
        vocab = int(cfg["vocab_size"])
        eps = float(cfg.get("norm_eps", cfg.get("layer_norm_eps", 1e-5)))
        g_every = int(cfg.get("global_attn_every_n_layers", 3))
        local_win = int(cfg.get("local_attention", 128))
        g_theta = float(cfg.get("global_rope_theta", 160000.0))
        l_theta = float(cfg.get("local_rope_theta", g_theta))
        n_labels = len(cfg.get("id2label", {"0": "contradiction", "1": "entailment", "2": "neutral"}))

        self.d = d
        self.num_layers = n_layers
        self.local_window = local_win
        self.pooling = cfg.get("classifier_pooling", "mean")
        self.word = nn.Embedding(vocab, d)
        self.emb_norm = nn.LayerNorm(d, eps=eps, bias=False)
        self.layers = [
            ModernBertLayer(
                d, heads, ff, eps,
                rope_theta=g_theta if (i % g_every == 0) else l_theta,
                is_global=(i % g_every == 0),
                local_window=local_win,
                has_attn_norm=(i > 0),
            )
            for i in range(n_layers)
        ]
        self.final_norm = nn.LayerNorm(d, eps=eps, bias=False)
        self.head_dense = nn.Linear(d, d, bias=False)
        self.head_norm = nn.LayerNorm(d, eps=eps, bias=False)
        self.classifier = nn.Linear(d, n_labels, bias=True)

    def encode(self, ids: mx.array, attention_mask: mx.array) -> mx.array:
        b, t = ids.shape
        x = self.emb_norm(self.word(ids))
        neg = mx.array(-1e4, dtype=x.dtype)
        zero = mx.array(0.0, dtype=x.dtype)
        pad_ok = attention_mask[:, None, None, :] > 0  # [B, 1, 1, T]
        global_mask = mx.where(pad_ok, zero, neg)
        pos = mx.arange(t, dtype=mx.int32)
        in_win = mx.abs(pos[:, None] - pos[None, :]) <= (self.local_window // 2)  # [T, T]
        local_mask = mx.where(pad_ok & in_win[None, None, :, :], zero, neg)
        for layer in self.layers:
            x = layer(x, global_mask, local_mask)
        return self.final_norm(x)

    def pooled(self, ids: mx.array, token_type_ids: mx.array, attention_mask: mx.array) -> mx.array:
        h = self.encode(ids, attention_mask)
        if self.pooling == "cls":
            p = h[:, 0, :]
        else:
            m = attention_mask[:, :, None].astype(h.dtype)
            p = (h * m).sum(axis=1) / mx.maximum(m.sum(axis=1), mx.array(1.0, dtype=h.dtype))
        return self.head_norm(nn.gelu(self.head_dense(p)))

    def __call__(self, ids: mx.array, token_type_ids: mx.array, attention_mask: mx.array) -> mx.array:
        return self.classifier(self.pooled(ids, token_type_ids, attention_mask))


def snapshot_dir(repo_id: str) -> pathlib.Path:
    from huggingface_hub import snapshot_download
    return pathlib.Path(snapshot_download(
        repo_id, allow_patterns=["config.json", "tokenizer.json", "model.safetensors"],
    ))


def load(repo_id: str = "dleemiller/EttinX-nli-xs", dtype=mx.float32) -> tuple[ModernBertNLI, dict, pathlib.Path]:
    snap = snapshot_dir(repo_id)
    cfg = json.loads((snap / "config.json").read_text())
    w = mx.load(str(snap / "model.safetensors"))

    names = {
        "model.embeddings.tok_embeddings.weight": "word.weight",
        "model.embeddings.norm.weight": "emb_norm.weight",
        "model.final_norm.weight": "final_norm.weight",
        "head.dense.weight": "head_dense.weight",
        "head.norm.weight": "head_norm.weight",
        "classifier.weight": "classifier.weight",
        "classifier.bias": "classifier.bias",
    }
    for i in range(int(cfg["num_hidden_layers"])):
        if i > 0:
            names[f"model.layers.{i}.attn_norm.weight"] = f"layers.{i}.attn_norm.weight"
        names[f"model.layers.{i}.attn.Wqkv.weight"] = f"layers.{i}.Wqkv.weight"
        names[f"model.layers.{i}.attn.Wo.weight"] = f"layers.{i}.Wo.weight"
        names[f"model.layers.{i}.mlp_norm.weight"] = f"layers.{i}.mlp_norm.weight"
        names[f"model.layers.{i}.mlp.Wi.weight"] = f"layers.{i}.Wi.weight"
        names[f"model.layers.{i}.mlp.Wo.weight"] = f"layers.{i}.mlp_Wo.weight"

    model = ModernBertNLI(cfg)
    model.load_weights([(names[k], v.astype(dtype)) for k, v in w.items() if k in names], strict=True)
    mx.eval(model.parameters())
    return model, cfg, snap


def tokenizer(snap: pathlib.Path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(snap / "tokenizer.json"))


def quantize(model: ModernBertNLI, bits: int) -> None:
    if bits == 48:
        nn.quantize(model, class_predicate=lambda path, m: (
            {"group_size": 64, "bits": 4} if isinstance(m, nn.Embedding) and path == "word"
            else {"group_size": 64, "bits": 8} if hasattr(m, "to_quantized") else False))
    elif bits:
        nn.quantize(model, group_size=64, bits=bits)


def sanity_and_bench(repo_id: str = "dleemiller/EttinX-nli-xs") -> None:
    model, cfg, snap = load(repo_id, dtype=mx.float32)
    tok = tokenizer(snap)
    cls_id, sep_id, pad_id = cfg["cls_token_id"], cfg["sep_token_id"], cfg["pad_token_id"]
    pairs = [
        ("Annie smiled warmly and lowered her sword, inviting the player inside.", "The character trusts the player more now."),
        ("Annie snarled, drew her blade, and ordered the player to leave immediately.", "The character trusts the player more now."),
        ("Annie checked the weather on the eastern wall without speaking.", "The character trusts the player more now."),
    ]
    seqs = []
    for p, h in pairs:
        ep = [x for x in tok.encode(p).ids if x not in (cls_id, sep_id)]
        eh = [x for x in tok.encode(h).ids if x not in (cls_id, sep_id)]
        seqs.append([cls_id] + ep + [sep_id] + eh + [sep_id])
    T = max(len(s) for s in seqs)
    ids = mx.array([s + [pad_id] * (T - len(s)) for s in seqs], dtype=mx.int32)
    m = mx.array([[1] * len(s) + [0] * (T - len(s)) for s in seqs], dtype=mx.int32)
    logits = model(ids, mx.zeros_like(ids), m)
    probs = mx.softmax(logits, axis=-1)
    mx.eval(probs)
    print("Zero-shot NLI sanity [contra, entail, neutral]:")
    for (p, h), pr in zip(pairs, probs.tolist()):
        print(f"  {[round(x, 3) for x in pr]} | {p[:55]}")
    for label, dtype, bits in (("fp16", mx.float16, 0), ("emb4+layers8", mx.float16, 48)):
        qm, _, _ = load(repo_id, dtype=dtype)
        quantize(qm, bits)
        mx.eval(qm.parameters())
        size = sum(v.nbytes for _, v in nn.utils.tree_flatten(qm.parameters())) / 2**20
        row = []
        for shape in ((1, 256), (5, 256), (12, 256), (16, 256)):
            xids = mx.random.randint(10, 49000, shape).astype(mx.int32)
            xm = mx.ones(shape, dtype=mx.int32)
            for _ in range(5):
                mx.eval(qm(xids, xm, xm))
            times = []
            for _ in range(30):
                t0 = time.perf_counter()
                mx.eval(qm(xids, xm, xm))
                times.append((time.perf_counter() - t0) * 1000)
            times.sort()
            row.append(f"{shape[0]}x{shape[1]}: p50 {times[15]:.2f} p95 {times[28]:.2f} ms")
        print(f"{repo_id} {label} ({size:.2f} MiB): " + " | ".join(row))


if __name__ == "__main__":
    sanity_and_bench()
