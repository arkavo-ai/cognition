"""granite-embedding-30m-english (RoBERTa, 6 layers, 384 wide) in MLX, for on-device System One.

  uv run --with mlx --with tokenizers --with numpy python system-one/encoder_mlx.py --check --bench

--check compares token states and the CLS vector with the PyTorch cache built by encode_cache.py.
--bench times one forward pass at decision-time lengths, in float16 and with 8- and 4-bit weights.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import pathlib
import sys
import time

import mlx.core as mx
import mlx.nn as nn

REVISION = "9b5b096411652ec1189c68fcfb90d0a82c5b45af"
SNAPSHOT = pathlib.Path.home() / ".cache/huggingface/hub/models--ibm-granite--granite-embedding-30m-english/snapshots" / REVISION
PAD = 1


class Layer(nn.Module):
    def __init__(self, d: int = 384, heads: int = 12, ff: int = 1536, eps: float = 1e-12):
        super().__init__()
        self.query, self.key, self.value, self.attn_out = (nn.Linear(d, d) for _ in range(4))
        self.attn_norm = nn.LayerNorm(d, eps=eps)
        self.ff_in, self.ff_out = nn.Linear(d, ff), nn.Linear(ff, d)
        self.ff_norm = nn.LayerNorm(d, eps=eps)
        self.heads = heads

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        b, t, d = x.shape
        split = lambda y: y.reshape(b, t, self.heads, d // self.heads).transpose(0, 2, 1, 3)
        q, k, v = split(self.query(x)), split(self.key(x)), split(self.value(x))
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / math.sqrt(d // self.heads), mask=mask)
        x = self.attn_norm(x + self.attn_out(a.transpose(0, 2, 1, 3).reshape(b, t, d)))
        return self.ff_norm(x + self.ff_out(nn.gelu(self.ff_in(x))))


class Encoder(nn.Module):
    def __init__(self, vocab: int = 50265, d: int = 384, layers: int = 6, positions: int = 514):
        super().__init__()
        self.word = nn.Embedding(vocab, d)
        self.position = nn.Embedding(positions, d)
        self.token_type = nn.Embedding(2, d)
        self.emb_norm = nn.LayerNorm(d, eps=1e-12)
        self.layers = [Layer(d) for _ in range(layers)]

    def __call__(self, ids: mx.array, attention_mask: mx.array) -> mx.array:
        """ids, attention_mask: [B, T] (int32, 1 for real tokens). Returns last hidden states [B, T, D]."""
        positions = mx.cumsum(attention_mask, axis=1) * attention_mask + PAD  # RoBERTa: padding_idx + 1 onward
        x = self.word(ids) + self.position(positions) + self.token_type(mx.zeros_like(ids))
        x = self.emb_norm(x)
        mask = mx.where(attention_mask[:, None, None, :] > 0, 0.0, -1e9).astype(x.dtype)
        for layer in self.layers:
            x = layer(x, mask)
        return x


def load(dtype=mx.float16) -> Encoder:
    w = mx.load(glob.glob(str(SNAPSHOT / "*.safetensors"))[0])
    names = {"embeddings.word_embeddings.weight": "word.weight",
             "embeddings.position_embeddings.weight": "position.weight",
             "embeddings.token_type_embeddings.weight": "token_type.weight",
             "embeddings.LayerNorm.weight": "emb_norm.weight", "embeddings.LayerNorm.bias": "emb_norm.bias"}
    parts = {"attention.self.query": "query", "attention.self.key": "key", "attention.self.value": "value",
             "attention.output.dense": "attn_out", "attention.output.LayerNorm": "attn_norm",
             "intermediate.dense": "ff_in", "output.dense": "ff_out", "output.LayerNorm": "ff_norm"}
    for i in range(6):
        for src, dst in parts.items():
            for p in ("weight", "bias"):
                names[f"encoder.layer.{i}.{src}.{p}"] = f"layers.{i}.{dst}.{p}"
    model = Encoder()
    model.load_weights([(names[k], v.astype(dtype)) for k, v in w.items() if k in names], strict=True)
    mx.eval(model.parameters())
    return model


def quantize(model: Encoder, bits: int) -> None:
    """bits 4 or 8 quantise everything; 48 means a 4-bit embedding table with 8-bit layers (the table is 19.3M of the
    30.3M weights, so it dominates the size, while the layers carry most of the accuracy)."""
    if bits == 48:
        nn.quantize(model, class_predicate=lambda path, m: (
            {"group_size": 64, "bits": 4} if isinstance(m, nn.Embedding) and path == "word"
            else {"group_size": 64, "bits": 8} if hasattr(m, "to_quantized") else False))
    elif bits:
        nn.quantize(model, group_size=64, bits=bits)


def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(SNAPSHOT / "tokenizer.json"))


def encode(model: Encoder, tok, texts: list[str]) -> tuple[mx.array, mx.array]:
    enc = tok.encode_batch(texts)
    t = max(len(e.ids) for e in enc)
    ids = mx.array([e.ids + [PAD] * (t - len(e.ids)) for e in enc], dtype=mx.int32)
    m = mx.array([[1] * len(e.ids) + [0] * (t - len(e.ids)) for e in enc], dtype=mx.int32)
    return model(ids, m), m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--write-cache", type=pathlib.Path, help="re-encode every text in an encode_cache.py cache here")
    ap.add_argument("--from-cache", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1] / "datasets/e2b-s1/cache/granite-30m")
    ap.add_argument("--bits", type=int, choices=[0, 4, 8, 48], default=0, help="quantise weights (0 = float16; 48 = mixed)")
    args = ap.parse_args()
    tok = tokenizer()
    if args.check:
        import numpy as np
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        import data as D
        cache = D.Cache(pathlib.Path(__file__).resolve().parents[1] / "datasets/e2b-s1/cache/granite-30m")
        model = load(mx.float32)
        r = json.loads((pathlib.Path(__file__).resolve().parents[1] / "datasets/e2b-s1/stage2-heldout.requests.jsonl").read_text().splitlines()[3])
        texts = [s["text"] for s in r["observation"]["slots"]]
        h, m = encode(model, tok, texts)
        for i, t in enumerate(texts):
            n = int(m[i].sum())
            ours, ref = np.array(h[i, :n]), cache.toks(t)
            if ours.shape != ref.shape:
                print(f"slot {i}: token count {ours.shape[0]} vs cache {ref.shape[0]}")
                continue
            cos = (ours * ref).sum(1) / (np.linalg.norm(ours, axis=1) * np.linalg.norm(ref, axis=1))
            print(f"slot {i}: {n} tokens, token cosine min {cos.min():.4f} mean {cos.mean():.4f}")
    if args.write_cache:
        # Same format as encode_cache.py, so data.Cache and the training scripts read it unchanged.
        import numpy as np
        meta = json.loads((args.from_cache / "index.json").read_text())
        texts = {}
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "evaluation/decision_eval"))
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        from encode_cache import texts_of, sha
        for req in meta["requests"]:
            for line in pathlib.Path(req).read_text().splitlines():
                for t in texts_of(json.loads(line)):
                    texts.setdefault(sha(t), t)
        model = load(mx.float16)
        quantize(model, args.bits)
        keys = sorted(texts, key=lambda k: len(texts[k]))
        tokens, pooled, index, offset = [], [], {}, 0
        for i in range(0, len(keys), 32):
            batch = keys[i: i + 32]
            h, m = encode(model, tok, [texts[k] for k in batch])
            h = np.array(h.astype(mx.float32))
            for j, k in enumerate(batch):
                n = int(m[j].sum())
                tokens.append(h[j, :n].astype(np.float16))
                cls = h[j, 0] / np.linalg.norm(h[j, 0])
                pooled.append(cls.astype(np.float16))
                index[k] = [len(pooled) - 1, offset, n]
                offset += n
        args.write_cache.mkdir(parents=True, exist_ok=True)
        np.save(args.write_cache / "tokens.npy", np.concatenate(tokens))
        np.save(args.write_cache / "pooled.npy", np.stack(pooled))
        (args.write_cache / "index.json").write_text(json.dumps(dict(meta, runtime="mlx", bits=args.bits or 16, index=index,
                                                                     texts=len(index), tokens=offset)))
        print(f"wrote {len(index)} texts to {args.write_cache} ({args.bits or 16}-bit weights)")
    if args.bench:
        for label, dtype, bits in (("fp16", mx.float16, 0), ("int8", mx.float16, 8), ("int4", mx.float16, 4),
                                   ("emb4+layers8", mx.float16, 48)):
            model = load(dtype)
            quantize(model, bits)
            mx.eval(model.parameters())
            size = sum(v.nbytes for _, v in nn.utils.tree_flatten(model.parameters())) / 2**20
            row = []
            for shape in ((1, 64), (1, 128), (1, 256), (1, 400), (3, 400), (3, 128)):
                ids = mx.random.randint(4, 50000, shape).astype(mx.int32)
                m = mx.ones(shape, dtype=mx.int32)
                for _ in range(5):
                    mx.eval(model(ids, m))
                times = []
                for _ in range(30):
                    t0 = time.perf_counter()
                    mx.eval(model(ids, m))
                    times.append((time.perf_counter() - t0) * 1000)
                times.sort()
                row.append(f"{shape[0]}x{shape[1]}: p50 {times[15]:.2f} p95 {times[28]:.2f} ms")
            print(f"{label} ({size:.1f} MiB): " + " | ".join(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
