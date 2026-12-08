"""Cache the frozen text encoder's outputs for every slot, question and option text.

  uv run --with 'transformers>=4.46' --with torch --with numpy python system-one/encode_cache.py \\
      --requests datasets/e2b-s1/*.requests.jsonl --out datasets/e2b-s1/cache/granite-30m

The encoder is frozen (plan §4.1), so its outputs are computed once. Each unique text is stored once, keyed by the
sha256 of its UTF-8 bytes:

  tokens.npy   float16 [total_tokens, 384]  last hidden state of every token, texts end to end
  pooled.npy   float16 [texts, 384]         the model's own sentence vector: CLS token, then L2-normalised
  index.json   {sha256: [row, token_offset, token_count]} plus the encoder's id, revision and settings

Texts over 512 tokens raise an error rather than being truncated silently.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

ENCODER = "ibm-granite/granite-embedding-30m-english"
REVISION = "9b5b096411652ec1189c68fcfb90d0a82c5b45af"
MAX_TOKENS = 512

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "evaluation" / "decision_eval"))
from render import options_of  # noqa: E402


def texts_of(request: dict) -> list[str]:
    out = [s["text"] for s in request["observation"]["slots"]]
    for q in request["questions"]:
        out.append(q["text"])
        if q["primitive"] != "noul":
            out += [text for _, text in options_of(q)]
    return out


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=pathlib.Path, nargs="+", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    unique: dict[str, str] = {}
    for path in args.requests:
        for line in path.read_text().splitlines():
            if line.strip():
                for t in texts_of(json.loads(line)):
                    unique.setdefault(sha(t), t)
    keys = sorted(unique, key=lambda k: len(unique[k]))  # similar lengths batch together

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(ENCODER, revision=REVISION)
    model = AutoModel.from_pretrained(ENCODER, revision=REVISION, torch_dtype=torch.float32).to(device).eval()

    tokens, pooled, index, offset = [], [], {}, 0
    with torch.no_grad():
        for i in range(0, len(keys), args.batch):
            batch = keys[i: i + args.batch]
            enc = tok([unique[k] for k in batch], padding=True, truncation=False, return_tensors="pt")
            if enc["input_ids"].shape[1] > MAX_TOKENS:
                raise SystemExit(f"a text exceeds {MAX_TOKENS} tokens; split it before encoding")
            hidden = model(**{k: v.to(device) for k, v in enc.items()}).last_hidden_state.float().cpu()
            cls = torch.nn.functional.normalize(hidden[:, 0], dim=-1)
            for j, k in enumerate(batch):
                n = int(enc["attention_mask"][j].sum())
                tokens.append(hidden[j, :n].numpy().astype(np.float16))
                pooled.append(cls[j].numpy().astype(np.float16))
                index[k] = [len(pooled) - 1, offset, n]
                offset += n
            if (i // args.batch) % 20 == 0:
                print(f"{i + len(batch)}/{len(keys)} texts", file=sys.stderr)

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "tokens.npy", np.concatenate(tokens))
    np.save(args.out / "pooled.npy", np.stack(pooled))
    (args.out / "index.json").write_text(json.dumps({
        "encoder": ENCODER, "revision": REVISION, "pooling": "cls", "normalised": True, "dtype": "float16",
        "requests": [str(p) for p in args.requests], "texts": len(index), "tokens": offset, "index": index}))
    print(f"wrote {len(index)} texts, {offset} tokens to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
