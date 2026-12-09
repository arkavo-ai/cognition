"""Portable Python MLX inference runtime for cognition/system-one-pack/v2 (PairwiseNLISystemOne).

  # Verify 100% parity on all 1,385 stage2-heldout questions:
  uv run --offline --with mlx --with tokenizers --with numpy python system-one/runtime_nli_mlx.py \\
      --pack experiments/system-one-2026-12-09/packs/nli-v2 \\
      --check datasets/e2b-s1/stage2-heldout.requests.jsonl \\
      --ref experiments/system-one-2026-12-09/runs/.../heldout-predictions-int48.jsonl

  # Benchmark whole-decision latency on M4 Max:
  uv run --offline --with mlx --with tokenizers --with numpy python system-one/runtime_nli_mlx.py \\
      --pack experiments/system-one-2026-12-09/packs/nli-v2 \\
      --bench datasets/e2b-s1/character.requests.jsonl --limit 150
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "evaluation" / "decision_eval"))
import bert_nli_mlx as B  # noqa: E402
import data as D  # noqa: E402
import modernbert_nli_mlx as MB  # noqa: E402
import train_nli as TN  # noqa: E402
from render import options_of  # noqa: E402


class NLIRuntime:
    def __init__(self, pack_dir: pathlib.Path):
        self.pack_dir = pack_dir
        self.manifest = json.loads((pack_dir / "manifest.json").read_text())
        schema = self.manifest.get("schema")
        if schema not in ("cognition/system-one-pack/v2", "cognition/system-one-pack/v3"):
            raise ValueError(f"unsupported pack schema: {schema}")
        cfg = self.manifest["config"]
        btype = self.manifest["backbone_type"]
        qbits = int(self.manifest.get("quant_bits", 0))
        self.max_tokens = int(self.manifest.get("max_tokens", 384))
        self.add_cues = bool(self.manifest.get("add_cues", True))
        self.noul_paired = bool(self.manifest.get("noul_paired", False))

        if btype == "modernbert":
            nli = MB.ModernBertNLI(cfg)
            if qbits:
                nli.set_dtype(mx.float16)
                MB.quantize(nli, qbits)
        elif btype == "bert":
            nli = B.BertNLI(cfg)
            if qbits:
                nli.set_dtype(mx.float16)
                B.quantize(nli, qbits)
        else:
            raise ValueError(f"unsupported backbone_type: {btype}")

        self.model = TN.PairwiseNLISystemOne(nli, dropout=0.0)
        self.model.load_weights(str(pack_dir / "model.safetensors"), strict=True)
        self.model.eval()
        mx.eval(self.model.parameters())

        self.tok = Tokenizer.from_file(str(pack_dir / "tokenizer.json"))
        self.cls_id = self.tok.token_to_id("[CLS]")
        self.sep_id = self.tok.token_to_id("[SEP]")
        self.pad_id = self.tok.token_to_id("[PAD]")
        if self.cls_id is None:
            self.cls_id = self.tok.token_to_id("<s>")
            self.sep_id = self.tok.token_to_id("</s>")
            self.pad_id = self.tok.token_to_id("<pad>")

    def decide(self, req: dict) -> list[dict]:
        """Run one whole DecisionRequest (all its questions in a single batched forward pass)."""
        rows = []
        for q in req["questions"]:
            prem_full = TN.build_premise_ids(self.tok, req, self.cls_id, self.sep_id, add_cues=self.add_cues, q=q)
            opts = options_of(q)
            qtext = q.get("text") or q["key"].replace("_", " ")
            prim = D.PRIMITIVES[q["primitive"]]
            pairs = []
            if prim == 0 and not self.noul_paired:
                hyp = TN._strip_special(self.tok.encode(qtext).ids, self.cls_id, self.sep_id)[:96]
                prem = prem_full[: max(1, self.max_tokens - len(hyp) - 3)]
                ids = [self.cls_id] + prem + [self.sep_id] + hyp + [self.sep_id]
                tt = [0] * (len(prem) + 2) + [1] * (len(hyp) + 1)
                pairs.append((ids, tt))
            else:
                for _, otext in opts:
                    hyp = TN.encode_option_hypothesis(self.tok, qtext, otext, self.cls_id, self.sep_id, max_hyp=96)
                    prem = prem_full[: max(1, self.max_tokens - len(hyp) - 3)]
                    ids = [self.cls_id] + prem + [self.sep_id] + hyp + [self.sep_id]
                    tt = [0] * (len(prem) + 2) + [1] * (len(hyp) + 1)
                    pairs.append((ids, tt))
            rows.append({
                "request_id": req["request_id"], "key": q["key"], "primitive": prim,
                "option_ids": [o for o, _ in opts], "pairs": pairs,
                "target": np.zeros(TN.MAX_OPTIONS, np.float32), "split": 0.0, "pad_id": self.pad_id,
            })

        b = TN.collate_questions(rows, pad_multiple=1)
        logits, h_ctx = TN.forward_questions(self.model, b)
        masked = mx.where(b["omask"] > 0, logits, -1e9)
        probs = mx.softmax(masked, axis=-1)
        esc_p = mx.sigmoid(self.model.escalate_logit(logits, b["omask"], h_ctx))
        mx.eval(probs, esc_p)
        p_np, e_np = np.array(probs), np.array(esc_p)

        out = []
        for j, r in enumerate(rows):
            opts = r["option_ids"]
            pv = p_np[j, : len(opts)]
            raw = pv * 10000
            bp = np.floor(raw).astype(int)
            for idx in np.argsort(-(raw - bp))[: 10000 - bp.sum()]:
                bp[idx] += 1
            out.append({
                "request_id": r["request_id"], "key": r["key"],
                "options": opts, "probs": pv.tolist(),
                "distribution_bp": dict(zip(opts, map(int, bp))),
                "escalate_p": float(e_np[j]),
            })
        return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", type=pathlib.Path, required=True)
    ap.add_argument("--check", type=pathlib.Path, help="requests JSONL to verify parity against --ref")
    ap.add_argument("--ref", type=pathlib.Path, help="reference predictions JSONL from train_nli.py")
    ap.add_argument("--bench", type=pathlib.Path, help="requests JSONL to time whole-decision latency")
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--loop", type=pathlib.Path, help="run --bench requests continuously until this stop-file exists")
    ap.add_argument("--json", type=pathlib.Path, help="write benchmark latency stats as JSON")
    args = ap.parse_args()

    rt = NLIRuntime(args.pack)
    if args.check and args.ref:
        ref_map = {}
        for ln in args.ref.read_text().splitlines()[1:]:
            if ln.strip():
                o = json.loads(ln)
                ref_map[(o["request_id"], o["key"])] = o["distribution_bp"]
        diffs, agree, total = [], 0, 0
        for ln in args.check.read_text().splitlines():
            if not ln.strip():
                continue
            req = json.loads(ln)
            for res in rt.decide(req):
                ref = ref_map.get((res["request_id"], res["key"]))
                if ref is None:
                    continue
                opts = res["options"]
                p = np.array([res["distribution_bp"][o] / 10000.0 for o in opts])
                r = np.array([ref[o] / 10000.0 for o in opts])
                diffs.append(float(np.abs(p - r).max()))
                agree += int(p.argmax() == r.argmax())
                total += 1
        diffs.sort()
        print(f"PARITY {total} questions: top-1 agree {agree}/{total} | max |p-p_ref| {max(diffs):.5f} | median {diffs[len(diffs)//2]:.5f}")

    if args.bench:
        reqs = [json.loads(ln) for ln in args.bench.read_text().splitlines() if ln.strip()][: args.limit]
        # Warmup 10 decisions
        for r in reqs[:10]:
            rt.decide(r)
        times, q_counts = [], []
        if args.loop:
            print("ready", flush=True)
            idx = 0
            while not args.loop.exists():
                r = reqs[idx % len(reqs)]
                t0 = time.perf_counter()
                res = rt.decide(r)
                times.append((time.perf_counter() - t0) * 1000)
                q_counts.append(len(res))
                idx += 1
        else:
            for r in reqs:
                t0 = time.perf_counter()
                res = rt.decide(r)
                times.append((time.perf_counter() - t0) * 1000)
                q_counts.append(len(res))
        times.sort()
        n = len(times)
        stats = {
            "n": n,
            "avg_q_per_dec": round(float(np.mean(q_counts)), 2),
            "model_size_mib": rt.manifest["model_size_mib"],
            "p50_ms": round(times[n // 2], 2),
            "p95_ms": round(times[int(0.95 * n)], 2),
            "p99_ms": round(times[min(n - 1, int(0.99 * n))], 2),
            "max_ms": round(times[-1], 2),
        }
        if args.json:
            args.json.write_text(json.dumps(stats, indent=2) + "\n")
        print(f"BENCH {n} decisions (avg {stats['avg_q_per_dec']:.2f} q/dec, pack {stats['model_size_mib']} MiB): "
              f"p50 {stats['p50_ms']:.2f} ms | p95 {stats['p95_ms']:.2f} ms | max {stats['max_ms']:.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
