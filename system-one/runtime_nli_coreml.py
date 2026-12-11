"""Whole-decision Core ML runtime & benchmark for System One (`cognition/system-one-coreml/v2`).

Mirrors `system-one/runtime_nli_mlx.py` for whole-decision benchmarking and E2B contention testing,
executing `h256_base_int8.mlpackage` under the requested Core ML compute-unit preference
(default `CPU_AND_NE`, isolating System One off the Metal GPU while E2B generates).

Usage:
    uv run --python 3.12 --with coremltools --with numpy --with tokenizers \\
      python3 system-one/runtime_nli_coreml.py \\
      --pack experiments/week2-h256-2026-12-12/packs/h256-base-coreml \\
      --bench datasets/e2b-s1/character.requests.jsonl --limit 150 \\
      --compute-unit CPU_AND_NE --json /tmp/coreml_idle.json
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import pathlib
import platform
import subprocess
import sys
import time
from typing import Any

import coremltools as ct
import numpy as np
from tokenizers import Tokenizer

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "evaluation" / "decision_eval"))
import data as D  # noqa: E402
import train_nli as TN  # noqa: E402
from render import options_of  # noqa: E402


def _detect_host_device() -> str:
    try:
        model = subprocess.check_output(["sysctl", "-n", "hw.model"], text=True, stderr=subprocess.DEVNULL).strip()
        brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL).strip()
        if brand and model:
            return f"{brand} ({model})"
        return model or brand or platform.platform()
    except Exception:
        return platform.platform()


def _sha256_optional(path: pathlib.Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class CoreMLNLIRuntime:
    """Whole-decision Core ML System One engine (paired NLI + 2-layer escalation MLP)."""

    def __init__(
        self,
        pack_dir: pathlib.Path,
        compute_unit: str = "CPU_AND_NE",
        tile_batch: int = 12,
        pad_tiles: bool = False,
        pad_batch3_to_4: bool | None = None,
    ) -> None:
        self.pack_dir = pack_dir
        self.manifest = json.loads((pack_dir / "manifest.json").read_text())
        self.seq_len = int(self.manifest["seq_len"])
        self.max_batch = int(self.manifest.get("max_batch", 12))
        self.tile_batch = max(1, min(int(tile_batch), self.max_batch))
        self.pad_tiles = bool(pad_tiles)
        # Only enable 3->4 auto-padding by default on ANE batch-4 tiling; tile_batch=12 stays
        # an exact unpadded legacy §6 baseline unless pad_batch3_to_4=True is explicitly requested.
        self.pad_batch3_to_4 = (
            bool(pad_batch3_to_4)
            if pad_batch3_to_4 is not None
            else (compute_unit == "CPU_AND_NE" and self.tile_batch == 4)
        )
        self.noul_paired = bool(self.manifest.get("noul_paired", False))
        self.add_cues = bool(self.manifest.get("add_cues", True))
        self.compute_unit = compute_unit
        self.pkg_path = pack_dir / self.manifest["package"]

        tok_json = pack_dir / "tokenizer.json"
        if tok_json.exists():
            self.tok = Tokenizer.from_file(str(tok_json))
        else:
            from tokenizers.implementations import BertWordPieceTokenizer

            self.tok = BertWordPieceTokenizer(str(pack_dir / "vocab.txt"), lowercase=True)
        self.pad_id = self.tok.token_to_id("[PAD]")
        self.cls_id = self.tok.token_to_id("[CLS]")
        self.sep_id = self.tok.token_to_id("[SEP]")

        cu = getattr(ct.ComputeUnit, compute_unit)
        self.mlmodel = ct.models.MLModel(str(self.pkg_path), compute_units=cu)

        esc = json.loads((pack_dir / "esc_head.json").read_text())
        self.esc_w1 = np.array(esc["esc_fc1_weight"], dtype=np.float32)
        self.esc_b1 = np.array(esc["esc_fc1_bias"], dtype=np.float32)
        self.esc_w2 = np.array(esc["esc_fc2_weight"], dtype=np.float32)
        self.esc_b2 = np.array(esc["esc_fc2_bias"], dtype=np.float32)

    def _escalate_prob(self, probs: np.ndarray, cls_mean: np.ndarray) -> float:
        k = len(probs)
        h = float(-np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0))) / max(math.log(k), 1e-6))
        sp = np.sort(probs)[::-1]
        max_p = float(sp[0])
        gap = float(sp[0] - sp[1]) if k > 1 else max_p
        feat = np.concatenate([np.array([h, max_p, gap], dtype=np.float32), cls_mean.astype(np.float32)])
        x = feat @ self.esc_w1.T + self.esc_b1
        # Fast exact GELU (vectorized erf)
        x = 0.5 * x * (1.0 + np.array([math.erf(float(v) / math.sqrt(2.0)) for v in x], dtype=np.float32))
        logit = float((x @ self.esc_w2.T + self.esc_b2)[0])
        return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit)))))

    def decide(self, req: dict[str, Any]) -> list[dict[str, Any]]:
        """Run one whole DecisionRequest (all its questions in a single batched Core ML pass)."""
        q_meta: list[tuple[str, int, list[str], int, int]] = []
        all_pairs: list[tuple[list[int], list[int]]] = []

        for q in req.get("questions", []):
            prem_full = TN.build_premise_ids(self.tok, req, self.cls_id, self.sep_id, add_cues=self.add_cues, q=q)
            opts = options_of(q)
            qtext = q.get("text") or q["key"].replace("_", " ")
            prim = D.PRIMITIVES[q["primitive"]]
            start_idx = len(all_pairs)
            if prim == 0 and not self.noul_paired:
                hyp = TN._strip_special(self.tok.encode(qtext).ids, self.cls_id, self.sep_id)[:96]
                prem = prem_full[: max(1, self.seq_len - len(hyp) - 3)]
                ids = [self.cls_id] + prem + [self.sep_id] + hyp + [self.sep_id]
                tt = [0] * (len(prem) + 2) + [1] * (len(hyp) + 1)
                all_pairs.append((ids, tt))
            else:
                for _, otext in opts:
                    hyp = TN.encode_option_hypothesis(self.tok, qtext, otext, self.cls_id, self.sep_id, max_hyp=96)
                    prem = prem_full[: max(1, self.seq_len - len(hyp) - 3)]
                    ids = [self.cls_id] + prem + [self.sep_id] + hyp + [self.sep_id]
                    tt = [0] * (len(prem) + 2) + [1] * (len(hyp) + 1)
                    all_pairs.append((ids, tt))
            q_meta.append((q["key"], prim, [o for o, _ in opts], start_idx, len(all_pairs)))

        if not all_pairs:
            return []

        # Tile option pairs into chunks (default tile_batch=12 for §6 reproducibility;
        # tile_batch=4 on CPU_AND_NE auto-pads batch=3->4 to avoid the >=5 ANE cliff)
        margins_chunks: list[np.ndarray] = []
        cls_chunks: list[np.ndarray] = []
        step = self.tile_batch
        for s in range(0, len(all_pairs), step):
            sub = all_pairs[s : s + step]
            real_b = len(sub)
            if self.pad_tiles and real_b < step:
                b = step
            elif self.pad_batch3_to_4 and real_b == 3 and step >= 4:
                b = 4
            else:
                b = real_b
            arr_ids = np.full((b, self.seq_len), self.pad_id, dtype=np.int32)
            arr_tt = np.zeros((b, self.seq_len), dtype=np.int32)
            arr_mask = np.zeros((b, self.seq_len), dtype=np.float32)
            for i in range(b):
                ids, tt = sub[min(i, real_b - 1)]
                n = min(len(ids), self.seq_len)
                arr_ids[i, :n] = ids[:n]
                arr_tt[i, :n] = tt[:n]
                arr_mask[i, :n] = 1.0
            out = self.mlmodel.predict(
                {"input_ids": arr_ids, "token_type_ids": arr_tt, "attention_mask": arr_mask}
            )
            margins_chunks.append(out["scaled_margin"].reshape(-1)[:real_b])
            cls_chunks.append(out["pooled"][:real_b])

        all_margins = np.concatenate(margins_chunks, axis=0)
        all_cls = np.concatenate(cls_chunks, axis=0)

        results: list[dict[str, Any]] = []
        for key, prim, opt_ids, s_i, e_i in q_meta:
            m = all_margins[s_i:e_i]
            cls_mean = all_cls[s_i:e_i].mean(axis=0)
            if prim == 0 and not self.noul_paired:
                logits = np.array([m[0], 0.0], dtype=np.float64)
            else:
                logits = m.astype(np.float64)
            logits -= logits.max()
            p = np.exp(logits)
            p /= p.sum()
            esc_p = self._escalate_prob(p, cls_mean)
            results.append(
                {
                    "request_id": req["request_id"],
                    "key": key,
                    "options": opt_ids,
                    "choice": opt_ids[int(p.argmax())],
                    "escalate_p": round(esc_p, 4),
                }
            )
        return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", type=pathlib.Path, required=True)
    ap.add_argument("--bench", type=pathlib.Path, required=True)
    ap.add_argument("--compute-unit", choices=["ALL", "CPU_AND_NE", "CPU_AND_GPU"], default="CPU_AND_NE")
    ap.add_argument("--tile-batch", type=int, default=12, help="Batch chunk size (default 12 for §6 reproducibility; pass 4 for ANE batch-4 tiling)")
    ap.add_argument("--pad-tiles", action="store_true", help="Pad trailing partial tile up to --tile-batch")
    ap.add_argument("--sweep-tiles", nargs="+", default=None, help="Optional tile sweep specs, e.g. 1 2 4 4p 6 8 12 (suffix 'p' enables --pad-tiles)")
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--loop", type=pathlib.Path, default=None, help="Run continuously until this stop file exists")
    ap.add_argument("--json", type=pathlib.Path, default=None)
    args = ap.parse_args()

    reqs = [json.loads(ln) for ln in args.bench.read_text().splitlines() if ln.strip()][: args.limit]
    if args.sweep_tiles:
        sweep_rows = []
        for spec in args.sweep_tiles:
            pad = spec.endswith("p")
            tb = int(spec[:-1] if pad else spec)
            rt = CoreMLNLIRuntime(args.pack, compute_unit=args.compute_unit, tile_batch=tb, pad_tiles=pad)
            for r in reqs[:10]:
                rt.decide(r)
            ts = []
            for r in reqs:
                t0 = time.perf_counter()
                rt.decide(r)
                ts.append((time.perf_counter() - t0) * 1000.0)
            ts.sort()
            n = len(ts)
            row = {
                "tile_batch": tb,
                "pad_tiles": pad,
                "pad_batch3_to_4": rt.pad_batch3_to_4,
                "p50_ms": round(ts[n // 2], 2),
                "p95_ms": round(ts[int(0.95 * n)], 2),
                "p99_ms": round(ts[min(n - 1, int(0.99 * n))], 2),
                "max_ms": round(ts[-1], 2),
            }
            sweep_rows.append(row)
            print(f"tile={tb:2d} pad={str(pad):5s} pad3to4={str(rt.pad_batch3_to_4):5s} | p50={row['p50_ms']:6.2f} ms  p95={row['p95_ms']:6.2f} ms  p99={row['p99_ms']:6.2f} ms", flush=True)
        pkg_path = args.pack / json.loads((args.pack / "manifest.json").read_text())["package"]
        payload = {
            "device": _detect_host_device(),
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "compute_unit": args.compute_unit,
            "pack": str(args.pack),
            "weights_sha256": _sha256_optional(pkg_path / "Data/com.apple.CoreML/weights/weight.bin"),
            "model_mlmodel_sha256": _sha256_optional(pkg_path / "Data/com.apple.CoreML/model.mlmodel"),
            "n_decisions": len(reqs),
            "avg_q_per_dec": round(float(np.mean([len(r["questions"]) for r in reqs])), 2),
            "sweep": sweep_rows,
        }
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(payload, indent=2) + "\n")
        return 0

    rt = CoreMLNLIRuntime(
        args.pack,
        compute_unit=args.compute_unit,
        tile_batch=args.tile_batch,
        pad_tiles=args.pad_tiles,
    )
    for r in reqs[:10]:
        rt.decide(r)

    times: list[float] = []
    q_counts: list[int] = []
    if args.loop:
        print("ready", flush=True)
        idx = 0
        while not args.loop.exists():
            r = reqs[idx % len(reqs)]
            t0 = time.perf_counter()
            res = rt.decide(r)
            times.append((time.perf_counter() - t0) * 1000.0)
            q_counts.append(len(res))
            idx += 1
    else:
        for r in reqs:
            t0 = time.perf_counter()
            res = rt.decide(r)
            times.append((time.perf_counter() - t0) * 1000.0)
            q_counts.append(len(res))

    times.sort()
    n = len(times)
    stats = {
        "device": _detect_host_device(),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pack": str(args.pack),
        "weights_sha256": _sha256_optional(rt.pkg_path / "Data/com.apple.CoreML/weights/weight.bin"),
        "model_mlmodel_sha256": _sha256_optional(rt.pkg_path / "Data/com.apple.CoreML/model.mlmodel"),
        "n": n,
        "compute_unit_preference": args.compute_unit,
        "tile_batch": rt.tile_batch,
        "pad_tiles": rt.pad_tiles,
        "pad_batch3_to_4": rt.pad_batch3_to_4,
        "avg_q_per_dec": round(float(np.mean(q_counts)), 2),
        "model_size_mib": rt.manifest.get("size_mib", 0.0),
        "p50_ms": round(times[n // 2], 2),
        "p95_ms": round(times[int(0.95 * n)], 2),
        "p99_ms": round(times[min(n - 1, int(0.99 * n))], 2),
        "max_ms": round(times[-1], 2),
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(stats, indent=2) + "\n")
    print(
        f"COREML BENCH [{args.compute_unit}] {n} decisions (avg {stats['avg_q_per_dec']:.2f} q/dec, "
        f"pack {stats['model_size_mib']} MiB): p50 {stats['p50_ms']:.2f} ms | "
        f"p95 {stats['p95_ms']:.2f} ms | p99 {stats['p99_ms']:.2f} ms | max {stats['max_ms']:.2f} ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
