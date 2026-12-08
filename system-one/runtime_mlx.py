"""System One at decision time, in MLX: encoder + similarity features + head, from a portable checkpoint.

  uv run --with mlx --with tokenizers --with numpy python system-one/runtime_mlx.py <run-dir> --parity --bench

A checkpoint is a run directory from train.py: best.safetensors (head), norm.npz (input statistics from training
data), summary.json (key ids, model name). The encoder is granite-embedding-30m-english at the pinned revision,
quantised as the run's cache was (4-bit embedding table, 8-bit layers by default).

Static text (world and persona slots, question and option texts) is encoded once and cached; the dynamic slots
(journey, memory, context) are encoded on every decision, in one batch.
--parity compares decisions with the training pipeline's held-out predictions for the same run.
--bench times whole decisions over development situations (timing only; no labels are read).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "evaluation" / "decision_eval"))
import encoder_mlx as E  # noqa: E402
from data import FOCUS_SLOTS, MAX_OPTIONS, PRIMITIVES, SLOTS, catalog_key, line_ids  # noqa: E402
from models import build  # noqa: E402
from render import options_of  # noqa: E402

DYNAMIC = {"journey", "memory", "context"}


class SystemOne:
    def __init__(self, run: pathlib.Path, bits: int = 48):
        summary = json.loads((run / "summary.json").read_text())
        self.keys = summary["keys"]
        self.encoder = E.load(mx.float16)
        E.quantize(self.encoder, bits)
        self.tok = E.tokenizer()
        n = np.load(run / "norm.npz")
        self.head = build(summary["model"], dim=384, hidden=256, keys=len(self.keys) + 8, dropout=0.0,
                          f_opt=n["fm"].shape[-1], f_q=n["qm"].shape[-1])
        self.head.load_weights(str(run / "best.safetensors"))
        self.head.eval()
        self.mu, self.sd, self.fm, self.fs, self.qm, self.qs = (mx.array(n[k]) for k in ("mu", "sd", "fm", "fs", "qm", "qs"))
        self.static: dict[str, tuple[mx.array, mx.array]] = {}
        self.focus = self.fm.shape[-1] > len(SLOTS) * 3 + 1  # the head was trained with --focus
        mx.eval(self.head.parameters(), self.encoder.parameters())

    def _encode(self, texts: list[str]) -> list[tuple[mx.array, mx.array]]:
        """(normalised CLS [D], normalised token states [T, D]) per text."""
        h, m = E.encode(self.encoder, self.tok, texts)
        h = h.astype(mx.float32)
        out = []
        for i in range(len(texts)):
            n = int(m[i].sum().item())
            t = h[i, :n]
            out.append((t[0] / mx.linalg.norm(t[0]), t / (mx.linalg.norm(t, axis=1, keepdims=True) + 1e-6)))
        return out

    def _static(self, texts: list[str]) -> list[tuple[mx.array, mx.array]]:
        todo = [t for t in dict.fromkeys(texts) if t not in self.static]
        if todo:
            for t, v in zip(todo, self._encode(todo)):
                self.static[t] = v
        return [self.static[t] for t in texts]

    def decide(self, request: dict) -> dict:
        by_slot = {s["slot"]: s["text"] for s in request["observation"]["slots"]}
        dyn = [n for n in SLOTS if n in by_slot and n in DYNAMIC]
        enc = dict(zip(dyn, self._encode([by_slot[n] for n in dyn]))) if dyn else {}
        enc.update({n: v for n, v in zip([n for n in SLOTS if n in by_slot and n not in DYNAMIC],
                                          self._static([by_slot[n] for n in SLOTS if n in by_slot and n not in DYNAMIC]))})
        qs = request["questions"]
        Q, K, D = len(qs), MAX_OPTIONS, 384
        qvec = mx.stack([c for c, _ in self._static([q["text"] for q in qs])])                    # [Q, D]
        opts = [options_of(q) for q in qs]
        ovec, omask = [], np.zeros((Q, K), np.float32)
        for i, (q, o) in enumerate(zip(qs, opts)):
            omask[i, : len(o)] = 1
            vs = [c for c, _ in self._static([t for _, t in o])] if q["primitive"] != "noul" else []
            vs += [mx.zeros((D,))] * (K - len(vs))
            ovec.append(mx.stack(vs))
        ovec = mx.stack(ovec)                                                                     # [Q, K, D]
        real = mx.array(omask * np.array([[q["primitive"] != "noul"] for q in qs], np.float32))   # [Q, K]
        f_opt = mx.zeros((Q, K, len(SLOTS) * 3 + 1))
        f_q = mx.zeros((Q, len(SLOTS) * 3))
        cols_o, cols_q = [], []
        for j, name in enumerate(SLOTS):
            if name in enc:
                c, T = enc[name]
                so = ovec @ T.T                                                                   # [Q, K, T]
                sq = qvec @ T.T                                                                   # [Q, T]
                cols_o += [ovec @ c, so.max(-1), so.mean(-1)]
                cols_q += [qvec @ c, sq.max(-1), sq.mean(-1)]
            else:
                cols_o += [mx.zeros((Q, K))] * 3
                cols_q += [mx.zeros((Q,))] * 3
        f_opt = mx.concatenate([mx.stack(cols_o, axis=-1), (ovec @ qvec[:, :, None])], axis=-1)    # [Q, K, 16]
        f_q = mx.stack(cols_q, axis=-1)                                                           # [Q, 15]
        if self.focus:
            fo, fq = self._focus(request, by_slot, enc, qs, opts, ovec)
            f_opt = mx.concatenate([f_opt, fo], axis=-1)
            f_q = mx.concatenate([f_q, fq], axis=-1)
        f_opt = mx.where(real[..., None] > 0, mx.clip((f_opt - self.fm) / self.fs, -8, 8), 0.0)
        f_q = mx.clip((f_q - self.qm) / self.qs, -8, 8)
        x = {"options": mx.where(real[..., None] > 0, (ovec - self.mu) / self.sd, 0.0),
             "question": (qvec - self.mu) / self.sd, "f_opt": f_opt, "f_q": f_q,
             "option_mask": mx.array(omask), "primitive": mx.array([PRIMITIVES[q["primitive"]] for q in qs]),
             "key": mx.array([self.keys.get(catalog_key(q["key"]), 0) for q in qs]), "slots": None}
        logits = self.head(x)
        logits = mx.where(x["option_mask"] > 0, logits, -1e9)
        p = mx.softmax(logits, axis=-1)
        mx.eval(p)
        p = np.array(p)
        return {q["key"]: dict(zip([oid for oid, _ in o], p[i, : len(o)].tolist())) for i, (q, o) in enumerate(zip(qs, opts))}


def _focus_impl(self, request, by_slot, enc, qs, opts, ovec):
    """Same features as data.add_focus: per dynamic slot, the line that best matches the question by late
    interaction; options scored against it (max, mean token cosine, exact id match, exact text match)."""
    Q, K = len(qs), MAX_OPTIONS
    fo = np.zeros((Q, K, len(FOCUS_SLOTS) * 4), np.float32)
    fq = np.zeros((Q, len(FOCUS_SLOTS)), np.float32)
    qtoks = [np.array(t)[1:-1] for _, t in self._static([q["text"] for q in qs])]
    ov = np.array(ovec)
    for j, name in enumerate(FOCUS_SLOTS):
        if name not in enc:
            continue
        T = np.array(enc[name][1])
        lid = line_ids(by_slot[name])
        lines = [l for l in np.unique(lid) if l >= 0]
        text_lines = by_slot[name].split("\n")
        for i in range(Q):
            S = qtoks[i] @ T.T
            scores = [S[:, lid == l].max(axis=1).mean() for l in lines]
            best = lines[int(np.argmax(scores))]
            fq[i, j] = max(scores)
            if qs[i]["primitive"] == "noul":
                continue
            L = T[lid == best]
            line = text_lines[best].lower()
            for k, (oid, otext) in enumerate(opts[i]):
                so = L @ ov[i, k]
                fo[i, k, j * 4: j * 4 + 4] = (so.max(), so.mean(), float(oid.lower().replace("_", " ") in line.replace("_", " ")),
                                              float(otext.lower() in line))
    return mx.array(fo), mx.array(fq)


SystemOne._focus = _focus_impl


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=pathlib.Path)
    ap.add_argument("--bits", type=int, default=48)
    ap.add_argument("--parity", action="store_true")
    ap.add_argument("--bench", type=int, default=0, help="number of development situations to time")
    ap.add_argument("--loop", type=pathlib.Path, help="decide continuously until this file exists, then write latencies to --json")
    ap.add_argument("--json", type=pathlib.Path)
    args = ap.parse_args()
    s1 = SystemOne(args.run, args.bits)
    e2b = HERE.parent / "datasets" / "e2b-s1"
    if args.parity:
        ref = {(r["request_id"], r["key"]): r["distribution_bp"] for r in map(json.loads, (args.run / "heldout-predictions.jsonl").read_text().splitlines()) if "header" not in r}
        diffs, agree, n = [], 0, 0
        for line in (e2b / "stage2-heldout.requests.jsonl").read_text().splitlines()[:60]:
            r = json.loads(line)
            out = s1.decide(r)
            for k, dist in out.items():
                if (r["request_id"], k) not in ref:
                    continue
                rd = ref[(r["request_id"], k)]
                diffs.append(max(abs(dist[o] - rd[o] / 1e4) for o in dist))
                agree += max(dist, key=dist.get) == max(rd, key=rd.get)
                n += 1
        print(f"parity over {n} held-out questions: max |p - p_ref| {max(diffs):.4f}, median {sorted(diffs)[len(diffs)//2]:.5f}, top-1 agreement {agree}/{n}")
    if args.bench:
        reqs = [json.loads(l) for l in (e2b / "character.requests.jsonl").read_text().splitlines()[: args.bench]]
        for r in reqs[:10]:
            s1.decide(r)  # warm the static cache and kernels
        times, qn = [], []
        for r in reqs:
            t0 = time.perf_counter()
            s1.decide(r)
            times.append((time.perf_counter() - t0) * 1000)
            qn.append(len(r["questions"]))
        times.sort()
        print(f"whole decision over {len(reqs)} situations ({sum(qn)/len(qn):.1f} questions each, all slots, dynamic slots encoded every time): "
              f"p50 {times[len(times)//2]:.2f} ms, p95 {times[int(0.95*len(times))]:.2f} ms, max {times[-1]:.2f} ms")
    if args.loop:
        reqs = [json.loads(l) for l in (e2b / "character.requests.jsonl").read_text().splitlines()]
        for r in reqs:
            s1.decide(r)  # encode every static text first, as a game would at load
        print("ready", flush=True)
        times, i = [], 0
        while not args.loop.exists():
            r = reqs[i % len(reqs)]
            t0 = time.perf_counter()
            s1.decide(r)
            times.append((time.perf_counter() - t0) * 1000)
            i += 1
        times.sort()
        q = lambda f: times[min(int(f * len(times)), len(times) - 1)]
        res = {"decisions": len(times), "p50_ms": q(0.5), "p95_ms": q(0.95), "p99_ms": q(0.99), "max_ms": times[-1],
               "mean_questions": sum(len(r["questions"]) for r in reqs) / len(reqs)}
        (args.json or pathlib.Path("/dev/stdout")).write_text(json.dumps(res) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
