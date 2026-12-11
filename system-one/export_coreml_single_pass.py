"""Export N1 SinglePassSystemOne (XtremeDistil-L6-H256 / L6-H384) to Core ML (.mlpackage) for ANE.

Inputs:
  - `input_ids`:      [B, T] int32   (fixed static B=5 covers 100% of real 1-5Q decisions, or enumerated B)
  - `token_type_ids`: [B, T] int32
  - `attention_mask`: [B, T] float32
  - `opt_pool`:       [B, 12, T] float32  (per-option span averaging weights)

Outputs:
  - `logits`: [B, 12] float32 (scaled option scores for Noul / Choice / Score — zero primitive branching)
  - `pooled`: [B, D]  float32 (tanh-pooled CLS representation for escalation head)

Also benchmarks M4 Max `CPU_AND_NE` / `ALL` latency (`p50 / p95`) and optionally verifies
exact `stage2-heldout` Core ML INT8 vs MLX INT8 option + escalation parity (`--verify-heldout`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import shutil
import sys
import time
from typing import Any

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
import safetensors.torch as st_torch
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from export_coreml import TorchBertLayer, dir_size_mib  # noqa: E402

MAX_OPTIONS = 12


class TorchSinglePassSystemOne(nn.Module):
    """Exact 1:1 PyTorch mirror of `train_single_pass.SinglePassSystemOne`."""

    def __init__(self, cfg: dict[str, Any], seq_len: int = 512, hidden: int = 128) -> None:
        super().__init__()
        d = int(cfg["hidden_size"])
        layers = int(cfg["num_hidden_layers"])
        heads = int(cfg["num_attention_heads"])
        ff = int(cfg["intermediate_size"])
        vocab = int(cfg["vocab_size"])
        max_pos = int(cfg.get("max_position_embeddings", 512))
        eps = float(cfg.get("layer_norm_eps", 1e-12))

        self.word = nn.Embedding(vocab, d)
        self.position = nn.Embedding(max_pos, d)
        self.token_type = nn.Embedding(int(cfg.get("type_vocab_size", 2)), d)
        self.emb_norm = nn.LayerNorm(d, eps=eps)
        self.layers = nn.ModuleList([TorchBertLayer(d, heads, ff, eps=eps) for _ in range(layers)])
        self.pooler = nn.Linear(d, d)

        self.opt_norm = nn.LayerNorm(d, eps=1e-5)
        self.cls_norm = nn.LayerNorm(d, eps=1e-5)
        # ANE-native mathematically identical decomposition of Linear(3*d -> hidden) on
        # [h_opt, h_cls, h_opt * h_cls]: avoids expand_as + cat which forces Core ML CPU fallback.
        self.opt_fc1_a = nn.Linear(d, hidden, bias=True)
        self.opt_fc1_b = nn.Linear(d, hidden, bias=False)
        self.opt_fc1_c = nn.Linear(d, hidden, bias=False)
        self.opt_fc2 = nn.Linear(hidden, 1)

        self.register_buffer("pos_ids", torch.arange(seq_len, dtype=torch.long).unsqueeze(0))
        self.register_buffer("temp", torch.tensor(1.0, dtype=torch.float32))

    def forward(
        self,
        input_ids: torch.Tensor,
        token_type_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        opt_pool: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.word(input_ids) + self.position(self.pos_ids) + self.token_type(token_type_ids)
        x = self.emb_norm(x)
        attn_bias = (1.0 - attention_mask.to(x.dtype)) * (-1e4)
        attn_bias = attn_bias.unsqueeze(1).unsqueeze(2)
        for layer in self.layers:
            x = layer(x, attn_bias)
        pooled = torch.tanh(self.pooler(x[:, 0, :]))
        h_cls = self.cls_norm(pooled).unsqueeze(1)
        h_opt = self.opt_norm(torch.matmul(opt_pool, x))
        hidden = F.gelu(self.opt_fc1_a(h_opt) + self.opt_fc1_b(h_cls) + self.opt_fc1_c(h_opt * h_cls))
        logits = self.opt_fc2(hidden).squeeze(-1) * self.temp
        return logits, pooled


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_bool(val: Any, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes")


def _gelu_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def compute_esc_prob_np(logits_valid: np.ndarray, pooled: np.ndarray, esc_head: dict[str, Any]) -> float:
    """Exact NumPy mirror of `SinglePassSystemOne.escalate_logit` on raw (uncalibrated) option logits."""
    z = logits_valid - logits_valid.max()
    p = np.exp(z) / np.exp(z).sum()
    n_opts = max(float(len(p)), 2.0)
    ent = float(-(p * np.log(np.maximum(p, 1e-6))).sum() / math.log(n_opts))
    sp = np.sort(p)
    max_p = float(sp[-1])
    margin = float(max_p - (sp[-2] if len(sp) >= 2 else 0.0))
    feat = np.concatenate([np.array([ent, max_p, margin], dtype=np.float64), pooled.astype(np.float64)])
    w1 = np.asarray(esc_head["esc_fc1_weight"], dtype=np.float64)
    b1 = np.asarray(esc_head["esc_fc1_bias"], dtype=np.float64)
    w2 = np.asarray(esc_head["esc_fc2_weight"], dtype=np.float64)
    b2 = np.asarray(esc_head["esc_fc2_bias"], dtype=np.float64)
    h = _gelu_np(w1 @ feat + b1)
    esc_logit = float((w2 @ h + b2).squeeze())
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, esc_logit))))


def validate_export_config(summary: dict[str, Any], seq_len: int, allow_seq_len_mismatch: bool = False) -> tuple[bool, bool, int]:
    """Read `add_cues`, `option_focus`, and `max_tokens` from `summary.json` and guard seq_len parity."""
    run_args = summary.get("args") or {}
    run_max_tokens = int(run_args.get("max_tokens", seq_len))
    if not allow_seq_len_mismatch and int(seq_len) != run_max_tokens:
        raise ValueError(
            f"Export --seq-len={seq_len} does not match trained run max_tokens={run_max_tokens} "
            f"(pass --allow-seq-len-mismatch explicitly to truncate/override positional embeddings)."
        )
    add_cues = _parse_bool(run_args.get("add_cues"), True)
    option_focus = _parse_bool(run_args.get("option_focus"), True)
    return add_cues, option_focus, run_max_tokens


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--allow-seq-len-mismatch", action="store_true",
                    help="Explicitly allow exporting with --seq-len != run summary max_tokens (cannot combine with --verify-heldout)")
    ap.add_argument("--allow-uncalibrated", action="store_true",
                    help="Explicitly allow exporting with temps_by_prim=1.0 when summary.json lacks cv_temp_cal.temps")
    ap.add_argument("--fixed-batch", type=int, default=0,
                    help="If >0, export a single static [B, T] ANE graph (0 shape-switching overhead; e.g. 4 or 5)")
    ap.add_argument("--enum-batches", type=int, nargs="+", default=[1, 2, 4],
                    help="Enumerated static batch sizes when --fixed-batch=0 (default: 1 2 4)")
    ap.add_argument("--no-int8", action="store_true")
    ap.add_argument("--licence", required=True)
    ap.add_argument("--verify-heldout", action="store_true", help="Verify stage2-heldout Core ML INT8 vs MLX INT8 parity (0 dev reads)")
    args = ap.parse_args()
    if args.allow_seq_len_mismatch and args.verify_heldout:
        ap.error("--allow-seq-len-mismatch cannot be combined with --verify-heldout (MLX reference predictions were generated at run max_tokens).")

    summary = json.loads((args.run / "summary.json").read_text())
    add_cues, option_focus, run_max_tokens = validate_export_config(
        summary, args.seq_len, allow_seq_len_mismatch=args.allow_seq_len_mismatch
    )
    repo = summary["repo"]
    hidden = int(summary.get("args", {}).get("hidden", 128))
    from huggingface_hub import snapshot_download

    snap = pathlib.Path(snapshot_download(repo, allow_patterns=["config.json", "vocab.txt", "tokenizer.json"]))
    cfg = json.loads((snap / "config.json").read_text())
    weights = st_torch.load_file(str(args.run / "best.safetensors"))

    d = int(cfg["hidden_size"])
    model = TorchSinglePassSystemOne(cfg, seq_len=args.seq_len, hidden=hidden)
    sd = model.state_dict()
    mapped = {}
    for k, v in weights.items():
        nk = k[4:] if k.startswith("nli.") else k
        if nk == "opt_fc1.weight":
            wf = v.float()
            mapped["opt_fc1_a.weight"] = wf[:, 0:d]
            mapped["opt_fc1_b.weight"] = wf[:, d : 2 * d]
            mapped["opt_fc1_c.weight"] = wf[:, 2 * d : 3 * d]
        elif nk == "opt_fc1.bias":
            mapped["opt_fc1_a.bias"] = v.float()
        elif nk in sd:
            mapped[nk] = v.float()
    log_temp = float(weights["log_temp"].float().item())
    mapped["temp"] = torch.tensor(math.exp(max(-2.0, min(2.0, log_temp))), dtype=torch.float32)
    mapped["pos_ids"] = sd["pos_ids"]
    missing = set(sd.keys()) - set(mapped.keys())
    if missing:
        raise RuntimeError(f"Missing keys for N1 Core ML export: {sorted(missing)}")
    model.load_state_dict(mapped, strict=True)
    model.eval()

    trace_b = int(args.fixed_batch) if args.fixed_batch > 0 else max(4, max(args.enum_batches))
    rng = np.random.default_rng(0)
    ex_ids = torch.tensor(rng.integers(100, 5000, size=(trace_b, args.seq_len)), dtype=torch.int32)
    ex_tt = torch.zeros((trace_b, args.seq_len), dtype=torch.int32)
    ex_tt[:, 64:] = 1
    ex_mask = torch.ones((trace_b, args.seq_len), dtype=torch.float32)
    ex_pool = torch.zeros((trace_b, MAX_OPTIONS, args.seq_len), dtype=torch.float32)
    for b_i in range(trace_b):
        for k_i in range(4):
            ex_pool[b_i, k_i, 10 + k_i * 6: 10 + (k_i + 1) * 6] = 1.0 / 6.0

    with torch.no_grad():
        ref_logits, ref_pooled = model(ex_ids.long(), ex_tt.long(), ex_mask, ex_pool)
        traced = torch.jit.trace(model, (ex_ids.long(), ex_tt.long(), ex_mask, ex_pool))

    if args.fixed_batch > 0:
        enum_bs = [int(args.fixed_batch)]
        shape_2d: Any = (int(args.fixed_batch), args.seq_len)
        shape_3d: Any = (int(args.fixed_batch), MAX_OPTIONS, args.seq_len)
    else:
        enum_bs = sorted(set(args.enum_batches))
        default_b = 4 if 4 in enum_bs else enum_bs[-1]
        shape_2d = ct.EnumeratedShapes(shapes=[[b, args.seq_len] for b in enum_bs], default=[default_b, args.seq_len])
        shape_3d = ct.EnumeratedShapes(shapes=[[b, MAX_OPTIONS, args.seq_len] for b in enum_bs], default=[default_b, MAX_OPTIONS, args.seq_len])

    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
        inputs=[
            ct.TensorType(name="input_ids", shape=shape_2d, dtype=np.int32),
            ct.TensorType(name="token_type_ids", shape=shape_2d, dtype=np.int32),
            ct.TensorType(name="attention_mask", shape=shape_2d, dtype=np.float32),
            ct.TensorType(name="opt_pool", shape=shape_3d, dtype=np.float32),
        ],
        outputs=[
            ct.TensorType(name="logits", dtype=np.float32),
            ct.TensorType(name="pooled", dtype=np.float32),
        ],
    )

    if not args.no_int8:
        op_cfg = cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", weight_threshold=512)
        mlmodel = cto.linear_quantize_weights(mlmodel, config=cto.OptimizationConfig(global_config=op_cfg))

    args.out.mkdir(parents=True, exist_ok=True)
    h_dim = int(cfg["hidden_size"])
    n_layers = int(cfg["num_hidden_layers"])
    qtag = "fp16" if args.no_int8 else "int8"
    btag = f"_b{args.fixed_batch}" if args.fixed_batch > 0 else ""
    pkg_name = f"sp_l{n_layers}_h{h_dim}{btag}_t{args.seq_len}_{qtag}.mlpackage"
    pkg_path = args.out / pkg_name
    if pkg_path.exists():
        shutil.rmtree(pkg_path)
    mlmodel.save(str(pkg_path))
    shutil.copy2(snap / "vocab.txt", args.out / "vocab.txt")
    if (snap / "tokenizer.json").exists():
        shutil.copy2(snap / "tokenizer.json", args.out / "tokenizer.json")

    cv_cal = (summary.get("heldout_quant") or summary.get("heldout") or {}).get("cv_temp_cal") or {}
    temps_raw = cv_cal.get("temps") or {}
    missing_temps = [p for p in ("noul", "choice", "score") if p not in temps_raw]
    if missing_temps and not args.allow_uncalibrated:
        raise ValueError(
            f"Run summary.json is missing cv_temp_cal.temps for {missing_temps} "
            f"(refusing to ship silently uncalibrated temps=1.0; pass --allow-uncalibrated to override)."
        )
    temps_by_prim = {
        "noul": round(float(temps_raw.get("noul", 1.0)), 4),
        "choice": round(float(temps_raw.get("choice", 1.0)), 4),
        "score": round(float(temps_raw.get("score", 1.0)), 4),
    }
    esc_head = {
        "schema": "cognition/single-pass-postprocess/v1",
        "calibrated": not bool(missing_temps),
        "log_temp": log_temp,
        "temp": float(mapped["temp"].item()),
        "temp_clamp": [-2.0, 2.0],
        "temps_by_prim": temps_by_prim,
        "decode_rule": {
            "logits_mask_value": -1e9,
            "choice_and_noul_point_estimate": "argmax over valid option logits (invariant to positive temperature)",
            "score_point_estimate": "CDF median (smallest k with cumsum(softmax(raw_logits)) >= 0.5) on raw logits (chosen for simplicity; cvT effect on CDF-median MAE is mixed and <=0.03 levels)",
            "calibrated_probabilities": "softmax(valid_logits / temps_by_prim[primitive]) for NLL, ECE, and confidence reporting",
            "escalation_probability_source": "raw (uncalibrated) softmax over valid options, matching train_single_pass.SinglePassSystemOne.escalate_logit",
        },
        "feature_spec": {
            "input_dim": 3 + h_dim,
            "order": ["normalized_entropy", "max_prob", "top1_top2_margin", f"pooled_cls[0..{h_dim - 1}]"],
            "entropy_formula": "-sum(p * log(max(p, 1e-6))) / log(max(n_valid_options, 2))",
            "hidden_activation": "gelu",
            "output_activation": "sigmoid",
        },
        "esc_fc1_weight": weights["esc_fc1.weight"].float().tolist(),
        "esc_fc1_bias": weights["esc_fc1.bias"].float().tolist(),
        "esc_fc2_weight": weights["esc_fc2.weight"].float().tolist(),
        "esc_fc2_bias": weights["esc_fc2.bias"].float().tolist(),
    }
    (args.out / "esc_head.json").write_text(json.dumps(esc_head))

    # Benchmark M4 Max Core ML latency across configured batch sizes (e.g. fixed batch=5 or enumerated [1,2,4])
    bench: dict[str, Any] = {}
    for cu_name, cu_val in [("CPU_AND_NE", ct.ComputeUnit.CPU_AND_NE), ("ALL", ct.ComputeUnit.ALL)]:
        loaded = ct.models.MLModel(str(pkg_path), compute_units=cu_val)
        cu_res: dict[str, Any] = {}
        for bsz in enum_bs:
            inp = {
                "input_ids": ex_ids[:bsz].numpy(),
                "token_type_ids": ex_tt[:bsz].numpy(),
                "attention_mask": ex_mask[:bsz].numpy(),
                "opt_pool": ex_pool[:bsz].numpy(),
            }
            for _ in range(10):
                out_d = loaded.predict(inp)
            times = []
            for _ in range(60):
                t0 = time.perf_counter()
                out_d = loaded.predict(inp)
                times.append((time.perf_counter() - t0) * 1000.0)
            entry = {
                "p50_ms": round(float(np.percentile(times, 50)), 2),
                "p95_ms": round(float(np.percentile(times, 95)), 2),
                "mean_ms": round(float(np.mean(times)), 2),
            }
            if bsz == trace_b:
                cm_logits = np.asarray(out_d["logits"], dtype=np.float32)
                cm_pooled = np.asarray(out_d["pooled"], dtype=np.float32)
                ref_l = ref_logits.numpy()
                ref_p = ref_pooled.numpy()
                valid_mask = ex_pool.numpy().sum(axis=-1) > 0
                entry["max_valid_logit_abs_diff"] = round(float(np.abs(cm_logits[valid_mask] - ref_l[valid_mask]).max()), 5)
                cos = (cm_pooled * ref_p).sum(axis=-1) / (
                    np.linalg.norm(cm_pooled, axis=-1) * np.linalg.norm(ref_p, axis=-1) + 1e-12
                )
                entry["pooled_cosine"] = round(float(cos.mean()), 6)
            cu_res[f"batch{bsz}"] = entry
        bench[cu_name] = cu_res

    parity_info: dict[str, Any] = {}
    if args.verify_heldout:
        import bert_nli_mlx as B
        import train_single_pass as TSP

        tok = B.tokenizer(snap)
        held_req = ROOT / "datasets/e2b-s1/stage2-heldout.requests.jsonl"
        held_tgt = ROOT / "datasets/e2b-s1/stage2-heldout-ergo-dat.targets.jsonl"
        rows = TSP.load_examples([held_req], [held_tgt], tok, max_tokens=args.seq_len, add_cues=add_cues, option_focus=option_focus)
        # Load MLX INT8 reference predictions
        ref_map = {}
        for line in (args.run / "heldout-predictions-int8.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "header" in r:
                continue
            ref_map[(r["request_id"], r["key"])] = r

        loaded = ct.models.MLModel(str(pkg_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
        # Group into real situations to measure actual whole-decision latency on stage2-heldout!
        by_sit: dict[str, list[dict]] = {}
        for r in rows:
            by_sit.setdefault(r["request_id"], []).append(r)

        agree_cnt = 0
        total_cnt = 0
        prob_diffs = []
        esc_prob_diffs = []
        sit_times_ms = []
        sit_q_counts = []
        pad_id = rows[0]["pad_id"]

        for sit_idx, (rid, qrows) in enumerate(by_sit.items()):
            bsz = len(qrows)
            ids_np = np.full((bsz, args.seq_len), pad_id, dtype=np.int32)
            tt_np = np.zeros((bsz, args.seq_len), dtype=np.int32)
            mask_np = np.zeros((bsz, args.seq_len), dtype=np.float32)
            pool_np = np.zeros((bsz, MAX_OPTIONS, args.seq_len), dtype=np.float32)
            for i, qr in enumerate(qrows):
                L = len(qr["ids"])
                ids_np[i, :L] = qr["ids"]
                tt_np[i, :L] = qr["tt"]
                mask_np[i, :L] = 1.0
                for k, (a, b) in enumerate(qr["spans"]):
                    pool_np[i, k, a:b] = 1.0 / max(1, b - a)

            # Static-batch tiling: if fixed_batch > 0, pad each chunk up to fixed_batch (0 shape-switching!)
            # Otherwise greedily decompose bsz into enumerated static ANE plans.
            t0 = time.perf_counter()
            logits_chunks = []
            pooled_chunks = []
            pos = 0
            desc_bs = sorted(enum_bs, reverse=True)
            while pos < bsz:
                rem = bsz - pos
                if args.fixed_batch > 0:
                    fb = int(args.fixed_batch)
                    take = min(rem, fb)
                    if take == fb:
                        sub_ids = ids_np[pos : pos + fb]
                        sub_tt = tt_np[pos : pos + fb]
                        sub_mask = mask_np[pos : pos + fb]
                        sub_pool = pool_np[pos : pos + fb]
                    else:
                        sub_ids = np.full((fb, args.seq_len), pad_id, dtype=np.int32)
                        sub_tt = np.zeros((fb, args.seq_len), dtype=np.int32)
                        sub_mask = np.zeros((fb, args.seq_len), dtype=np.float32)
                        sub_pool = np.zeros((fb, MAX_OPTIONS, args.seq_len), dtype=np.float32)
                        sub_ids[:take] = ids_np[pos : pos + take]
                        sub_tt[:take] = tt_np[pos : pos + take]
                        sub_mask[:take] = mask_np[pos : pos + take]
                        sub_pool[:take] = pool_np[pos : pos + take]
                    out_d = loaded.predict({
                        "input_ids": sub_ids,
                        "token_type_ids": sub_tt,
                        "attention_mask": sub_mask,
                        "opt_pool": sub_pool,
                    })
                    logits_chunks.append(np.asarray(out_d["logits"], dtype=np.float64)[:take])
                    pooled_chunks.append(np.asarray(out_d["pooled"], dtype=np.float64)[:take])
                    pos += take
                else:
                    tile = next((b for b in desc_bs if b <= rem), enum_bs[0])
                    end = pos + tile
                    out_d = loaded.predict({
                        "input_ids": ids_np[pos:end],
                        "token_type_ids": tt_np[pos:end],
                        "attention_mask": mask_np[pos:end],
                        "opt_pool": pool_np[pos:end],
                    })
                    logits_chunks.append(np.asarray(out_d["logits"], dtype=np.float64))
                    pooled_chunks.append(np.asarray(out_d["pooled"], dtype=np.float64))
                    pos = end
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if sit_idx >= 5:  # skip 5 warmup situations
                sit_times_ms.append(dt_ms)
                sit_q_counts.append(bsz)
            cm_logits = np.concatenate(logits_chunks, axis=0)
            cm_pooled = np.concatenate(pooled_chunks, axis=0)

            for i, qr in enumerate(qrows):
                ref = ref_map.get((qr["request_id"], qr["key"]))
                if ref is None:
                    continue
                k_opts = len(qr["option_ids"])
                z = cm_logits[i, :k_opts]
                z = z - z.max()
                p_cm = np.exp(z) / np.exp(z).sum()
                ref_bp = ref["distribution_bp"]
                p_ref = np.array([ref_bp[oid] / 10000.0 for oid in qr["option_ids"]], dtype=np.float64)
                if int(p_cm.argmax()) == int(p_ref.argmax()):
                    agree_cnt += 1
                total_cnt += 1
                prob_diffs.append(float(np.abs(p_cm - p_ref).max()))
                if "escalate_p" in ref:
                    cm_esc = compute_esc_prob_np(cm_logits[i, :k_opts], cm_pooled[i], esc_head)
                    esc_prob_diffs.append(abs(cm_esc - float(ref["escalate_p"])))

        parity_info = {
            "split": "stage2-heldout-ergo-dat (0 dev reads)",
            "compute_units": "CPU_AND_NE",
            "questions_evaluated": total_cnt,
            "top1_agree_count": agree_cnt,
            "top1_agreement": round(agree_cnt / max(total_cnt, 1), 4),
            "median_max_prob_diff": round(float(np.median(prob_diffs)), 4) if prob_diffs else None,
            "mean_max_prob_diff": round(float(np.mean(prob_diffs)), 4) if prob_diffs else None,
            "esc_questions_evaluated": len(esc_prob_diffs),
            "median_esc_prob_diff": round(float(np.median(esc_prob_diffs)), 4) if esc_prob_diffs else None,
            "max_esc_prob_diff": round(float(np.max(esc_prob_diffs)), 4) if esc_prob_diffs else None,
            "real_whole_decision_ane_n": len(sit_times_ms),
            "real_whole_decision_mean_qs": round(float(np.mean(sit_q_counts)), 2) if sit_q_counts else None,
            "real_whole_decision_p50_ms": round(float(np.percentile(sit_times_ms, 50)), 2) if sit_times_ms else None,
            "real_whole_decision_p95_ms": round(float(np.percentile(sit_times_ms, 95)), 2) if sit_times_ms else None,
        }

    manifest = {
        "architecture": "single-pass-bert",
        "repo": repo,
        "licence": args.licence,
        "package": pkg_name,
        "size_mib": round(dir_size_mib(pkg_path), 2),
        "seq_len": args.seq_len,
        "run_max_tokens": run_max_tokens,
        "fixed_batch": int(args.fixed_batch),
        "enum_batches": enum_bs,
        "max_options": MAX_OPTIONS,
        "hidden_size": h_dim,
        "head_hidden": hidden,
        "add_cues": add_cues,
        "option_focus": option_focus,
        "temps_by_prim": temps_by_prim,
        "quant": qtag,
        "source_run": str(args.run),
        "weights_sha256": _sha256_file(args.run / "best.safetensors"),
        "bench_mac": bench,
        "heldout_parity_and_whole_decision_latency": parity_info,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
