"""Offline unit checks for System One multi-role data loading, soft focus, SimAttn, and rights guards.

  uv run --offline --with mlx --with numpy python system-one/selftest.py
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile

import mlx.core as mx
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import models as M  # noqa: E402
import train as T  # noqa: E402


def main() -> int:
    failures = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"{'ok' if ok else 'FAIL':4} {name}" + (f" ({detail})" if detail else ""))
        if not ok:
            failures.append(name)

    # 1. Canonical multi-role slot extraction (merges duplicate slots, maps offer/goal, renders features/entities)
    sample_req = {
        "schema": "arkavo.cognition.decision-request/0.1",
        "request_id": "test-1",
        "observation": {
            "slots": [
                {"slot": "world", "text": "Test world."},
                {"slot": "persona", "text": "Test rules."},
                {"slot": "memory", "text": "Memory A."},
                {"slot": "memory", "text": "Memory B."},
                {"slot": "offer", "text": "Offer text."},
                {"slot": "goal", "text": "Goal text."},
            ],
            "features": {"amount_minor": 12000, "verified": False},
            "entities": [{"id": "visitor", "kind": "person", "attributes": {"pace": "slow"}}],
            "witness": ["door_open"],
            "history": [{"action": "warn", "outcome": "ignored"}],
        },
        "questions": [],
    }
    slots = D.canonical_slots(sample_req, multi_role=True)
    check("canonical_slots joins duplicate memory slots", slots.get("memory") == "Memory A.\nMemory B.")
    check("canonical_slots maps offer -> observation", slots.get("observation") == "Offer text.")
    check("canonical_slots maps goal -> journey", slots.get("journey") == "Goal text.")
    facts = slots.get("facts", "")
    check("canonical_slots renders features/entities/witness/history into facts",
          "amount_minor = 12000" in facts and "verified = false" in facts
          and "Entity: visitor (person)" in facts and "Perceived: door_open" in facts
          and "History: warn -> ignored" in facts)

    # 1b. Float edge-case serialisation matches Python json.dumps (aligned with C++ compact_json_to)
    float_req = {
        "schema": "arkavo.cognition.decision-request/0.1",
        "request_id": "test-floats",
        "observation": {
            "slots": [],
            "features": {
                "a": 100000.0, "b": 1000000.0, "c": 0.0001, "d": 1e-5,
                "e": 1e16, "f": -0.0, "g": 0.1 + 0.2,
            },
        },
        "questions": [],
    }
    ffacts = D.canonical_slots(float_req, multi_role=True)["facts"]
    check("canonical_slots float repr edge cases",
          "a = 100000.0" in ffacts and "b = 1000000.0" in ffacts and "c = 0.0001" in ffacts
          and "d = 1e-05" in ffacts and "e = 1e+16" in ffacts and "f = -0.0" in ffacts
          and "g = 0.30000000000000004" in ffacts)

    # 2. Split-vote detector handles dict, list, and explicit flag
    check("is_split_vote dict unanimous -> False", not D.is_split_vote({"votes": {"yes": 0, "no": 3}}))
    check("is_split_vote dict split -> True", D.is_split_vote({"votes": {"yes": 1, "no": 2}}))
    check("is_split_vote list unanimous -> False", not D.is_split_vote({"votes": ["a", "a", "a"]}))
    check("is_split_vote list split -> True", D.is_split_vote({"votes": ["a", "b", "a"]}))
    check("is_split_vote explicit flag overrides", D.is_split_vote({"split_vote": True, "votes": ["a", "a"]}))

    # 3. SimAttn forward pass, ordinal score probabilities, escalation logit, and gradient step
    mx.random.seed(0)
    B, S, F, K, Ddim = 6, 7, 6, 12, 384
    f_opt_dim = S * 3 + 1 + F * 4
    f_q_dim = S * 3 + F
    m = M.build("simattn", dim=Ddim, hidden=256, keys=8, dropout=0.1,
                f_opt=f_opt_dim, f_q=f_q_dim, sem_dim=64, n_slots=S, n_focus=F)
    omask = np.zeros((B, K), np.float32)
    omask[0:2, :2] = 1.0  # noul
    omask[2:4, :4] = 1.0  # choice
    omask[4:6, :5] = 1.0  # score
    x = {
        "slots": mx.random.normal((B, S, Ddim)),
        "slot_mask": mx.ones((B, S)),
        "focus_vecs": mx.random.normal((B, F, Ddim)),
        "focus_mask": mx.ones((B, F)),
        "question": mx.random.normal((B, Ddim)),
        "options": mx.random.normal((B, K, Ddim)),
        "option_mask": mx.array(omask),
        "primitive": mx.array([0, 0, 1, 1, 2, 2], dtype=mx.int32),
        "key": mx.zeros((B,), dtype=mx.int32),
        "f_opt": mx.random.normal((B, K, f_opt_dim)),
        "f_q": mx.random.normal((B, f_q_dim)),
        "split_vote": mx.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
    }
    target = np.zeros((B, K), np.float32)
    target[0, 0] = 1.0
    target[1, 1] = 1.0
    target[2, 2] = 1.0
    target[3, 1] = 0.67
    target[3, 0] = 0.33
    target[4, 3] = 1.0
    target[5, 2] = 1.0

    logits, z, qh = m.forward_with_state(x)
    esc = m.escalate_logit(logits, x["option_mask"], z, qh)
    loss_fn = lambda model, xi, ti: T.soft_nll(model, xi, ti, esc_weight=0.25, esc_pos_weight=2.0)
    loss, grads = M.nn.value_and_grad(m, loss_fn)(m, x, mx.array(target))
    mx.eval(logits, esc, loss, grads)
    check("SimAttn logits finite and shaped [B, K]", logits.shape == (B, K) and bool(np.isfinite(np.array(logits)).all()))
    check("SimAttn escalation logit finite and shaped [B]", esc.shape == (B,) and bool(np.isfinite(np.array(esc)).all()))
    check("SimAttn joint decision+escalation loss finite", bool(np.isfinite(float(loss.item()))))
    score_p = np.exp(np.array(T.log_probs(m, x))[4:6, :5])
    check("SimAttn ordinal score probs sum to 1", bool(np.allclose(score_p.sum(-1), 1.0, atol=1e-4)))

    # 4. teacher_to_targets refuses evaluation-only predictions
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        req_p = tdp / "r.jsonl"
        pred_p = tdp / "p.jsonl"
        out_p = tdp / "t.jsonl"
        req_p.write_text(json.dumps({**sample_req, "subject": {"kind": "event", "id": "e1"}}) + "\n")
        pred_p.write_text(json.dumps({"header": {"teacher": "bedrock:foo", "use": "evaluation-only: §50.5"}}) + "\n")
        proc = subprocess.run(
            [sys.executable, str(ROOT / "datasets" / "teacher_to_targets.py"),
             "--requests", str(req_p), "--pred", str(pred_p), "--out", str(out_p)],
            capture_output=True, text=True,
        )
        check("teacher_to_targets rejects evaluation-only predictions", proc.returncode != 0 and not out_p.exists())

    # 5. Pairwise NLI backbones (BertNLI & ModernBertNLI), permutation equivariance, numeric cues
    import bert_nli_mlx as B_NLI
    import modernbert_nli_mlx as MB_NLI
    import train_cross as TC
    import train_nli as TN

    cues = TC.format_numeric_cues({"features": {
        "char_count": 310, "limit_chars": 280,
        "amount_minor": 180000, "budget_remaining_minor": 150000,
        "local_hour": 2, "quiet_hours_start_hour": 22, "quiet_hours_end_hour": 7,
        "strike_count": 3, "ban_review_threshold_strikes": 3,
        "dwell_s": 12, "reading_time_est_s": 30,
    }})
    check("format_numeric_cues detects all 5 relational rules",
          len(cues) == 5 and any("exceeds limit_chars" in c for c in cues)
          and any("within 40% negotiate band" in c for c in cues)
          and any("inside quiet hours" in c for c in cues)
          and any("reaches ban_review_threshold" in c for c in cues)
          and any("still reading" in c for c in cues))

    tiny_bert_cfg = {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
                     "intermediate_size": 128, "vocab_size": 256, "max_position_embeddings": 64,
                     "id2label": {"0": "entailment", "1": "not_entailment"}}
    b_model = TN.PairwiseNLISystemOne(B_NLI.BertNLI(tiny_bert_cfg), dropout=0.0)
    b_model.eval()
    row_a = {
        "request_id": "r1", "key": "k", "primitive": 1, "option_ids": ["a", "b", "c"],
        "pairs": [([1, 5, 6, 2, 10, 2], [0, 0, 0, 0, 1, 1]),
                  ([1, 5, 6, 2, 20, 2], [0, 0, 0, 0, 1, 1]),
                  ([1, 5, 6, 2, 30, 2], [0, 0, 0, 0, 1, 1])],
        "target": np.zeros(TN.MAX_OPTIONS, np.float32), "split": 0.0, "pad_id": 0,
    }
    row_perm = {**row_a, "option_ids": ["c", "a", "b"], "pairs": [row_a["pairs"][2], row_a["pairs"][0], row_a["pairs"][1]]}
    l1, _ = TN.forward_questions(b_model, TN.collate_questions([row_a]))
    l2, _ = TN.forward_questions(b_model, TN.collate_questions([row_perm]))
    mx.eval(l1, l2)
    p1 = np.array(l1[0, :3])
    p2 = np.array(l2[0, :3])
    check("PairwiseNLISystemOne (BertNLI) is permutation-equivariant over options",
          bool(np.allclose(p2, p1[[2, 0, 1]], atol=1e-5)))

    # 5b. Unprefixed base BertModel checkpoint (no bert. prefix, no classifier.*) + INT8 quantization
    with tempfile.TemporaryDirectory() as td:
        snap = pathlib.Path(td)
        (snap / "config.json").write_text(json.dumps({
            "hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4,
            "intermediate_size": 128, "vocab_size": 64, "max_position_embeddings": 32,
        }))
        ref_b = B_NLI.BertNLI(json.loads((snap / "config.json").read_text()))
        mx.eval(ref_b.parameters())
        # Export unprefixed HF BertModel weights (without classifier.*)
        flat = dict(M.nn.utils.tree_flatten(ref_b.parameters()))
        inv = {
            "word.weight": "embeddings.word_embeddings.weight",
            "position.weight": "embeddings.position_embeddings.weight",
            "token_type.weight": "embeddings.token_type_embeddings.weight",
            "emb_norm.weight": "embeddings.LayerNorm.weight",
            "emb_norm.bias": "embeddings.LayerNorm.bias",
            "pooler.weight": "pooler.dense.weight",
            "pooler.bias": "pooler.dense.bias",
            "layers.0.query.weight": "encoder.layer.0.attention.self.query.weight",
            "layers.0.query.bias": "encoder.layer.0.attention.self.query.bias",
            "layers.0.key.weight": "encoder.layer.0.attention.self.key.weight",
            "layers.0.key.bias": "encoder.layer.0.attention.self.key.bias",
            "layers.0.value.weight": "encoder.layer.0.attention.self.value.weight",
            "layers.0.value.bias": "encoder.layer.0.attention.self.value.bias",
            "layers.0.attn_out.weight": "encoder.layer.0.attention.output.dense.weight",
            "layers.0.attn_out.bias": "encoder.layer.0.attention.output.dense.bias",
            "layers.0.attn_norm.weight": "encoder.layer.0.attention.output.LayerNorm.weight",
            "layers.0.attn_norm.bias": "encoder.layer.0.attention.output.LayerNorm.bias",
            "layers.0.ff_in.weight": "encoder.layer.0.intermediate.dense.weight",
            "layers.0.ff_in.bias": "encoder.layer.0.intermediate.dense.bias",
            "layers.0.ff_out.weight": "encoder.layer.0.output.dense.weight",
            "layers.0.ff_out.bias": "encoder.layer.0.output.dense.bias",
            "layers.0.ff_norm.weight": "encoder.layer.0.output.LayerNorm.weight",
            "layers.0.ff_norm.bias": "encoder.layer.0.output.LayerNorm.bias",
        }
        mx.save_safetensors(str(snap / "model.safetensors"), {hf_k: flat[mlx_k] for mlx_k, hf_k in inv.items()})
        loaded_b, _, _ = B_NLI.load_from_dir(snap)
        loaded_b.eval()
        loaded_b.set_dtype(mx.float16)
        B_NLI.quantize(loaded_b, 8)
        lb_q, _ = TN.forward_questions(TN.PairwiseNLISystemOne(loaded_b, dropout=0.0), TN.collate_questions([row_a]))
        mx.eval(lb_q)
        check("BertNLI loads unprefixed base BERT (no classifier.*) and INT8 logits finite",
              bool(np.isfinite(np.array(lb_q[0, :3])).all()))

    tiny_mb_cfg = {"hidden_size": 64, "num_hidden_layers": 3, "num_attention_heads": 4,
                   "intermediate_size": 128, "vocab_size": 256, "global_attn_every_n_layers": 3,
                   "local_attention": 16, "global_rope_theta": 160000.0, "norm_eps": 1e-5,
                   "classifier_pooling": "mean", "id2label": {"0": "c", "1": "e", "2": "n"}}
    mb_model = TN.PairwiseNLISystemOne(MB_NLI.ModernBertNLI(tiny_mb_cfg), dropout=0.0)
    mb_model.eval()
    lmb, hmb = TN.forward_questions(mb_model, TN.collate_questions([row_a]))
    emb_esc = mb_model.escalate_logit(lmb, TN.collate_questions([row_a])["omask"], hmb)
    mx.eval(lmb, emb_esc)
    check("PairwiseNLISystemOne (ModernBertNLI 3-class) logits & escalation finite",
          bool(np.isfinite(np.array(lmb[0, :3])).all()) and bool(np.isfinite(float(emb_esc[0].item()))))
    mb_model.nli.set_dtype(mx.float16)
    MB_NLI.quantize(mb_model.nli, 48)
    lmb_q, _ = TN.forward_questions(mb_model, TN.collate_questions([row_a]))
    mx.eval(lmb_q)
    check("ModernBertNLI int48 quantization produces finite logits", bool(np.isfinite(np.array(lmb_q[0, :3])).all()))

    # 5b. Paired Noul (2 pairs) vs legacy single-pair Noul (1 pair) shift-invariance & backward compatibility
    noul_single_row = {
        "primitive": 0, "option_ids": ["yes", "no"],
        "pairs": [([1, 12, 13, 2, 20, 2], [0, 0, 0, 0, 1, 1])],
        "target": np.array([1.0, 0.0] + [0.0] * 10, np.float32), "split": 0.0, "pad_id": 0,
    }
    noul_paired_row = {
        "primitive": 0, "option_ids": ["yes", "no"],
        "pairs": [([1, 12, 13, 2, 20, 21, 2], [0, 0, 0, 0, 1, 1, 1]),
                  ([1, 12, 13, 2, 20, 22, 2], [0, 0, 0, 0, 1, 1, 1])],
        "target": np.array([1.0, 0.0] + [0.0] * 10, np.float32), "split": 0.0, "pad_id": 0,
    }
    b_noul = TN.collate_questions([noul_single_row, noul_paired_row])
    lg_noul, _ = TN.forward_questions(b_model, b_noul)
    mx.eval(lg_noul)
    # Single-pair Noul sets slot 1 == 0.0; paired Noul sets slot 1 from pair 1 margin (not forced to 0)
    check("collate_questions distinguishes legacy single-pair vs paired Noul",
          bool(b_noul["noul_single"].tolist() == [True, False])
          and abs(float(lg_noul[0, 1].item())) < 1e-6
          and bool(np.isfinite(np.array(lg_noul[1, :2])).all()))
    # Verify shift invariance of paired Noul softmax when classifier bias shifts
    p_before = np.array(mx.softmax(lg_noul[1, :2]))
    orig_bias = b_model.nli.classifier.bias
    b_model.nli.classifier.bias = orig_bias + mx.array([2.5, -2.5], dtype=orig_bias.dtype)
    lg_shifted, _ = TN.forward_questions(b_model, b_noul)
    mx.eval(lg_shifted)
    p_after = np.array(mx.softmax(lg_shifted[1, :2]))
    b_model.nli.classifier.bias = orig_bias
    check("paired Noul probabilities are shift-invariant to classifier bias",
          float(np.abs(p_before - p_after).max()) < 1e-5)

    class _SimpleHypTok:
        _vocab = {"Yes": 1001, "No": 1002}

        def encode(self, text: str):
            toks = [self._vocab.get(w, 100 + (sum(ord(c) * (i + 1) for i, c in enumerate(w)) % 500)) for w in text.split()]
            return type("_E", (), {"ids": [101] + toks + [102]})()

    long_q_txt = " ".join(f"qtok{i}" for i in range(120))
    htok = _SimpleHypTok()
    hyp_yes = TN.encode_option_hypothesis(htok, long_q_txt, "Yes", 101, 102, max_hyp=96)
    hyp_no = TN.encode_option_hypothesis(htok, long_q_txt, "No", 101, 102, max_hyp=96)
    check("encode_option_hypothesis preserves distinct Yes/No tokens on >96-token questions",
          len(hyp_yes) == 96 and len(hyp_no) == 96 and hyp_yes[-1] == 1001 and hyp_no[-1] == 1002)

    # 6. train_cross.build_prompt_and_spans bounds long question + option prefixes within MAX_TOKENS
    class _DummyEnc:
        def __init__(self, ids):
            self.ids = ids

    class _DummyTok:
        def encode(self, text: str):
            toks = [10 + (hash(w) % 1000) for w in text.split()]
            return _DummyEnc([TC.BOS_ID] + toks + [TC.EOS_ID])

    long_q = {
        "key": "long_choice", "primitive": "choice",
        "text": " ".join(f"qword{i}" for i in range(200)),
        "options": [{"id": f"opt_{k}", "text": " ".join(f"opt{k}w{i}" for i in range(120))} for k in range(10)],
    }
    long_req = {
        "request_id": "req-long-1",
        "observation": {"slots": [{"slot": "context", "text": " ".join(f"sit{i}" for i in range(200))}]},
        "questions": [long_q],
    }
    c_ids, c_spans = TC.build_prompt_and_spans(_DummyTok(), long_req, long_q, add_cues=False)
    check("train_cross bounds long question+options <= MAX_TOKENS with distinct non-EOS spans",
          len(c_ids) <= TC.MAX_TOKENS and c_ids[-1] == TC.EOS_ID
          and len(c_spans) == 10
          and all(0 < a < b < len(c_ids) - 1 for a, b in c_spans)
          and len(set(c_spans)) == 10
          and c_spans[-1][1] <= len(c_ids) - 65)
    raised = False
    try:
        TC.collate([{"ids": [0] * (TC.MAX_TOKENS + 1), "spans": [(1, 2)], "primitive": 1,
                     "target": np.zeros(TC.MAX_OPTIONS, np.float32), "split": 0.0}])
    except ValueError:
        raised = True
    check("train_cross.collate rejects sequences longer than MAX_TOKENS", raised)

    # 7. N1 SinglePassSystemOne: bounded spans, option-aware Focus, permutation-equivariant head, INT8 finite
    import train_single_pass as TSP

    sp_ids, sp_tt, sp_spans = TSP.build_single_pass_prompt(
        _DummyTok(), long_req, long_q, cls_id=TC.BOS_ID, sep_id=TC.EOS_ID, max_tokens=512, add_cues=False,
    )
    sep1 = sp_ids.index(TC.EOS_ID)
    check("train_single_pass bounds long prompt <= 512 with distinct spans in segment 0",
          len(sp_ids) <= 512 and len(sp_spans) == 10 and sp_tt[sep1] == 0 and sp_tt[sep1 + 1] == 1
          and all(0 < a < b <= sep1 for a, b in sp_spans) and len(set(sp_spans)) == 10)
    # Option-aware Focus surfaces persona/memory lines matching option IDs on generic-question keys (e.g. commit_flag)
    opt_focus_slots = {
        "persona": "Annie is calm.\nKnows:\n- annie warned about border stakes at dawn",
        "memory": "Walked slowly.",
    }
    opt_focus_q = {
        "key": "commit_flag", "primitive": "choice", "text": "Which flag should be committed?",
        "options": [{"id": "annie_warned_about_border", "text": "annie warned about border"}, {"id": "none", "text": "none"}],
    }
    fl_opt = TSP.extract_focus_lines_with_options(opt_focus_slots, opt_focus_q, max_lines=2, include_options=True)
    check("extract_focus_lines_with_options surfaces option-matched persona lines on commit_flag",
          any("border" in ln for ln in fl_opt))
    # Forward pass, option-span head permutation equivariance (note: full BERT is prompt-order-sensitive),
    # fixed-batch padding invariance, split-bilinear ANE equivalence, escalation parity, CDF-median, INT8
    sp_cfg = {"hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4,
              "intermediate_size": 128, "vocab_size": 64, "max_position_embeddings": 32}
    sp_nli = B_NLI.BertNLI(sp_cfg)
    sp_model = TSP.SinglePassSystemOne(sp_nli, hidden=32, dropout=0.0)
    sp_model.eval()
    sp_row = {
        "request_id": "sp-test-1", "key": "next_action", "role": "character",
        "option_ids": ["a", "b", "c"],
        "ids": [1, 10, 11, 12, 13, 14, 2, 20, 21, 2],
        "tt": [0, 0, 0, 0, 0, 0, 0, 1, 1, 1],
        "spans": [(1, 3), (3, 5), (5, 6)],
        "primitive": 1, "target": np.array([1.0, 0.0, 0.0] + [0.0] * 9, np.float32),
        "split": 0.0, "pad_id": 0,
    }
    sp_b = TSP.collate([sp_row])
    sp_lg, sp_pl = sp_model.forward_with_state(sp_b["ids"], sp_b["tt"], sp_b["mask"], sp_b["opt_pool"])
    sp_esc = sp_model.escalate_logit(sp_lg, sp_b["omask"], sp_pl)
    sp_row_perm = dict(sp_row, spans=[(5, 6), (1, 3), (3, 5)])
    sp_bp = TSP.collate([sp_row_perm])
    sp_lg_p, _ = sp_model.forward_with_state(sp_bp["ids"], sp_bp["tt"], sp_bp["mask"], sp_bp["opt_pool"])
    mx.eval(sp_lg, sp_esc, sp_lg_p)
    sp_l1 = np.array(sp_lg[0, :3])
    sp_l2 = np.array(sp_lg_p[0, :3])
    check("SinglePassSystemOne option-span head is permutation-equivariant and escalation finite",
          bool(np.isfinite(sp_l1).all()) and bool(np.isfinite(float(sp_esc[0].item())))
          and float(np.abs(sp_l1[[2, 0, 1]] - sp_l2).max()) < 1e-5)

    # Fixed-batch padding invariance (padded batch rows with zero mask/pool stay finite and don't affect valid rows)
    T_sp = int(sp_b["ids"].shape[1])
    pad_ids = np.zeros((5, T_sp), np.int32)
    pad_tt = np.zeros((5, T_sp), np.int32)
    pad_mask = np.zeros((5, T_sp), np.float32)
    pad_pool = np.zeros((5, TSP.MAX_OPTIONS, T_sp), np.float32)
    pad_ids[0] = np.array(sp_b["ids"][0])
    pad_tt[0] = np.array(sp_b["tt"][0])
    pad_mask[0] = np.array(sp_b["mask"][0])
    pad_pool[0] = np.array(sp_b["opt_pool"][0])
    sp_lg5, sp_pl5 = sp_model.forward_with_state(mx.array(pad_ids), mx.array(pad_tt), mx.array(pad_mask), mx.array(pad_pool))
    mx.eval(sp_lg5, sp_pl5)
    check("SinglePassSystemOne fixed-batch padding is finite and leaves valid rows invariant",
          bool(np.isfinite(np.array(sp_lg5)).all()) and bool(np.isfinite(np.array(sp_pl5)).all())
          and float(np.abs(np.array(sp_lg5[0, :3]) - sp_l1).max()) < 1e-5)

    # ANE split-bilinear decomposition equivalence: opt_fc1(cat([h_opt, h_cls, h_opt*h_cls])) == sum of 3 slices
    d_sp = sp_cfg["hidden_size"]
    h_enc = sp_model.nli.encode(sp_b["ids"], sp_b["tt"], sp_b["mask"]).astype(mx.float32)
    h_cls_sp = sp_model.cls_norm(sp_pl)
    h_opt_sp = sp_model.opt_norm(mx.matmul(sp_b["opt_pool"], h_enc))
    cls_exp_sp = mx.broadcast_to(h_cls_sp[:, None, :], h_opt_sp.shape)
    cat_out = sp_model.opt_fc1(mx.concatenate([h_opt_sp, cls_exp_sp, h_opt_sp * cls_exp_sp], axis=-1))
    w_fc1 = sp_model.opt_fc1.weight
    b_fc1 = sp_model.opt_fc1.bias
    split_out = (
        mx.matmul(h_opt_sp, w_fc1[:, 0:d_sp].T) + b_fc1
        + mx.matmul(h_cls_sp[:, None, :], w_fc1[:, d_sp:2 * d_sp].T)
        + mx.matmul(h_opt_sp * h_cls_sp[:, None, :], w_fc1[:, 2 * d_sp:3 * d_sp].T)
    )
    mx.eval(cat_out, split_out)
    check("SinglePassSystemOne ANE split-bilinear head matches concatenated Linear(3D->H)",
          float(np.abs(np.array(cat_out) - np.array(split_out)).max()) < 1e-5)

    # Escalation head NumPy mirror parity against SinglePassSystemOne.escalate_logit
    import math as _math
    z_np = sp_l1.astype(np.float64)
    z_np = z_np - z_np.max()
    p_np = np.exp(z_np) / np.exp(z_np).sum()
    ent_np = float(-(p_np * np.log(np.maximum(p_np, 1e-6))).sum() / _math.log(max(len(p_np), 2)))
    sp_sorted = np.sort(p_np)
    feat_np = np.concatenate([np.array([ent_np, sp_sorted[-1], sp_sorted[-1] - sp_sorted[-2]]), np.array(sp_pl[0], dtype=np.float64)])
    w1_np = np.array(sp_model.esc_fc1.weight, dtype=np.float64)
    b1_np = np.array(sp_model.esc_fc1.bias, dtype=np.float64)
    w2_np = np.array(sp_model.esc_fc2.weight, dtype=np.float64)
    b2_np = np.array(sp_model.esc_fc2.bias, dtype=np.float64)
    h_np = w1_np @ feat_np + b1_np
    h_gelu = 0.5 * h_np * (1.0 + np.vectorize(_math.erf)(h_np / _math.sqrt(2.0)))
    esc_np = float((w2_np @ h_gelu + b2_np).squeeze())
    check("SinglePassSystemOne escalation head matches NumPy export formula",
          abs(esc_np - float(sp_esc[0].item())) < 1e-5)

    # Score CDF-median decoding & L1-CDF ordinal monotonicity
    sc_row = {
        "request_id": "sc-1", "key": "trust_shift", "role": "character",
        "primitive": 2, "option_ids": ["-2", "-1", "0", "+1", "+2"],
    }
    # Target at level 2 ("0"); prediction puts 0.45 on level 0, 0.25 on level 2, 0.30 on level 3 -> argmax=0, CDF median=2
    p_sc = np.array([0.45, 0.0, 0.25, 0.30, 0.0], dtype=np.float64)
    lg_sc = np.zeros((1, TSP.MAX_OPTIONS), dtype=np.float64)
    lg_sc[0, :5] = np.log(np.maximum(p_sc, 1e-12))
    tg_sc = np.zeros((1, TSP.MAX_OPTIONS), dtype=np.float64)
    tg_sc[0, 2] = 1.0
    sc_m = TSP.score_from_logits(lg_sc, tg_sc, [sc_row])
    p_near = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
    p_far = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    l1_near = float(np.abs(np.cumsum(p_near) - np.cumsum(tg_sc[0, :5])).sum())
    l1_far = float(np.abs(np.cumsum(p_far) - np.cumsum(tg_sc[0, :5])).sum())
    check("SinglePassSystemOne Score CDF-median decoding and L1-CDF ordinality",
          abs(sc_m["score_mae"] - 0.0) < 1e-9 and abs(sc_m["score_mae_argmax"] - 2.0) < 1e-9 and l1_near < l1_far)

    sp_model.nli.set_dtype(mx.float16)
    B_NLI.quantize(sp_model.nli, 8)
    sp_lg_q, _ = sp_model.forward_with_state(sp_b["ids"], sp_b["tt"], sp_b["mask"], sp_b["opt_pool"])
    mx.eval(sp_lg_q)
    check("SinglePassSystemOne INT8 quantization produces finite logits", bool(np.isfinite(np.array(sp_lg_q[0, :3])).all()))

    # 7b. Choice/Noul option-order shuffle augmentation preserves length/tt/targets and never shuffles Score
    perm_ids, perm_spans, perm_tgt = TSP.permute_row_options(sp_row, [2, 0, 1])
    check("permute_row_options preserves length, prefix, suffix, spans, and target alignment",
          len(perm_ids) == len(sp_row["ids"])
          and perm_ids[0] == sp_row["ids"][0]
          and perm_ids[6:] == sp_row["ids"][6:]
          and [perm_ids[a:b] for a, b in perm_spans] == [[14], [10, 11], [12, 13]]
          and float(perm_tgt[1]) == 1.0 and float(perm_tgt.sum()) == 1.0)
    score_shuf_row = {
        "request_id": "sp-score-1", "key": "trust_shift", "role": "character",
        "option_ids": ["-2", "-1", "0", "+1", "+2"],
        "ids": [1, 10, 11, 12, 13, 14, 2, 20, 21, 2],
        "tt": [0, 0, 0, 0, 0, 0, 0, 1, 1, 1],
        "spans": [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6)],
        "primitive": 2,
        "target": np.array([0.0, 0.0, 1.0, 0.0, 0.0] + [0.0] * 7, np.float32),
        "split": 0.0, "pad_id": 0,
    }
    noul_shuf_row = {
        "request_id": "sp-noul-1", "key": "should_speak", "role": "character",
        "option_ids": ["yes", "no"],
        "ids": [1, 30, 31, 32, 2, 20, 21, 2],
        "tt": [0, 0, 0, 0, 0, 1, 1, 1],
        "spans": [(1, 2), (2, 4)],
        "primitive": 0,
        "target": np.array([1.0, 0.0] + [0.0] * 10, np.float32),
        "split": 0.0, "pad_id": 0,
    }
    shuf_rng = np.random.default_rng(7)
    score_unchanged = True
    choice_permuted = False
    noul_permuted = False
    for _ in range(25):
        b_shuf = TSP.collate([sp_row, noul_shuf_row, score_shuf_row], shuffle_rng=shuf_rng)
        ids_np = np.array(b_shuf["ids"])
        tgt_np = np.array(b_shuf["target"])
        if not np.array_equal(ids_np[2, :10], np.array(score_shuf_row["ids"], np.int32)):
            score_unchanged = False
        if not np.allclose(tgt_np[2, :5], score_shuf_row["target"][:5]):
            score_unchanged = False
        if not np.array_equal(ids_np[0, :10], np.array(sp_row["ids"], np.int32)):
            choice_permuted = True
        if not np.array_equal(ids_np[1, :8], np.array(noul_shuf_row["ids"], np.int32)):
            noul_permuted = True
    check("SinglePassSystemOne collate(shuffle_rng) shuffles Choice & Noul while keeping Score strictly ordinal",
          score_unchanged and choice_permuted and noul_permuted)

    # 7c. Step-matched eval schedule exact count & soft-target loader integrity validation
    check("build_eval_schedule delivers exact checkpoint count including terminal step",
          TSP.build_eval_schedule(100, 6) == {17, 33, 50, 67, 83, 100}
          and len(TSP.build_eval_schedule(10, 6)) == 6 and 10 in TSP.build_eval_schedule(10, 6)
          and TSP.build_eval_schedule(4, 6) == {1, 2, 3, 4})
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        ok_p = tdp / "ok.jsonl"
        ok_p.write_text(json.dumps({
            "request_id": "sp-test-1", "key": "next_action",
            "option_ids": ["a", "b", "c"], "probs": [0.2, 0.5, 0.3],
        }) + "\n")
        row_cp = dict(sp_row, target=sp_row["target"].copy())
        n_blended = TSP.load_and_blend_soft_targets([row_cp], ok_p, alpha=0.5)
        check("load_and_blend_soft_targets validates option_ids and blends probabilities",
              n_blended == 1 and np.allclose(row_cp["target"][:3], [0.6, 0.25, 0.15], atol=1e-5))
        bad_order_p = tdp / "bad_order.jsonl"
        bad_order_p.write_text(json.dumps({
            "request_id": "sp-test-1", "key": "next_action",
            "option_ids": ["c", "b", "a"], "probs": [0.2, 0.5, 0.3],
        }) + "\n")
        bad_dup_p = tdp / "bad_dup.jsonl"
        bad_dup_p.write_text(ok_p.read_text() + ok_p.read_text())
        bad_nan_p = tdp / "bad_nan.jsonl"
        bad_nan_p.write_text(json.dumps({
            "request_id": "sp-test-1", "key": "next_action",
            "option_ids": ["a", "b", "c"], "probs": [-0.1, 0.6, 0.5],
        }) + "\n")
        def _raises(fn) -> bool:
            try:
                fn()
                return False
            except ValueError:
                return True
        check("load_and_blend_soft_targets rejects bad option order, duplicates, negative probs, bad alpha, missing rows",
              _raises(lambda: TSP.load_and_blend_soft_targets([dict(sp_row, target=sp_row["target"].copy())], bad_order_p, 0.5))
              and _raises(lambda: TSP.load_and_blend_soft_targets([dict(sp_row, target=sp_row["target"].copy())], bad_dup_p, 0.5))
              and _raises(lambda: TSP.load_and_blend_soft_targets([dict(sp_row, target=sp_row["target"].copy())], bad_nan_p, 0.5))
              and _raises(lambda: TSP.load_and_blend_soft_targets([dict(sp_row, target=sp_row["target"].copy())], ok_p, 1.5))
              and _raises(lambda: TSP.load_and_blend_soft_targets([dict(sp_row, target=sp_row["target"].copy()), noul_shuf_row], ok_p, 0.5)))

        check("parse_role_mult / repeat_roles keep the requested role mix and reject mismatches",
              [r["role"] for r in TSP.repeat_roles([{"role": "character"}, {"role": "guide"}], {"character": 2, "guide": 1})]
              == ["character", "character", "guide"]
              and TSP.parse_role_mult(["character=2", "guide=3"]) == {"character": 2, "guide": 3}
              and _raises(lambda: TSP.parse_role_mult(["character=0"]))
              and _raises(lambda: TSP.parse_role_mult(["guide=1", "guide=2"]))
              and _raises(lambda: TSP.repeat_roles([{"role": "character"}], {"guide": 1})))
    check("train_nli.selection_value reads the requested metric",
          [TN.selection_value({"select": 1.0, "cv_temp_cal": {"select": 2.0, "character_select": 3.0}}, s)
           for s in ("raw_select", "cv_temp_select", "cv_char_select")] == [1.0, 2.0, 3.0])

    print("PASS" if not failures else f"{len(failures)} FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
