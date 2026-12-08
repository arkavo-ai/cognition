"""In-house clean synthetic-only binary NLI pretraining for MIT H=256 base (`microsoft/xtremedistil-l6-h256-uncased`).

Zero third-party NLI datasets (no ANLI, no SNLI, no MultiNLI, no FEVER). Generates a
100% synthetic binary entailment corpus (label 0 = entailment, label 1 = not_entailment)
covering six general reasoning families with multi-sentence distractors and hard
lexical-overlap negatives:
  1. Quantitative / arithmetic bounds (budgets, caps, durations, counts, distances)
  2. Policy / permission / negation & conditionals (`only if`, `unless`, revoked/unsigned)
  3. Goal / task state & evidence (`completed`, `failed`, `active`, `inconclusive`)
  4. Social / intent / trust-shift polarity (warm/helpful vs hostile/neutral/urgent)
  5. Temporal & causal ordering (`before`/`after`, `already`/`not yet`, `cancelled`)
  6. Entity attribute & multi-clause distractor grounding

Saves a clean MIT-licensed `best_nli.safetensors` checkpoint compatible with
`system-one/train_nli.py --repo microsoft/xtremedistil-l6-h256-uncased --init-nli-weights ...`.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import random
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bert_nli_mlx as B  # noqa: E402


NAMES = [
    "Avery", "Blake", "Camila", "Devon", "Elena", "Farah", "Gideon", "Hana",
    "Ibrahim", "Jules", "Kieran", "Lin", "Mateo", "Nadia", "Omar", "Priya",
    "Quinn", "Rohan", "Sora", "Tessa", "Uma", "Victor", "Wren", "Yuki",
]
ITEMS = [
    "license pack", "sensor kit", "audio bundle", "map archive", "supply crate",
    "repair module", "terrain mesh", "lighting rig", "lantern", "medical kit",
    "shipping manifest", "telemetry module", "tool voucher", "storage quota",
]
PLACES = [
    "north dock", "workshop", "ridge camp", "east corridor", "studio bay",
    "main lobby", "observatory", "warehouse", "control room", "courtyard",
]
DISTRACTORS = [
    "The morning weather forecast called for light clouds and mild wind.",
    "Two backup batteries sit labeled on the upper shelf near the door.",
    "A weekly inventory checklist was archived on Tuesday afternoon.",
    "The overhead lamp flickered briefly before stabilizing at normal brightness.",
    "Delivery trucks usually arrive around noon on odd-numbered days.",
    "Standard operating notes are kept in the binder beside the console.",
    "The hallway clock runs about thirty seconds ahead of network time.",
    "A spare cable coil hangs near the workbench by the west window.",
]


def _add_distractors(rng: random.Random, core_sentences: list[str], n_dist: int) -> str:
    sents = list(core_sentences)
    for d in rng.sample(DISTRACTORS, k=min(n_dist, len(DISTRACTORS))):
        pos = rng.randint(0, len(sents))
        sents.insert(pos, d)
    return " ".join(sents)


def gen_quant_pair(rng: random.Random) -> tuple[str, str, int, str]:
    who = rng.choice(NAMES)
    item = rng.choice(ITEMS)
    kind = rng.choice(["budget", "term", "stock", "distance", "age"])
    if kind == "budget":
        cap = rng.randint(10, 500) * 10
        cost = rng.randint(5, 600) * 10
        cur = rng.choice(["USD", "EUR", "GBP"])
        within = cost <= cap
        prem = _add_distractors(
            rng,
            [
                f"{who}'s remaining budget cap is {cap} {cur}.",
                f"The quoted price for the {item} is {cost} {cur}.",
            ],
            rng.randint(1, 3),
        )
        ask_within = rng.random() < 0.5
        if ask_within:
            hyp = rng.choice([
                f"The {item} fits within {who}'s budget.",
                f"The price does not exceed the budget cap.",
                f"{who} can afford the {item} under the current limit.",
            ])
            label = 0 if within else 1
        else:
            hyp = rng.choice([
                f"The {item} exceeds {who}'s budget limit.",
                f"The quoted price is above the allowed cap.",
                f"The offer is too expensive for the remaining budget.",
            ])
            label = 0 if (not within) else 1
    elif kind == "term":
        max_m = rng.choice([3, 6, 12, 24])
        req_m = rng.choice([1, 3, 6, 12, 18, 24, 36])
        ok = req_m <= max_m
        prem = _add_distractors(
            rng,
            [
                f"The contract authority permits terms up to {max_m} months.",
                f"The vendor proposes a {req_m}-month commitment for the {item}.",
            ],
            rng.randint(1, 2),
        )
        ask_ok = rng.random() < 0.5
        hyp = (
            f"The proposed term is allowed under the authority limit."
            if ask_ok
            else f"The proposed duration violates the maximum allowed months."
        )
        label = (0 if ok else 1) if ask_ok else (0 if not ok else 1)
    elif kind == "stock":
        have = rng.randint(0, 25)
        need = rng.randint(1, 25)
        enough = have >= need
        prem = _add_distractors(
            rng,
            [
                f"The {rng.choice(PLACES)} currently holds {have} units of the {item}.",
                f"{who}'s order requires {need} units immediately.",
            ],
            rng.randint(1, 2),
        )
        ask_ok = rng.random() < 0.5
        hyp = "Available inventory is sufficient to fulfill the order." if ask_ok else "There is a shortage of units for the order."
        label = (0 if enough else 1) if ask_ok else (0 if not enough else 1)
    elif kind == "distance":
        rng_m = rng.randint(2, 30)
        dist_m = rng.randint(1, 40)
        close = dist_m <= rng_m
        prem = _add_distractors(
            rng,
            [
                f"The sensor alert triggers within {rng_m} meters of the {rng.choice(PLACES)}.",
                f"{who} is currently measured at {dist_m} meters away.",
            ],
            rng.randint(1, 2),
        )
        ask_close = rng.random() < 0.5
        hyp = f"{who} is inside the alert range." if ask_close else f"{who} is outside the alert range."
        label = (0 if close else 1) if ask_close else (0 if not close else 1)
    else:
        min_age = rng.choice([13, 16, 18, 21])
        age = rng.randint(8, 35)
        ok = age >= min_age
        prem = _add_distractors(
            rng,
            [
                f"Access to this stream requires a minimum age of {min_age}.",
                f"The verified viewer profile lists an age of {age}.",
            ],
            rng.randint(1, 2),
        )
        ask_ok = rng.random() < 0.5
        hyp = "The viewer meets the age requirement." if ask_ok else "The viewer is under the required minimum age."
        label = (0 if ok else 1) if ask_ok else (0 if not ok else 1)
    return prem, hyp, label, "quant"


def gen_policy_pair(rng: random.Random) -> tuple[str, str, int, str]:
    who = rng.choice(NAMES)
    item = rng.choice(ITEMS)
    sig_ok = rng.random() < 0.6
    revoked = rng.random() < 0.35
    consent = rng.random() < 0.6
    permitted = sig_ok and (not revoked) and consent

    s1 = f"{who} holds a {'validly signed' if sig_ok else 'unsigned'} authorization token for the {item}."
    s2 = "The token was revoked earlier today." if revoked else "The token remains active and has not been revoked."
    s3 = "Explicit user consent is recorded." if consent else "No user consent has been granted."
    prem = _add_distractors(rng, [s1, s2, s3], rng.randint(1, 2))

    q_type = rng.choice(["allow", "block", "revoked", "consent"])
    if q_type == "allow":
        hyp = rng.choice([
            "The action is permitted under current authorization and consent.",
            "All policy prerequisites for execution are satisfied.",
        ])
        label = 0 if permitted else 1
    elif q_type == "block":
        hyp = rng.choice([
            "The policy gate must block or hold this action.",
            "At least one authorization or consent requirement is missing.",
        ])
        label = 0 if (not permitted) else 1
    elif q_type == "revoked":
        hyp = "The authorization token is currently revoked."
        label = 0 if revoked else 1
    else:
        hyp = "Explicit consent is present."
        label = 0 if consent else 1
    return prem, hyp, label, "policy"


def gen_goal_pair(rng: random.Random) -> tuple[str, str, int, str]:
    who = rng.choice(NAMES)
    place = rng.choice(PLACES)
    item = rng.choice(ITEMS)
    state = rng.choice(["completed", "failed", "active", "inconclusive"])
    templates = {
        "completed": [
            f"{who} delivered the {item} to the {place} and logged confirmation.",
            f"The retrieval of the {item} is finished; {who} signed off on the handoff.",
        ],
        "failed": [
            f"The {item} broke before reaching the {place}, so {who} abandoned the task.",
            f"The shipment was lost in transit and cannot be recovered.",
        ],
        "active": [
            f"{who} is halfway to the {place} carrying the {item} and expects to finish soon.",
            f"Work on the {item} is still underway with two steps remaining.",
        ],
        "inconclusive": [
            f"No one has heard from {who} since departure, and there is no report from the {place}.",
            f"Logs are missing, so it is unknown whether the {item} arrived.",
        ],
    }
    prem = _add_distractors(rng, [rng.choice(templates[state])], rng.randint(1, 3))
    asked = rng.choice(["completed", "failed", "active", "inconclusive"])
    hyps = {
        "completed": "The goal has been completed.",
        "failed": "The goal has failed.",
        "active": "The goal is still in progress.",
        "inconclusive": "There is not enough evidence to determine the goal outcome.",
    }
    label = 0 if asked == state else 1
    return prem, hyps[asked], label, "goal_state"


def gen_social_pair(rng: random.Random) -> tuple[str, str, int, str]:
    a, b = rng.sample(NAMES, 2)
    item = rng.choice(ITEMS)
    stance = rng.choice(["trust_more", "trust_less", "trust_same", "urgent", "routine"])
    templates = {
        "trust_more": [
            f"{b} kept their promise, returned the {item} early, and apologized for the earlier mix-up.",
            f"{b} stepped in to help {a} repair the {item} without asking for payment.",
        ],
        "trust_less": [
            f"{b} lied about taking the {item} and refused to return it when confronted by {a}.",
            f"{b} broke the agreement and tried to blame {a} in front of the group.",
        ],
        "trust_same": [
            f"{a} and {b} exchanged brief greetings in the corridor and discussed the weather.",
            f"{b} passed by the {rng.choice(PLACES)} without mentioning the {item}.",
        ],
        "urgent": [
            f"Smoke is rising from the {rng.choice(PLACES)} and the alarm is sounding loudly.",
            f"A heavy crate slipped off the shelf directly toward {b} in the {rng.choice(PLACES)}.",
        ],
        "routine": [
            f"The {rng.choice(PLACES)} is quiet; every instrument reads within normal operating range.",
            f"{b} is calmly reading notes at the desk with no unusual activity nearby.",
        ],
    }
    prem = _add_distractors(rng, [rng.choice(templates[stance])], rng.randint(1, 2))
    if stance in ("trust_more", "trust_less", "trust_same"):
        asked = rng.choice(["trust_more", "trust_less", "trust_same"])
        hyps = {
            "trust_more": f"{a}'s trust in {b} should increase.",
            "trust_less": f"{a}'s trust in {b} should decrease.",
            "trust_same": f"{a}'s trust in {b} should remain unchanged.",
        }
        label = 0 if asked == stance else 1
        hyp = hyps[asked]
    else:
        ask_urgent = rng.random() < 0.5
        hyp = (
            "Immediate attention or notification is warranted."
            if ask_urgent
            else "The situation is routine and requires no urgent intervention."
        )
        label = (0 if stance == "urgent" else 1) if ask_urgent else (0 if stance == "routine" else 1)
    return prem, hyp, label, "social_risk"


def gen_temporal_pair(rng: random.Random) -> tuple[str, str, int, str]:
    who = rng.choice(NAMES)
    e1, e2 = rng.sample(["inspection", "handoff", "calibration", "backup", "briefing", "departure"], 2)
    e1_first = rng.random() < 0.5
    if e1_first:
        s = rng.choice([
            f"{who} completed the {e1} before starting the {e2}.",
            f"First {who} ran the {e1}; afterward they moved on to the {e2}.",
            f"The {e2} took place only after the {e1} had finished.",
        ])
    else:
        s = rng.choice([
            f"{who} completed the {e2} before starting the {e1}.",
            f"The {e1} happened after the {e2} concluded.",
        ])
    prem = _add_distractors(rng, [s], rng.randint(1, 2))
    ask_e1_first = rng.random() < 0.5
    hyp = f"The {e1} happened before the {e2}." if ask_e1_first else f"The {e2} happened before the {e1}."
    label = 0 if (e1_first == ask_e1_first) else 1
    return prem, hyp, label, "temporal"


def gen_entity_pair(rng: random.Random) -> tuple[str, str, int, str]:
    a, b = rng.sample(NAMES, 2)
    p1, p2 = rng.sample(PLACES, 2)
    i1, i2 = rng.sample(ITEMS, 2)
    prem = _add_distractors(
        rng,
        [
            f"{a} is stationed in the {p1} with the {i1}.",
            f"{b} is stationed in the {p2} with the {i2}.",
        ],
        rng.randint(1, 2),
    )
    is_pos = rng.random() < 0.5
    if is_pos:
        hyp = rng.choice([
            f"{a} has the {i1} at the {p1}.",
            f"{b} is located in the {p2}.",
            f"The {i2} is currently with {b}.",
        ])
        label = 0
    else:
        # Hard entity-swap contradiction (100% lexical overlap!)
        hyp = rng.choice([
            f"{a} has the {i2} at the {p1}.",
            f"{b} is located in the {p1}.",
            f"The {i1} is currently with {b}.",
        ])
        label = 1
    return prem, hyp, label, "entity_swap"


GENERATORS = [
    gen_quant_pair,
    gen_policy_pair,
    gen_goal_pair,
    gen_social_pair,
    gen_temporal_pair,
    gen_entity_pair,
]


def build_dataset(n_total: int, seed: int) -> list[tuple[str, str, int, str]]:
    rng = random.Random(seed)
    rows = []
    for i in range(n_total):
        gen = GENERATORS[i % len(GENERATORS)]
        rows.append(gen(rng))
    rng.shuffle(rows)
    return rows


def tokenize_pairs(rows: list[tuple[str, str, int, str]], tok, max_tokens: int = 192) -> list[dict]:
    cls_id = tok.token_to_id("[CLS]")
    sep_id = tok.token_to_id("[SEP]")
    out = []
    for prem, hyp, label, fam in rows:
        p_ids = tok.encode(prem).ids
        if p_ids and p_ids[0] == cls_id:
            p_ids = p_ids[1:]
        if p_ids and p_ids[-1] == sep_id:
            p_ids = p_ids[:-1]
        h_ids = tok.encode(hyp).ids
        if h_ids and h_ids[0] == cls_id:
            h_ids = h_ids[1:]
        if h_ids and h_ids[-1] == sep_id:
            h_ids = h_ids[:-1]
        h_ids = h_ids[:64]
        p_ids = p_ids[: max(1, max_tokens - len(h_ids) - 3)]
        ids = [cls_id] + p_ids + [sep_id] + h_ids + [sep_id]
        tt = [0] * (len(p_ids) + 2) + [1] * (len(h_ids) + 1)
        out.append({"ids": ids, "tt": tt, "label": label, "family": fam})
    return out


def collate(batch: list[dict], pad_id: int = 0) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    mlen = max(len(r["ids"]) for r in batch)
    n = len(batch)
    ids = np.full((n, mlen), pad_id, dtype=np.int32)
    tt = np.zeros((n, mlen), dtype=np.int32)
    mask = np.zeros((n, mlen), dtype=np.int32)
    labels = np.array([r["label"] for r in batch], dtype=np.int32)
    for i, r in enumerate(batch):
        L = len(r["ids"])
        ids[i, :L] = r["ids"]
        tt[i, :L] = r["tt"]
        mask[i, :L] = 1
    return mx.array(ids), mx.array(tt), mx.array(mask), mx.array(labels)


def eval_nli(model: B.BertNLI, rows: list[dict], batch_size: int = 64) -> dict[str, Any]:
    model.eval()
    correct = 0
    total_loss = 0.0
    by_fam: dict[str, list[int]] = collections.defaultdict(list)
    for i in range(0, len(rows), batch_size):
        sub = rows[i : i + batch_size]
        ids, tt, mask, y = collate(sub)
        logits = model(ids, tt, mask).astype(mx.float32)
        loss = nn.losses.cross_entropy(logits, y, reduction="sum")
        preds = mx.argmax(logits, axis=-1)
        mx.eval(loss, preds)
        total_loss += float(loss.item())
        p_np = np.array(preds)
        for r, p in zip(sub, p_np):
            ok = int(p == r["label"])
            correct += ok
            by_fam[r["family"]].append(ok)
    return {
        "acc": round(correct / max(1, len(rows)), 4),
        "nll": round(total_loss / max(1, len(rows)), 4),
        "by_family": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_fam.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="microsoft/xtremedistil-l6-h256-uncased")
    ap.add_argument("--n-train", type=int, default=24000)
    ap.add_argument("--n-val", type=int, default=2400)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--out", default="experiments/week2-h256-2026-12-12/runs/synth-nli-pretrain")
    args = ap.parse_args()

    mx.random.seed(args.seed)
    rng_np = np.random.default_rng(args.seed)
    model, cfg, snap = B.load(args.repo, dtype=mx.float32)
    tok = B.tokenizer(snap)

    tr_rows = tokenize_pairs(build_dataset(args.n_train, args.seed), tok)
    va_rows = tokenize_pairs(build_dataset(args.n_val, args.seed + 99991), tok)

    opt = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)

    def loss_fn(m: B.BertNLI, ids, tt, mask, y):
        return nn.losses.cross_entropy(m(ids, tt, mask).astype(mx.float32), y, reduction="mean")

    lag = nn.value_and_grad(model, loss_fn)
    steps_per_epoch = math.ceil(len(tr_rows) / args.batch)
    total_steps = args.epochs * steps_per_epoch
    warmup = max(1, int(0.1 * total_steps))
    step = 0

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_nll = float("inf")
    t0 = time.time()
    history = []

    for ep in range(args.epochs):
        t_ep = time.time()
        model.train()
        order = rng_np.permutation(len(tr_rows))
        for i in range(0, len(order), args.batch):
            step += 1
            if step <= warmup:
                lr = args.lr * (step / warmup)
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            opt.learning_rate = lr
            batch = [tr_rows[j] for j in order[i : i + args.batch]]
            ids, tt, mask, y = collate(batch)
            _, grads = lag(model, ids, tt, mask, y)
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state)
            if step % 50 == 0:
                mx.clear_cache()

        val = eval_nli(model, va_rows)
        history.append({"epoch": ep, "val": val, "sec": round(time.time() - t_ep, 1)})
        print(f"epoch {ep} ({time.time() - t_ep:.1f}s) | synth-NLI val acc={val['acc']:.4f} nll={val['nll']:.4f} | {val['by_family']}", flush=True)
        if val["nll"] < best_nll:
            best_nll = val["nll"]
            model.save_weights(str(out_dir / "best_nli.safetensors"))

    summary = {
        "repo": args.repo,
        "licence": "MIT (100% synthetic in-house NLI corpus, zero third-party NLI data)",
        "n_train": args.n_train,
        "n_val": args.n_val,
        "epochs": args.epochs,
        "seed": args.seed,
        "best_val_nll": best_nll,
        "seconds": round(time.time() - t0, 1),
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved clean MIT synthetic-NLI checkpoint to {out_dir / 'best_nli.safetensors'} ({summary['seconds']}s)")


if __name__ == "__main__":
    main()
