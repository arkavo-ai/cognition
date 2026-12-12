"""Python side of the Swift single-pass (N1) parity checks.

  - `fixtures`: committed golden prompts (token ids, types, option spans) from the tracked `eval-new-roles`
    requests plus synthetic edge cases. Carries only the vocabulary entries those prompts can touch.
  - `cases`:    local-only file with `stage2-heldout` requests, golden prompts and Python Core ML outputs.
    Held-out text must not be committed, so write this outside the repository.
  - `compare`:  aggregate a Swift run against that file and the run's MLX INT8 predictions.

Usage (fixtures need no Core ML):
  uv run --python 3.12 --with mlx --with numpy --with tokenizers --with huggingface_hub \\
      python3 system-one/single_pass_parity.py fixtures
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import bert_nli_mlx as B  # noqa: E402
import train_single_pass as TSP  # noqa: E402
from gen_premise_parity_fixtures import adversarial_edge_cases  # noqa: E402
from render import options_of  # noqa: E402

REPO = "microsoft/xtremedistil-l6-h256-uncased"
FIXTURE = ROOT / "apple/Tests/ArkavoCognitionCoreTests/Fixtures/single_pass_golden.json"
ROLES = ("business", "guardian", "guide", "companion")
HELD_REQ = ROOT / "datasets/e2b-s1/stage2-heldout.requests.jsonl"
TARGETS = ROOT / "datasets/e2b-s1/stage2-heldout-ergo-dat.targets.jsonl"


def _snapshot() -> pathlib.Path:
    from huggingface_hub import snapshot_download

    return pathlib.Path(snapshot_download(REPO, allow_patterns=["config.json", "vocab.txt", "tokenizer.json"]))


def _read(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def golden_request(tok, req: dict[str, Any], max_tokens: int) -> dict[str, Any]:
    """One request in the shape the Swift tests and bench read, with the expected prompt per question."""
    cls_id, sep_id = tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")
    questions = []
    for q in req["questions"]:
        ids, tt, spans = TSP.build_single_pass_prompt(tok, req, q, cls_id, sep_id, max_tokens=max_tokens)
        questions.append({
            "key": q["key"], "primitive": q["primitive"], "text": q.get("text") or "",
            "options": [{"id": o, "text": t} for o, t in options_of(q)],
            "expected_ids": ids, "expected_segment_a": tt.index(1), "expected_spans": [list(s) for s in spans],
        })
    return {"request_id": req["request_id"], "max_tokens": max_tokens, "observation": req["observation"], "questions": questions}


def edge_requests() -> list[dict[str, Any]]:
    """Prompt-specific edge cases on top of the shared premise-builder ones."""
    choice = {"primitive": "choice", "options": [{"id": "wait_here", "text": "Wait here"}, {"id": "go", "text": "Inspect the chronometer warranty"}]}
    out = []
    for name, req, q, _ in adversarial_edge_cases():
        out.append({"request_id": name, "observation": req["observation"], "questions": [{**choice, **q}]})
    words = "Seller insists chronometer warranty expires tomorrow; inspect beacon alpha. "
    out.append({
        "request_id": "edge_truncation",
        "observation": {"slots": [{"slot": "memory", "text": words * 60}, {"slot": "persona", "text": "Guarded.\nInspects every chronometer warranty twice"}]},
        "questions": [
            {"key": "long_question", "text": "Does the long question " + "keep going and " * 60 + "end?", "primitive": "noul"},
            {"key": "twelve_options", "text": "Pick one.", "primitive": "choice",
             "options": [{"id": f"option_{i}", "text": words * 3} for i in range(12)]},
            {"key": "trust_shift", "text": "", "primitive": "score", "options": [{"id": s, "text": t} for s, t in (
                ("less", "Less"), ("same", " same "), ("more", "Inspects the chronometer more"))]},
        ],
    })
    out.append({
        "request_id": "edge_unicode_tokenization",
        "observation": {"slots": [{"slot": "context", "text": (
            "Café NAÏVE ÅNGSTRÖM İstanbul ß ﬁne été 5°C → €30 ½ ™ 東京タワー 한국어 "
            "zero​width soft­hyphen nbsp here tab\tvt\x0bff\x0c � “quotes” — dash… 🚀👩‍👩‍👧 "
            + "x" * 101 + " " + "y" * 100)}]},
        "questions": [{**choice, "key": "unicode", "text": "Où est le café?"}],
    })
    return out


def cmd_fixtures(args: argparse.Namespace) -> int:
    snap = _snapshot()
    tok = B.tokenizer(snap)
    reqs = [golden_request(tok, r, 320) for r in edge_requests()]
    reqs.append(golden_request(tok, next(r for r in edge_requests() if r["request_id"] == "edge_truncation"), 512))
    for version in ("v0", "v1"):
        for role in ROLES:
            reqs += [golden_request(tok, r, 320) for r in _read(ROOT / f"datasets/eval-new-roles-{version}/{role}.requests.jsonl")[:2]]

    # WordPiece depends on which entries are absent as well as present, so keep every entry that occurs as a
    # substring of any normalized input word. Dropping the rest cannot change a longest match.
    norm = tok.normalizer.normalize_str
    text = norm("\n".join([
        json.dumps(reqs, ensure_ascii=False), json.dumps(reqs, ensure_ascii=False).replace("_", " ").replace("\\n", "\n"),
        "Question: Options: Checks: Focus: Context: Observation: Journey: Facts: Persona: Memory: World: Entity Perceived History",
        "amount exceeds within budget of by negotiate band above seller latest price owner ceiling local_hour is inside outside "
        "quiet hours strike_count reaches below ban_review_threshold dwell_s finished still reading panel vs s -> = % at in",
    ]))
    vocab = {t: i for t, i in tok.get_vocab().items() if t.startswith("[") and t.endswith("]") and len(t) > 2 and "unused" not in t
             or t.removeprefix("##") in text}
    used = {i for r in reqs for q in r["questions"] for i in q["expected_ids"]}
    missing = used - set(vocab.values())
    if missing:
        raise ValueError(f"fixture vocabulary is missing ids {sorted(missing)[:10]}")
    args.out.write_text(json.dumps({"vocab": dict(sorted(vocab.items(), key=lambda kv: kv[1])), "requests": reqs},
                                   ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {len(reqs)} requests, {sum(len(r['questions']) for r in reqs)} prompts, {len(vocab)} vocab entries -> {args.out}")
    return 0


def cmd_cases(args: argparse.Namespace) -> int:
    import coremltools as ct

    if args.out.resolve().is_relative_to(ROOT):
        raise ValueError("held-out cases must be written outside the repository")
    manifest = json.loads((args.pack / "manifest.json").read_text())
    T, batch = manifest["seq_len"], manifest["fixed_batch"]
    tok = B.tokenizer(_snapshot())
    model = ct.models.MLModel(str(args.pack / manifest["package"]), compute_units=ct.ComputeUnit.CPU_AND_NE)
    reqs = [golden_request(tok, r, T) for r in _read(HELD_REQ)]
    for r in reqs:
        for start in range(0, len(r["questions"]), batch):
            qs = r["questions"][start: start + batch]
            ids = np.full((batch, T), tok.token_to_id("[PAD]"), np.int32)
            tt, mask = np.zeros((batch, T), np.int32), np.zeros((batch, T), np.float32)
            pool = np.zeros((batch, TSP.MAX_OPTIONS, T), np.float32)
            for i, q in enumerate(qs):
                n = len(q["expected_ids"])
                ids[i, :n], mask[i, :n], tt[i, q["expected_segment_a"]: n] = q["expected_ids"], 1.0, 1
                for k, (a, b) in enumerate(q["expected_spans"]):
                    pool[i, k, a:b] = 1.0 / (b - a)
            out = model.predict({"input_ids": ids, "token_type_ids": tt, "attention_mask": mask, "opt_pool": pool})
            for i, q in enumerate(qs):
                q["python_logits"] = [float(x) for x in np.asarray(out["logits"])[i, : len(q["options"])]]
    args.out.write_text(json.dumps({"requests": reqs}, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(reqs)} requests, {sum(len(r['questions']) for r in reqs)} questions -> {args.out}")
    return 0


def _probs(logits: list[float], temp: float) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / temp
    p = np.exp(z - z.max())
    return p / p.sum()


def cmd_compare(args: argparse.Namespace) -> int:
    """Swift output rows: {request_id, key, choice, probs: {id: p}, escalate_p, prompt_exact}."""
    manifest = json.loads((args.pack / "manifest.json").read_text())
    temps = manifest["temps_by_prim"]
    swift = {(r["request_id"], r["key"]): r for r in json.loads(args.swift.read_text())["rows"]}
    run_dir = pathlib.Path(manifest["source_run"])
    mlx = {(r["request_id"], r["key"]): r for r in _read(run_dir / "heldout-predictions-int8.jsonl") if "header" not in r}
    # The MLX file covers all five held-out roles and only questions with an eligible target. Anything else missing
    # would shrink the denominator of the 98% gate, so it is an error.
    eligible = {(r["request_id"], t["key"]) for r in _read(args.targets) for t in r.get("targets", []) if t["eligible"]}
    cases = {(r["request_id"], q["key"]) for r in json.loads(args.cases.read_text())["requests"] for q in r["questions"]}
    if missing := (cases & eligible) - mlx.keys():
        raise ValueError(f"{len(missing)} eligible questions have no MLX prediction")
    n = same_core = same_choice = exact = n_mlx = same_mlx = same_py_mlx = 0
    prob_diff, esc_diff = [], []
    for r in json.loads(args.cases.read_text())["requests"]:
        for q in r["questions"]:
            key = (r["request_id"], q["key"])
            s = swift.pop(key)
            ids = [o["id"] for o in q["options"]]
            sp = np.array([s["probs"][i] for i in ids])
            py = _probs(q["python_logits"], temps[q["primitive"]])
            raw = _probs(q["python_logits"], 1.0)
            answer = int(np.searchsorted(np.cumsum(raw), 0.5 - 1e-9)) if q["primitive"] == "score" else int(raw.argmax())
            n += 1
            exact += bool(s["prompt_exact"])
            same_core += int(sp.argmax() == py.argmax())
            same_choice += int(s["choice"] == ids[answer])
            prob_diff.append(float(np.abs(sp - py).max()))
            if key in mlx:
                ref = np.array([mlx[key]["distribution_bp"][i] for i in ids])
                n_mlx += 1
                same_mlx += int(sp.argmax() == ref.argmax())
                same_py_mlx += int(py.argmax() == ref.argmax())
                esc_diff.append(abs(s["escalate_p"] - mlx[key]["escalate_p"]))
    if swift:
        raise ValueError(f"{len(swift)} Swift rows match no case")
    out = {
        "pack": manifest["package"], "weights_sha256": manifest["weights_sha256"], "split": "stage2-heldout (zero dev reads)",
        "questions": n,
        "1_prompt_exact": {"count": exact, "rate": round(exact / n, 4)},
        "2_swift_vs_python_same_coreml_package": {
            "top1": round(same_core / n, 4), "decoded_answer": round(same_choice / n, 4),
            "max_prob_diff_median": round(float(np.median(prob_diff)), 6), "max_prob_diff_max": round(float(np.max(prob_diff)), 6)},
        "3_swift_coreml_vs_mlx_int8": {
            "questions": n_mlx, "top1": round(same_mlx / n_mlx, 4), "python_coreml_top1": round(same_py_mlx / n_mlx, 4),
            "escalate_p_diff_median": round(float(np.median(esc_diff)), 4), "gate_0_98_pass": same_mlx / n_mlx >= 0.98},
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fixtures")
    p.add_argument("--out", type=pathlib.Path, default=FIXTURE)
    p.set_defaults(fn=cmd_fixtures)
    p = sub.add_parser("cases")
    p.add_argument("--pack", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.set_defaults(fn=cmd_cases)
    p = sub.add_parser("compare")
    for flag in ("--pack", "--cases", "--swift", "--out"):
        p.add_argument(flag, type=pathlib.Path, required=True)
    p.add_argument("--targets", type=pathlib.Path, default=TARGETS)
    p.set_defaults(fn=cmd_compare)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
