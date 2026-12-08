"""Convert E2B-S1's development situations and unanimous labels into decision requests and an answer key,
so the character role runs through the same evaluation harness as the four new roles.

  python3 datasets/e2b_s1_convert.py --e2b-s1 ../arkavo-agent/experiments/e2b-s1
  python3 datasets/e2b_s1_convert.py --e2b-s1 ../arkavo-agent/experiments/e2b-s1 \
      --stage2 ../arkavo-agent/experiments/e2b-s1/runs/stage2-v4-20261013

With --stage2 it also writes stage2-{train,heldout}.requests.jsonl and .targets.jsonl: the stage-2
training split (818 situations) and its held-out split (382), with Qwen teacher soft targets as
basis-point distributions. Questions the teacher marked ineligible keep `eligible: false`.

Writes datasets/e2b-s1/character.requests.jsonl, character.key.jsonl and provenance.json (all gitignored:
the situations are Game of Mods content, copied with provenance and never committed here).

Only the development split is read. The acceptance set is sealed (R11) and this script refuses any
other split. Split-vote questions (Kimi's 3 samples disagreed) get `ambiguity: contested` and
`unscored: true`: they have no trustworthy answer key and serve only escalation analysis.

The text rendering here is this repo's, not E2B-S1's `SystemOneRenderer`, so teacher results on these
requests are not directly comparable with E2B-S1's Kimi labelling prompts.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import subprocess
import uuid

HERE = pathlib.Path(__file__).resolve().parent
NAMESPACE = uuid.UUID("6f1d9a52-3c47-4d8e-9b0a-2e5c7f1a4b36")  # stable request ids across reruns

CONSUMERS = {
    "should_speak": "gom.NPCDialogueController", "ambient_topic": "gom.AmbientDialogueController",
    "trust_shift": "gom.GossipEngine", "should_update_goals": "gom.JourneyController",
    "goal_status": "gom.JourneyController", "commit_flag": "gom.FlagCommitter",
    "next_action": "gom.NPCBehaviour", "dialogue_intent": "gom.NPCDialogueController",
}


def lines(items, prefix="- "):
    return "\n".join(prefix + str(i) for i in items)


def slots_of(s: dict) -> list[dict]:
    w, p, j, m, c = s["world"], s["persona"], s["journey"], s["memory"], s["context"]
    world = f"{w['title']}. {w['summary']}" + (f" Phase: {w['phase']}." if w.get("phase") else "") \
        + (f" Location: {w['zone']}." if w.get("zone") else "")
    persona = [f"{p['name']}, a {p['temperament']} {p['archetype']}."]
    if p.get("hindrance"):
        persona.append(f"Hindrance: {p['hindrance']}.")
    persona.append("Goals:\n" + lines(p["goals"]))
    if p.get("knows"):
        persona.append("Knows:\n" + lines(p["knows"]))
    if p.get("does_not_know"):
        persona.append("Does not know:\n" + lines(p["does_not_know"]))
    if p.get("relationships"):
        persona.append("Relationships:\n" + lines(f"{r['target']}: {r['attitude']}" for r in p["relationships"]))
    if p.get("secrets"):
        persona.append("Secrets:\n" + lines(f"{x['description']} ({'revealed' if x['revealed'] else 'not revealed'})"
                                            for x in p["secrets"]))
    journey = ["Active flags: " + (", ".join(j["active_flags"]) or "none")]
    if j.get("goals"):
        journey.append("Player goals:\n" + lines(f"{g['id']} ({g['status']}): {g['text']}" for g in j["goals"]))
    memory = []
    for k in ("biography", "witnessed", "recalled", "gossip"):
        if m.get(k):
            memory.append(f"{k.capitalize()}:\n" + lines(m[k]))
    context = [f"Activity: {c['activity']}."]
    for k in ("player", "mood", "trust", "affinity"):
        if c.get(k):
            context.append(f"{k.capitalize()}: {c[k]}.")
    if "in_conversation" in c:
        context.append("In conversation with the player." if c["in_conversation"] else "Not in conversation.")
    if c.get("last_exchange"):
        context.append("Last exchange:\n" + lines(c["last_exchange"]))
    out = [("world", world, True), ("persona", "\n".join(persona), True), ("journey", "\n".join(journey), False),
           ("memory", "\n".join(memory) or "Nothing notable.", False), ("context", "\n".join(context), False)]
    return [{"slot": k, "text": t, "provenance": "synthetic", "static": st, "locale": "en"} for k, t, st in out]


def to_request(s: dict, i: int) -> tuple[dict, str]:
    rid = str(uuid.uuid5(NAMESPACE, s["id"]))
    questions = []
    for q in s["questions"]:
        opts = q.get("options") or q.get("levels")
        out_q = {"key": q.get("qid") or q["key"], "primitive": q["primitive"], "text": q["text"],
                 "decision_type": {"effect": "advisory_to_deterministic_code",
                                   "consumer": CONSUMERS.get(q["key"], "gom.Game")}}
        if q["primitive"] != "noul":
            out_q["options"] = [{"id": o["id"], "text": o["text"]} for o in opts]
            out_q["option_source"] = "authored"
        questions.append(out_q)
    return {
        "schema": "arkavo.cognition.decision-request/0.1", "request_id": rid,
        "consumer": {"app": "game-of-mods", "version": f"e2b-s1-{s['split']}", "device_class": "mac"},
        "subject": {"kind": "entity", "id": f"npc:{s['npc']}"},
        "clock": {"wall_unix_s": 1796688000, "sequence": i},
        "deadline": {"ms": 2000, "on_no_answer": "game_default"},
        "observation": {"slots": slots_of(s)},
        "questions": questions,
    }, rid


def to_bp(probabilities: list[float]) -> list[int]:
    raw = [p * 10000 for p in probabilities]
    bp = [int(x) for x in raw]
    for i in sorted(range(len(raw)), key=lambda i: raw[i] - bp[i], reverse=True)[: 10000 - sum(bp)]:
        bp[i] += 1
    return bp


def convert_stage2(stage2: pathlib.Path, out: pathlib.Path) -> dict:
    counts = {}
    for split, teacher_dir in (("train", "teacher-train"), ("heldout", "teacher-heldout")):
        situations = [json.loads(l) for l in (stage2 / "partition" / f"{split}.jsonl").read_text().splitlines() if l.strip()]
        targets = collections.defaultdict(list)
        for l in (stage2 / teacher_dir / "targets.jsonl").read_text().splitlines():
            if l.strip():
                t = json.loads(l)
                targets[t["situation"]].append(t)
        reqs, tgts = [], []
        for i, s in enumerate(situations):
            if s["split"] == "acceptance":
                raise SystemExit("refusing the sealed acceptance split")
            req, rid = to_request(s, i)
            reqs.append(req)
            tgts.append({"request_id": rid, "situation": s["id"], "principal": f"npc:{s['npc']}", "targets": [
                {"key": t["question"], "options": t["optionIds"], "distribution_bp": to_bp(t["probabilities"]) if t.get("probabilities") else None,
                 "votes": t["votes"], "eligible": t["eligible"]} for t in targets.get(s["id"], [])]})
        (out / f"stage2-{split}.requests.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in reqs))
        (out / f"stage2-{split}.targets.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tgts))
        counts[split] = {"situations": len(reqs), "targets": sum(len(t["targets"]) for t in tgts),
                         "eligible": sum(x["eligible"] for t in tgts for x in t["targets"]),
                         "targets_sha256": hashlib.sha256((stage2 / teacher_dir / "targets.jsonl").read_bytes()).hexdigest()}
    return counts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e2b-s1", type=pathlib.Path, required=True, help="arkavo-agent/experiments/e2b-s1")
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "e2b-s1")
    ap.add_argument("--stage2", type=pathlib.Path, help="arkavo-agent/experiments/e2b-s1/runs/stage2-v4-20261013")
    args = ap.parse_args()
    sit_path = args.e2b_s1 / "development" / "situations.jsonl"
    lab_path = args.e2b_s1 / "development" / "kimi-labels-unanimous.jsonl"
    situations = [json.loads(l) for l in sit_path.read_text().splitlines() if l.strip()]
    labels = {}
    for l in lab_path.read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            labels[(r["situation"], r["question"])] = r

    requests, keys = [], []
    for i, s in enumerate(situations):
        if s["split"] != "development":
            raise SystemExit(f"refusing split {s['split']!r}: only development may be read (acceptance is sealed)")
        req, rid = to_request(s, i)  # uuid5 ids: stable across reruns
        requests.append(req)
        kq = []
        for q in s["questions"]:
            qkey = q.get("qid") or q["key"]
            lab = labels.get((s["id"], qkey))
            if lab is None:
                continue
            unclear = bool(lab["unclear"])
            best = lab.get("preferred")
            acceptable = [best] if q["primitive"] == "noul" else list(lab.get("acceptable") or [best])
            entry = {"key": qkey, "best": best, "acceptable": acceptable,
                     "ambiguity": "contested" if unclear else "clear",
                     "rationale": f"E2B-S1 development label: {lab['note']}; votes {lab.get('votes')}"}
            if unclear:
                entry["unscored"] = True
            kq.append(entry)
        keys.append({"request_id": rid, "role": "character", "principal": f"npc:{s['npc']}",
                     "world": s["world"]["title"], "family": "e2b-s1-development", "situation": s["id"],
                     "questions": kq})

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "character.requests.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests))
    (args.out / "character.key.jsonl").write_text("".join(json.dumps(k, ensure_ascii=False) + "\n" for k in keys))
    stage2 = convert_stage2(args.stage2, args.out) if args.stage2 else None
    commit = subprocess.run(["git", "-C", str(args.e2b_s1), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    (args.out / "provenance.json").write_text(json.dumps({
        "source": "arkavo-agent experiments/e2b-s1/development", "arkavo_agent_commit": commit,
        "situations_sha256": sha(sit_path), "labels_sha256": sha(lab_path),
        "situations": len(requests), "questions": sum(len(k["questions"]) for k in keys),
        "unscored": sum(q.get("unscored", False) for k in keys for q in k["questions"]),
        "renderer": "cognition datasets/e2b_s1_convert.py (not E2B-S1 SystemOneRenderer)",
        "stage2": stage2,
        "note": "Game of Mods content: never commit. Acceptance split sealed (R11) and never read.",
    }, indent=2) + "\n")
    print(f"wrote {len(requests)} requests to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
