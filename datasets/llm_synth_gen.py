"""Author diverse, balanced Game of Mods and 4-new-role decision requests with Amazon Ergo on AkashML.

  HF_TOKEN=... uv run --with 'jsonschema>=4.23,<5' python datasets/llm_synth_gen.py \\
      --mode gom --count 1000 --workers 6 --resume \\
      --gom-train datasets/e2b-s1/stage2-train.requests.jsonl \\
      --out datasets/e2b-s1/rebalanced/gom-llm-train.requests.jsonl

Authoring uses Amazon-FMR/Ergo:akashml (ToS-verified for training in datasets/licences.md).
The authoring hint is NEVER stored in the DecisionRequest; labels are produced in a separate
independent K=3 pass via evaluation/decision_eval/run.py.

Privacy & contamination rules:
- Contains zero Game of Mods lore: NPCs/worlds/goals/flags are read only from --gom-train at runtime.
- Refuses any development or acceptance split input.
- Validates every emitted request against datasets/schema/decision-request.schema.json.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import pathlib
import random
import re
import sys
import time
import urllib.error
import urllib.request
import uuid

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "schema"))
import synth_gen as SG  # noqa: E402
import validate as contract  # noqa: E402

LLM_NS = uuid.UUID("c4b1e820-6f3d-4a91-9e12-71a0b34c8819")
HF_URL = "https://router.huggingface.co/v1/chat/completions"

GOM_FLAVOR_SCHEDULE: list[tuple[str, str, int]] = [
    # trust_shift (240): cover full 5-point scale so ordinal Score head sees clear shifts in both directions
    ("trust_shift", "much_less — player clearly betrays, threatens, mocks harshly, or violates a core boundary of the character", 44),
    ("trust_shift", "less — player is dismissive, intrusive, impatient, or pushes past a line causing noticeable friction", 52),
    ("trust_shift", "same — routine, guarded, or neutral exchange where trust neither rises nor falls", 48),
    ("trust_shift", "more — player shows genuine empathy, honesty, patience, or insight that earns warmer respect", 56),
    ("trust_shift", "much_more — profound moment of vulnerability, solidarity, or earned breakthrough that deepens trust strongly", 40),
    # should_speak (180): 50/50 split fixing stage2-train's 11% yes skew
    ("should_speak", "yes — character is NOT in conversation yet, and clearly has a compelling reason to speak up unprompted (urgent warning, warm greeting to approaching player, pressing observation, or offering a clue)", 90),
    ("should_speak", "no — character is NOT in conversation, and would stay quiet (distant player, absorbed in delicate task, guarded/cool, or peaceful silence)", 90),
    # dialogue_intent (180): 30 each across all 6 intents (fixes 34% deflect / 4% warn skew)
    ("dialogue_intent", "inform — character is about to tell the player something genuinely useful or factual", 30),
    ("dialogue_intent", "ask — character is about to ask the player a direct, meaningful question", 30),
    ("dialogue_intent", "warn — character is about to warn the player about a risk, boundary, or mistake", 30),
    ("dialogue_intent", "deflect — character is evasive, guarded, and trying to steer away from a sensitive topic", 30),
    ("dialogue_intent", "joke — character uses dry humour, banter, or playful teasing to lighten the mood", 30),
    ("dialogue_intent", "plead — character urgently asks the player for help, mercy, or intervention", 30),
    # goal_status (140): 35 each across active, completed, failed, inconclusive
    ("goal_status", "active — the named player goal is clearly still underway and not finished yet", 35),
    ("goal_status", "completed — the exchange and witnessed events show the named player goal has just been clearly achieved", 35),
    ("goal_status", "failed — the exchange or events show the named player goal has clearly failed or been ruined", 35),
    ("goal_status", "inconclusive — there is not enough evidence in the scene to tell whether the goal succeeded or failed", 35),
    # commit_flag (100): 56 earned beat / 44 none
    ("commit_flag", "earned — the last exchange clearly fulfills the specific story beat listed below", 56),
    ("commit_flag", "none — the exchange is interesting dialogue but does NOT fulfill any of the listed story beats", 44),
    # next_action (100): balanced across all 6 options
    ("next_action", "keep_talking — mid-conversation with natural momentum to keep talking", 22),
    ("next_action", "continue_routine — conversation has wound down or character is not in conversation and returns to routine work", 18),
    ("next_action", "end_conversation — character politely wraps up and closes the conversation", 16),
    ("next_action", "walk_away — tension peaks and character is about to walk away abruptly", 14),
    ("next_action", "lead — character invites the player to follow them to a specific spot", 15),
    ("next_action", "give_item — character is about to hand the player a physical token, note, key, or object", 15),
    # ambient_topic (60): 15 each (Not in conversation)
    ("ambient_topic", "gossip — character is not talking to the player and is inclined to pass on something they heard to another nearby character", 15),
    ("ambient_topic", "chore — character is not talking to the player and would remark to a bystander about the task they are doing", 15),
    ("ambient_topic", "greeting — character is not talking to the player and would offer a simple greeting to a nearby character", 15),
    ("ambient_topic", "none — character is absorbed or solitary and would not start a conversation with anyone", 15),
]


def _load_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    env_path = HERE.parent / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if line.startswith("HF_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    hf_tok = pathlib.Path.home() / ".cache" / "huggingface" / "token"
    if hf_tok.exists():
        t = hf_tok.read_text().strip()
        if t:
            return t
    raise SystemExit("HF_TOKEN not found in environment, .env, or ~/.cache/huggingface/token")


def _call_author(token: str, model: str, system: str, user: str, max_tokens: int = 1600, temperature: float = 0.85) -> tuple[dict | None, dict]:
    payload: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
    }
    req = urllib.request.Request(
        HF_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                chunks = []
                deadline = time.monotonic() + 65.0
                while True:
                    if time.monotonic() > deadline:
                        raise TimeoutError("wall-clock read deadline exceeded (65s)")
                    chunk = resp.read(16384)
                    if not chunk:
                        break
                    chunks.append(chunk)
                body = json.loads(b"".join(chunks).decode("utf-8"))
            usage = body.get("usage") or {}
            usage["ms"] = int((time.monotonic() - t0) * 1000)
            msg = (body.get("choices") or [{}])[0].get("message") or {}
            content = (msg.get("content") or "").strip()
            if not content:
                return None, {**usage, "error": "empty content"}
            m = re.search(r"\{.*\}", content, re.S)
            if not m:
                return None, {**usage, "error": "no json object"}
            return json.loads(m.group(0)), usage
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(min(15.0, 2.0 * (2 ** attempt) + random.random()))
                continue
            return None, {"error": f"HTTP {e.code}"}
        except Exception as e:
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))
                continue
            return None, {"error": str(e)}
    return None, {"error": "exhausted retries"}


GOM_SYSTEM = (
    "You write concise, vivid, literary interactive-fiction game states in strict JSON. "
    "Stay faithful to the character's voice, persona, and world. Every dialogue exchange must feel "
    "natural, specific, and varied — never repeat stock phrases or mention game-mechanics labels directly. "
    "Return ONLY valid JSON."
)


def _author_gom_pair(token: str, model: str, npc: dict, key: str, flavor: str,
                     chosen_goal: tuple[str, str] | None, chosen_flag: tuple[str, str] | None,
                     seed_idx: int) -> tuple[list[dict], dict]:
    in_conv_req = key not in ("should_speak", "ambient_topic")
    extra_ctx = ""
    if key == "goal_status" and chosen_goal:
        extra_ctx = f"\nTarget player goal being evaluated: {chosen_goal[0]}: {chosen_goal[1]}"
    elif key == "commit_flag" and chosen_flag:
        extra_ctx = f"\nCandidate story beat: {chosen_flag[0]} — {chosen_flag[1]}"

    user_prompt = (
        f"World: {npc['worlds'][seed_idx % len(npc['worlds'])]}\n"
        f"Character persona:\n{npc['personas'][seed_idx % len(npc['personas'])]}\n"
        f"{extra_ctx}\n\n"
        f"Write 2 COMPLETELY DIFFERENT, vivid game scenes for {npc['name']} illustrating this dramatic situation:\n"
        f"  Scene flavor: {flavor}\n"
        f"  In conversation with player: {'YES (include a realistic 3-to-5 line Last exchange between Player and ' + npc['name'] + ')' if in_conv_req else 'NO (set in_conversation=false and last_exchange=[])'}\n\n"
        "Return JSON with exactly this schema:\n"
        '{"scenes": [\n'
        '  {\n'
        '    "activity": "one sentence describing what the character is physically doing right now",\n'
        '    "player": "one sentence describing what the player is doing or how they stand right now",\n'
        '    "mood": "one of: calm, curiosity, joy, sadness, fear, anger, disgust, surprise",\n'
        '    "trust": "one of: very low, low, medium, high, very high",\n'
        '    "affinity": "one of: cold, cool, neutral, warm, close",\n'
        '    "in_conversation": true or false,\n'
        '    "last_exchange": [{"speaker": "Player", "line": "..."}, {"speaker": "' + npc["name"] + '", "line": "..."}],\n'
        '    "witnessed": ["1-2 short factual observations the character witnessed"],\n'
        '    "recalled": ["1 short relevant memory"],\n'
        '    "gossip": ["0-1 short rumor about another character if relevant"]\n'
        '  }\n'
        "]}\n"
        "Make the two scenes have totally different physical details, topics, and dialogue wording."
    )
    data, usage = _call_author(token, model, GOM_SYSTEM, user_prompt, max_tokens=2800, temperature=0.9)
    if not data or not isinstance(data.get("scenes"), list):
        return [], usage

    valid_moods = {"calm", "curiosity", "joy", "sadness", "fear", "anger", "disgust", "surprise"}
    valid_trust = {"very low", "low", "medium", "high", "very high"}
    valid_aff = {"cold", "cool", "neutral", "warm", "close"}
    out = []
    for s in data["scenes"][:2]:
        if not isinstance(s, dict):
            continue
        act = str(s.get("activity", "")).strip()
        plr = str(s.get("player", "")).strip()
        if not act or not plr:
            continue
        mood = str(s.get("mood", "calm")).strip().lower()
        if mood not in valid_moods:
            mood = "calm"
        trust = str(s.get("trust", "medium")).strip().lower()
        if trust not in valid_trust:
            trust = "medium"
        aff = str(s.get("affinity", "neutral")).strip().lower()
        if aff not in valid_aff:
            aff = "neutral"
        ex = s.get("last_exchange") or []
        if in_conv_req and (not isinstance(ex, list) or len(ex) < 2):
            continue
        out.append({
            "activity": act, "player": plr, "mood": mood, "trust": trust, "affinity": aff,
            "in_conversation": in_conv_req,
            "last_exchange": ex if in_conv_req else [],
            "witnessed": [str(x).strip() for x in (s.get("witnessed") or []) if str(x).strip()][:2],
            "recalled": [str(x).strip() for x in (s.get("recalled") or []) if str(x).strip()][:2],
            "gossip": [str(x).strip() for x in (s.get("gossip") or []) if str(x).strip()][:1],
        })
    return out, usage


def _build_gom_request(rng: random.Random, npc: dict, key: str, scene: dict,
                       chosen_goal: tuple[str, str] | None, chosen_flag: tuple[str, str] | None,
                       seq: int) -> dict:
    world_txt = rng.choice(npc["worlds"])
    persona_txt = rng.choice(npc["personas"])
    bio_items = rng.sample(npc["bio"], k=min(2, len(npc["bio"]))) if npc["bio"] else ["tended to daily duties"]

    flag_ids = list(npc["flags"].keys())
    active_flags = []
    if key != "commit_flag" and flag_ids and rng.random() < 0.4:
        active_flags = [rng.choice(flag_ids)]
    journey_lines = ["Active flags: " + (", ".join(active_flags) or "none")]

    goal_items = list(npc["goals"].items())
    if chosen_goal:
        # For goal_status, keep listed status as active so the model reads the exchange rather than copying a label
        others = [(g, t) for g, t in goal_items if g != chosen_goal[0]]
        gl = [f"- {chosen_goal[0]} (active): {chosen_goal[1]}"]
        if others:
            og, ot = rng.choice(others)
            gl.append(f"- {og} ({rng.choice(['active', 'completed'])}): {ot}")
        journey_lines.append("Player goals:\n" + "\n".join(gl))
    elif goal_items:
        sel = rng.sample(goal_items, k=min(2, len(goal_items)))
        gl = [f"- {g} ({rng.choice(['active', 'completed'])}): {t}" for g, t in sel]
        journey_lines.append("Player goals:\n" + "\n".join(gl))
    journey_txt = "\n".join(journey_lines)

    mem_parts = ["Biography:\n" + "\n".join(f"- {x}" for x in bio_items)]
    if scene["witnessed"]:
        mem_parts.append("Witnessed:\n" + "\n".join(f"- {x}" for x in scene["witnessed"]))
    if scene["recalled"]:
        mem_parts.append("Recalled:\n" + "\n".join(f"- {x}" for x in scene["recalled"]))
    gossip_list = scene["gossip"] or (rng.sample(npc["gossip"], k=1) if npc["gossip"] and rng.random() < 0.4 else [])
    if gossip_list:
        mem_parts.append("Gossip:\n" + "\n".join(f"- {x}" for x in gossip_list))
    memory_txt = "\n".join(mem_parts)

    ctx_lines = [
        f"Activity: {scene['activity']}",
        f"Player: {scene['player']}",
        f"Mood: {scene['mood']}.",
        f"Trust: {scene['trust']}.",
        f"Affinity: {scene['affinity']}.",
    ]
    if scene["in_conversation"]:
        ctx_lines.append("In conversation with the player.")
        ctx_lines.append("Last exchange:")
        for turn in scene["last_exchange"][:6]:
            spk = str(turn.get("speaker", "Player")).strip()
            ln = str(turn.get("line", "")).strip()
            if ln:
                ctx_lines.append(f"- {spk}: {ln}")
    else:
        ctx_lines.append("Not in conversation.")
    context_txt = "\n".join(ctx_lines)

    if key == "should_speak":
        q = SG._make_gom_q("should_speak", "noul", "Would the character say something to the player right now, unprompted?")
    elif key == "ambient_topic":
        q = SG._make_gom_q("ambient_topic", "choice", "If the character starts a conversation with another character now, what is it about?")
    elif key == "trust_shift":
        q = SG._make_gom_q("trust_shift", "score", "After this exchange, how does the character's trust in the player change?")
    elif key == "dialogue_intent":
        q = SG._make_gom_q("dialogue_intent", "choice", "If the character speaks next, what are they trying to do?")
    elif key == "next_action":
        q = SG._make_gom_q("next_action", "choice", "What does the character do next?")
    elif key == "goal_status":
        assert chosen_goal is not None
        q = SG._make_gom_q(f"goal_status.{chosen_goal[0]}", "choice", f"What is the status of this player goal now? Goal: {chosen_goal[1]}")
    elif key == "commit_flag":
        cand_ids = [chosen_flag[0]] if chosen_flag else []
        others = [fid for fid in flag_ids if fid not in cand_ids]
        rng.shuffle(others)
        opts_ids = cand_ids + others[: max(0, 3 - len(cand_ids))]
        rng.shuffle(opts_ids)
        opts = [{"id": fid, "text": npc["flags"][fid]} for fid in opts_ids] + [{"id": "none", "text": "None of these"}]
        q = SG._make_gom_q("commit_flag", "choice", "Did the last exchange earn one of these story beats? Pick the beat it earned, or none.", options=opts)
    else:
        raise ValueError(key)

    return {
        "schema": "arkavo.cognition.decision-request/0.1",
        "request_id": str(uuid.uuid5(LLM_NS, f"gom-llm-v1:{seq}:{npc['id']}:{key}")),
        "consumer": {"app": "game-of-mods", "version": "synth-gom-llm-v1", "device_class": "mac"},
        "subject": {"kind": "entity", "id": npc["id"]},
        "clock": {"wall_unix_s": 1796950000 + seq * 60, "sequence": seq},
        "deadline": {"ms": 2000, "on_no_answer": "game_default"},
        "observation": {
            "slots": [
                {"slot": "world", "text": world_txt, "provenance": "synthetic", "static": True, "locale": "en"},
                {"slot": "persona", "text": persona_txt, "provenance": "synthetic", "static": True, "locale": "en"},
                {"slot": "journey", "text": journey_txt, "provenance": "synthetic", "static": False, "locale": "en"},
                {"slot": "memory", "text": memory_txt, "provenance": "synthetic", "static": False, "locale": "en"},
                {"slot": "context", "text": context_txt, "provenance": "synthetic", "static": False, "locale": "en"},
            ]
        },
        "questions": [q],
    }


def run_gom(args: argparse.Namespace) -> int:
    token = _load_hf_token()
    catalog = SG.extract_gom_catalog(args.gom_train)
    goal_npcs = [n for n in catalog if n["goals"]]
    flag_npcs = [n for n in catalog if n["flags"]]
    rng = random.Random(args.seed)

    # Expand schedule into pair jobs (2 scenes per call) scaled to args.count
    total_sched = sum(n for _, _, n in GOM_FLAVOR_SCHEDULE)
    jobs = []
    job_idx = 0
    for key, flavor, n_items in GOM_FLAVOR_SCHEDULE:
        n_scaled = max(2, round(n_items * args.count / total_sched))
        n_pairs = max(1, (n_scaled + 1) // 2)
        for _ in range(n_pairs):
            pool = goal_npcs if key == "goal_status" else (flag_npcs if key == "commit_flag" else catalog)
            npc = rng.choice(pool)
            cg = rng.choice(list(npc["goals"].items())) if key == "goal_status" else None
            cf = rng.choice(list(npc["flags"].items())) if key == "commit_flag" else None
            jobs.append((job_idx, npc, key, flavor, cg, cf))
            job_idx += 1
    rng.shuffle(jobs)

    existing_ids = set()
    if args.resume and args.out.exists():
        for line in args.out.read_text().splitlines():
            if line.strip():
                existing_ids.add(json.loads(line)["request_id"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if (args.resume and args.out.exists()) else "w"

    # Skip jobs whose both seq IDs already exist
    todo = []
    for j in jobs:
        jidx, npc, key, *_ = j
        id0 = str(uuid.uuid5(LLM_NS, f"gom-llm-v1:{jidx * 2}:{npc['id']}:{key}"))
        id1 = str(uuid.uuid5(LLM_NS, f"gom-llm-v1:{jidx * 2 + 1}:{npc['id']}:{key}"))
        if id0 in existing_ids and id1 in existing_ids:
            continue
        todo.append(j)
    print(f"gom-llm: {len(jobs)} pair jobs ({len(jobs)*2} target scenes), {len(existing_ids)} already written, {len(todo)} jobs to run", flush=True)

    in_tok = out_tok = written = failed = 0
    total_cost = 0.0
    t0 = time.monotonic()

    def worker(j):
        jidx, npc, key, flavor, cg, cf = j
        scenes, usage = _author_gom_pair(token, args.author_model, npc, key, flavor, cg, cf, jidx)
        return j, scenes, usage

    with args.out.open(mode) as fh, concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(worker, j) for j in todo]
        for done_i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            j, scenes, usage = fut.result()
            jidx, npc, key, flavor, cg, cf = j
            in_tok += int(usage.get("prompt_tokens") or 0)
            out_tok += int(usage.get("completion_tokens") or 0)
            total_cost += float(usage.get("cost") or 0.0)
            if not scenes:
                failed += 1
                if failed <= 5:
                    print(f"  [author err] {usage.get('error')}", flush=True)
            local_rng = random.Random(args.seed * 10007 + jidx)
            for off, sc in enumerate(scenes):
                seq = jidx * 2 + off
                req = _build_gom_request(local_rng, npc, key, sc, cg, cf, seq)
                if req["request_id"] in existing_ids:
                    continue
                errs = contract.schema_errors(contract.REQUEST, req)
                if errs:
                    failed += 1
                    print(f"  [schema err] {errs[0]}", flush=True)
                    continue
                fh.write(json.dumps(req) + "\n")
                existing_ids.add(req["request_id"])
                written += 1
            if done_i % 20 == 0 or done_i == len(todo):
                fh.flush()
                print(f"  [{done_i}/{len(todo)}] +{written} scenes (failed={failed}) | in={in_tok:,} out={out_tok:,} (${total_cost:.3f}) | {time.monotonic()-t0:.0f}s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gom"], default="gom")
    ap.add_argument("--author-model", default="Qwen/Qwen4-35B-A3B:akashml")
    ap.add_argument("--gom-train", type=pathlib.Path, default=HERE / "e2b-s1/stage2-train.requests.jsonl")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.mode == "gom":
        return run_gom(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
