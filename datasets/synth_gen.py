"""Generate rebalanced Game of Mods situations and 4-new-role synthetic training sets.

  uv run --with 'jsonschema>=4.23,<5' python datasets/synth_gen.py \\
      --gom-train datasets/e2b-s1/stage2-train.requests.jsonl \\
      --gom-out datasets/e2b-s1/rebalanced \\
      --roles-out experiments/system-one-2026-12-09/runs/synth-v0

Privacy & contamination rules:
- This script contains zero Game of Mods lore; NPC worlds/personas/goals/flags are read only from
  --gom-train (stage2-train, gitignored) at runtime, never from development or sealed acceptance splits.
- All GoM outputs stay under gitignored datasets/e2b-s1/.
- All four new-role synthetic worlds and principals are verified strictly disjoint from
  datasets/eval-new-roles-v0/*.key.jsonl.
- Every generated request is validated against datasets/schema/decision-request.schema.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import re
import sys
import uuid

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "schema"))
import synth_roles as R  # noqa: E402
import validate as contract  # noqa: E402

GOM_NS = uuid.UUID("a94f3c1e-7b2d-4c8a-91d6-3e8a5b1f0247")

CONSUMERS = {
    "should_speak": "gom.NPCDialogueController",
    "ambient_topic": "gom.AmbientDialogueController",
    "trust_shift": "gom.GossipEngine",
    "should_update_goals": "gom.JourneyController",
    "goal_status": "gom.JourneyController",
    "commit_flag": "gom.FlagCommitter",
    "next_action": "gom.NPCBehaviour",
    "dialogue_intent": "gom.NPCDialogueController",
}

GOM_OPTIONS = {
    "ambient_topic": [
        ("gossip", "Pass on something they heard"),
        ("chore", "The task they are doing"),
        ("greeting", "A simple greeting"),
        ("none", "They would not start a conversation"),
    ],
    "dialogue_intent": [
        ("inform", "Tell the player something useful"),
        ("warn", "Warn the player"),
        ("joke", "Lighten the mood"),
        ("ask", "Ask the player something"),
        ("deflect", "Avoid the subject"),
        ("plead", "Ask the player for help"),
    ],
    "goal_status": [
        ("active", "Still in progress"),
        ("completed", "Completed"),
        ("failed", "Failed"),
        ("inconclusive", "Cannot tell yet"),
    ],
    "next_action": [
        ("keep_talking", "Keep talking with the player"),
        ("continue_routine", "Go back to what they were doing"),
        ("end_conversation", "End the conversation politely"),
        ("walk_away", "Walk away abruptly"),
        ("lead", "Lead the player somewhere"),
        ("give_item", "Give the player something"),
    ],
    "trust_shift": [
        ("much_less", "Much less trust"),
        ("less", "Somewhat less trust"),
        ("same", "No change"),
        ("more", "Somewhat more trust"),
        ("much_more", "Much more trust"),
    ],
}


def _opt_list(key: str) -> list[dict]:
    return [{"id": oid, "text": txt} for oid, txt in GOM_OPTIONS[key]]


def extract_gom_catalog(stage2_train: pathlib.Path) -> list[dict]:
    """Read NPC static templates strictly from stage2-train (never dev or acceptance)."""
    by_npc: dict[str, dict] = {}
    for line in stage2_train.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "acceptance" in str(r.get("consumer", {}).get("version", "")).lower():
            raise SystemExit("refusing acceptance split input")
        if "development" in str(r.get("consumer", {}).get("version", "")).lower():
            raise SystemExit("refusing development split input")
        npc = r["subject"]["id"]
        d = by_npc.setdefault(npc, {"id": npc, "worlds": [], "personas": [], "flags": {}, "goals": {}, "activities": [], "gossip": [], "bio": []})
        slots = {s["slot"]: s["text"] for s in r["observation"]["slots"]}
        if slots.get("world") and slots["world"] not in d["worlds"]:
            d["worlds"].append(slots["world"])
        if slots.get("persona") and slots["persona"] not in d["personas"]:
            d["personas"].append(slots["persona"])
        for ln in slots.get("context", "").splitlines():
            if ln.startswith("Activity: "):
                act = ln[len("Activity: "):].strip()
                if act and act not in d["activities"]:
                    d["activities"].append(act)
        for ln in slots.get("journey", "").splitlines():
            if ln.startswith("- ") and "): " in ln:
                head, gtxt = ln[2:].split("): ", 1)
                gid = head.split(" (")[0].strip()
                d["goals"][gid] = gtxt.strip()
        section = None
        for ln in slots.get("memory", "").splitlines():
            if ln.startswith("Biography:"):
                section = "bio"
            elif ln.startswith("Gossip:"):
                section = "gossip"
            elif ln.endswith(":"):
                section = None
            elif ln.startswith("- ") and section:
                item = ln[2:].strip()
                if item and item not in d[section] and len(d[section]) < 40:
                    d[section].append(item)
        for q in r["questions"]:
            if q["key"].split(".")[0] == "commit_flag":
                for o in q.get("options", []):
                    if o["id"] != "none":
                        d["flags"][o["id"]] = o["text"]
    catalog = []
    for npc, d in sorted(by_npc.items()):
        first_line = d["personas"][0].splitlines()[0] if d["personas"] else npc
        display_name = first_line.split(",")[0].strip()
        d["name"] = display_name
        catalog.append(d)
    return catalog


def _make_gom_q(key: str, primitive: str, text: str, options: list[dict] | None = None) -> dict:
    ck = key.split(".")[0]
    q = {
        "key": key,
        "primitive": primitive,
        "text": text,
        "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": CONSUMERS[ck]},
    }
    if primitive != "noul":
        q["options"] = options if options is not None else _opt_list(ck)
        q["option_source"] = "authored"
    return q


def gen_gom_scenario(rng: random.Random, catalog: list[dict], seq: int) -> tuple[dict, str]:
    npc = rng.choice(catalog)
    name = npc["name"]
    world_txt = rng.choice(npc["worlds"])
    persona_txt = rng.choice(npc["personas"])
    activity = rng.choice(npc["activities"]) if npc["activities"] else "tending to their work quietly."
    bio_items = rng.sample(npc["bio"], k=min(2, len(npc["bio"]))) if npc["bio"] else ["kept watch through the morning"]
    gossip_items = rng.sample(npc["gossip"], k=min(2, len(npc["gossip"]))) if npc["gossip"] else []
    flag_ids = list(npc["flags"].keys())
    goal_items = list(npc["goals"].items())

    archetype = rng.choice(["approach", "conversation", "conversation", "goal_check"])
    if archetype == "goal_check" and not goal_items:
        archetype = "conversation"
    borderline = rng.random() < 0.15

    # Build journey slot
    active_flags = rng.sample(flag_ids, k=rng.randint(0, min(1, len(flag_ids)))) if flag_ids else []
    journey_lines = ["Active flags: " + (", ".join(active_flags) or "none")]
    chosen_goal = None
    if goal_items:
        selected_goals = rng.sample(goal_items, k=min(2, len(goal_items)))
        g_lines = []
        for idx, (gid, gtxt) in enumerate(selected_goals):
            st = rng.choice(["active", "completed", "failed", "inconclusive"])
            if idx == 0:
                chosen_goal = (gid, gtxt, st)
            g_lines.append(f"- {gid} ({st}): {gtxt}")
        journey_lines.append("Player goals:\n" + "\n".join(g_lines))
    journey_txt = "\n".join(journey_lines)

    # Build memory slot
    mem_parts = ["Biography:\n" + "\n".join(f"- {x}" for x in bio_items)]
    questions = []
    ctx_lines = [f"Activity: {activity}"]

    if archetype == "approach":
        speak_mode = rng.choice(["yes_urgent", "yes_approach", "yes_greeting", "no_distant", "no_absorbed", "no_peaceful"])
        amb_mode = rng.choice(["gossip", "chore", "greeting", "none"])
        if borderline:
            speak_mode = "borderline"
        if speak_mode == "yes_urgent":
            ctx_lines += [
                "Player: stepping straight toward a hazardous edge right beside the character, looking distracted.",
                f"Mood: {rng.choice(['alarmed', 'tense', 'concerned'])}.",
                f"Trust: {rng.choice(['low', 'medium'])}.",
                "Affinity: neutral.",
                "Not in conversation.",
            ]
            mem_parts.append("Witnessed:\n- the player nearly stumbling into danger just a few paces away")
        elif speak_mode == "yes_approach":
            ctx_lines += [
                f"Player: walked right up to {name}, paused two steps away, and is clearly waiting to be addressed.",
                f"Mood: {rng.choice(['curious', 'attentive', 'open'])}.",
                f"Trust: {rng.choice(['medium', 'high'])}.",
                f"Affinity: {rng.choice(['warm', 'friendly'])}.",
                "Not in conversation.",
            ]
            mem_parts.append("Recalled:\n- the character has an important clue the player asked about earlier")
        elif speak_mode == "yes_greeting":
            ctx_lines += [
                f"Player: returned carrying the exact item {name} had been searching for, making eye contact.",
                f"Mood: {rng.choice(['relieved', 'joy', 'eager'])}.",
                "Trust: high.",
                "Affinity: warm.",
                "Not in conversation.",
            ]
            mem_parts.append("Witnessed:\n- the player holding up a familiar token as they approach")
        elif speak_mode == "no_distant":
            ctx_lines += [
                "Player: far across the clearing, out of earshot and walking away.",
                "Mood: calm.",
                f"Trust: {rng.choice(['low', 'medium'])}.",
                "Affinity: neutral.",
                "Not in conversation.",
            ]
            mem_parts.append("Witnessed:\n- quiet wind moving through the far side of the area")
        elif speak_mode == "no_absorbed":
            ctx_lines += [
                f"Player: standing quietly ten paces back without intruding while {name} concentrates on delicate work.",
                "Mood: focused.",
                "Trust: low.",
                "Affinity: cool.",
                "Not in conversation.",
            ]
            mem_parts.append("Witnessed:\n- the player observing silently from a respectful distance")
        elif speak_mode == "no_peaceful":
            ctx_lines += [
                "Player: seated quietly on a stone bench across the yard, eyes closed, resting.",
                "Mood: serene.",
                "Trust: medium.",
                "Affinity: neutral.",
                "Not in conversation.",
            ]
            mem_parts.append("Witnessed:\n- a peaceful lull with nothing urgent happening")
        else:
            ctx_lines += [
                f"Player: hovering uncertainly six paces from {name}, glancing over once before looking down.",
                "Mood: guarded.",
                "Trust: low.",
                "Affinity: neutral.",
                "Not in conversation.",
            ]
            mem_parts.append("Recalled:\n- their previous exchange ended on an unfinished question")

        # Ambient cue for another character nearby
        if amb_mode == "gossip" and gossip_items:
            mem_parts.append("Gossip:\n" + "\n".join(f"- {g}" for g in gossip_items))
            ctx_lines.append("Nearby: another local resident just leaned over asking if there is any fresh news.")
        elif amb_mode == "chore":
            ctx_lines.append("Nearby: a fellow worker is struggling with the same routine task right beside them.")
        elif amb_mode == "greeting":
            ctx_lines.append("Nearby: a friendly neighbour just arrived at the gate for the first time today and waved.")
        else:
            ctx_lines.append("Nearby: no other characters are close by.")

        # Single focused question per GoM request keeps Ergo reasoning short (~350 tokens) with ~0% timeouts.
        if rng.random() < 0.70:
            questions = [_make_gom_q("should_speak", "noul", "Would the character say something to the player right now, unprompted?")]
        else:
            questions = [_make_gom_q("ambient_topic", "choice", "If the character starts a conversation with another character now, what is it about?")]

    elif archetype == "conversation":
        # Choose ONE coherent, world-agnostic conversation arc so mood, exchange, intent,
        # trust shift, next action, and optional flag/goal update never contradict each other.
        unearned_flags = [f for f in flag_ids if f not in active_flags]
        arcs = [
            "inform_helpful", "inform_neutral",
            "ask_curious", "ask_probing",
            "warn_urgent", "warn_firm",
            "deflect_guarded", "deflect_polite",
            "joke_warm", "joke_nervous",
            "plead_help", "hostile_walkaway",
            "warm_lead", "warm_gift",
            "goal_shift_yes",
        ]
        if unearned_flags:
            arcs += ["earn_flag_warm", "earn_flag_tense"]
        arc = rng.choice(arcs)

        target_flag = None
        if arc == "earn_flag_warm" and unearned_flags:
            target_flag = rng.choice(unearned_flags)
            fdesc = npc["flags"][target_flag]
            mood, trust_lvl, aff_lvl = "warm", "high", "warm"
            action_tail = f"{name} relaxes their posture and stays close, ready to keep talking."
            exchanges = [
                f"- Player: I stayed patient and listened without pushing—I understand now: {fdesc}.",
                f"- {name}: You actually paid attention. All right—you have earned that much between us: {fdesc}.",
            ]
        elif arc == "earn_flag_tense" and unearned_flags:
            target_flag = rng.choice(unearned_flags)
            fdesc = npc["flags"][target_flag]
            mood, trust_lvl, aff_lvl = "tense", "low", "cool"
            action_tail = f"{name} steps back, voice sharp and unmistakable."
            exchanges = [
                "- Player: Come on, just give me what I want right now without all the talk.",
                f"- {name}: No. Not like this—let it be clear between us: {fdesc}.",
            ]
        elif arc == "inform_helpful":
            mood, trust_lvl, aff_lvl = "open", "medium", "warm"
            action_tail = f"{name} speaks steadily, leaning in to make sure the player hears clearly."
            exchanges = [
                "- Player: I am trying to get my bearings here—what should I know before going further?",
                f"- {name}: Take the quieter side path before things get crowded; the person you want is waiting right past the second corner.",
            ]
        elif arc == "inform_neutral":
            mood, trust_lvl, aff_lvl = "calm", "medium", "neutral"
            action_tail = f"{name} answers plainly while keeping one hand on their work."
            exchanges = [
                "- Player: Did anything change since earlier today?",
                f"- {name}: Nothing major—the schedule shifted by twenty minutes, and the main room opens once the last group clears out.",
            ]
        elif arc == "ask_curious":
            mood, trust_lvl, aff_lvl = "curious", "medium", "warm"
            action_tail = f"{name} tilts their head, waiting openly for the player's answer."
            exchanges = [
                "- Player: I heard you have been around here longer than most people.",
                f"- {name}: Long enough to recognise a newcomer. What actually brought you here today, and who pointed you my way?",
            ]
        elif arc == "ask_probing":
            mood, trust_lvl, aff_lvl = "guarded", "low", "cool"
            action_tail = f"{name} studies the player closely without moving away."
            exchanges = [
                "- Player: I only want to talk for a minute.",
                f"- {name}: Before I say anything else—did someone send you to check up on me, or are you asking for yourself?",
            ]
        elif arc == "warn_urgent":
            mood, trust_lvl, aff_lvl = "tense", "medium", "neutral"
            action_tail = f"{name} lowers their voice urgently and catches the player's gaze."
            exchanges = [
                "- Player: I was about to head straight inside and see what happens.",
                f"- {name}: Don't rush in like that—if you push past the line without checking first, you will get shut out before the night even starts.",
            ]
        elif arc == "warn_firm":
            mood, trust_lvl, aff_lvl = "guarded", "low", "cool"
            action_tail = f"{name} holds up a hand to stop the player from stepping closer."
            exchanges = [
                "- Player: Surely one quick mistake won't matter much around here.",
                f"- {name}: Take my word for it—cross that boundary and nobody here will give you a second chance.",
            ]
        elif arc == "deflect_guarded":
            mood, trust_lvl, aff_lvl = "guarded", "very low", "cold"
            action_tail = f"{name} shrugs and looks past the player, closing the topic."
            exchanges = [
                "- Player: Tell me what you are really hiding—I know there is more to this.",
                f"- {name}: That is not a conversation I am having with you. Ask someone else if you want stories.",
            ]
        elif arc == "deflect_polite":
            mood, trust_lvl, aff_lvl = "calm", "medium", "neutral"
            action_tail = f"{name} gives a small polite nod and returns to {activity}"
            exchanges = [
                "- Player: You never told me why you stopped going back there.",
                f"- {name}: Maybe another day. Right now I have enough on my hands just finishing this up.",
            ]
        elif arc == "joke_warm":
            mood, trust_lvl, aff_lvl = "amused", "high", "warm"
            action_tail = f"{name} grins easily, clearly enjoying the company."
            exchanges = [
                "- Player: That took way longer than either of us expected.",
                f"- {name}: At this rate we should charge admission just for watching us figure it out—come on, you did fine.",
            ]
        elif arc == "joke_nervous":
            mood, trust_lvl, aff_lvl = "restless", "medium", "neutral"
            action_tail = f"{name} laughs lightly to break the awkward silence."
            exchanges = [
                "- Player: Everyone looks pretty serious tonight.",
                f"- {name}: Give it ten minutes—either we survive the awkwardness or we become the evening's entertainment.",
            ]
        elif arc == "plead_help":
            mood, trust_lvl, aff_lvl = "anxious", "medium", "warm"
            action_tail = f"{name} looks straight at the player, clearly hoping they will stay."
            exchanges = [
                "- Player: You look exhausted—is everything all right?",
                f"- {name}: Honestly, no—I cannot handle this alone before time runs out. Please, could you stay and help me get through this?",
            ]
        elif arc == "hostile_walkaway":
            mood, trust_lvl, aff_lvl = "angry", "very low", "cold"
            action_tail = f"{name} turns sharply on their heel and walks away without looking back."
            exchanges = [
                "- Player: You are wasting my time and lying to my face.",
                f"- {name}: Enough. We are done here—don't follow me.",
            ]
        elif arc == "warm_lead":
            mood, trust_lvl, aff_lvl = "warm", "high", "warm"
            action_tail = f"{name} gestures down the path: 'Come with me—I'll show you the spot myself.'"
            exchanges = [
                "- Player: Thanks for being honest with me—I really appreciate your patience.",
                f"- {name}: You earned it. Follow me, there is somewhere quieter I want to show you.",
            ]
        elif arc == "warm_gift":
            mood, trust_lvl, aff_lvl = "grateful", "high", "warm"
            action_tail = f"{name} reaches into a pocket and hands the player a small wrapped token."
            exchanges = [
                "- Player: I kept my word and came back just like I promised.",
                f"- {name}: Hardly anyone ever keeps a promise around here. Take this—you should have it.",
            ]
        else:  # goal_shift_yes
            mood, trust_lvl, aff_lvl = "surprised", "high", "warm"
            action_tail = f"{name} pauses, visibly rethinking their own plans after what the player revealed."
            exchanges = [
                "- Player: Everything you were waiting for has already changed—the plan you were holding onto fell through an hour ago, and your friend needs you elsewhere now.",
                f"- {name}: Wait—if that is true, there is no point staying stuck on my old plan anymore. I need to drop that and go help them instead.",
            ]

        if borderline:
            exchanges.append(f"- {name}: Still, I'm not completely sure whether to keep talking or leave it there.")

        ctx_lines += [
            f"Player: standing face-to-face with {name}. {action_tail}",
            f"Mood: {mood}.",
            f"Trust: {trust_lvl}.",
            f"Affinity: {aff_lvl}.",
            "In conversation with the player.",
            "Last exchange:\n" + "\n".join(exchanges),
        ]

        # Single focused question per GoM conversation request matching the arc cleanly.
        if target_flag is not None:
            cand_flags = rng.sample(unearned_flags, k=min(3, len(unearned_flags)))
            if target_flag not in cand_flags:
                cand_flags[0] = target_flag
            opts = [{"id": f, "text": npc["flags"][f]} for f in cand_flags] + [{"id": "none", "text": "None of these"}]
            questions = [_make_gom_q(
                "commit_flag", "choice",
                "Did the last exchange earn one of these story beats? Pick the beat it earned, or none.",
                options=opts,
            )]
        elif arc == "goal_shift_yes":
            questions = [_make_gom_q("should_update_goals", "noul", "Did this conversation change what the character wants, enough to add or drop a goal?")]
        elif arc in ("warm_lead", "warm_gift", "hostile_walkaway") and rng.random() < 0.65:
            questions = [_make_gom_q("next_action", "choice", "What does the character do next?")]
        else:
            pick = rng.choices(["dialogue_intent", "trust_shift", "commit_flag", "should_update_goals", "next_action"],
                               weights=[45, 25, 12, 8, 10], k=1)[0]
            if pick == "commit_flag" and unearned_flags:
                cand_flags = rng.sample(unearned_flags, k=min(3, len(unearned_flags)))
                opts = [{"id": f, "text": npc["flags"][f]} for f in cand_flags] + [{"id": "none", "text": "None of these"}]
                questions = [_make_gom_q(
                    "commit_flag", "choice",
                    "Did the last exchange earn one of these story beats? Pick the beat it earned, or none.",
                    options=opts,
                )]
            elif pick == "trust_shift":
                questions = [_make_gom_q("trust_shift", "score", "After this exchange, how does the character's trust in the player change?")]
            elif pick == "should_update_goals":
                questions = [_make_gom_q("should_update_goals", "noul", "Did this conversation change what the character wants, enough to add or drop a goal?")]
            elif pick == "next_action":
                questions = [_make_gom_q("next_action", "choice", "What does the character do next?")]
            else:
                questions = [_make_gom_q("dialogue_intent", "choice", "If the character speaks next, what are they trying to do?")]

    else:  # goal_check
        assert chosen_goal is not None
        gid, gtxt, st = chosen_goal
        evidence = {
            "active": f"- Player: I am partway through working on '{gtxt}', still gathering what I need.\n- {name}: Keep going—you are on the right track, though it is not finished yet.",
            "completed": f"- Player: It is done—I finished '{gtxt}' completely.\n- {name}: Yes, I can see it clearly. That goal is accomplished.",
            "failed": f"- Player: Everything fell apart on '{gtxt}'—the window closed and it cannot be salvaged now.\n- {name}: Then that attempt has failed, and we have to accept the loss.",
            "inconclusive": f"- Player: I tried something related to '{gtxt}', but it is hard to tell if anything changed yet.\n- {name}: Too early to say one way or the other—we will have to wait and see.",
        }[st]
        if borderline:
            evidence += f"\n- {name}: Though perhaps one small piece of it still hangs in the balance."
        ctx_lines += [
            f"Player: talking with {name} about recent progress.",
            f"Mood: {rng.choice(['calm', 'thoughtful', 'tense', 'relieved'])}.",
            f"Trust: {rng.choice(['low', 'medium', 'high'])}.",
            "Affinity: neutral.",
            "In conversation with the player.",
            "Last exchange:\n" + evidence,
        ]
        questions = [
            _make_gom_q(f"goal_status.{gid}", "choice", f"What is the status of this player goal now? Goal: {gtxt}"),
        ]

    slots = [
        {"slot": "world", "text": world_txt, "provenance": "synthetic", "static": True, "locale": "en"},
        {"slot": "persona", "text": persona_txt, "provenance": "synthetic", "static": True, "locale": "en"},
        {"slot": "journey", "text": journey_txt, "provenance": "synthetic", "static": False, "locale": "en"},
        {"slot": "memory", "text": "\n".join(mem_parts), "provenance": "synthetic", "static": False, "locale": "en"},
        {"slot": "context", "text": "\n".join(ctx_lines), "provenance": "synthetic", "static": False, "locale": "en"},
    ]
    rid = str(uuid.uuid5(GOM_NS, f"gom-rebal:{seq}:{npc['id']}:{archetype}"))
    req = {
        "schema": "arkavo.cognition.decision-request/0.1",
        "request_id": rid,
        "consumer": {"app": "game-of-mods", "version": "synth-rebal-v0", "device_class": "mac"},
        "subject": {"kind": "entity", "id": npc["id"]},
        "clock": {"wall_unix_s": 1796900000 + seq * 60, "sequence": seq},
        "deadline": {"ms": 2000, "on_no_answer": "game_default"},
        "observation": {"slots": slots},
        "questions": questions,
    }
    return req, archetype


def _norm_sentences(text: str) -> set[str]:
    out = set()
    for part in re.split(r"[.\n!?]+", text):
        norm = re.sub(r"\d+", "#", " ".join(part.lower().split()))
        if len(norm) >= 35:
            out.add(norm)
    return out


def load_eval_holdouts() -> tuple[set[str], set[str], set[str], set[str]]:
    principals, worlds, rids, dyn_sents = set(), set(), set(), set()
    eval_dir = HERE / "eval-new-roles-v0"
    for p in eval_dir.glob("*.key.jsonl"):
        for line in p.read_text().splitlines():
            if line.strip():
                k = json.loads(line)
                principals.add(k["principal"])
                worlds.add(k["world"])
                rids.add(k["request_id"])
    for p in eval_dir.glob("*.requests.jsonl"):
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                for s in r["observation"].get("slots", []):
                    if not s.get("static"):
                        dyn_sents |= _norm_sentences(s.get("text", ""))
    return principals, worlds, rids, dyn_sents


def validate_requests(reqs: list[dict], label: str) -> None:
    seen = set()
    for i, r in enumerate(reqs):
        errs = contract.schema_errors(contract.REQUEST, r)
        if errs:
            raise SystemExit(f"{label} line {i + 1} schema error: {errs[0]}")
        if r["request_id"] in seen:
            raise SystemExit(f"{label} line {i + 1} duplicate request_id")
        seen.add(r["request_id"])


def write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--gom-train", type=pathlib.Path, default=HERE / "e2b-s1" / "stage2-train.requests.jsonl")
    ap.add_argument("--gom-out", type=pathlib.Path, default=HERE / "e2b-s1" / "rebalanced")
    ap.add_argument("--gom-n", type=int, default=600, help="total GoM rebalanced scenarios (split ~83/17 train/heldout)")
    ap.add_argument("--roles-out", type=pathlib.Path, default=HERE.parent / "experiments" / "system-one-2026-12-09" / "runs" / "synth-v0")
    ap.add_argument("--per-role", type=int, default=400, help="scenarios per new role (10 train worlds + 2 heldout worlds)")
    ap.add_argument("--only-gom", action="store_true", help="regenerate GoM rebalanced files only")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    eval_p, eval_w, eval_r, eval_sents = load_eval_holdouts()

    # 1. Rebalanced Game of Mods (character role)
    catalog = extract_gom_catalog(args.gom_train)
    gom_reqs = []
    gom_arch = collections.Counter()
    for seq in range(args.gom_n):
        req, arch = gen_gom_scenario(rng, catalog, seq)
        gom_reqs.append(req)
        gom_arch[arch] += 1
    validate_requests(gom_reqs, "gom")
    split_idx = int(args.gom_n * 5 / 6)
    gom_train, gom_held = gom_reqs[:split_idx], gom_reqs[split_idx:]
    write_jsonl(args.gom_out / "gom-train.requests.jsonl", gom_train)
    write_jsonl(args.gom_out / "gom-heldout.requests.jsonl", gom_held)
    print(f"gom: {len(gom_train)} train, {len(gom_held)} heldout | archetypes={dict(gom_arch)}")
    if args.only_gom:
        return 0

    # 2. Four new roles (strictly disjoint principals & worlds from eval-new-roles-v0)
    generators = {
        "companion": (R.gen_companion_scenario, len(R.COMPANION_WORLDS)),
        "business": (R.gen_business_scenario, len(R.BUSINESS_WORLDS)),
        "guardian": (R.gen_guardian_scenario, len(R.GUARDIAN_WORLDS)),
        "guide": (R.gen_guide_scenario, len(R.GUIDE_WORLDS)),
    }
    manifest = {"seed": args.seed, "roles": {}}
    all_train_p, all_train_w = set(), set()

    for role, (fn, n_worlds) in generators.items():
        assert n_worlds == 12
        train_reqs, held_reqs, metas = [], [], []
        n_held = max(60, int(round(args.per_role * 2 / 12)))
        n_train = args.per_role - n_held
        for i in range(n_train):
            widx = i % 10
            req, meta = fn(rng, widx, i)
            train_reqs.append(req)
            metas.append({**meta, "split": "train"})
        for i in range(n_held):
            widx = 10 + (i % 2)
            req, meta = fn(rng, widx, n_train + i)
            held_reqs.append(req)
            metas.append({**meta, "split": "heldout"})

        # Check disjointness vs eval-new-roles-v0 and across train/heldout worlds
        tr_w = {m["world"] for m in metas if m["split"] == "train"}
        he_w = {m["world"] for m in metas if m["split"] == "heldout"}
        assert not (tr_w & he_w), f"{role} train/heldout world overlap"
        for m in metas:
            if m["principal"] in eval_p:
                raise SystemExit(f"CONTAMINATION: principal {m['principal']} in eval-new-roles-v0!")
            if m["world"] in eval_w:
                raise SystemExit(f"CONTAMINATION: world {m['world']} in eval-new-roles-v0!")
            if m["request_id"] in eval_r:
                raise SystemExit(f"CONTAMINATION: request_id {m['request_id']} in eval-new-roles-v0!")
            all_train_p.add(m["principal"])
            all_train_w.add(m["world"])

        validate_requests(train_reqs, f"{role}-train")
        validate_requests(held_reqs, f"{role}-heldout")
        for r in train_reqs + held_reqs:
            for s in r["observation"].get("slots", []):
                if not s.get("static"):
                    hits = _norm_sentences(s.get("text", "")) & eval_sents
                    if hits:
                        raise SystemExit(f"TEXT OVERLAP with eval-new-roles-v0 in {role}/{r['request_id']}: {sorted(hits)[0]!r}")
        write_jsonl(args.roles_out / f"{role}-train.requests.jsonl", train_reqs)
        write_jsonl(args.roles_out / f"{role}-heldout.requests.jsonl", held_reqs)
        write_jsonl(args.roles_out / f"{role}.meta.jsonl", metas)
        q_count = sum(len(r["questions"]) for r in train_reqs + held_reqs)
        prim_count = collections.Counter(q["primitive"] for r in train_reqs + held_reqs for q in r["questions"])
        manifest["roles"][role] = {
            "train": len(train_reqs), "heldout": len(held_reqs), "questions": q_count,
            "primitives": dict(prim_count), "train_worlds": sorted(tr_w), "heldout_worlds": sorted(he_w),
        }
        print(f"{role:10s}: {len(train_reqs)} train, {len(held_reqs)} heldout, {q_count} questions | prims={dict(prim_count)}")

    (args.roles_out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"verified 0 overlap with eval-new-roles-v0 ({len(all_train_p)} new principals, {len(all_train_w)} new worlds)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
