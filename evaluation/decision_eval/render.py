"""Render a decision request (datasets/schema) as a teacher prompt and an answer schema.

The prompt shows what a person would need to decide: the slots, entities, features, history and
questions with their options. It hides the contract plumbing (deadline, decision type,
determinism), which says how the answer is used, not what it should be.
"""
from __future__ import annotations

import json

SYSTEM = (
    "You make decisions for software that acts on behalf of a person. Read the situation and answer every "
    "question by choosing exactly one option id from that question's list. Base each answer only on the facts "
    "given. Do not explain."
)

SLOT_TITLES = {
    "world": "World", "persona": "Persona", "journey": "Journey", "memory": "Memory", "context": "Context",
    "observation": "Observation", "state": "State", "goal": "Goal", "offer": "Offer", "other": "Other",
}


def options_of(question: dict) -> list[tuple[str, str]]:
    if question["primitive"] == "noul":
        return [("yes", "Yes"), ("no", "No")]
    def label(o: dict) -> str:
        if o.get("text"):
            return o["text"]
        parts = [", ".join(f"{k} {v}" for k, v in o.get("params", {}).items())] + o.get("flags", [])
        return "; ".join(x for x in parts if x) or o["id"].replace("_", " ")

    return [(o["id"], label(o)) for o in question["options"]]


def _compact(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": "))


def render(request: dict) -> str:
    obs = request["observation"]
    lines = [f"App: {request['consumer']['app']} on {request['consumer']['device_class']}",
             f"About: {request['subject']['kind']} {request['subject']['id']}"]
    for slot in obs.get("slots", []):
        lines.append(f"{SLOT_TITLES.get(slot['slot'], slot['slot'])}: {slot['text']}")
    if obs.get("entities"):
        lines.append("Entities:")
        for e in obs["entities"]:
            parts = [f"{e['id']} ({e['kind']})"]
            if "spatial" in e:
                s = e["spatial"]
                parts.append(f"at {s['position']} {s['units']} in {s['frame']}")
            if e.get("attributes"):
                parts.append(_compact(e["attributes"]))
            lines.append("- " + " ".join(parts))
    if obs.get("witness"):
        lines.append("Perceived by the subject: " + ", ".join(obs["witness"]))
    if obs.get("features"):
        lines.append("Facts: " + "; ".join(f"{k} = {_compact(v)}" for k, v in obs["features"].items()))
    if obs.get("history"):
        lines.append("Recent decisions:")
        lines += [f"- {h['action']} -> {h['outcome']}" for h in obs["history"]]
    lines.append("")
    lines.append("Questions:")
    for q in request["questions"]:
        text = q.get("text") or q["key"].replace("_", " ")
        lines.append(f"[{q['key']}] {text}")
        lines += [f"  - {oid}: {otext}" for oid, otext in options_of(q)]
    return "\n".join(lines)


def answer_schema(request: dict) -> dict:
    """JSON Schema for {"answers": {key: option_id}} with each key's options enumerated."""
    props = {q["key"]: {"type": "string", "enum": [oid for oid, _ in options_of(q)]} for q in request["questions"]}
    return {
        "type": "object",
        "properties": {"answers": {"type": "object", "properties": props, "required": list(props),
                                   "additionalProperties": False}},
        "required": ["answers"],
        "additionalProperties": False,
    }
