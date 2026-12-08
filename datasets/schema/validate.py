"""Validate the decision-contract schemas and worked examples.

Run:  uv run --with 'jsonschema>=4.23,<5' python datasets/schema/validate.py

Checks every example against its schema, then the rules JSON Schema cannot express:
the record matches its request (ids, key, primitive, decision type, options),
distributions sum to exactly 10000 basis points, the chosen option exists, and
input_digest is the sha256 of the request's canonical JSON. It also runs negative
cases that must be rejected.
"""
from __future__ import annotations

import copy
import hashlib
import json
import pathlib
import sys

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

HERE = pathlib.Path(__file__).resolve().parent
EXAMPLES = HERE / "examples"


def load(path: pathlib.Path):
    return json.loads(path.read_text())


SAFE_INT = 2**53 - 1


def canonical_digest(obj) -> str:
    """sha256 of RFC 8785 (JCS) canonical JSON. Python's json matches JCS here because the contract
    has no floats, integers stay within ±(2^53 − 1), and map keys are ASCII ids, so code-point and
    UTF-16 key order agree."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def request_digest(req: dict) -> str:
    """input_digest: the request without its non-deterministic envelope (request_id, clock.wall_unix_s)."""
    view = {k: v for k, v in req.items() if k != "request_id"}
    view["clock"] = {k: v for k, v in req["clock"].items() if k != "wall_unix_s"}
    return canonical_digest(view)


def unsafe_ints(obj, path="") -> list[str]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, int):
        return [] if -SAFE_INT <= obj <= SAFE_INT else [f"{path or '<root>'}: integer outside ±(2^53 − 1)"]
    if isinstance(obj, dict):
        return [e for k, v in obj.items() for e in unsafe_ints(v, f"{path}/{k}")]
    if isinstance(obj, list):
        return [e for i, v in enumerate(obj) for e in unsafe_ints(v, f"{path}/{i}")]
    return []


SCHEMAS = {name: load(HERE / f"{name}.schema.json") for name in ("common", "decision-request", "decision-record")}
REGISTRY = Registry().with_resources(
    (s["$id"], Resource.from_contents(s)) for s in SCHEMAS.values()
)
for s in SCHEMAS.values():
    Draft202012Validator.check_schema(s)
REQUEST = Draft202012Validator(SCHEMAS["decision-request"], registry=REGISTRY)
RECORD = Draft202012Validator(SCHEMAS["decision-record"], registry=REGISTRY)


def schema_errors(validator, obj) -> list[str]:
    errs = [f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}" for e in validator.iter_errors(obj)]
    return errs + unsafe_ints(obj)


def semantic_errors(req: dict, rec: dict) -> list[str]:
    errs = []
    if rec["request_id"] != req["request_id"]:
        errs.append("request_id differs from its request")
    for field in ("consumer", "subject", "clock"):
        if rec[field] != req[field]:
            errs.append(f"{field} differs from its request")
    if rec["input_digest"] != request_digest(req):
        errs.append(f"input_digest should be {request_digest(req)}")
    q = next((q for q in req["questions"] if q["key"] == rec["key"]), None)
    if q is None:
        return errs + [f"key {rec['key']!r} is not a question in its request"]
    if rec["primitive"] != q["primitive"]:
        errs.append("primitive differs from the question")
    if rec["decision_type"] != q["decision_type"]:
        errs.append("decision_type differs from the question")
    expected = {"yes", "no"} if q["primitive"] == "noul" else {o["id"] for o in q["options"]}
    dist = rec["distribution"]
    got = [d["option"] for d in dist]
    if rec["outcome"]["kind"] == "no_answer" and not dist:
        pass
    else:
        if len(got) != len(set(got)) or set(got) != expected:
            errs.append(f"distribution options {sorted(got)} must be exactly {sorted(expected)}")
        total = sum(d["bp"] for d in dist)
        if total != 10000:
            errs.append(f"distribution sums to {total}, not 10000")
    choice = rec["outcome"].get("choice")
    if choice is not None and choice not in expected:
        errs.append(f"choice {choice!r} is not an option")
    if rec["outcome"]["kind"] == "abstain" and q.get("abstain_option") is None:
        errs.append("abstain outcome but the question has no abstain_option")
    if "value_bp" in rec and not q.get("value_head"):
        errs.append("value_bp present but the question did not ask for a value head")
    if "proposal" in rec and rec["proposal"]["authority_ref"] != q["decision_type"].get("authority_ref"):
        errs.append("proposal.authority_ref differs from the decision type's authority_ref")
    return errs


def negative_cases(req: dict, rec: dict):
    """Mutations that must be rejected, by schema or semantics."""
    def m(desc, target, fn):
        r, c = copy.deepcopy(req), copy.deepcopy(rec)
        fn(r if target == "req" else c)
        return desc, r, c

    yield m("float in features", "req", lambda r: r["observation"].setdefault("features", {}).__setitem__("x", 0.5))
    yield m("an effect that grants authority", "rec", lambda c: c["decision_type"].__setitem__("effect", "grant"))
    yield m("no_answer that still names a choice", "rec", lambda c: c.__setitem__("outcome", {"kind": "no_answer", "fallback": "greet", "choice": "yes"}))
    yield m("distribution off by one basis point", "rec", lambda c: c["distribution"][0].__setitem__("bp", c["distribution"][0]["bp"] - 1))
    yield m("proposal on a non-proposing decision", "rec", lambda c: c.__setitem__("proposal", {"authority_ref": "a", "offer_id": "o", "term_months": 1, "amount_minor": 1, "currency": "USD"}))
    yield m("mod text without its mod identity", "req", lambda r: r["observation"]["slots"].append({"slot": "persona", "text": "x", "provenance": "mod", "locale": "en"}))
    yield m("deadline with no bound", "req", lambda r: r.__setitem__("deadline", {"on_no_answer": "greet"}))
    yield m("integer beyond 2^53", "req", lambda r: r["observation"].setdefault("features", {}).__setitem__("big", 2**53))
    yield m("abstain on a question with no abstain option", "rec", lambda c: c.__setitem__("outcome", {"kind": "abstain"}))
    yield m("state change with no verification mode", "rec", lambda c: c["decision_type"].__setitem__("effect", "state_change_in_replayed_log"))
    yield m("tampered input", "req", lambda r: r["observation"]["slots"][1].__setitem__("text", "Annie greets the player warmly."))


def replay_digest_is_stable(req: dict) -> bool:
    """A host recomputing a replayed decision has a new request_id and wall time but the same digest."""
    r = copy.deepcopy(req)
    r["request_id"] = "00000000-0000-4000-8000-000000000000"
    r["clock"]["wall_unix_s"] += 86400
    return request_digest(r) == request_digest(req)


def main() -> int:
    failures = 0
    requests = sorted(EXAMPLES.glob("*.request.json"))
    if not requests:
        print("no examples found")
        return 1
    for req_path in requests:
        name = req_path.name.removesuffix(".request.json")
        req = load(req_path)
        errs = schema_errors(REQUEST, req)
        records = sorted(EXAMPLES.glob(f"{name}.record*.json"))
        if not records:
            errs.append("no record for this request")
        for rec_path in records:
            rec = load(rec_path)
            errs += [f"{rec_path.name}: {e}" for e in schema_errors(RECORD, rec) + semantic_errors(req, rec)]
        status = "ok" if not errs else "FAIL"
        print(f"{status:4} {name} ({len(records)} record{'s' if len(records) != 1 else ''})")
        for e in errs:
            print(f"     {e}")
        failures += bool(errs)

    base_req = load(EXAMPLES / "game-of-mods.should-speak.request.json")
    base_rec = load(EXAMPLES / "game-of-mods.should-speak.record.json")
    for desc, r, c in negative_cases(base_req, base_rec):
        if desc != "tampered input":
            c["input_digest"] = request_digest(r)
        rejected = bool(schema_errors(REQUEST, r) or schema_errors(RECORD, c) or semantic_errors(r, c))
        print(f"{'ok' if rejected else 'FAIL':4} rejects: {desc}")
        failures += not rejected
    stable = replay_digest_is_stable(base_req)
    print(f"{'ok' if stable else 'FAIL':4} digest ignores request_id and wall time")
    failures += not stable
    print("all checks passed" if not failures else f"{failures} check(s) failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
