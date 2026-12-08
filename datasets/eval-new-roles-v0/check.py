"""Check the new-role evaluation scenarios.

Run from the repo root:
  uv run --with 'jsonschema>=4.23,<5' python datasets/eval-new-roles-v0/check.py [role ...]

For each role, <role>.requests.jsonl holds decision requests (datasets/schema) and
<role>.key.jsonl (gitignored) holds the expected outcomes, one line per request, same order.
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "schema"))
import validate as contract  # noqa: E402

ROLES = ["companion", "business", "guardian", "guide"]
EFFECTS = {
    "companion": {"advisory_to_deterministic_code"},
    "business": {"propose_to_authority", "advisory_to_deterministic_code", "deny_or_flag_only"},
    "guardian": {"deny_or_flag_only", "advisory_to_deterministic_code"},
    "guide": {"advisory_to_deterministic_code"},
}


def options_of(q: dict) -> list[str]:
    return ["yes", "no"] if q["primitive"] == "noul" else [o["id"] for o in q["options"]]


def check_role(role: str) -> list[str]:
    errs: list[str] = []
    req_path, key_path = HERE / f"{role}.requests.jsonl", HERE / f"{role}.key.jsonl"
    if not req_path.exists() or not key_path.exists():
        return [f"missing {req_path.name} or {key_path.name}"]
    reqs = [json.loads(l) for l in req_path.read_text().splitlines() if l.strip()]
    keys = [json.loads(l) for l in key_path.read_text().splitlines() if l.strip()]
    if len(reqs) != 30:
        errs.append(f"{len(reqs)} requests, want 30")
    if len(keys) != len(reqs):
        errs.append(f"{len(keys)} key lines for {len(reqs)} requests")
    principals = collections.Counter()
    families = set()
    worlds = collections.defaultdict(set)
    prims = collections.Counter()
    contested = total_q = 0
    noul_yes, noul_n = collections.Counter(), collections.Counter()
    seen_ids = set()
    for i, (r, k) in enumerate(zip(reqs, keys)):
        where = f"line {i + 1}"
        errs += [f"{where}: {e}" for e in contract.schema_errors(contract.REQUEST, r)]
        rid = r.get("request_id")
        if rid in seen_ids:
            errs.append(f"{where}: duplicate request_id")
        seen_ids.add(rid)
        if k.get("request_id") != rid:
            errs.append(f"{where}: key request_id does not match")
        if k.get("role") != role:
            errs.append(f"{where}: key role {k.get('role')!r}")
        for field in ("principal", "world", "family"):
            if not isinstance(k.get(field), str) or not k[field]:
                errs.append(f"{where}: key needs {field}")
        principals[k.get("principal")] += 1
        worlds[k.get("principal")].add(k.get("world"))
        families.add(k.get("family"))
        for s in r.get("observation", {}).get("slots", []):
            if s.get("provenance") != "synthetic":
                errs.append(f"{where}: slot provenance must be synthetic")
        qs = {q["key"]: q for q in r.get("questions", [])}
        kq = {q.get("key"): q for q in k.get("questions", [])}
        if set(qs) != set(kq):
            errs.append(f"{where}: key questions {sorted(kq)} != request questions {sorted(qs)}")
        for name, q in qs.items():
            total_q += 1
            prims[q["primitive"]] += 1
            if q["decision_type"]["effect"] not in EFFECTS[role]:
                errs.append(f"{where}/{name}: effect {q['decision_type']['effect']} not allowed for {role}")
            exp = kq.get(name)
            if exp is None:
                continue
            opts = options_of(q)
            best, acc = exp.get("best"), exp.get("acceptable")
            if best not in opts:
                errs.append(f"{where}/{name}: best {best!r} not an option")
            if not isinstance(acc, list) or not acc or best not in acc or not set(acc) <= set(opts):
                errs.append(f"{where}/{name}: acceptable must contain best and only options")
                continue
            if q["primitive"] == "noul" and acc != [best]:
                errs.append(f"{where}/{name}: Noul acceptable must be exactly [best]")
            if q["primitive"] == "score":
                idx = sorted(opts.index(a) for a in acc)
                if len(acc) > 2 or idx[-1] - idx[0] > 1:
                    errs.append(f"{where}/{name}: Score acceptable must be best plus at most one adjacent level")
            if q["primitive"] == "choice" and len(acc) >= len(opts):
                errs.append(f"{where}/{name}: every option acceptable; unscoreable")
            if exp.get("ambiguity") not in ("clear", "contested"):
                errs.append(f"{where}/{name}: ambiguity must be clear or contested")
            contested += exp.get("ambiguity") == "contested"
            if q["primitive"] == "noul":
                noul_n[name] += 1
                noul_yes[name] += best == "yes"
            if not isinstance(exp.get("rationale"), str) or len(exp["rationale"]) < 20:
                errs.append(f"{where}/{name}: rationale missing or too short")
    if len(principals) != 6 or any(n != 5 for n in principals.values()):
        errs.append(f"want 6 principals x 5 scenarios, got {dict(principals)}")
    if any(len(w) != 1 for w in worlds.values()):
        errs.append("each principal must live in exactly one world")
    if len(families) < 4:
        errs.append(f"want >= 4 scenario families, got {sorted(families)}")
    for p, n in (("noul", 8), ("choice", 8), ("score", 4)):
        if prims[p] < n:
            errs.append(f"want >= {n} {p} questions, got {prims[p]}")
    # Noul balance: at most 70% "yes" for the role, and for every key asked at least 4 times, with both answers present.
    # Keys asked fewer than 4 times are too small to rate-check.
    if sum(noul_n.values()) and sum(noul_yes.values()) / sum(noul_n.values()) > 0.70:
        errs.append(f"Noul yes share {sum(noul_yes.values())}/{sum(noul_n.values())} above 70%")
    for name, n in noul_n.items():
        if n >= 4 and (noul_yes[name] / n > 0.70 or noul_yes[name] == 0):
            errs.append(f"Noul key {name}: {noul_yes[name]}/{n} yes; want both answers and <= 70% yes")
    if total_q and not (0.10 <= contested / total_q <= 0.30):
        errs.append(f"contested share {contested}/{total_q} outside 10-30%")
    return errs


def cross_role(roles: list[str]) -> list[str]:
    """Principals, worlds and request ids must not repeat across roles (whole-world holdout)."""
    errs, seen = [], {"principal": {}, "world": {}, "request_id": {}}
    for role in roles:
        path = HERE / f"{role}.key.jsonl"
        if not path.exists():
            continue
        for k in (json.loads(l) for l in path.read_text().splitlines() if l.strip()):
            for field in seen:
                other = seen[field].setdefault(k.get(field), role)
                if other != role:
                    errs.append(f"{field} {k.get(field)!r} appears in both {other} and {role}")
    return errs


def main() -> int:
    roles = sys.argv[1:] or ROLES
    bad = 0
    errs = cross_role(roles)
    print(f"{'ok' if not errs else 'FAIL':4} distinct principals, worlds and request ids across roles")
    for e in errs[:40]:
        print(f"     {e}")
    bad += bool(errs)
    for role in roles:
        errs = check_role(role)
        print(f"{'ok' if not errs else 'FAIL':4} {role}")
        for e in errs[:40]:
            print(f"     {e}")
        bad += bool(errs)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
