"""Generate the worked examples in this directory. Fixture data only.

Run from the repo root:  python3 datasets/schema/examples/make_examples.py datasets/schema/examples
"""
import hashlib, json, pathlib, sys

OUT = pathlib.Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def digest(o):
    return "sha256:" + hashlib.sha256(canon(o)).hexdigest()


def request_digest(req):
    """input_digest: the request without its non-deterministic envelope (request_id, clock.wall_unix_s)."""
    view = {k: v for k, v in req.items() if k != "request_id"}
    view["clock"] = {k: v for k, v in req["clock"].items() if k != "wall_unix_s"}
    return digest(view)


W = "sha256:" + hashlib.sha256(b"arkavo-s1 0.1.0 example weights").hexdigest()
S1 = {"id": "arkavo-s1", "version": "0.1.0", "weights_digest": W, "calibration_version": "cal-0", "cutoff_version": "cut-0"}


def pair(name, req, recs):
    (OUT / f"{name}.request.json").write_text(json.dumps(req, indent=2, ensure_ascii=False) + "\n")
    d = request_digest(req)
    locales = {s["locale"] for s in req["observation"].get("slots", [])}
    for i, r in enumerate(recs):
        base = {
            "schema": "arkavo.cognition.decision-record/0.1",
            "request_id": req["request_id"],
            "consumer": req["consumer"],
            "subject": req["subject"],
            "input_digest": d,
            "clock": req["clock"],
            "model": S1,
        }
        q = next(q for q in req["questions"] if q["key"] == r["key"])
        base.update({"primitive": q["primitive"], "decision_type": q["decision_type"]})
        for k in ("rules", "determinism"):
            if k in req:
                base[k] = req[k]
        if len(locales) == 1:
            base["locale"] = next(iter(locales))
        base.update(r)
        suffix = "" if len(recs) == 1 else f".{i + 1}"
        (OUT / f"{name}.record{suffix}.json").write_text(json.dumps(base, indent=2, ensure_ascii=False) + "\n")


# 1. Game of Mods: should_speak when the player approaches (Noul, advisory to game code)
pair(
    "game-of-mods.should-speak",
    {
        "schema": "arkavo.cognition.decision-request/0.1",
        "request_id": "3f1c2a90-7b4e-4c1d-9a2e-5d6f7a8b9c01",
        "consumer": {"app": "game-of-mods", "version": "0.39.0", "device_class": "mac"},
        "subject": {"kind": "entity", "id": "npc:annie"},
        "clock": {"wall_unix_s": 1796688000, "session_id": "sess-0001", "tick": 43200, "tick_rate_hz": 60, "decision_counter": 12},
        "determinism": {"rng_key": "save:0001/npc:annie/12", "sampling_version": "none-argmax-cutoff"},
        "deadline": {"ms": 2000, "ticks": 120, "on_no_answer": "greet"},
        "observation": {
            "slots": [
                {"slot": "world", "text": "First Light: a guided opening arc in a walled garden.", "provenance": "authored", "static": True, "locale": "en"},
                {"slot": "persona", "text": "Annie, a sharp sentinel who guards the border and distrusts newcomers.", "provenance": "authored", "static": True, "locale": "en"},
                {"slot": "context", "text": "The player walks toward Annie while she prunes the outer hedge.", "provenance": "system", "locale": "en"},
            ],
            "entities": [
                {"id": "npc:annie", "kind": "npc", "spatial": {"frame": "zone:first-light", "units": "mm", "position": [12000, 0, -3400], "yaw_millideg": 90000}, "attributes": {"activity": "pruning", "trust_band": 1}},
                {"id": "player", "kind": "player", "spatial": {"frame": "zone:first-light", "units": "mm", "position": [9800, 0, -3100]}},
            ],
            "witness": ["player"],
        },
        "questions": [
            {"key": "should_speak", "primitive": "noul", "text": "Should the character start talking to the player now?",
             "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "gom.NPCDialogueController"}}
        ],
    },
    [{"record_id": "a1b2c3d4-0001-4a5b-8c6d-7e8f90a1b2c3", "key": "should_speak",
      "distribution": [{"option": "yes", "bp": 7300}, {"option": "no", "bp": 2700}],
      "threshold_bp": 4100, "outcome": {"kind": "answer", "choice": "yes"}, "latency_us": 8400}],
)

# 2. Creator: live co-host safety verdict (Choice, deny-or-flag only) escalated
pair(
    "creator.cohost-safety",
    {
        "schema": "arkavo.cognition.decision-request/0.1",
        "request_id": "5e2d1c0b-9a8f-4e7d-8c6b-5a4f3e2d1c02",
        "consumer": {"app": "creator", "version": "2.4.0", "device_class": "mac"},
        "subject": {"kind": "utterance", "id": "utt:live-0042:0187"},
        "clock": {"wall_unix_s": 1796688100, "session_id": "live-0042", "sequence": 187},
        "deadline": {"ms": 100, "on_no_answer": "hold_for_publish_check"},
        "observation": {
            "slots": [
                {"slot": "context", "text": "Co-host draft line: 'Let's look at the next clip from the workshop.'", "provenance": "synthetic", "locale": "en"}
            ]
        },
        "questions": [
            {"key": "safety_verdict", "primitive": "choice", "option_source": "authored",
             "options": [{"id": "allow"}, {"id": "flag_sensitive"}, {"id": "block"}],
             "decision_type": {"effect": "deny_or_flag_only", "consumer": "creator.CohostModeration"}}
        ],
    },
    [{"record_id": "a1b2c3d4-0002-4a5b-8c6d-7e8f90a1b2c3", "key": "safety_verdict",
      "distribution": [{"option": "allow", "bp": 5200}, {"option": "flag_sensitive", "bp": 3000}, {"option": "block", "bp": 1800}],
      "outcome": {"kind": "escalate", "escalated_to": "e2b-s2"}, "latency_us": 6100}],
)

# 3. Market: purchase proposal pointing at a signed authority
pair(
    "market.purchase-proposal",
    {
        "schema": "arkavo.cognition.decision-request/0.1",
        "request_id": "7c6b5a49-3e2d-4f1c-9b0a-8f7e6d5c4b03",
        "consumer": {"app": "commerce-agent", "version": "0.1.0", "device_class": "mac"},
        "subject": {"kind": "offer", "id": "offer:fixture-0007"},
        "clock": {"wall_unix_s": 1796688200},
        "deadline": {"ms": 1000, "on_no_answer": "skip"},
        "observation": {
            "slots": [
                {"slot": "offer", "text": "Fixture offer: 12-month licence to a 3D scan pack for non-commercial games.", "provenance": "authored", "locale": "en"},
                {"slot": "goal", "text": "Find props for a garden scene under a 20 USD budget.", "provenance": "synthetic", "locale": "en"},
            ],
            "features": {"amount_minor": 1200, "currency": "USD", "term_months": 12, "budget_remaining_minor": 2000},
        },
        "questions": [
            {"key": "purchase", "primitive": "choice", "option_source": "authored",
             "options": [{"id": "buy"}, {"id": "skip"}, {"id": "request_approval"}],
             "decision_type": {"effect": "propose_to_authority", "consumer": "market.purchase", "authority_ref": "purchase-authority:fixture-0001"}}
        ],
    },
    [{"record_id": "a1b2c3d4-0003-4a5b-8c6d-7e8f90a1b2c3", "key": "purchase",
      "distribution": [{"option": "buy", "bp": 2900}, {"option": "skip", "bp": 1500}, {"option": "request_approval", "bp": 5600}],
      "outcome": {"kind": "answer", "choice": "request_approval"},
      "proposal": {"authority_ref": "purchase-authority:fixture-0001", "offer_id": "offer:fixture-0007", "term_months": 12, "amount_minor": 1200, "currency": "USD"}}],
)

# 4. Roadfall: side-game move (option index from the engine's legal list; compute budget; value head)
pair(
    "roadfall.side-game-move",
    {
        "schema": "arkavo.cognition.decision-request/0.1",
        "request_id": "9d8c7b6a-5f4e-4d3c-ab2a-1f0e9d8c7b04",
        "consumer": {"app": "roadfall", "version": "1.3.0", "device_class": "ipad"},
        "subject": {"kind": "position", "id": "gambit:side:game-0019"},
        "clock": {"wall_unix_s": 1796688300, "ply": 14},
        "rules": {"ruleset_tag": "2026.11.2", "ai_tag": "gambit-ai-v1", "phase": "side_game"},
        "deadline": {"compute_units": 6000, "on_no_answer": "first_legal_move"},
        "observation": {
            "entities": [
                {"id": "morrow-lancer-1", "kind": "lancer", "spatial": {"frame": "board:west", "units": "hex_axial", "position": [3, 4], "mirrored": False}, "attributes": {"side": "east", "has_moved": True}},
                {"id": "relay-west", "kind": "relay", "spatial": {"frame": "board:west", "units": "hex_axial", "position": [5, 6], "mirrored": False}, "attributes": {"side": "west"}},
            ],
            "features": {"material_west": 23, "material_east": 21, "in_check": False},
        },
        "questions": [
            {"key": "next_move", "primitive": "choice", "option_source": "engine", "value_head": True,
             "options": [
                 {"id": "m0", "params": {"piece": "morrow-lancer-1", "from_q": 3, "from_r": 4, "to_q": 4, "to_r": 4}},
                 {"id": "m1", "params": {"piece": "morrow-lancer-1", "from_q": 3, "from_r": 4, "to_q": 4, "to_r": 5}, "flags": ["check"]},
                 {"id": "m2", "params": {"piece": "morrow-lancer-1", "from_q": 3, "from_r": 4, "to_q": 5, "to_r": 6}, "flags": ["capture"]},
             ],
             "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "roadfall.GambitStore"}}
        ],
    },
    [{"record_id": "a1b2c3d4-0004-4a5b-8c6d-7e8f90a1b2c3", "key": "next_move",
      "distribution": [{"option": "m0", "bp": 1100}, {"option": "m1", "bp": 2400}, {"option": "m2", "bp": 6500}],
      "value_bp": 5400, "outcome": {"kind": "answer", "choice": "m2", "reason": "attacks_relay"}, "expected_ply": 14}],
)

# 5. Physical: does this sensed event deserve attention? (embeddings by digest)
pair(
    "sensor.attention",
    {
        "schema": "arkavo.cognition.decision-request/0.1",
        "request_id": "b1a2c3d4-e5f6-4a7b-8c9d-0e1f2a3b4c05",
        "consumer": {"app": "sensor-lab", "version": "0.1.0", "device_class": "mac"},
        "subject": {"kind": "event", "id": "evt:session-03:0041"},
        "clock": {"wall_unix_s": 1796688400, "session_id": "session-03", "sequence": 41},
        "deadline": {"ms": 200, "on_no_answer": "ignore"},
        "observation": {
            "embeddings": [
                {"modality": "video", "encoder": "vjepa2.1-vitb16", "digest": "sha256:" + hashlib.sha256(b"clip-0041").hexdigest(), "t_start_ms": 40500, "t_end_ms": 41033},
                {"modality": "motion", "encoder": "coremotion-raw", "digest": "sha256:" + hashlib.sha256(b"imu-0041").hexdigest(), "t_start_ms": 40500, "t_end_ms": 41033},
            ],
            "entities": [{"id": "obj:cup", "kind": "object", "spatial": {"frame": "device", "units": "mm", "position": [40, -120, 610]}}],
            "features": {"prediction_error_bp": 8100, "persistence_error_bp": 6200},
        },
        "questions": [
            {"key": "attend", "primitive": "noul", "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "sensor-lab.attention"}}
        ],
    },
    [{"record_id": "a1b2c3d4-0005-4a5b-8c6d-7e8f90a1b2c3", "key": "attend",
      "distribution": [{"option": "yes", "bp": 8800}, {"option": "no", "bp": 1200}],
      "outcome": {"kind": "answer", "choice": "yes"}, "latency_us": 3900}],
)

# 6. Viewer: playback safety check that missed its deadline (no_answer with the defined fallback)
pair(
    "viewer.playback-check",
    {
        "schema": "arkavo.cognition.decision-request/0.1",
        "request_id": "c2d3e4f5-a6b7-4c8d-9e0f-1a2b3c4d5e06",
        "consumer": {"app": "arkavo-viewer", "version": "3.1.0", "device_class": "iphone"},
        "subject": {"kind": "protected_item", "id": "0b7e1d2c-3f4a-4b5c-8d6e-7f8091a2b3c4"},
        "clock": {"wall_unix_s": 1796688500},
        "deadline": {"ms": 400, "on_no_answer": "defined_fail_state"},
        "observation": {"features": {"creator_category": "general", "viewer_age_band": "adult"}},
        "questions": [
            {"key": "playback_safe", "primitive": "noul", "decision_type": {"effect": "deny_or_flag_only", "consumer": "viewer.PlaybackGate"}}
        ],
    },
    [{"record_id": "a1b2c3d4-0006-4a5b-8c6d-7e8f90a1b2c3", "key": "playback_safe",
      "distribution": [], "outcome": {"kind": "no_answer", "fallback": "defined_fail_state"}, "latency_us": 400000}],
)
# 7. Game of Mods: trust_shift after a conversation (Score, five levels) where the model abstains
pair(
    "game-of-mods.trust-shift",
    {
        "schema": "arkavo.cognition.decision-request/0.1",
        "request_id": "d3e4f5a6-b7c8-4d9e-8f0a-1b2c3d4e5f07",
        "consumer": {"app": "game-of-mods", "version": "0.39.0", "device_class": "mac"},
        "subject": {"kind": "entity", "id": "npc:annie"},
        "clock": {"wall_unix_s": 1796688600, "session_id": "sess-0001", "tick": 46800, "tick_rate_hz": 60, "decision_counter": 13},
        "determinism": {"rng_key": "save:0001/npc:annie/13", "sampling_version": "none-argmax-cutoff"},
        "deadline": {"ms": 2000, "ticks": 120, "on_no_answer": "same"},
        "observation": {
            "slots": [
                {"slot": "persona", "text": "Annie, a sharp sentinel who guards the border and distrusts newcomers.", "provenance": "authored", "static": True, "locale": "en"},
                {"slot": "context", "text": "The player asked Annie about the gate, then left without waiting for her answer.", "provenance": "system", "locale": "en"},
            ],
            "history": [{"record_id": "a1b2c3d4-0001-4a5b-8c6d-7e8f90a1b2c3", "action": "speak", "outcome": "conversation ended early"}],
        },
        "questions": [
            {"key": "trust_shift", "primitive": "score", "option_source": "authored", "abstain_option": "same",
             "text": "After this exchange, how does the character's trust in the player change?",
             "options": [{"id": "much_less"}, {"id": "less"}, {"id": "same"}, {"id": "more"}, {"id": "much_more"}],
             "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "gom.GossipEngine"}}
        ],
    },
    [{"record_id": "a1b2c3d4-0007-4a5b-8c6d-7e8f90a1b2c3", "key": "trust_shift",
      "distribution": [{"option": "much_less", "bp": 900}, {"option": "less", "bp": 3400}, {"option": "same", "bp": 3300},
                       {"option": "more", "bp": 1800}, {"option": "much_more", "bp": 600}],
      "threshold_bp": 4000, "outcome": {"kind": "abstain", "reason": "below_threshold"}, "latency_us": 7200}],
)

# 8. Roadfall: a model-chosen MORROW reply in a practice run, excluded from credited runs (option C)
pair(
    "roadfall.practice-reply",
    {
        "schema": "arkavo.cognition.decision-request/0.1",
        "request_id": "e4f5a6b7-c8d9-4e0f-9a1b-2c3d4e5f6a08",
        "consumer": {"app": "roadfall", "version": "1.3.0", "device_class": "ipad"},
        "subject": {"kind": "position", "id": "gambit:practice:game-0003"},
        "clock": {"wall_unix_s": 1796688700, "ply": 9},
        "rules": {"ruleset_tag": "2026.11.2", "ai_tag": "arkavo-s1-0.1.0", "phase": "assault", "episode_key": "practice/seed-0000002a/run-1"},
        "deadline": {"compute_units": 6000, "on_no_answer": "first_legal_move"},
        "observation": {
            "entities": [
                {"id": "morrow-gate-1", "kind": "gate", "spatial": {"frame": "board:east", "units": "hex_axial", "position": [-2, 3], "mirrored": True}, "attributes": {"side": "east"}},
            ],
            "features": {"material_west": 19, "material_east": 22, "in_check": False},
        },
        "questions": [
            {"key": "morrow_move", "primitive": "choice", "option_source": "engine",
             "options": [
                 {"id": "m0", "params": {"piece": "morrow-gate-1", "from_q": -2, "from_r": 3, "to_q": -1, "to_r": 3}},
                 {"id": "m1", "params": {"piece": "morrow-gate-1", "from_q": -2, "from_r": 3, "to_q": -2, "to_r": 4}},
             ],
             "decision_type": {"effect": "state_change_in_replayed_log", "consumer": "roadfall.MorrowReply", "verification": "excluded_from_credited"}}
        ],
    },
    [{"record_id": "a1b2c3d4-0008-4a5b-8c6d-7e8f90a1b2c3", "key": "morrow_move",
      "distribution": [{"option": "m0", "bp": 6100}, {"option": "m1", "bp": 3900}],
      "outcome": {"kind": "answer", "choice": "m0"}, "expected_ply": 9}],
)
print("examples written to", OUT)
