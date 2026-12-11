"""Generate reproducible Python-to-Swift premise-builder golden parity fixtures.

Runs `system-one/data.py:canonical_slots`, `system-one/train_cross.py:format_numeric_cues`,
and `system-one/train_nli.py:extract_focus_lines` directly to emit JSON fixtures consumed by
`apple/Tests/ArkavoCognitionCoreTests/ArkavoCognitionCoreTests.swift`.

Default mode writes `apple/Tests/ArkavoCognitionCoreTests/Fixtures/premise_parity_golden.json`
from committed `eval-new-roles-v0` / `eval-new-roles-v1` requests plus adversarial edge cases
(floats `40.0`/`-0.0`, integers > `Int64.max`, extreme budget ratios `10^17 / 1`, omitted `slots`,
`history` + `entities` + unescaped `/`, all Python `splitlines()` / `strip()` Unicode boundaries,
emoji/combining-mark code-point length checks, and canonical-equivalent Unicode deduplication).

Usage:
  uv run --python 3.12 --with mlx --with numpy --with tokenizers \\
      python3 system-one/gen_premise_parity_fixtures.py
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "system-one"))
sys.path.insert(0, str(ROOT / "evaluation" / "decision_eval"))
import data as D  # noqa: E402
import train_nli as TN  # noqa: E402
from train_cross import format_numeric_cues  # noqa: E402


def make_fixture(name: str, req: dict[str, Any], q: dict[str, Any], max_lines: int = 2) -> dict[str, Any]:
    slots = D.canonical_slots(req, multi_role=True)
    return {
        "name": name,
        "observation": req["observation"],
        "question_key": q["key"],
        "question_text": q.get("text") or "",
        "max_lines": max_lines,
        "expected_cues": format_numeric_cues(req.get("observation") or {}),
        "expected_focus": TN.extract_focus_lines(slots, q, max_lines=max_lines),
        "expected_premise": TN.build_premise_str(req, q=q, add_cues=True),
        "expected_premise_no_cues": TN.build_premise_str(req, q=q, add_cues=False),
    }


def adversarial_edge_cases() -> list[tuple[str, dict[str, Any], dict[str, Any], int]]:
    return [
        (
            "edge_all_cues_history_entity_floats",
            {
                "request_id": "edge-all-cues",
                "observation": {
                    "slots": [
                        {"slot": "offer", "text": "Seller asks 180000 for rare chronometer."},
                        {"slot": "goal", "text": "Stay below budget and inspect seller strikes.\nCheck chronometer warranty before purchase."},
                        {"slot": "state", "text": "Negotiation round 3"},
                        {"slot": "other", "text": "Quiet mode active"},
                    ],
                    "features": {
                        "char_count": 310,
                        "limit_chars": 280,
                        "amount_minor": 180000,
                        "budget_remaining_minor": 150000,
                        "owner_ceiling_minor": 170000,
                        "seller_prices_minor": [195000, 180000],
                        "local_hour": 23,
                        "quiet_hours_start_hour": 22,
                        "quiet_hours_end_hour": 7,
                        "strike_count": 3,
                        "ban_review_threshold_strikes": 3,
                        "dwell_s": 42.5,
                        "reading_time_est_s": 40.0,
                        "zero_neg": -0.0,
                        "verified": True,
                        "huge_id": 100000000000000000000,
                    },
                    "entities": [
                        {
                            "id": "seller_1",
                            "kind": "vendor",
                            "spatial": {"frame": "market", "units": "m", "position": [1, 2, 0]},
                            "attributes": {"trust": 0.75, "tag": "a/b", "exact_float": 40.0},
                        }
                    ],
                    "witness": ["cam_1", "audio_1"],
                    "history": [{"action": "counter_offer", "outcome": "rejected"}],
                },
            },
            {"key": "purchase_decision", "text": "Should the agent inspect chronometer warranty before purchase?"},
            2,
        ),
        (
            "edge_extreme_budget_ratio_omitted_slots",
            {
                "request_id": "edge-extreme-ratio",
                "observation": {
                    "features": {
                        "amount_minor": 100000000000000000,
                        "budget_remaining_minor": 1,
                        "exact_float_val": 40.0,
                        "big_counter": 99999999999999999999999,
                    }
                },
            },
            {"key": "budget_check", "text": "Does amount exceed budget ceiling?"},
            2,
        ),
        (
            "edge_unicode_splitlines_strip_length_dedupe",
            {
                "request_id": "edge-unicode-free-text",
                "observation": {
                    "slots": [
                        {
                            "slot": "memory",
                            # Exercises \v, \f, \x1c-\x1e, \x85, \u2028, \u2029, \x1f strip,
                            # combining-mark code-point length (7 graphemes / 8 scalars: "fox\u0301 box"),
                            # and canonical-equivalent dedupe ("caf\u00e9" vs "cafe\u0301").
                            "text": (
                                "\x1falert beacon alpha\x1f\v"
                                "second beacon alpha\f"
                                "caf\u00e9 beacon alpha\x1c"
                                "cafe\u0301 beacon alpha\x1d"
                                "gamma beacon alpha\x1e"
                                "delta beacon alpha\x85"
                                "fox\u0301 box\u2028"
                                "omega beacon alpha\u2029"
                                "trailing line"
                            ),
                        },
                        {
                            "slot": "journey",
                            # Exactly 7 grapheme clusters ("abc def" = 7) vs 8 Unicode scalars with combining acute
                            "text": "fox\u0301 box",
                        },
                    ]
                },
            },
            {"key": "beacon_alpha", "text": "Which fox box beacon alpha alert fired?"},
            6,
        ),
        (
            "edge_contract_valid_string_escapes",
            {
                "request_id": "edge-contract-valid-escapes",
                "observation": {
                    "slots": [
                        {
                            "slot": "context",
                            "text": "Quote \"alpha\" \\ backslash\tand café naïve 🚀",
                        }
                    ],
                    "features": {
                        "char_count": 120,
                        "limit_chars": 280,
                        "note": "line1\nline2 \"quoted\" \\ slash",
                        "tag": "café/naïve",
                    },
                },
            },
            {"key": "reply_style", "text": "Should the agent quote alpha backslash?"},
            2,
        ),
        (
            "edge_max_lines_zero",
            {
                "request_id": "edge-max-lines-zero",
                "observation": {
                    "slots": [
                        {"slot": "memory", "text": "Chronometer warranty expires tomorrow morning."},
                    ]
                },
            },
            {"key": "warranty_check", "text": "Check chronometer warranty expiry."},
            0,
        ),
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        type=pathlib.Path,
        default=ROOT / "apple/Tests/ArkavoCognitionCoreTests/Fixtures/premise_parity_golden.json",
    )
    ap.add_argument(
        "--full-corpus",
        action="store_true",
        help="Emit every question across eval-new-roles-v0, eval-new-roles-v1, and (if present) character.requests.jsonl",
    )
    args = ap.parse_args()

    fixtures: list[dict[str, Any]] = []
    for name, req, q, max_lines in adversarial_edge_cases():
        fixtures.append(make_fixture(name, req, q, max_lines=max_lines))

    tracked_role_files = [
        ROOT / "datasets/eval-new-roles-v0/business.requests.jsonl",
        ROOT / "datasets/eval-new-roles-v0/guardian.requests.jsonl",
        ROOT / "datasets/eval-new-roles-v0/guide.requests.jsonl",
        ROOT / "datasets/eval-new-roles-v0/companion.requests.jsonl",
        ROOT / "datasets/eval-new-roles-v1/business.requests.jsonl",
        ROOT / "datasets/eval-new-roles-v1/guardian.requests.jsonl",
        ROOT / "datasets/eval-new-roles-v1/guide.requests.jsonl",
        ROOT / "datasets/eval-new-roles-v1/companion.requests.jsonl",
    ]

    if args.full_corpus:
        all_paths = list(tracked_role_files)
        char_path = ROOT / "datasets/e2b-s1/character.requests.jsonl"
        if char_path.exists():
            all_paths.append(char_path)
        for p in all_paths:
            tag = f"{p.parent.name}:{p.stem}"
            for ln in p.read_text().splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                for q in r["questions"]:
                    fixtures.append(make_fixture(f"{tag}:{r['request_id']}:{q['key']}", r, q))
    else:
        # Compact deterministic committed suite: first 2 requests per tracked multi-role file (covering all 4 roles x v0/v1)
        for p in tracked_role_files:
            tag = f"{p.parent.name}:{p.stem}"
            rows = [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
            picked = 0
            for r in rows:
                for q in r["questions"]:
                    fixtures.append(make_fixture(f"{tag}:{r['request_id']}:{q['key']}", r, q))
                picked += 1
                if picked >= 2:
                    break

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(fixtures, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(fixtures)} golden premise parity fixtures -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
