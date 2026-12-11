"""Unit self-tests for datasets/relabel_should_speak.py (CI-active, pure stdlib)."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import relabel_should_speak as R  # noqa: E402


def _write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_extract_single_and_multi_key() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        req_path = d / "reqs.jsonl"
        _write_jsonl(
            req_path,
            [
                {
                    "request_id": "req-1",
                    "questions": [
                        {"key": "dialogue_intent", "options": ["ask", "deflect", "warn"]},
                        {"key": "ambient_topic", "options": ["none", "chore"]},
                        {"key": "trust_shift", "options": ["less", "same", "more"]},
                    ],
                }
            ],
        )

        # Multi-key extract emits unique rid::key + origin_request_id
        out_multi = d / "multi.jsonl"
        assert R.cmd_extract([req_path], out_multi, ["dialogue_intent", "ambient_topic"]) == 0
        rows = [json.loads(ln) for ln in out_multi.read_text().splitlines() if ln.strip()]
        assert len(rows) == 2
        assert rows[0]["request_id"] == "req-1::dialogue_intent"
        assert rows[0]["origin_request_id"] == "req-1"
        assert [q["key"] for q in rows[0]["questions"]] == ["dialogue_intent"]
        assert rows[1]["request_id"] == "req-1::ambient_topic"
        assert rows[1]["origin_request_id"] == "req-1"

        # Single-key extract preserves plain request_id for backward compatibility
        out_single = d / "single.jsonl"
        assert R.cmd_extract([req_path], out_single, ["dialogue_intent"]) == 0
        srows = [json.loads(ln) for ln in out_single.read_text().splitlines() if ln.strip()]
        assert len(srows) == 1
        assert srows[0]["request_id"] == "req-1"
        assert "origin_request_id" not in srows[0]
    print("ok   extract single-key and multi-key composite request_ids")


def test_merge_min_samples_buckets_and_stats_sections() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        base = d / "base.targets.jsonl"
        _write_jsonl(
            base,
            [
                {
                    "request_id": "r1",
                    "targets": [
                        {
                            "key": "dialogue_intent",
                            "options": ["ask", "deflect", "warn"],
                            "distribution_bp": [0, 10000, 0],
                            "eligible": True,
                        },
                        {
                            "key": "ambient_topic",
                            "options": ["none", "chore"],
                            "distribution_bp": [10000, 0],
                            "eligible": True,
                        },
                    ],
                },
                {
                    "request_id": "r2",
                    "targets": [
                        {
                            "key": "dialogue_intent",
                            "options": ["ask", "deflect", "warn"],
                            "distribution_bp": None,
                            "eligible": False,  # rescued when merged
                        }
                    ],
                },
                {
                    "request_id": "r3",
                    "targets": [
                        {
                            "key": "dialogue_intent",
                            "options": ["ask", "deflect", "warn"],
                            "distribution_bp": [0, 10000, 0],
                            "eligible": True,
                        }
                    ],
                },
            ],
        )

        pred = d / "pred.jsonl"
        _write_jsonl(
            pred,
            [
                {"header": {"teacher": "hf-router:Amazon-FMR/Ergo:wafer", "use": "training"}},
                # r1 dialogue_intent: valid 3/3 split vote
                {
                    "request_id": "r1::dialogue_intent",
                    "origin_request_id": "r1",
                    "key": "dialogue_intent",
                    "samples": ["warn", "warn", "ask"],
                    "distribution_bp": {"warn": 6667, "ask": 3333},
                    "valid": True,
                    "usage": {"cost": 0.01},
                },
                # r2 dialogue_intent: 2/3 partial tie (valid=False because <3 samples)
                {
                    "request_id": "r2::dialogue_intent",
                    "origin_request_id": "r2",
                    "key": "dialogue_intent",
                    "samples": ["ask", "warn"],
                    "distribution_bp": {"ask": 5000, "warn": 5000},
                    "valid": False,
                    "usage": {"cost": 0.01},
                },
                # r3 dialogue_intent: 3 samples but valid=False -> ge3_invalid, must be REJECTED even at min_samples=2
                {
                    "request_id": "r3::dialogue_intent",
                    "origin_request_id": "r3",
                    "key": "dialogue_intent",
                    "samples": ["ask", "ask", "ask"],
                    "distribution_bp": {"ask": 10000},
                    "valid": False,
                    "usage": {"cost": 0.01},
                },
                # r1 ambient_topic: legacy unprefixed request_id
                {
                    "request_id": "r1",
                    "key": "ambient_topic",
                    "samples": ["chore", "chore", "chore"],
                    "distribution_bp": {"chore": 10000},
                    "valid": True,
                    "usage": {"cost": 0.01},
                },
            ],
        )

        # Default min_samples=3 rejects r2 (2/3 partial) and r3 (ge3_invalid)
        out3 = d / "out3.targets.jsonl"
        stats_file = d / "stats.json"
        assert (
            R.cmd_merge(
                base,
                [pred],
                out3,
                ["dialogue_intent"],
                min_samples=3,
                stats_json=stats_file,
                stats_section="strict3",
            )
            == 0
        )
        rows3 = [json.loads(ln) for ln in out3.read_text().splitlines() if ln.strip()]
        t_r1 = rows3[0]["targets"][0]
        assert t_r1["eligible"] is True
        assert t_r1["votes"] == {"ask": 1, "deflect": 0, "warn": 2}  # full-option dict
        assert t_r1["split_vote"] is True
        assert rows3[1]["targets"][0]["eligible"] is False  # r2 not merged under min_samples=3
        assert rows3[2]["targets"][0]["distribution_bp"] == [0, 10000, 0]  # r3 fallback kept

        # min_samples=2 rescues r2 (2/3 partial), still rejects r3 (ge3_invalid), updates same stats_file cleanly
        out2 = d / "out2.targets.jsonl"
        assert (
            R.cmd_merge(
                base,
                [pred],
                out2,
                ["dialogue_intent", "ambient_topic"],
                min_samples=2,
                stats_json=stats_file,
                stats_section="partial2",
            )
            == 0
        )
        rows2 = [json.loads(ln) for ln in out2.read_text().splitlines() if ln.strip()]
        assert rows2[1]["targets"][0]["eligible"] is True  # r2 rescued
        assert rows2[2]["targets"][0]["distribution_bp"] == [0, 10000, 0]  # r3 STILL rejected
        assert rows2[0]["targets"][1]["votes"] == {"none": 0, "chore": 3}  # legacy unprefixed rid worked

        stats = json.loads(stats_file.read_text())
        assert "strict3" in stats and "partial2" in stats
        di = stats["partial2"]["keys"]["dialogue_intent"]
        assert di["pred_sample_buckets"] == {"3_of_3_valid": 1, "2_of_3_partial": 1, "ge3_invalid": 1}
        assert di["replaced"] == 2
        assert di["matched_previously_eligible"] == 1
        assert di["rescued_previously_ineligible"] == 1
        assert di["missing_fallback"] == 1
        assert di["ties_broken_first_opt"] == 1
    print("ok   merge min_samples=3 vs 2, ge3_invalid rejection, full-option votes, stats sections")


def test_merge_duplicate_and_eval_only_guards() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        base = d / "base.targets.jsonl"
        _write_jsonl(
            base,
            [
                {
                    "request_id": "r1",
                    "targets": [
                        {"key": "dialogue_intent", "options": ["ask", "warn"], "distribution_bp": [10000, 0], "eligible": True}
                    ],
                }
            ],
        )
        p1 = d / "p1.jsonl"
        p2 = d / "p2.jsonl"
        row = {
            "request_id": "r1::dialogue_intent",
            "key": "dialogue_intent",
            "samples": ["warn", "warn", "warn"],
            "distribution_bp": {"warn": 10000},
            "valid": True,
        }
        _write_jsonl(p1, [{"header": {"use": "training"}}, row])
        _write_jsonl(p2, [{"header": {"use": "training"}}, row])

        # Duplicate refusal by default
        failed = False
        try:
            R.cmd_merge(base, [p1, p2], d / "dup.jsonl", ["dialogue_intent"], min_samples=3)
        except SystemExit as e:
            failed = "Duplicate prediction" in str(e)
        assert failed, "expected SystemExit on duplicate (rid, key)"

        # Allowed with explicit flag
        assert (
            R.cmd_merge(base, [p1, p2], d / "dup_ok.jsonl", ["dialogue_intent"], min_samples=3, allow_duplicate_preds=True)
            == 0
        )

        # Refuses evaluation-only predictions
        p_eval = d / "peval.jsonl"
        _write_jsonl(p_eval, [{"header": {"use": "evaluation-only"}}, row])
        refused = False
        try:
            R.cmd_merge(base, [p_eval], d / "eval.jsonl", ["dialogue_intent"], min_samples=3)
        except SystemExit as e:
            refused = "evaluation-only" in str(e)
        assert refused, "expected SystemExit on evaluation-only predictions"
    print("ok   merge duplicate refusal, --allow-duplicate-preds, and evaluation-only refusal")


def main() -> int:
    test_extract_single_and_multi_key()
    test_merge_min_samples_buckets_and_stats_sections()
    test_merge_duplicate_and_eval_only_guards()
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
