"""Self-test of the runner and scorer, offline. Exits non-zero on any failure.

  python3 evaluation/decision_eval/selftest.py

A fake Bedrock client returns, in turn: a correct tool answer, the same as a JSON string, a flat map, an option id
that is not offered, a reply with no tool block, and a raised exception. Only the first three may count as valid,
and a run where every call fails must score zero, not the first-option tie-break.
"""
from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import subprocess
import sys
import tempfile
import types

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run  # noqa: E402

# A full request, from the schema's worked examples, with its questions replaced by two small ones.
REQUEST = json.loads((HERE.parent.parent / "datasets/schema/examples/game-of-mods.should-speak.request.json").read_text())
REQUEST["questions"] = [
    {"key": "should_reach_out", "primitive": "noul", "text": "Reach out?",
     "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "test"}},
    {"key": "mode", "primitive": "choice", "text": "Mode?", "option_source": "authored",
     "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "test"},
     "options": [{"id": "listen", "text": "Listen"}, {"id": "comfort", "text": "Comfort"}]},
]
GOOD = {"should_reach_out": "no", "mode": "comfort"}


def reply(inp):
    return {"output": {"message": {"content": [{"toolUse": {"name": "answer", "input": inp}}]}},
            "usage": {"inputTokens": 10, "outputTokens": 5}, "stopReason": "tool_use"}


class FakeClient:
    def __init__(self, script):
        self.script = itertools.cycle(script)
        self.calls = []

    def converse(self, **kw):
        self.calls.append(kw)
        r = next(self.script)
        if isinstance(r, Exception):
            raise r
        return r


def answers_for(script, samples=1):
    t = run.Bedrock("fake", None, 0.0, 64, client=FakeClient(script))
    return run.answer_request(t, REQUEST, samples), t


def main() -> int:
    failures = []

    def check(name, cond):
        print(("ok   " if cond else "FAIL ") + name)
        if not cond:
            failures.append(name)

    cases = {
        "object": reply({"answers": GOOD}),
        "json string": reply(json.dumps({"answers": GOOD})),
        "flat map": reply(GOOD),
    }
    for name, r in cases.items():
        rows, t = answers_for([r])
        check(f"{name} is valid", all(x["valid"] for x in rows))
        check(f"{name} is one-hot on the answer",
              rows[1]["distribution_bp"] == {"listen": 0, "comfort": 10000} and rows[0]["distribution_bp"]["no"] == 10000)
    check("forced tool choice is sent", t.client.calls[0]["toolConfig"]["toolChoice"] == {"tool": {"name": "answer"}})

    bad = {
        "option not offered": reply({"answers": {"should_reach_out": "maybe", "mode": "shout"}}),
        "no tool block": {"output": {"message": {"content": [{"text": "I think no."}]}}, "usage": {}},
        "unparseable string": reply("no, comfort"),
        "exception": RuntimeError("ThrottlingException"),
    }
    for name, r in bad.items():
        rows, _ = answers_for([r])
        check(f"{name} is invalid", not any(x["valid"] for x in rows))
        check(f"{name} has an all-zero distribution", all(sum(x["distribution_bp"].values()) == 0 for x in rows))

    rows, _ = answers_for([reply({"answers": GOOD}), RuntimeError("x"), reply({"answers": GOOD})], samples=3)
    check("2 of 3 samples valid: marked invalid", not rows[1]["valid"])
    check("2 of 3 samples valid: distribution from the valid ones", rows[1]["distribution_bp"]["comfort"] == 10000)

    # End to end: a run where every call fails must score zero.
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        (d / "r.jsonl").write_text(json.dumps(REQUEST) + "\n")
        (d / "k.jsonl").write_text(json.dumps({"request_id": REQUEST["request_id"], "role": "test", "questions": [
            {"key": "should_reach_out", "best": "no", "acceptable": ["no"], "ambiguity": "clear"},
            {"key": "mode", "best": "listen", "acceptable": ["listen"], "ambiguity": "clear"}]}) + "\n")
        t = run.Bedrock("fake", None, 0.0, 64, client=FakeClient([RuntimeError("down")]))
        args = argparse.Namespace(out=d / "p.jsonl", samples=1, workers=2, teacher="bedrock", temperature=0.0,
                                  requests=[d / "r.jsonl"])
        run.run(t, [REQUEST], args)
        out = subprocess.run([sys.executable, str(HERE / "score.py"), "--pred", str(d / "p.jsonl"), "--requests",
                              str(d / "r.jsonl"), "--key", str(d / "k.jsonl"), "--json", str(d / "m.json")],
                             capture_output=True, text=True)
        if out.returncode:
            print(out.stdout, out.stderr)
        m = json.loads((d / "m.json").read_text())["groups"]
        g = next(v for k, v in m.items() if k.endswith("/any") and k.startswith("all"))
        check("all-failed run scores zero on choice", g["choice_top1"] == 0.0)
        check("all-failed run scores zero on noul", g["noul_acc"] == 0.0)

    # OpenAI-compatible adapter (hf-router + local Qwen4): structured JSON, <think> stripping, logprobs, rights guards.
    sent_payloads = []
    def fake_transport(url, payload):
        sent_payloads.append((url, payload))
        return {
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": "<think>short reasoning</think>\n```json\n" + json.dumps({"answers": GOOD}) + "\n```"},
                "logprobs": {"content": [{"token": "comfort", "logprob": -0.05, "top_logprobs": [{"token": "comfort", "logprob": -0.05}, {"token": "listen", "logprob": -3.0}]}]},
            }],
            "usage": {"prompt_tokens": 120, "completion_tokens": 45},
        }

    hf = run.OpenAIChat(
        base_url="https://router.huggingface.co/v1",
        model="Amazon-FMR/Ergo:akashml",
        api_key="test-token",
        temperature=0.0,
        max_tokens=2048,
        name="hf-router:Amazon-FMR/Ergo:akashml",
        use_rights=run.hf_router_rights("akashml", eval_only=False, provider_tos_verified=False),
        reasoning_effort="low",
        logprobs=True,
        transport=fake_transport,
    )
    rows = run.answer_request(hf, REQUEST, samples=1)
    check("hf-router strips <think> + fence and parses valid JSON", all(x["valid"] for x in rows))
    check("hf-router pins model:provider and sends reasoning_effort + logprobs",
          sent_payloads[0][1]["model"] == "Amazon-FMR/Ergo:akashml"
          and sent_payloads[0][1]["reasoning_effort"] == "low"
          and sent_payloads[0][1]["logprobs"] is True)
    check("hf-router records logprobs_count in usage", rows[0]["usage"].get("logprobs_count") == 1)

    # Rights guard: Bedrock, Reka, and Relace must be rejected unless --eval-only is passed (even with --provider-tos-verified).
    for blocked in ("amazon-bedrock", "reka", "relace"):
        threw = False
        try:
            run.hf_router_rights(blocked, eval_only=False, provider_tos_verified=True)
        except ValueError:
            threw = True
        check(f"hf-router rejects {blocked} without --eval-only", threw)
    check("hf-router allows amazon-bedrock with --eval-only",
          "evaluation-only" in run.hf_router_rights("amazon-bedrock", eval_only=True, provider_tos_verified=False))
    check("hf-router allows akashml for training",
          "training-permitted" in run.hf_router_rights("akashml", eval_only=False, provider_tos_verified=False))

    # Local teacher rights guard: requires --eval-only or explicit licence attestation.
    threw = False
    try:
        run.local_rights("some-model", eval_only=False, licence_verified=False)
    except ValueError:
        threw = True
    check("local rejects unattested model without --eval-only", threw)
    check("local allows --eval-only", "evaluation-only" in run.local_rights("some-model", eval_only=True, licence_verified=False))
    check("local allows attested model", "training-permitted" in run.local_rights("Qwen4-35B-A3B", eval_only=False, licence_verified=True))

    # --resume on duplicate request_id single-question rows must neither drop incomplete keys nor re-send valid ones.
    with tempfile.TemporaryDirectory() as td:
        out_p = pathlib.Path(td) / "resume.pred.jsonl"
        sub_a = dict(REQUEST, questions=[REQUEST["questions"][0]])  # should_reach_out
        sub_b = dict(REQUEST, questions=[REQUEST["questions"][1]])  # mode
        # Prior file has key 1 (second/last key) valid and key 0 invalid
        out_p.write_text(
            json.dumps({"header": {"teacher": "fake"}}) + "\n"
            + json.dumps({"request_id": REQUEST["request_id"], "key": "should_reach_out", "teacher": "fake",
                          "samples": [], "distribution_bp": {"yes": 0, "no": 0}, "valid": False, "usage": {}}) + "\n"
            + json.dumps({"request_id": REQUEST["request_id"], "key": "mode", "teacher": "fake",
                          "samples": ["comfort"], "distribution_bp": {"listen": 0, "comfort": 10000}, "valid": True, "usage": {}}) + "\n"
        )
        seen_keys = []

        class CountingTeacher:
            name = "counting"
            use_rights = "test"

            def answer(self, req):
                seen_keys.append(req["questions"][0]["key"])
                return {"answers": {"should_reach_out": "no"}}, {}

        ns = types.SimpleNamespace(
            teacher="counting", samples=1, temperature=0.0, requests=[], workers=1,
            out=out_p, resume=True, reasoning_effort=None, logprobs=False,
        )
        run.run(CountingTeacher(), [sub_a, sub_b], ns)
        res_rows = [json.loads(ln) for ln in out_p.read_text().splitlines()[1:] if ln.strip()]
        check("resume with shared request_id re-runs only invalid key", seen_keys == ["should_reach_out"])
        check("resume with shared request_id preserves both keys in output",
              {r["key"] for r in res_rows} == {"should_reach_out", "mode"} and all(r["valid"] for r in res_rows))

    print("PASS" if not failures else f"{len(failures)} FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
