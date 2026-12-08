"""Run a teacher over decision requests and write its answers.

  uv run --with boto3 python evaluation/decision_eval/run.py \\
      --teacher bedrock --model-id <bedrock model id> --samples 3 \\
      --requests datasets/eval-new-roles-v0/guide.requests.jsonl --out <predictions.jsonl>

Teachers:
  uniform  every option equally likely (a floor; needs no network)
  oracle   reads the answer key (checks the scorer reaches 100%; never a result)
  bedrock  Amazon Bedrock Converse with a forced JSON tool answer

Each output line: {request_id, key, teacher, samples, distribution_bp, valid, usage}. With
--samples k > 1 the distribution is the vote share across k samples at the given temperature;
with k = 1 it is one-hot. Verbalised confidence is never asked for or used (plan §8.2).

RIGHTS. Every run writes a header line recording how its outputs may be used. Bedrock outputs
are evaluation-only (Service Terms §50.5, plan §5; no permission requested):
no training, threshold fitting or calibration on them.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import pathlib
import random
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from render import SYSTEM, answer_schema, options_of, render  # noqa: E402

RIGHTS = {
    "uniform": "baseline; no model output",
    "oracle": "scorer self-test only; never a result",
    "bedrock": "evaluation-only: AWS Service Terms §50.5 restricts training on Bedrock outputs (no permission requested)",
}


def largest_remainder_bp(counts: dict[str, int], options: list[str]) -> dict[str, int]:
    total = sum(counts.values())
    if total == 0:
        return {o: 0 for o in options}
    raw = {o: counts.get(o, 0) * 10000 / total for o in options}
    bp = {o: int(v) for o, v in raw.items()}
    for o in sorted(options, key=lambda o: raw[o] - bp[o], reverse=True)[: 10000 - sum(bp.values())]:
        bp[o] += 1
    return bp


class Uniform:
    name = "uniform"

    def answer(self, request: dict) -> tuple[dict | None, dict]:
        return None, {}


class Oracle:
    name = "oracle"

    def __init__(self, key_paths: list[pathlib.Path]):
        self.keys = {}
        for path in key_paths:
            for line in path.read_text().splitlines():
                if line.strip():
                    k = json.loads(line)
                    self.keys[k["request_id"]] = {q["key"]: q["best"] for q in k["questions"]}

    def answer(self, request: dict) -> tuple[dict | None, dict]:
        return {"answers": self.keys[request["request_id"]]}, {}


class Bedrock:
    def __init__(self, model_id: str, region: str | None, temperature: float, max_tokens: int,
                 tool_choice: str = "tool", client=None):
        if client is None:
            import boto3  # only needed for this teacher
            from botocore.config import Config

            # Adaptive retries absorb throttling; a call that still fails is recorded as an invalid answer.
            client = boto3.client("bedrock-runtime", region_name=region,
                                  config=Config(retries={"max_attempts": 8, "mode": "adaptive"}, read_timeout=120))
        self.client = client
        self.model_id, self.temperature, self.max_tokens = model_id, temperature, max_tokens
        # "tool" forces the answer tool. Some Bedrock models accept only "any" (some tool) or "auto".
        self.tool_choice = {"tool": {"tool": {"name": "answer"}}, "any": {"any": {}}, "auto": {"auto": {}}}[tool_choice]
        self.name = f"bedrock:{model_id}"

    def answer(self, request: dict) -> tuple[dict | None, dict]:
        tool = {"toolSpec": {"name": "answer", "description": "Submit one option id per question.",
                             "inputSchema": {"json": answer_schema(request)}}}
        started = time.monotonic()
        resp = self.client.converse(
            modelId=self.model_id,
            system=[{"text": SYSTEM}],
            messages=[{"role": "user", "content": [{"text": render(request)}]}],
            inferenceConfig={"temperature": self.temperature, "maxTokens": self.max_tokens},
            toolConfig={"tools": [tool], "toolChoice": self.tool_choice},
        )
        usage = dict(resp.get("usage", {}))
        usage["latency_ms"] = int((time.monotonic() - started) * 1000)
        usage["stop_reason"] = resp.get("stopReason", "")
        for block in resp.get("output", {}).get("message", {}).get("content", []):
            if "toolUse" in block:
                return parse_reply(block["toolUse"].get("input"), request), usage
        usage["error"] = "no toolUse block"
        return None, usage


def parse_reply(reply, request: dict) -> dict | None:
    """Accept {"answers": {...}}, the same as a JSON string, or a flat {key: option} map.

    Leniency is on format only: each choice must still be one of the question's option ids, or it counts as invalid.
    """
    if isinstance(reply, str):
        try:
            reply = json.loads(reply)
        except json.JSONDecodeError:
            return None
    if not isinstance(reply, dict):
        return None
    if isinstance(reply.get("answers"), dict):
        return reply
    if isinstance(reply.get("answers"), str):
        return parse_reply(reply["answers"], request) if reply["answers"].strip().startswith("{") else None
    keys = {q["key"] for q in request["questions"]}
    if reply and set(reply) <= keys:
        return {"answers": reply}
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", choices=["uniform", "oracle", "bedrock"], required=True)
    ap.add_argument("--requests", type=pathlib.Path, required=True, nargs="+")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--key", type=pathlib.Path, nargs="*", default=[], help="answer keys (oracle only)")
    ap.add_argument("--model-id")
    ap.add_argument("--region")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--tool-choice", choices=["tool", "any", "auto"], default="tool")
    ap.add_argument("--workers", type=int, default=1, help="requests in flight at once (bedrock)")
    ap.add_argument("--limit", type=int, help="first N requests per file (smoke runs)")
    args = ap.parse_args()
    if args.samples > 1 and args.temperature == 0:
        ap.error("--samples > 1 needs --temperature > 0, or every sample is identical")

    if args.teacher == "uniform":
        teacher = Uniform()
    elif args.teacher == "oracle":
        if not args.key:
            ap.error("--key is required for oracle")
        teacher = Oracle(args.key)
    else:
        if not args.model_id:
            ap.error("--model-id is required for bedrock")
        teacher = Bedrock(args.model_id, args.region, args.temperature, args.max_tokens, args.tool_choice)

    requests = []
    for path in args.requests:
        lines = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        requests += lines[: args.limit] if args.limit else lines

    return run(teacher, requests, args)


def answer_request(teacher, request: dict, samples: int) -> list[dict]:
    votes = {q["key"]: [] for q in request["questions"]}
    valid = {q["key"]: 0 for q in request["questions"]}
    usage_total: dict = {}
    for _ in range(samples):
        try:
            reply, usage = teacher.answer(request)
        except Exception as e:  # a failed call is an invalid answer, recorded, not fatal
            reply, usage = None, {"error": type(e).__name__ + ": " + str(e)[:200]}
        for k, v in usage.items():
            usage_total[k] = usage_total.get(k, 0) + v if isinstance(v, int) else v
        answers = (reply or {}).get("answers", {}) if isinstance(reply, dict) else {}
        for q in request["questions"]:
            choice = answers.get(q["key"])
            if choice in [oid for oid, _ in options_of(q)]:
                votes[q["key"]].append(choice)
                valid[q["key"]] += 1
    rows = []
    for q in request["questions"]:
        opts = [oid for oid, _ in options_of(q)]
        counts = {o: votes[q["key"]].count(o) for o in opts}
        if teacher.name == "uniform":
            counts = {o: 1 for o in opts}
        rows.append({
            "request_id": request["request_id"], "key": q["key"], "teacher": teacher.name,
            "samples": votes[q["key"]], "distribution_bp": largest_remainder_bp(counts, opts),
            "valid": teacher.name == "uniform" or valid[q["key"]] == samples, "usage": usage_total,
        })
    return rows


def run(teacher, requests: list[dict], args) -> int:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    invalid, errors = 0, collections.Counter()
    with args.out.open("w") as out:
        out.write(json.dumps({"header": {"teacher": teacher.name, "use": RIGHTS[args.teacher],
                                         "samples": args.samples, "temperature": args.temperature,
                                         "requests": [str(p) for p in args.requests],
                                         "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}}) + "\n")
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            # map keeps input order, so output files are comparable line by line across runs
            for n, rows in enumerate(pool.map(lambda r: answer_request(teacher, r, args.samples), requests), 1):
                for row in rows:
                    out.write(json.dumps(row) + "\n")
                    invalid += not row["valid"]
                    if row["usage"].get("error"):
                        errors[row["usage"]["error"][:60]] += 1
                if n % 100 == 0:
                    print(f"{n}/{len(requests)}", file=sys.stderr)
    if invalid:
        print(f"invalid answers: {invalid}; most common errors: {errors.most_common(3)}", file=sys.stderr)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
