"""Run a teacher over decision requests and write its answers.

  # Local Qwen4-35B-A3B (Apache 2.0) via an OpenAI-compatible local server:
  python3 evaluation/decision_eval/run.py \\
      --teacher local --model-id Qwen4-35B-A3B --base-url http://127.0.0.1:8080/v1 --samples 3 --temperature 0.7 \\
      --requests datasets/eval-new-roles-v0/guide.requests.jsonl --out <predictions.jsonl>

  # Amazon Ergo open weights via a ToS-verified non-Bedrock Hugging Face Router provider:
  HF_TOKEN=... python3 evaluation/decision_eval/run.py \\
      --teacher hf-router --model-id Amazon-FMR/Ergo --provider akashml --reasoning-effort low --max-tokens 2048 \\
      --requests datasets/eval-new-roles-v0/guide.requests.jsonl --out <predictions.jsonl>

  # Amazon Bedrock (evaluation-only under AWS Service Terms §50.5):
  uv run --with boto3 python evaluation/decision_eval/run.py \\
      --teacher bedrock --model-id <bedrock model id> --samples 3 --temperature 0.7 \\
      --requests datasets/eval-new-roles-v0/guide.requests.jsonl --out <predictions.jsonl>

Teachers:
  uniform    every option equally likely (a floor; needs no network)
  oracle     reads the answer key (checks the scorer reaches 100%; never a result)
  bedrock    Amazon Bedrock Converse with a forced JSON tool answer (evaluation-only)
  hf-router  Hugging Face Router (OpenAI-compatible) with explicit --provider pinning
  local      Local OpenAI-compatible endpoint (e.g. Qwen4-35B-A3B GGUF, Apache 2.0)

Each output line: {request_id, key, teacher, samples, distribution_bp, valid, usage}. With
--samples k > 1 the distribution is the vote share across k samples at the given temperature;
with k = 1 it is one-hot. Verbalised confidence is never asked for or used (plan §8.2).

RIGHTS. Every run writes a header line recording how its outputs may be used. Bedrock outputs
(Service Terms §50.5) and restricted HF Router providers (amazon-bedrock, reka, morph) are
evaluation-only: no training, threshold fitting or calibration on them.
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

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from render import SYSTEM, answer_schema, options_of, render  # noqa: E402

RIGHTS = {
    "uniform": "baseline; no model output",
    "oracle": "scorer self-test only; never a result",
    "bedrock": "evaluation-only: AWS Service Terms §50.5 restricts training on Bedrock outputs (no permission requested)",
}

# HF Router providers verified 2026-12-07 from primary-source ToS (datasets/licences.md).
HF_TRAINING_PERMITTED_PROVIDERS = {"akashml"}
HF_EVAL_ONLY_PROVIDERS = {"amazon-bedrock", "bedrock", "reka", "morph", "relace"}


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


def _extract_json_text(text: str) -> str:
    """Strip optional <think>...</think> blocks or ```json fences from a chat completion."""
    s = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.S)
    if m:
        return m.group(1).strip()
    return s


class OpenAIChat:
    """OpenAI-compatible chat completions teacher (used for --teacher hf-router and --teacher local)."""

    def __init__(self, base_url: str, model: str, api_key: str | None, temperature: float, max_tokens: int,
                 name: str, use_rights: str, reasoning_effort: str | None = None, logprobs: bool = False,
                 use_tools: bool = False, transport=None, timeout: int = 180):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.name = name
        self.use_rights = use_rights
        self.reasoning_effort = reasoning_effort
        self.logprobs = logprobs
        self.use_tools = use_tools
        self.transport = transport
        self.timeout = timeout

    def _post(self, payload: dict) -> dict:
        if self.transport is not None:
            return self.transport(self.url, payload)
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", "User-Agent": "arkavo-cognition/0.1"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        for attempt in range(4):
            req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
            t0 = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    chunks = []
                    while True:
                        if time.monotonic() - t0 > 65.0:
                            raise TimeoutError("wall-clock deadline exceeded (keepalive stall)")
                        chunk = resp.read(8192)
                        if not chunk:
                            break
                        chunks.append(chunk)
                    return json.loads(b"".join(chunks).decode("utf-8"))
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(min(2.0 ** attempt + random.random() * 0.25, 10.0))
                    continue
                detail = e.read().decode("utf-8", errors="replace")[:200]
                raise RuntimeError(f"HTTP {e.code}: {detail}") from e
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
                if attempt < 3:
                    time.sleep(min(2.0 ** attempt, 6.0))
                    continue
                raise
        raise RuntimeError("exhausted retries")

    def answer(self, request: dict) -> tuple[dict | None, dict]:
        schema = answer_schema(request)
        payload: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": render(request)},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.use_tools:
            payload["tools"] = [{"type": "function", "function": {
                "name": "answer", "description": "Submit one option id per question.", "parameters": schema}}]
            payload["tool_choice"] = {"type": "function", "function": {"name": "answer"}}
        else:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": schema},
            }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if self.logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = 5

        started = time.monotonic()
        resp = self._post(payload)
        usage = dict(resp.get("usage", {}))
        usage["latency_ms"] = int((time.monotonic() - started) * 1000)
        choices = resp.get("choices") or []
        if not choices:
            usage["error"] = "no choices"
            return None, usage
        ch = choices[0]
        usage["stop_reason"] = ch.get("finish_reason", "")
        if self.logprobs and isinstance(ch.get("logprobs"), dict):
            content_lp = ch["logprobs"].get("content") or []
            usage["logprobs_count"] = len(content_lp)
            usage["logprobs_tail"] = [
                {"token": t.get("token"), "logprob": t.get("logprob"),
                 "top": [(x.get("token"), x.get("logprob")) for x in (t.get("top_logprobs") or [])[:5]]}
                for t in content_lp[-32:]
            ]
        msg = ch.get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            fn = tool_calls[0].get("function") or {}
            return parse_reply(fn.get("arguments"), request), usage
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            return parse_reply(_extract_json_text(content), request), usage
        usage["error"] = "empty message content"
        return None, usage


def hf_router_rights(provider: str, eval_only: bool, provider_tos_verified: bool) -> str:
    p = provider.lower().strip()
    if p in HF_EVAL_ONLY_PROVIDERS:
        if not eval_only:
            raise ValueError(
                f"provider {provider!r} is restricted for training ({p} ToS / §50.5); pass --eval-only to score only"
            )
        return f"evaluation-only: provider {p} restricts training on outputs"
    if p in HF_TRAINING_PERMITTED_PROVIDERS:
        if eval_only:
            return f"evaluation-only (requested): HF Router pinned to {p} (open weights; ToS verified 2026-12-07)"
        return f"training-permitted: HF Router pinned to {p} (open weights; ToS verified 2026-12-07 in datasets/licences.md)"
    if eval_only:
        return f"evaluation-only: HF Router pinned to {p} (provider ToS not yet verified for training)"
    if not provider_tos_verified:
        raise ValueError(
            f"provider {provider!r} ToS is not in HF_TRAINING_PERMITTED_PROVIDERS ({sorted(HF_TRAINING_PERMITTED_PROVIDERS)}); "
            "pass --eval-only, or verify its ToS in datasets/licences.md and pass --provider-tos-verified"
        )
    return f"training-permitted (caller verified ToS): HF Router pinned to {p}"


def local_rights(model_id: str, eval_only: bool, licence_verified: bool) -> str:
    if eval_only:
        return f"evaluation-only: local model {model_id}"
    if not licence_verified:
        raise ValueError(
            f"local model {model_id!r} licence is not attested; pass --eval-only, "
            "or verify its open-weights licence in datasets/licences.md and pass --provider-tos-verified"
        )
    return f"training-permitted (caller verified licence): local model {model_id}"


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
    ap.add_argument("--teacher", choices=["uniform", "oracle", "bedrock", "hf-router", "local"], required=True)
    ap.add_argument("--requests", type=pathlib.Path, required=True, nargs="+")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--key", type=pathlib.Path, nargs="*", default=[], help="answer keys (oracle only)")
    ap.add_argument("--model-id")
    ap.add_argument("--provider", help="required for hf-router (e.g. akashml); explicitly pinned so Bedrock is never a silent fallback")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible base URL (--teacher local)")
    ap.add_argument("--region")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--reasoning-effort", choices=["low", "medium", "high"], help="reasoning effort for hf-router/local")
    ap.add_argument("--logprobs", action="store_true", help="request top-5 token logprobs (hf-router/local pilot)")
    ap.add_argument("--use-tools", action="store_true", help="use forced function call instead of json_schema (hf-router/local)")
    ap.add_argument("--eval-only", action="store_true", help="mark hf-router output as evaluation-only (required for restricted/unverified providers)")
    ap.add_argument("--provider-tos-verified", action="store_true", help="attest that an unlisted hf-router provider ToS permits training")
    ap.add_argument("--tool-choice", choices=["tool", "any", "auto"], default="tool")
    ap.add_argument("--workers", type=int, default=1, help="requests in flight at once")
    ap.add_argument("--limit", type=int, help="first N requests per file (smoke runs)")
    ap.add_argument("--resume", action="store_true", help="skip requests already validly answered in --out")
    args = ap.parse_args()
    if args.samples > 1 and args.temperature == 0:
        ap.error("--samples > 1 needs --temperature > 0, or every sample is identical")

    if args.teacher == "uniform":
        teacher = Uniform()
    elif args.teacher == "oracle":
        if not args.key:
            ap.error("--key is required for oracle")
        teacher = Oracle(args.key)
    elif args.teacher == "bedrock":
        if not args.model_id:
            ap.error("--model-id is required for bedrock")
        teacher = Bedrock(args.model_id, args.region, args.temperature, args.max_tokens, args.tool_choice)
    elif args.teacher == "hf-router":
        if not args.model_id:
            ap.error("--model-id is required for hf-router (e.g. Amazon-FMR/Ergo)")
        if not args.provider:
            ap.error("--provider is required for hf-router so requests are explicitly pinned (e.g. --provider akashml)")
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        if not token:
            tok_file = pathlib.Path.home() / ".cache" / "huggingface" / "token"
            if tok_file.exists():
                token = tok_file.read_text().strip()
        if not token:
            ap.error("HF_TOKEN env var or ~/.cache/huggingface/token is required for hf-router")
        try:
            use_rights = hf_router_rights(args.provider, args.eval_only, args.provider_tos_verified)
        except ValueError as e:
            ap.error(str(e))
        pinned_model = f"{args.model_id}:{args.provider}"
        teacher = OpenAIChat(
            base_url="https://router.huggingface.co/v1",
            model=pinned_model,
            api_key=token,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            name=f"hf-router:{pinned_model}",
            use_rights=use_rights,
            reasoning_effort=args.reasoning_effort,
            logprobs=args.logprobs,
            use_tools=args.use_tools,
        )
    else:  # local
        model_id = args.model_id or "Qwen4-35B-A3B"
        try:
            use_rights = local_rights(model_id, args.eval_only, args.provider_tos_verified)
        except ValueError as e:
            ap.error(str(e))
        teacher = OpenAIChat(
            base_url=args.base_url,
            model=model_id,
            api_key=os.environ.get("OPENAI_API_KEY"),
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            name=f"local:{model_id}",
            use_rights=use_rights,
            reasoning_effort=args.reasoning_effort,
            logprobs=args.logprobs,
            use_tools=args.use_tools,
        )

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
    use_rights = getattr(teacher, "use_rights", RIGHTS.get(args.teacher, "unspecified"))
    header = {"teacher": teacher.name, "use": use_rights,
              "samples": args.samples, "temperature": args.temperature,
              "requests": [str(p) for p in args.requests],
              "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if getattr(args, "reasoning_effort", None):
        header["reasoning_effort"] = args.reasoning_effort
    if getattr(args, "logprobs", False):
        header["logprobs"] = True

    kept_rows: list[dict] = []
    todo = requests
    if getattr(args, "resume", False) and args.out.exists():
        # Key by (request_id, key) so single-question extracts that share an original request_id
        # neither double-send completed keys nor silently drop incomplete sibling keys.
        valid_by_pair: dict[tuple[str, str], dict] = {}
        for line in args.out.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "header" in row:
                continue
            if row.get("valid"):
                valid_by_pair[(row["request_id"], row["key"])] = row
        todo = []
        done_count = 0
        for r in requests:
            rid = r["request_id"]
            qkeys = [q["key"] for q in r["questions"]]
            if qkeys and all((rid, k) in valid_by_pair for k in qkeys):
                done_count += 1
                kept_rows.extend(valid_by_pair[(rid, k)] for k in qkeys)
            else:
                todo.append(r)
        print(f"resume: keeping {done_count}/{len(requests)} complete valid requests, running {len(todo)}", file=sys.stderr)

    with args.out.open("w") as out:
        out.write(json.dumps({"header": header}) + "\n")
        for row in kept_rows:
            out.write(json.dumps(row) + "\n")
        out.flush()
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [pool.submit(answer_request, teacher, r, args.samples) for r in todo]
            for n, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                rows = fut.result()
                for row in rows:
                    out.write(json.dumps(row) + "\n")
                    invalid += not row["valid"]
                    if row["usage"].get("error"):
                        errors[row["usage"]["error"][:60]] += 1
                if n % 5 == 0:
                    out.flush()
                if n % 25 == 0:
                    print(f"{n}/{len(todo)}", file=sys.stderr, flush=True)
    if invalid:
        print(f"invalid answers: {invalid}; most common errors: {errors.most_common(3)}", file=sys.stderr)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
