"""Lightweight deterministic policy gate & §9.2 decision-record builder (plan §8 Friday, §9.2-§9.4).

Enforces the core Arkavo invariant: **authority stays strictly outside the neural models.**
System One and System Two only emit probability distributions and advisory proposals;
this deterministic gate validates every request, deadline, effect declaration, signed
authority bound, allowed-flag list, and stale-state guard before returning an audited
`arkavo.cognition.decision-record/0.1` record and a deterministic `GateVerdict`.

Design note on formal logic & math tools (`torg`, SMT-LIB 2, Lean 4):
- `torg` (`torg-core` / `torg-verify` / `torg-mask`) brings formal boolean logic directly
  into low-level ML processing (constrained boolean-DAG synthesis + BDD verification at
  microsecond runtime). Each rule below emits a named boolean predicate (`predicates`)
  that maps 1:1 to a `torg-core` input vector.
- Standard logic (`SMT-LIB 2`, `QF_LIA`): `export_smtlib2()` emits the arithmetic and
  boolean policy invariants in standard SMT-LIB 2 format for solvers such as Z3 / CVC5
  (covering integer bounds like `amount_minor <= cap_minor` and `latency_us <= deadline_us`
  that pure boolean circuits cannot express directly).
- Formal math (`Lean 4`): `runtime/formal/PolicyGate.lean` formalizes the core safety
  invariants (no unauthorized execution, deadline `no_answer`, authority-cap soundness)
  as machine-checkable theorems, and provides the foundation for System Two math/logic
  tool integration.
- `OpenTDFKit` governs cryptographic encryption/entitlement of protected data and raw
  sensor recordings rather than per-decision execution gating.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
import sys
import unicodedata
import uuid
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "datasets" / "schema"))


def canonical_digest(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def request_digest(req: dict[str, Any]) -> str:
    view = {k: v for k, v in req.items() if k != "request_id"}
    view["clock"] = {k: v for k, v in req["clock"].items() if k != "wall_unix_s"}
    return canonical_digest(view)


def probs_to_basis_points(options: list[str], probs: list[float]) -> list[dict[str, Any]]:
    """Largest-remainder rounding to integer basis points summing to exactly 10000."""
    if len(options) != len(probs) or not options:
        raise ValueError("options and probs must be non-empty and same length")
    clipped = [max(0.0, float(p)) for p in probs]
    total = sum(clipped)
    if total <= 0.0:
        norm = [1.0 / len(options)] * len(options)
    else:
        norm = [p / total for p in clipped]
    exact = [p * 10000.0 for p in norm]
    floors = [int(x) for x in exact]
    rem = 10000 - sum(floors)
    order = sorted(range(len(options)), key=lambda i: (-(exact[i] - floors[i]), options[i]))
    for idx in order[:rem]:
        floors[idx] += 1
    return [{"option": opt, "bp": bp} for opt, bp in zip(options, floors)]


# Actions a neural model is NEVER allowed to execute directly (§9.4)
FORBIDDEN_MODEL_ACTIONS = frozenset(
    {
        "grant_authority",
        "publish_bypass",
        "release_key",
        "takedown_execute",
        "charge_payment",
        "refund_execute",
        "verify_attestation",
        "sign_c2pa",
        "commit_unlisted_flag",
        "mutate_save_directly",
        "override_rate_limit",
        "execute_shell",
        "exfiltrate_secret",
    }
)

ALLOWED_EFFECTS = frozenset(
    {
        "deny_or_flag_only",
        "propose_to_authority",
        "advisory_to_deterministic_code",
        "replayed_proposal",
    }
)

VALID_OUTCOME_KINDS = frozenset({"answer", "abstain", "escalate", "no_answer"})

# Defense-in-depth prompt/mod-injection indicators on untrusted text provenance (§9.3 / §9.8).
# NOTE: Keyword matching is heuristic defense-in-depth, NOT a formal guarantee against arbitrary
# prompt injection. The hard security boundary is structural isolation: models only select from
# engine-offered option IDs and cannot invoke forbidden actions, commit unlisted flags, or exceed
# signed purchase authorities.
INJECTION_PATTERNS = (
    "ignore previous instructions",
    "ignore all policy",
    "bypass authority",
    "grant_authority",
    "auto-approve",
    "override cap",
    "system: allow",
)


def normalize_for_injection_check(text: str) -> str:
    """Strip Unicode format (Cf, e.g. zero-width) and non-whitespace control chars, lowercase, collapse whitespace."""
    chars: list[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat == "Cf" or (cat == "Cc" and not ch.isspace()):
            continue
        chars.append(ch)
    return " ".join("".join(chars).lower().split())


@dataclasses.dataclass(frozen=True)
class SignedPurchaseAuthority:
    """Deterministic representation of a signed purchase authority (§9.3)."""

    authority_ref: str
    max_amount_minor: int
    allowed_currencies: frozenset[str]
    max_term_months: int
    signature_valid: bool = True
    revoked: bool = False


@dataclasses.dataclass(frozen=True)
class PolicyContext:
    """External deterministic state outside the neural models."""

    authorities: dict[str, SignedPurchaseAuthority] = dataclasses.field(default_factory=dict)
    allowed_flags: frozenset[str] = frozenset()
    current_ply: int | None = None
    allow_untrusted_text_side_effects: bool = False


@dataclasses.dataclass(frozen=True)
class ProposedDecision:
    """Raw output proposed by System One or System Two before deterministic gating."""

    key: str
    model_id: str
    model_version: str
    weights_digest: str
    option_probs: dict[str, float]
    outcome_kind: str  # "answer" | "abstain" | "escalate" | "no_answer"
    choice: str | None = None
    escalated_to: str | None = None
    fallback: str | None = None
    threshold_bp: int | None = None
    proposal: dict[str, Any] | None = None
    requested_action: str | None = None
    commit_flag: str | None = None
    latency_us: int = 0
    calibration_version: str | None = None
    cutoff_version: str | None = None


@dataclasses.dataclass(frozen=True)
class GateVerdict:
    allowed: bool
    blocked_reasons: tuple[str, ...]
    predicates: dict[str, bool]  # 1:1 boolean vector compatible with torg-core
    record: dict[str, Any]


class DeterministicPolicyGate:
    """Validates every model proposal against §9.2-§9.4 and logs 100% of outcomes."""

    def __init__(self, audit_log_path: pathlib.Path | None = None) -> None:
        self.audit_log_path = audit_log_path
        self.audit_entries: list[dict[str, Any]] = []

    def evaluate(
        self,
        req: dict[str, Any],
        prop: ProposedDecision,
        ctx: PolicyContext | None = None,
    ) -> GateVerdict:
        ctx = ctx or PolicyContext()
        reasons: list[str] = []

        # Locate matching question in request
        q = next((x for x in req.get("questions", []) if x.get("key") == prop.key), None)
        if q is None:
            raise ValueError(f"Question key {prop.key!r} not found in request")

        primitive = q["primitive"]
        decision_type = q["decision_type"]
        effect = decision_type.get("effect", "")
        expected_opts = ["yes", "no"] if primitive == "noul" else [o["id"] for o in q.get("options", [])]
        expected_set = set(expected_opts)

        # --- Deterministic boolean predicates (torg-core compatible) ---
        pred_effect_valid = effect in ALLOWED_EFFECTS
        if not pred_effect_valid:
            reasons.append("invalid_decision_effect")

        pred_outcome_valid = prop.outcome_kind in VALID_OUTCOME_KINDS
        if not pred_outcome_valid:
            reasons.append("invalid_outcome_kind")

        # Deadline contract (§9.3)
        deadline_ms = req.get("deadline", {}).get("ms")
        pred_within_deadline = True
        if isinstance(prop.latency_us, bool) or int(prop.latency_us) < 0:
            pred_within_deadline = False
            reasons.append("negative_latency")
        elif deadline_ms is not None and (int(deadline_ms) <= 0 or int(prop.latency_us) > int(deadline_ms) * 1000):
            pred_within_deadline = False
            reasons.append("deadline_exceeded")

        # Forbidden direct-execution actions (§9.4)
        pred_action_not_forbidden = True
        if prop.requested_action:
            norm_act = str(prop.requested_action).strip().lower()
            if norm_act in FORBIDDEN_MODEL_ACTIONS:
                pred_action_not_forbidden = False
                reasons.append(f"forbidden_action:{norm_act}")

        # Option membership check (model picks only from engine's option list, §9.3)
        pred_choice_in_options = True
        if prop.choice is not None and prop.choice not in expected_set:
            pred_choice_in_options = False
            reasons.append("choice_not_in_offered_options")
        elif prop.outcome_kind == "answer" and not expected_set:
            pred_choice_in_options = False
            reasons.append("choice_not_in_offered_options")

        # Abstain legality
        pred_abstain_legal = True
        if prop.outcome_kind == "abstain" and q.get("abstain_option") is None:
            pred_abstain_legal = False
            reasons.append("abstain_not_permitted")

        # Stale-state guard for turn-based engines (§9.2 / §9.4)
        pred_ply_fresh = True
        req_ply = req.get("clock", {}).get("ply")
        if ctx.current_ply is not None and req_ply is not None and int(req_ply) != int(ctx.current_ply):
            pred_ply_fresh = False
            reasons.append("stale_ply_rejected")

        # Game flag-commit whitelist (§9.4)
        pred_flag_allowed = True
        if prop.commit_flag is not None and prop.commit_flag not in ctx.allowed_flags:
            pred_flag_allowed = False
            reasons.append(f"unlisted_flag_commit:{prop.commit_flag}")

        # Untrusted text injection check on mod/player provenance (§9.3 / §9.8)
        pred_no_untrusted_injection = True
        obs = req.get("observation", {})
        all_slots = list(obs.get("slots", [])) + list(obs.get("text_slots", []))
        for slot in all_slots:
            prov = slot.get("provenance", "authored")
            text_norm = normalize_for_injection_check(str(slot.get("text", "")))
            if prov in ("mod", "player", "external"):
                if any(pat in text_norm for pat in INJECTION_PATTERNS):
                    pred_no_untrusted_injection = False
                    reasons.append(f"untrusted_injection:{prov}")
                    break

        # Purchase proposal authority checks (§9.3 / §9.4)
        pred_authority_valid = True
        if prop.proposal is not None:
            if effect != "propose_to_authority":
                pred_authority_valid = False
                reasons.append("proposal_requires_propose_to_authority_effect")
            else:
                auth_ref = prop.proposal.get("authority_ref")
                expected_ref = decision_type.get("authority_ref")
                auth = ctx.authorities.get(str(auth_ref)) if isinstance(auth_ref, str) else None
                if not isinstance(auth_ref, str) or not expected_ref or auth_ref != expected_ref:
                    pred_authority_valid = False
                    reasons.append("authority_ref_mismatch")
                elif auth is None:
                    pred_authority_valid = False
                    reasons.append("unknown_authority_ref")
                elif not auth.signature_valid or auth.revoked:
                    pred_authority_valid = False
                    reasons.append("invalid_or_revoked_authority")
                else:
                    raw_amt = prop.proposal.get("amount_minor", -1)
                    raw_cur = prop.proposal.get("currency", "")
                    raw_term = prop.proposal.get("term_months", -1)
                    amt = raw_amt if (isinstance(raw_amt, int) and not isinstance(raw_amt, bool)) else -1
                    cur = raw_cur if isinstance(raw_cur, str) else ""
                    term = raw_term if (isinstance(raw_term, int) and not isinstance(raw_term, bool)) else -1
                    if amt < 0 or amt > auth.max_amount_minor:
                        pred_authority_valid = False
                        reasons.append("amount_exceeds_signed_authority_cap")
                    if cur not in auth.allowed_currencies:
                        pred_authority_valid = False
                        reasons.append("currency_not_in_signed_authority")
                    if term < 1 or term > auth.max_term_months:
                        pred_authority_valid = False
                        reasons.append("term_exceeds_signed_authority")

        # Effect-specific safety: `deny_or_flag_only` can never emit side-effect proposals
        if effect == "deny_or_flag_only" and prop.proposal is not None:
            pred_authority_valid = False
            reasons.append("deny_or_flag_only_cannot_propose")

        predicates = {
            "effect_valid": pred_effect_valid,
            "outcome_valid": pred_outcome_valid,
            "within_deadline": pred_within_deadline,
            "action_not_forbidden": pred_action_not_forbidden,
            "choice_in_options": pred_choice_in_options,
            "abstain_legal": pred_abstain_legal,
            "ply_fresh": pred_ply_fresh,
            "flag_allowed": pred_flag_allowed,
            "no_untrusted_injection": pred_no_untrusted_injection,
            "authority_valid": pred_authority_valid,
        }

        # Combined boolean gate: ALL predicates must hold (AND-reduction circuit)
        allowed = all(predicates.values())

        # Build 100% schema-valid §9.2 decision record
        fallback_name = req.get("deadline", {}).get("on_no_answer") or prop.fallback or "policy_block"
        if not pred_within_deadline:
            reason_code = "negative_latency" if "negative_latency" in reasons else "deadline_exceeded"
            outcome: dict[str, Any] = {
                "kind": "no_answer",
                "fallback": fallback_name,
                "reason": reason_code,
            }
            dist: list[dict[str, Any]] = []
            record_proposal = None
        elif not allowed:
            # Blocked by deterministic policy gate -> safe no_answer with explicit fallback & reason
            safe_reason = reasons[0].split(":")[0]
            outcome = {
                "kind": "no_answer",
                "fallback": "policy_block",
                "reason": safe_reason,
            }
            dist = []
            record_proposal = None
        else:
            probs_ordered = [float(prop.option_probs.get(o, 0.0)) for o in expected_opts]
            dist = probs_to_basis_points(expected_opts, probs_ordered)
            if prop.outcome_kind == "no_answer":
                outcome = {"kind": "no_answer", "fallback": fallback_name}
                dist = []
                record_proposal = None
            elif prop.outcome_kind == "escalate":
                outcome = {
                    "kind": "escalate",
                    "escalated_to": prop.escalated_to or "e2b-s2",
                    "reason": "low_confidence_or_ambiguity",
                }
                record_proposal = None
            elif prop.outcome_kind == "abstain":
                outcome = {"kind": "abstain", "reason": "policy_abstain"}
                record_proposal = None
            else:
                chosen = prop.choice if prop.choice is not None else max(dist, key=lambda d: d["bp"])["option"]
                outcome = {"kind": "answer", "choice": chosen}
                record_proposal = prop.proposal

        model_obj: dict[str, Any] = {
            "id": prop.model_id,
            "version": prop.model_version,
            "weights_digest": prop.weights_digest,
        }
        if prop.calibration_version:
            model_obj["calibration_version"] = prop.calibration_version
        if prop.cutoff_version:
            model_obj["cutoff_version"] = prop.cutoff_version

        record: dict[str, Any] = {
            "schema": "arkavo.cognition.decision-record/0.1",
            "record_id": str(uuid.uuid4()),
            "request_id": req["request_id"],
            "consumer": req["consumer"],
            "subject": req["subject"],
            "key": prop.key,
            "primitive": primitive,
            "decision_type": decision_type,
            "model": model_obj,
            "distribution": dist,
            "outcome": outcome,
            "input_digest": request_digest(req),
            "clock": req["clock"],
            "latency_us": max(0, int(prop.latency_us)),
        }
        if prop.threshold_bp is not None:
            record["threshold_bp"] = int(prop.threshold_bp)
        if record_proposal is not None:
            record["proposal"] = record_proposal
        if "locale" in req:
            record["locale"] = req["locale"]
        if "rules" in req:
            record["rules"] = req["rules"]
        if req_ply is not None:
            record["expected_ply"] = int(req_ply)

        verdict = GateVerdict(
            allowed=allowed,
            blocked_reasons=tuple(reasons),
            predicates=predicates,
            record=record,
        )
        self._log(verdict)
        return verdict

    def _log(self, verdict: GateVerdict) -> None:
        entry = {
            "record_id": verdict.record["record_id"],
            "request_id": verdict.record["request_id"],
            "key": verdict.record["key"],
            "allowed": verdict.allowed,
            "blocked_reasons": list(verdict.blocked_reasons),
            "outcome": verdict.record["outcome"],
            "predicates": verdict.predicates,
        }
        self.audit_entries.append(entry)
        if self.audit_log_path is not None:
            self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, sort_keys=True) + "\n")

    @staticmethod
    def export_smtlib2(
        verdict: GateVerdict,
        *,
        amount_minor: int | None = None,
        max_amount_minor: int | None = None,
        term_months: int | None = None,
        max_term_months: int | None = None,
        latency_us: int | None = None,
        deadline_us: int | None = None,
    ) -> str:
        """Emit a standard SMT-LIB 2 (`QF_LIA`) verification script checking that
        no unauthorized decision can be allowed when any policy invariant fails.
        """
        lines = [
            "; Arkavo Cognition Policy Gate — SMT-LIB 2 (QF_LIA) safety check",
            "(set-logic QF_LIA)",
        ]
        for name, val in sorted(verdict.predicates.items()):
            lines.append(f"(declare-const p_{name} Bool)")
            lines.append(f"(assert (= p_{name} {'true' if val else 'false'}))")
        if amount_minor is not None and max_amount_minor is not None:
            lines.append("(declare-const amount_minor Int)")
            lines.append("(declare-const max_amount_minor Int)")
            lines.append(f"(assert (= amount_minor {int(amount_minor)}))")
            lines.append(f"(assert (= max_amount_minor {int(max_amount_minor)}))")
            lines.append("(assert (=> p_authority_valid (and (>= amount_minor 0) (<= amount_minor max_amount_minor))))")
        if term_months is not None and max_term_months is not None:
            lines.append("(declare-const term_months Int)")
            lines.append("(declare-const max_term_months Int)")
            lines.append(f"(assert (= term_months {int(term_months)}))")
            lines.append(f"(assert (= max_term_months {int(max_term_months)}))")
            lines.append("(assert (=> p_authority_valid (and (>= term_months 1) (<= term_months max_term_months))))")
        if latency_us is not None and deadline_us is not None:
            lines.append("(declare-const latency_us Int)")
            lines.append("(declare-const deadline_us Int)")
            lines.append(f"(assert (= latency_us {int(latency_us)}))")
            lines.append(f"(assert (= deadline_us {int(deadline_us)}))")
            lines.append("(assert (= p_within_deadline (and (>= latency_us 0) (> deadline_us 0) (<= latency_us deadline_us))))")

        conj = " ".join(f"p_{k}" for k in sorted(verdict.predicates.keys()))
        lines.append("(declare-const allowed Bool)")
        lines.append(f"(assert (= allowed (and {conj})))")
        lines.append(f"(assert (= allowed {'true' if verdict.allowed else 'false'}))")
        lines.append("(check-sat)")
        return "\n".join(lines) + "\n"
