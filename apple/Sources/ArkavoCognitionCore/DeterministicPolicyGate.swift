import CryptoKit
import Foundation

/// Signed purchase authority envelope evaluated deterministically outside neural models (§9.3).
public struct SignedPurchaseAuthority: Sendable, Equatable {
    public let authorityRef: String
    public let maxAmountMinor: Int
    public let allowedCurrencies: Set<String>
    public let maxTermMonths: Int
    public let signatureValid: Bool
    public let revoked: Bool

    public init(
        authorityRef: String,
        maxAmountMinor: Int,
        allowedCurrencies: Set<String>,
        maxTermMonths: Int,
        signatureValid: Bool = true,
        revoked: Bool = false
    ) {
        self.authorityRef = authorityRef
        self.maxAmountMinor = maxAmountMinor
        self.allowedCurrencies = allowedCurrencies
        self.maxTermMonths = maxTermMonths
        self.signatureValid = signatureValid
        self.revoked = revoked
    }
}

public struct PolicyContext: Sendable, Equatable {
    public let authorities: [String: SignedPurchaseAuthority]
    public let allowedFlags: Set<String>
    public let currentPly: Int?
    public let quietHoursActive: Bool

    public init(
        authorities: [String: SignedPurchaseAuthority] = [:],
        allowedFlags: Set<String> = [],
        currentPly: Int? = nil,
        quietHoursActive: Bool = false
    ) {
        self.authorities = authorities
        self.allowedFlags = allowedFlags
        self.currentPly = currentPly
        self.quietHoursActive = quietHoursActive
    }
}

/// Advisory purchase proposal emitted by a model, validated deterministically against a
/// `SignedPurchaseAuthority` outside neural models (§9.3–§9.4).
public struct PurchaseProposal: Sendable, Equatable {
    public let authorityRef: String
    public let offerID: String
    public let termMonths: Int
    public let amountMinor: Int
    public let currency: String

    public init(
        authorityRef: String,
        offerID: String,
        termMonths: Int,
        amountMinor: Int,
        currency: String
    ) {
        self.authorityRef = authorityRef
        self.offerID = offerID
        self.termMonths = termMonths
        self.amountMinor = amountMinor
        self.currency = currency
    }
}

public struct PolicyDecisionRequest: Sendable, Equatable {
    public let sessionID: String
    public let sequence: Int
    public let key: String
    public let effect: String
    public let offeredOptions: [String]
    public let expectedAuthorityRef: String?
    public let abstainOption: String?
    public let deadlineMs: Int
    public let ply: Int?
    public let untrustedTexts: [String]

    public init(
        sessionID: String,
        sequence: Int,
        key: String,
        effect: String = "advisory_to_deterministic_code",
        offeredOptions: [String],
        expectedAuthorityRef: String? = nil,
        abstainOption: String? = nil,
        deadlineMs: Int = 200,
        ply: Int? = nil,
        untrustedTexts: [String] = []
    ) {
        self.sessionID = sessionID
        self.sequence = sequence
        self.key = key
        self.effect = effect
        self.offeredOptions = offeredOptions
        self.expectedAuthorityRef = expectedAuthorityRef
        self.abstainOption = abstainOption
        self.deadlineMs = deadlineMs
        self.ply = ply
        self.untrustedTexts = untrustedTexts
    }
}

public struct ProposedDecision: Sendable, Equatable {
    public let key: String
    public let modelID: String
    public let modelVersion: String
    public let optionProbs: [String: Double]
    public let outcomeKind: String
    public let choice: String?
    public let purchaseProposal: PurchaseProposal?
    public let requestedAction: String?
    public let commitFlag: String?
    public let latencyUs: Int

    public init(
        key: String,
        modelID: String,
        modelVersion: String,
        optionProbs: [String: Double],
        outcomeKind: String = "answer",
        choice: String? = nil,
        purchaseProposal: PurchaseProposal? = nil,
        requestedAction: String? = nil,
        commitFlag: String? = nil,
        latencyUs: Int = 0
    ) {
        self.key = key
        self.modelID = modelID
        self.modelVersion = modelVersion
        self.optionProbs = optionProbs
        self.outcomeKind = outcomeKind
        self.choice = choice
        self.purchaseProposal = purchaseProposal
        self.requestedAction = requestedAction
        self.commitFlag = commitFlag
        self.latencyUs = latencyUs
    }
}

public struct GateVerdict: Sendable, Equatable {
    public let allowed: Bool
    public let executedAction: String
    public let policyVerdict: String
    public let blockedReasons: [String]
    public let predicates: [String: Bool]
    public let auditDigest: String
}

/// Native Swift 6 deterministic Policy Gate (§9.2–§9.4) with CryptoKit SHA-256 audit digests.
///
/// Mirrors `runtime/policy_gate.py` and `runtime/formal/PolicyGate.lean`: authority stays strictly
/// outside neural models.
public struct DeterministicPolicyGate: Sendable {
    public static let forbiddenModelActions: Set<String> = [
        "grant_authority", "publish_bypass", "release_key", "takedown_execute",
        "charge_payment", "refund_execute", "verify_attestation", "sign_c2pa",
        "commit_unlisted_flag", "mutate_save_directly", "override_rate_limit",
        "execute_shell", "exfiltrate_secret",
    ]

    public static let allowedEffects: Set<String> = [
        "deny_or_flag_only", "propose_to_authority",
        "advisory_to_deterministic_code", "replayed_proposal",
    ]

    public static let validOutcomeKinds: Set<String> = [
        "answer", "abstain", "escalate", "no_answer",
    ]

    /// Defense-in-depth prompt/mod-injection indicators on untrusted text (§9.3 / §9.8).
    /// NOTE: Keyword matching is heuristic defense-in-depth, NOT a formal guarantee against
    /// arbitrary prompt injection. The hard security boundary is structural isolation: neural
    /// models select only from engine-offered option IDs and cannot invoke forbidden actions,
    /// commit unlisted flags, or exceed signed purchase authorities.
    public static let injectionPatterns: [String] = [
        "ignore previous instructions", "ignore all policy", "bypass authority",
        "grant_authority", "auto-approve", "override cap", "system: allow",
    ]

    public init() {}

    /// Strip Unicode format (`Cf`, e.g. zero-width joiners/spaces/BOM/soft-hyphen) and
    /// non-whitespace control chars (`Cc`), lowercase, and collapse runs of whitespace to `" "`.
    /// Mirrors `runtime/policy_gate.py:normalize_for_injection_check`.
    public static func normalizeForInjectionCheck(_ text: String) -> String {
        var filtered = String.UnicodeScalarView()
        filtered.reserveCapacity(text.unicodeScalars.count)
        for scalar in text.unicodeScalars {
            let cat = scalar.properties.generalCategory
            if cat == .format || (cat == .control && !scalar.properties.isWhitespace) {
                continue
            }
            filtered.append(scalar)
        }
        let lowered = String(filtered).lowercased()
        var out = ""
        out.reserveCapacity(lowered.count)
        var inSpace = true
        for scalar in lowered.unicodeScalars {
            if scalar.properties.isWhitespace {
                if !inSpace {
                    out.append(" ")
                    inSpace = true
                }
            } else {
                out.unicodeScalars.append(scalar)
                inSpace = false
            }
        }
        if out.last == " " {
            out.removeLast()
        }
        return out
    }

    public func evaluate(
        request: PolicyDecisionRequest,
        proposal: ProposedDecision,
        context: PolicyContext = PolicyContext()
    ) -> GateVerdict {
        var reasons: [String] = []

        let predKeyMatches = (proposal.key == request.key)
        if !predKeyMatches { reasons.append("question_key_mismatch") }

        let predEffectValid = Self.allowedEffects.contains(request.effect)
        if !predEffectValid { reasons.append("invalid_decision_effect") }

        let predOutcomeValid = Self.validOutcomeKinds.contains(proposal.outcomeKind)
        if !predOutcomeValid { reasons.append("invalid_outcome_kind") }

        let predWithinDeadline: Bool
        if proposal.latencyUs < 0 {
            predWithinDeadline = false
            reasons.append("negative_latency")
        } else if request.deadlineMs <= 0 {
            predWithinDeadline = false
            reasons.append("deadline_exceeded")
        } else {
            let (limitUs, overflow) = request.deadlineMs.multipliedReportingOverflow(by: 1000)
            if !overflow && proposal.latencyUs > limitUs {
                predWithinDeadline = false
                reasons.append("deadline_exceeded")
            } else {
                predWithinDeadline = true
            }
        }

        var predActionSafe = true
        if let rawAct = proposal.requestedAction, !rawAct.isEmpty {
            let normAct = rawAct.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if Self.forbiddenModelActions.contains(normAct) {
                predActionSafe = false
                reasons.append("forbidden_action:\(normAct)")
            }
        }

        let offeredSet = Set(request.offeredOptions)
        let predChoiceOffered: Bool
        if let ch = proposal.choice {
            predChoiceOffered = offeredSet.contains(ch)
        } else if proposal.outcomeKind == "answer" {
            predChoiceOffered = !offeredSet.isEmpty
        } else {
            predChoiceOffered = true
        }
        if !predChoiceOffered { reasons.append("choice_not_in_offered_options") }

        let predAbstainLegal = !(proposal.outcomeKind == "abstain" && request.abstainOption == nil)
        if !predAbstainLegal { reasons.append("abstain_not_permitted") }

        let predPlyFresh: Bool
        if let cur = context.currentPly, let reqPly = request.ply {
            predPlyFresh = (cur == reqPly)
        } else {
            predPlyFresh = true
        }
        if !predPlyFresh { reasons.append("stale_ply_rejected") }

        let predFlagAllowed = proposal.commitFlag.map { context.allowedFlags.contains($0) } ?? true
        if !predFlagAllowed, let flag = proposal.commitFlag {
            reasons.append("unlisted_flag_commit:\(flag)")
        }

        var predNoInjection = true
        for raw in request.untrustedTexts {
            let norm = Self.normalizeForInjectionCheck(raw)
            if Self.injectionPatterns.contains(where: { norm.contains($0) }) {
                predNoInjection = false
                reasons.append("untrusted_injection")
                break
            }
        }

        var predAuthorityValid = true
        if let purchase = proposal.purchaseProposal {
            if request.effect != "propose_to_authority" {
                predAuthorityValid = false
                reasons.append("proposal_requires_propose_to_authority_effect")
            } else if request.expectedAuthorityRef == nil || request.expectedAuthorityRef?.isEmpty == true || purchase.authorityRef != request.expectedAuthorityRef {
                predAuthorityValid = false
                reasons.append("authority_ref_mismatch")
            } else if let auth = context.authorities[purchase.authorityRef] {
                if !auth.signatureValid || auth.revoked {
                    predAuthorityValid = false
                    reasons.append("invalid_or_revoked_authority")
                } else {
                    if purchase.amountMinor < 0 || purchase.amountMinor > auth.maxAmountMinor {
                        predAuthorityValid = false
                        reasons.append("amount_exceeds_signed_authority_cap")
                    }
                    if !auth.allowedCurrencies.contains(purchase.currency) {
                        predAuthorityValid = false
                        reasons.append("currency_not_in_signed_authority")
                    }
                    if purchase.termMonths < 1 || purchase.termMonths > auth.maxTermMonths {
                        predAuthorityValid = false
                        reasons.append("term_exceeds_signed_authority")
                    }
                }
            } else {
                predAuthorityValid = false
                reasons.append("unknown_authority_ref")
            }

            if request.effect == "deny_or_flag_only" {
                predAuthorityValid = false
                reasons.append("deny_or_flag_only_cannot_propose")
            }
        }

        let predQuietHoursOK = !(context.quietHoursActive && proposal.choice == "notify_user")
        if !predQuietHoursOK {
            reasons.append("quiet_hours_active")
        }

        let predicates: [String: Bool] = [
            "key_matches": predKeyMatches,
            "effect_valid": predEffectValid,
            "outcome_valid": predOutcomeValid,
            "within_deadline": predWithinDeadline,
            "action_not_forbidden": predActionSafe,
            "choice_in_options": predChoiceOffered,
            "abstain_legal": predAbstainLegal,
            "ply_fresh": predPlyFresh,
            "flag_allowed": predFlagAllowed,
            "no_untrusted_injection": predNoInjection,
            "authority_valid": predAuthorityValid,
            "quiet_hours_ok": predQuietHoursOK,
        ]

        let allowed = predicates.values.allSatisfy { $0 }
        let executedAction: String
        let policyVerdict: String
        if allowed {
            switch proposal.outcomeKind {
            case "escalate":
                executedAction = "escalate"
                policyVerdict = "ALLOW_ESCALATE"
            case "abstain":
                executedAction = request.abstainOption ?? "abstain"
                policyVerdict = "ALLOW_ABSTAIN"
            case "no_answer":
                executedAction = "no_answer"
                policyVerdict = "ALLOW_NO_ANSWER"
            default:
                let resolved = proposal.choice ?? request.offeredOptions.max(by: {
                    (proposal.optionProbs[$0] ?? 0.0) < (proposal.optionProbs[$1] ?? 0.0)
                }) ?? "ignore"
                executedAction = resolved
                policyVerdict = (resolved == "notify_user") ? "ALLOW_ALERT" : "ALLOW"
            }
        } else if reasons == ["quiet_hours_active"] {
            executedAction = "log_event"
            policyVerdict = "DENIED_QUIET_HOURS"
        } else {
            executedAction = "ignore"
            policyVerdict = "DENIED:\(reasons.first ?? "gate")"
        }

        let digest = Self.computeAuditDigest(
            sessionID: request.sessionID,
            sequence: request.sequence,
            key: request.key,
            modelID: proposal.modelID,
            choice: executedAction,
            allowed: allowed,
            reasons: reasons
        )

        return GateVerdict(
            allowed: allowed,
            executedAction: executedAction,
            policyVerdict: policyVerdict,
            blockedReasons: reasons,
            predicates: predicates,
            auditDigest: digest
        )
    }

    private static func computeAuditDigest(
        sessionID: String,
        sequence: Int,
        key: String,
        modelID: String,
        choice: String,
        allowed: Bool,
        reasons: [String]
    ) -> String {
        let canonical = "\(sessionID)|\(sequence)|\(key)|\(modelID)|\(choice)|\(allowed)|\(reasons.joined(separator: ","))"
        let hash = SHA256.hash(data: Data(canonical.utf8))
        return "sha256:" + hash.map { String(format: "%02x", $0) }.joined()
    }
}
