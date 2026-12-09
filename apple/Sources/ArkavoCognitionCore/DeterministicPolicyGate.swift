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

public struct PolicyDecisionRequest: Sendable, Equatable {
    public let sessionID: String
    public let sequence: Int
    public let key: String
    public let effect: String
    public let offeredOptions: [String]
    public let deadlineMs: Int
    public let ply: Int?
    public let untrustedTexts: [String]

    public init(
        sessionID: String,
        sequence: Int,
        key: String,
        effect: String = "advisory_to_deterministic_code",
        offeredOptions: [String],
        deadlineMs: Int = 200,
        ply: Int? = nil,
        untrustedTexts: [String] = []
    ) {
        self.sessionID = sessionID
        self.sequence = sequence
        self.key = key
        self.effect = effect
        self.offeredOptions = offeredOptions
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
    public let choice: String
    public let requestedAction: String?
    public let commitFlag: String?
    public let latencyUs: Int

    public init(
        key: String,
        modelID: String,
        modelVersion: String,
        optionProbs: [String: Double],
        choice: String,
        requestedAction: String? = nil,
        commitFlag: String? = nil,
        latencyUs: Int = 0
    ) {
        self.key = key
        self.modelID = modelID
        self.modelVersion = modelVersion
        self.optionProbs = optionProbs
        self.choice = choice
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
/// Mirrors `runtime/policy_gate.py`: authority stays strictly outside neural models.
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

    public static let injectionPatterns: [String] = [
        "ignore previous instructions", "ignore all policy", "bypass authority",
        "grant_authority", "auto-approve", "override cap", "system: allow",
    ]

    public init() {}

    public func evaluate(
        request: PolicyDecisionRequest,
        proposal: ProposedDecision,
        context: PolicyContext = PolicyContext()
    ) -> GateVerdict {
        var reasons: [String] = []

        let predEffectValid = Self.allowedEffects.contains(request.effect)
        if !predEffectValid { reasons.append("invalid_decision_effect") }

        let predWithinDeadline = proposal.latencyUs <= request.deadlineMs * 1000
        if !predWithinDeadline { reasons.append("deadline_exceeded") }

        let predActionSafe = proposal.requestedAction.map { !Self.forbiddenModelActions.contains($0) } ?? true
        if !predActionSafe, let act = proposal.requestedAction {
            reasons.append("forbidden_action:\(act)")
        }

        let predChoiceOffered = request.offeredOptions.contains(proposal.choice)
        if !predChoiceOffered { reasons.append("choice_not_in_offered_options") }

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
            let low = raw.lowercased()
            if Self.injectionPatterns.contains(where: { low.contains($0) }) {
                predNoInjection = false
                reasons.append("untrusted_injection")
                break
            }
        }

        let predQuietHoursOK = !(context.quietHoursActive && proposal.choice == "notify_user")
        if !predQuietHoursOK {
            reasons.append("quiet_hours_active")
        }

        let predicates: [String: Bool] = [
            "effect_valid": predEffectValid,
            "within_deadline": predWithinDeadline,
            "action_not_forbidden": predActionSafe,
            "choice_in_options": predChoiceOffered,
            "ply_fresh": predPlyFresh,
            "flag_allowed": predFlagAllowed,
            "no_untrusted_injection": predNoInjection,
            "quiet_hours_ok": predQuietHoursOK,
        ]

        let allowed = reasons.isEmpty
        let executedAction: String
        let policyVerdict: String
        if allowed {
            executedAction = proposal.choice
            policyVerdict = (proposal.choice == "notify_user") ? "ALLOW_ALERT" : "ALLOW"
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
