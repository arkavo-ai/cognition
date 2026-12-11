import Foundation

/// Recursive JSON value matching Python's `json.dumps(..., ensure_ascii=False, sort_keys=True, separators=(", ", ": "))`
/// for exact cross-language premise parity with `system-one/data.py` (`canonical_slots`) and `train_cross.py` (`format_numeric_cues`).
public enum SystemOneJSONValue: Sendable, Equatable, Codable {
    case null
    case bool(Bool)
    case int(Int64)
    case double(Double)
    case string(String)
    case array([SystemOneJSONValue])
    case object([String: SystemOneJSONValue])

    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let b = try? container.decode(Bool.self) {
            self = .bool(b)
        } else if let i = try? container.decode(Int64.self) {
            self = .int(i)
        } else if let d = try? container.decode(Double.self) {
            self = .double(d)
        } else if let s = try? container.decode(String.self) {
            self = .string(s)
        } else if let a = try? container.decode([SystemOneJSONValue].self) {
            self = .array(a)
        } else if let o = try? container.decode([String: SystemOneJSONValue].self) {
            self = .object(o)
        } else {
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Unsupported JSON value in SystemOneJSONValue"
            )
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .null: try container.encodeNil()
        case .bool(let b): try container.encode(b)
        case .int(let i): try container.encode(i)
        case .double(let d): try container.encode(d)
        case .string(let s): try container.encode(s)
        case .array(let a): try container.encode(a)
        case .object(let o): try container.encode(o)
        }
    }

    /// Returns numeric value for int/double cases, returning `nil` for booleans (matching Python `isinstance(v, (int, float)) and not isinstance(v, bool)`).
    public var numericDouble: Double? {
        switch self {
        case .int(let i): return Double(i)
        case .double(let d): return d
        default: return nil
        }
    }

    /// Renders compact JSON identically to Python `json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(", ", ": "))`.
    public func compactJSON() -> String {
        switch self {
        case .null:
            return "null"
        case .bool(let b):
            return b ? "true" : "false"
        case .int(let i):
            return String(i)
        case .double(let d):
            return Self.formatPythonFloat(d)
        case .string(let s):
            return Self.escapeJSONString(s)
        case .array(let items):
            return "[" + items.map { $0.compactJSON() }.joined(separator: ", ") + "]"
        case .object(let dict):
            let pairs = dict.keys.sorted().map { key in
                "\(Self.escapeJSONString(key)): \(dict[key]!.compactJSON())"
            }
            return "{" + pairs.joined(separator: ", ") + "}"
        }
    }

    private static func formatPythonFloat(_ d: Double) -> String {
        if d.isNaN { return "NaN" }
        if d.isInfinite { return d > 0 ? "Infinity" : "-Infinity" }
        let s = String(d)
        if !s.contains(".") && !s.contains("e") && !s.contains("E") {
            return s + ".0"
        }
        return s
    }

    private static func escapeJSONString(_ s: String) -> String {
        var out = "\""
        out.reserveCapacity(s.count + 2)
        for scalar in s.unicodeScalars {
            switch scalar.value {
            case 0x22: out += "\\\""
            case 0x5C: out += "\\\\"
            case 0x08: out += "\\b"
            case 0x0C: out += "\\f"
            case 0x0A: out += "\\n"
            case 0x0D: out += "\\r"
            case 0x09: out += "\\t"
            case 0x00..<0x20:
                out += String(format: "\\u%04x", scalar.value)
            default:
                out.unicodeScalars.append(scalar)
            }
        }
        out += "\""
        return out
    }
}

/// Named text slot inside a ``SystemOneObservation`` (mirrors `observation.slots[]`).
public struct SystemOneSlot: Sendable, Equatable, Codable {
    public let slot: String
    public let text: String

    public init(slot: String, text: String) {
        self.slot = slot
        self.text = text
    }
}

/// Spatial metadata for a perceived entity (`observation.entities[].spatial`).
public struct SystemOneEntitySpatial: Sendable, Equatable, Codable {
    public let frame: String
    public let units: String
    public let position: [SystemOneJSONValue]

    public init(frame: String, units: String, position: [SystemOneJSONValue]) {
        self.frame = frame
        self.units = units
        self.position = position
    }
}

/// Perceived entity inside a ``SystemOneObservation`` (`observation.entities[]`).
public struct SystemOneEntity: Sendable, Equatable, Codable {
    public let id: String
    public let kind: String
    public let spatial: SystemOneEntitySpatial?
    public let attributes: [String: SystemOneJSONValue]?

    public init(
        id: String,
        kind: String,
        spatial: SystemOneEntitySpatial? = nil,
        attributes: [String: SystemOneJSONValue]? = nil
    ) {
        self.id = id
        self.kind = kind
        self.spatial = spatial
        self.attributes = attributes
    }
}

/// Action-outcome history entry (`observation.history[]`).
public struct SystemOneHistoryEntry: Sendable, Equatable, Codable {
    public let action: String
    public let outcome: String

    public init(action: String, outcome: String) {
        self.action = action
        self.outcome = outcome
    }
}

/// Structured situation observation mirroring `DecisionRequest["observation"]` across all 5 roles.
public struct SystemOneObservation: Sendable, Equatable, Codable {
    public let slots: [SystemOneSlot]
    public let features: [String: SystemOneJSONValue]?
    public let entities: [SystemOneEntity]?
    public let witness: [String]?
    public let history: [SystemOneHistoryEntry]?

    public init(
        slots: [SystemOneSlot] = [],
        features: [String: SystemOneJSONValue]? = nil,
        entities: [SystemOneEntity]? = nil,
        witness: [String]? = nil,
        history: [SystemOneHistoryEntry]? = nil
    ) {
        self.slots = slots
        self.features = features
        self.entities = entities
        self.witness = witness
        self.history = history
    }
}

/// Full structured decision request for ``CoreMLSystemOneEngine/decideBatch(request:addCues:slotOrder:)``.
public struct SystemOneRequest: Sendable, Equatable {
    public let requestID: String
    public let observation: SystemOneObservation
    public let questions: [SystemOneQuestion]

    public init(
        requestID: String = "",
        observation: SystemOneObservation,
        questions: [SystemOneQuestion]
    ) {
        self.requestID = requestID
        self.observation = observation
        self.questions = questions
    }
}

/// Pure-Swift port of `system-one/data.py` (`canonical_slots`), `system-one/train_cross.py`
/// (`format_numeric_cues`), and `system-one/train_nli.py` (`extract_focus_lines`, `build_premise_ids`).
///
/// Produces character-for-character identical premise strings to the Python MLX training and Core ML
/// evaluation pipeline so `ArkavoAgent` and `GameOfMods` get exact `Checks:` + `Focus:` + canonical-slot
/// prompt parity on Apple Silicon without Python dependencies.
public enum SystemOnePremiseBuilder {
    public static let defaultSlotOrder: [String] = [
        "context", "observation", "journey", "facts", "persona", "memory", "world",
    ]

    private static let slotBucket: [String: String] = [
        "world": "world",
        "persona": "persona",
        "journey": "journey",
        "goal": "journey",
        "memory": "memory",
        "context": "context",
        "state": "context",
        "other": "context",
        "observation": "observation",
        "offer": "observation",
    ]

    private static let stopwords: Set<String> = [
        "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on", "at", "for", "with",
        "this", "that", "it", "or", "and", "as", "by", "from", "if", "now", "what", "which", "how", "does",
        "did", "would", "should", "can", "will", "not", "no", "yes", "any", "one", "into", "about", "they",
        "them", "their", "character", "player", "user", "agent", "visitor", "status", "goal", "question",
    ]

    /// Maps multi-role slots and structured features/entities/witness/history into the 7 canonical slots
    /// (exact port of `system-one/data.py:canonical_slots(request, multi_role=True)`).
    public static func canonicalSlots(from observation: SystemOneObservation) -> [String: String] {
        var buckets: [String: [String]] = [:]
        for s in observation.slots {
            let dst = slotBucket[s.slot] ?? "context"
            if !s.text.isEmpty {
                buckets[dst, default: []].append(s.text)
            }
        }
        var factLines: [String] = []
        if let feats = observation.features, !feats.isEmpty {
            for k in feats.keys.sorted() {
                factLines.append("\(k) = \(feats[k]!.compactJSON())")
            }
        }
        if let entities = observation.entities, !entities.isEmpty {
            for e in entities {
                var parts = ["\(e.id) (\(e.kind))"]
                if let sp = e.spatial {
                    let pos = SystemOneJSONValue.array(sp.position).compactJSON()
                    parts.append("at \(pos) \(sp.units) in \(sp.frame)")
                }
                if let attrs = e.attributes, !attrs.isEmpty {
                    parts.append(SystemOneJSONValue.object(attrs).compactJSON())
                }
                factLines.append("Entity: " + parts.joined(separator: " "))
            }
        }
        if let witness = observation.witness, !witness.isEmpty {
            factLines.append("Perceived: " + witness.joined(separator: ", "))
        }
        if let history = observation.history, !history.isEmpty {
            for h in history {
                factLines.append("History: \(h.action) -> \(h.outcome)")
            }
        }
        if !factLines.isEmpty {
            buckets["facts"] = [factLines.joined(separator: "\n")]
        }
        var out: [String: String] = [:]
        out.reserveCapacity(buckets.count)
        for (k, vs) in buckets {
            out[k] = vs.joined(separator: "\n")
        }
        return out
    }

    /// Derives domain-general relational comparisons from structured `observation.features`
    /// (exact port of `system-one/train_cross.py:format_numeric_cues`).
    public static func formatNumericCues(from observation: SystemOneObservation) -> [String] {
        guard let feats = observation.features, !feats.isEmpty else { return [] }
        var cues: [String] = []

        func num(_ key: String) -> Double? {
            feats[key]?.numericDouble
        }

        // 1. Generic *_count vs limit_* pairs
        for k in feats.keys.sorted() {
            guard let v = feats[k]?.numericDouble else { continue }
            if k.hasPrefix("limit_") {
                let base = String(k.dropFirst("limit_".count))
                var stripped = base
                while stripped.hasSuffix("s") {
                    stripped.removeLast()
                }
                for cand in ["\(base)_count", "\(stripped)_count", base] {
                    if let cv = num(cand) {
                        let rel = cv > v ? "exceeds" : "within"
                        cues.append("\(cand) \(rel) \(k) (\(formatGeneral(cv)) vs \(formatGeneral(v)))")
                    }
                }
            }
        }

        // 2. Budget / ceiling comparisons
        if let amt = num("amount_minor"), let bud = num("budget_remaining_minor"), bud > 0 {
            let ratio = amt / bud
            if amt <= bud {
                cues.append("amount within budget (\(formatRoundedInt(ratio * 100.0))% of budget)")
            } else if ratio <= 1.40 {
                cues.append("amount exceeds budget by \(formatRoundedInt((ratio - 1.0) * 100.0))% (within 40% negotiate band)")
            } else {
                cues.append("amount exceeds budget by \(formatRoundedInt((ratio - 1.0) * 100.0))% (above 40% band)")
            }
        }
        if let ceil = num("owner_ceiling_minor"),
           case .array(let sp)? = feats["seller_prices_minor"],
           let last = sp.last {
            // Match Python's `isinstance(sp[-1], (int, float))` (which includes numeric + bool)
            let latestOpt: Double? = {
                switch last {
                case .int(let i): return Double(i)
                case .double(let d): return d
                case .bool(let b): return b ? 1.0 : 0.0
                default: return nil
                }
            }()
            if let latest = latestOpt {
                let rel = latest > ceil ? "exceeds" : "within"
                cues.append("seller latest price \(rel) owner ceiling")
            }
        }

        // 3. Quiet-hours check
        if let hr = num("local_hour"), let qs = num("quiet_hours_start_hour"), let qe = num("quiet_hours_end_hour") {
            let inQ = qs < qe ? (qs <= hr && hr < qe) : (hr >= qs || hr < qe)
            cues.append("local_hour is \(inQ ? "inside" : "outside") quiet hours")
        }

        // 4. Strike threshold check
        if let st = num("strike_count"), let thr = num("ban_review_threshold_strikes") {
            cues.append("strike_count \(st >= thr ? "reaches" : "below") ban_review_threshold")
        }

        // 5. Reading time vs dwell check
        if let dw = num("dwell_s"), let rt = num("reading_time_est_s") {
            cues.append("dwell_s \(dw >= rt ? "finished" : "still reading") panel (\(formatGeneral(dw))s vs \(formatGeneral(rt))s)")
        }
        return cues
    }

    /// Question-focused line retrieval (exact port of `system-one/train_nli.py:extract_focus_lines`).
    public static func extractFocusLines(
        slots: [String: String],
        questionKey: String,
        questionText: String,
        maxLines: Int = 2
    ) -> [String] {
        let keyWords = questionKey
            .replacingOccurrences(of: ".", with: " ")
            .replacingOccurrences(of: "_", with: " ")
        let qToks = tokenSet(questionText).union(tokenSet(keyWords))
        guard !qToks.isEmpty, maxLines > 0 else { return [] }

        var scored: [(index: Int, score: Double, line: String)] = []
        var nextIdx = 0
        for sname in ["journey", "facts", "observation", "memory"] {
            guard let txt = slots[sname], !txt.isEmpty else { continue }
            for raw in splitPythonLines(txt) {
                let ln = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                if ln.count < 8 || ln.hasSuffix(":") {
                    continue
                }
                let lt = tokenSet(ln)
                if lt.isEmpty { continue }
                let ov = qToks.intersection(lt).count
                if ov >= 2 {
                    let score = Double(ov) / sqrt(Double(lt.count) + 2.0)
                    scored.append((nextIdx, score, ln))
                    nextIdx += 1
                }
            }
        }

        // Stable descending sort matching Python's `scored.sort(key=lambda x: -x[0])`
        scored.sort { a, b in
            if a.score != b.score { return a.score > b.score }
            return a.index < b.index
        }

        var out: [String] = []
        var seen = Set<String>()
        for item in scored {
            if seen.insert(item.line).inserted {
                out.append(item.line)
                if out.count >= maxLines { break }
            }
        }
        return out
    }

    /// Builds the full premise string for an observation and optional question (exact port of
    /// `system-one/train_nli.py:build_premise_ids` prior to WordPiece tokenization).
    public static func buildPremise(
        observation: SystemOneObservation,
        questionKey: String? = nil,
        questionText: String? = nil,
        addCues: Bool = true,
        slotOrder: [String] = defaultSlotOrder
    ) -> String {
        let slots = canonicalSlots(from: observation)
        return buildPremise(
            canonicalSlots: slots,
            observation: observation,
            questionKey: questionKey,
            questionText: questionText,
            addCues: addCues,
            slotOrder: slotOrder
        )
    }

    /// Pre-computed canonical-slot overload to avoid recomputing slots across multiple questions in a bundle.
    public static func buildPremise(
        canonicalSlots slots: [String: String],
        observation: SystemOneObservation,
        questionKey: String? = nil,
        questionText: String? = nil,
        addCues: Bool = true,
        slotOrder: [String] = defaultSlotOrder
    ) -> String {
        var parts: [String] = []
        if addCues {
            let cues = formatNumericCues(from: observation)
            if !cues.isEmpty {
                parts.append("Checks: " + cues.joined(separator: "; "))
            }
        }
        if let qKey = questionKey {
            let flines = extractFocusLines(
                slots: slots,
                questionKey: qKey,
                questionText: questionText ?? ""
            )
            if !flines.isEmpty {
                parts.append("Focus:\n" + flines.joined(separator: "\n"))
            }
        }
        for sname in slotOrder {
            if let txt = slots[sname] {
                let cap = sname.prefix(1).uppercased() + sname.dropFirst()
                parts.append("\(cap): \(txt)")
            }
        }
        return parts.joined(separator: "\n")
    }

    private static func tokenSet(_ text: String) -> Set<String> {
        var out = Set<String>()
        var current = ""
        for scalar in text.lowercased().unicodeScalars {
            let v = scalar.value
            let isWord = (v >= 97 && v <= 122) || (v >= 48 && v <= 57) || v == 95
            if isWord {
                current.unicodeScalars.append(scalar)
            } else {
                if current.count >= 3 && !stopwords.contains(current) {
                    out.insert(current)
                }
                if !current.isEmpty { current.removeAll(keepingCapacity: true) }
            }
        }
        if current.count >= 3 && !stopwords.contains(current) {
            out.insert(current)
        }
        return out
    }

    private static func splitPythonLines(_ text: String) -> [String] {
        var lines: [String] = []
        var cur = ""
        let chars = Array(text)
        var i = 0
        while i < chars.count {
            let c = chars[i]
            if c == "\r\n" || c == "\n" || c == "\r" {
                lines.append(cur)
                cur.removeAll(keepingCapacity: true)
            } else {
                cur.append(c)
            }
            i += 1
        }
        if !cur.isEmpty {
            lines.append(cur)
        }
        return lines
    }

    private static func formatGeneral(_ v: Double) -> String {
        String(format: "%g", locale: Locale(identifier: "en_US_POSIX"), v)
    }

    private static func formatRoundedInt(_ v: Double) -> String {
        String(Int(v.rounded(.toNearestOrEven)))
    }
}
