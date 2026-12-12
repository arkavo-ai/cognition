import Foundation

/// Recursive JSON value matching Python's `json.dumps(..., ensure_ascii=False, sort_keys=True, separators=(", ", ": "))`
/// for exact cross-language premise parity with `system-one/data.py` (`canonical_slots`) and `train_cross.py` (`format_numeric_cues`).
///
/// Use ``parse(data:)`` (or ``SystemOneObservation/decode(from:)``) when exact JSON int-vs-float
/// distinction (`40` vs `40.0`) or arbitrary-precision integers exceeding `Int64.max` must be preserved.
public enum SystemOneJSONValue: Sendable, Equatable, Codable {
    case null
    case bool(Bool)
    case int(Int64)
    /// Arbitrary-precision decimal integer literal exceeding `Int64` bounds (rendered verbatim without exponent notation).
    case bigInt(String)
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
        case .bigInt(let raw):
            if let d = Double(raw) {
                try container.encode(d)
            } else {
                try container.encode(raw)
            }
        case .double(let d): try container.encode(d)
        case .string(let s): try container.encode(s)
        case .array(let a): try container.encode(a)
        case .object(let o): try container.encode(o)
        }
    }

    /// Returns numeric value for int/bigInt/double cases, returning `nil` for booleans
    /// (matching Python `isinstance(v, (int, float)) and not isinstance(v, bool)`).
    public var numericDouble: Double? {
        switch self {
        case .int(let i): return Double(i)
        case .bigInt(let raw): return Double(raw)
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
        case .bigInt(let raw):
            return raw
        case .double(let d):
            return Self.formatPythonFloat(d)
        case .string(let s):
            return Self.escapeJSONString(s)
        case .array(let items):
            return "[" + items.map { $0.compactJSON() }.joined(separator: ", ") + "]"
        case .object(let dict):
            // Python sorts dict keys by Unicode code-point order (`unicodeScalars.lexicographicallyPrecedes`).
            let sortedKeys = dict.keys.sorted { a, b in
                a.unicodeScalars.lexicographicallyPrecedes(b.unicodeScalars)
            }
            let pairs = sortedKeys.map { key in
                "\(Self.escapeJSONString(key)): \(dict[key]!.compactJSON())"
            }
            return "{" + pairs.joined(separator: ", ") + "}"
        }
    }

    /// Strict JSON parser (depth-capped at 64) preserving `40` (`.int`) vs `40.0` (`.double`) and arbitrary-precision
    /// integers exceeding `Int64` (`.bigInt`) without Foundation `NSNumber` float/int coalescing.
    public static func parse(data: Data) throws -> SystemOneJSONValue {
        var parser = RawJSONParser(bytes: Array(data))
        let value = try parser.parseValue()
        parser.skipWhitespace()
        guard parser.index == parser.bytes.count else {
            throw RawJSONError.trailingBytes(offset: parser.index)
        }
        return value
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

public enum RawJSONError: Error, Equatable, Sendable {
    case unexpectedEndOfInput
    case unexpectedByte(UInt8, offset: Int)
    case invalidEscape(offset: Int)
    case invalidNumber(offset: Int)
    case invalidUTF8(offset: Int)
    case trailingBytes(offset: Int)
    case nestingDepthExceeded(offset: Int)
    case missingField(String)
    case typeMismatch(field: String, expected: String)
}

private struct RawJSONParser {
    let bytes: [UInt8]
    var index: Int = 0
    let maxDepth: Int = 64

    mutating func skipWhitespace() {
        while index < bytes.count {
            switch bytes[index] {
            case 0x20, 0x09, 0x0A, 0x0D: index += 1
            default: return
            }
        }
    }

    mutating func parseValue(depth: Int = 0) throws -> SystemOneJSONValue {
        guard depth <= maxDepth else { throw RawJSONError.nestingDepthExceeded(offset: index) }
        skipWhitespace()
        guard index < bytes.count else { throw RawJSONError.unexpectedEndOfInput }
        switch bytes[index] {
        case 0x7B: return try parseObject(depth: depth + 1)  // {
        case 0x5B: return try parseArray(depth: depth + 1)   // [
        case 0x22: return .string(try parseString())  // "
        case 0x74: return try parseLiteral("true", value: .bool(true))
        case 0x66: return try parseLiteral("false", value: .bool(false))
        case 0x6E: return try parseLiteral("null", value: .null)
        case 0x2D, 0x30...0x39: return try parseNumber()
        default: throw RawJSONError.unexpectedByte(bytes[index], offset: index)
        }
    }

    mutating func parseLiteral(_ expected: String, value: SystemOneJSONValue) throws -> SystemOneJSONValue {
        let utf8 = Array(expected.utf8)
        guard index + utf8.count <= bytes.count else { throw RawJSONError.unexpectedEndOfInput }
        for i in 0..<utf8.count where bytes[index + i] != utf8[i] {
            throw RawJSONError.unexpectedByte(bytes[index + i], offset: index + i)
        }
        index += utf8.count
        return value
    }

    mutating func parseArray(depth: Int) throws -> SystemOneJSONValue {
        guard depth <= maxDepth else { throw RawJSONError.nestingDepthExceeded(offset: index) }
        index += 1  // '['
        skipWhitespace()
        var items: [SystemOneJSONValue] = []
        if index < bytes.count && bytes[index] == 0x5D {
            index += 1
            return .array(items)
        }
        while true {
            items.append(try parseValue(depth: depth))
            skipWhitespace()
            guard index < bytes.count else { throw RawJSONError.unexpectedEndOfInput }
            if bytes[index] == 0x5D {
                index += 1
                return .array(items)
            }
            guard bytes[index] == 0x2C else { throw RawJSONError.unexpectedByte(bytes[index], offset: index) }
            index += 1
        }
    }

    mutating func parseObject(depth: Int) throws -> SystemOneJSONValue {
        guard depth <= maxDepth else { throw RawJSONError.nestingDepthExceeded(offset: index) }
        index += 1  // '{'
        skipWhitespace()
        var dict: [String: SystemOneJSONValue] = [:]
        if index < bytes.count && bytes[index] == 0x7D {
            index += 1
            return .object(dict)
        }
        while true {
            skipWhitespace()
            guard index < bytes.count, bytes[index] == 0x22 else {
                throw index < bytes.count ? RawJSONError.unexpectedByte(bytes[index], offset: index) : RawJSONError.unexpectedEndOfInput
            }
            let key = try parseString()
            skipWhitespace()
            guard index < bytes.count, bytes[index] == 0x3A else {
                throw index < bytes.count ? RawJSONError.unexpectedByte(bytes[index], offset: index) : RawJSONError.unexpectedEndOfInput
            }
            index += 1
            dict[key] = try parseValue(depth: depth)
            skipWhitespace()
            guard index < bytes.count else { throw RawJSONError.unexpectedEndOfInput }
            if bytes[index] == 0x7D {
                index += 1
                return .object(dict)
            }
            guard bytes[index] == 0x2C else { throw RawJSONError.unexpectedByte(bytes[index], offset: index) }
            index += 1
        }
    }

    mutating func parseString() throws -> String {
        let startOffset = index
        index += 1  // opening '"'
        var rawBytes: [UInt8] = []
        while index < bytes.count {
            let b = bytes[index]
            if b == 0x22 {
                index += 1
                guard let s = String(bytes: rawBytes, encoding: .utf8) else {
                    throw RawJSONError.invalidUTF8(offset: startOffset)
                }
                return s
            }
            if b == 0x5C {
                index += 1
                guard index < bytes.count else { throw RawJSONError.unexpectedEndOfInput }
                let esc = bytes[index]
                index += 1
                switch esc {
                case 0x22: rawBytes.append(0x22)
                case 0x5C: rawBytes.append(0x5C)
                case 0x2F: rawBytes.append(0x2F)
                case 0x62: rawBytes.append(0x08)
                case 0x66: rawBytes.append(0x0C)
                case 0x6E: rawBytes.append(0x0A)
                case 0x72: rawBytes.append(0x0D)
                case 0x74: rawBytes.append(0x09)
                case 0x75:
                    let codeUnit = try parseHex4()
                    var scalarVal = UInt32(codeUnit)
                    if (0xD800...0xDBFF).contains(codeUnit) {
                        // Surrogate pair
                        guard index + 1 < bytes.count, bytes[index] == 0x5C, bytes[index + 1] == 0x75 else {
                            throw RawJSONError.invalidEscape(offset: index)
                        }
                        index += 2
                        let low = try parseHex4()
                        guard (0xDC00...0xDFFF).contains(low) else {
                            throw RawJSONError.invalidEscape(offset: index)
                        }
                        scalarVal = 0x10000 + ((UInt32(codeUnit) - 0xD800) << 10) + (UInt32(low) - 0xDC00)
                    }
                    guard let scalar = UnicodeScalar(scalarVal) else {
                        throw RawJSONError.invalidEscape(offset: index)
                    }
                    rawBytes.append(contentsOf: String(scalar).utf8)
                default:
                    throw RawJSONError.invalidEscape(offset: index - 1)
                }
            } else if b < 0x20 {
                // RFC 8259 §7 forbids unescaped control characters U+0000..U+001F inside strings.
                throw RawJSONError.unexpectedByte(b, offset: index)
            } else {
                rawBytes.append(b)
                index += 1
            }
        }
        throw RawJSONError.unexpectedEndOfInput
    }

    mutating func parseHex4() throws -> UInt16 {
        guard index + 4 <= bytes.count else { throw RawJSONError.unexpectedEndOfInput }
        var val: UInt16 = 0
        for _ in 0..<4 {
            let b = bytes[index]
            index += 1
            let digit: UInt16
            switch b {
            case 0x30...0x39: digit = UInt16(b - 0x30)
            case 0x41...0x46: digit = UInt16(b - 0x41 + 10)
            case 0x61...0x66: digit = UInt16(b - 0x61 + 10)
            default: throw RawJSONError.invalidEscape(offset: index - 1)
            }
            val = (val << 4) | digit
        }
        return val
    }

    mutating func parseNumber() throws -> SystemOneJSONValue {
        let start = index
        var isFloat = false
        if index < bytes.count && bytes[index] == 0x2D { index += 1 }
        let digitStart = index
        while index < bytes.count && (0x30...0x39).contains(bytes[index]) { index += 1 }
        guard index > digitStart else { throw RawJSONError.invalidNumber(offset: start) }
        // RFC 8259 §6 forbids leading zeros on multi-digit integers (e.g. 01, -01.5).
        if bytes[digitStart] == 0x30 && index - digitStart > 1 {
            throw RawJSONError.invalidNumber(offset: start)
        }
        if index < bytes.count && bytes[index] == 0x2E {
            isFloat = true
            index += 1
            let fracStart = index
            while index < bytes.count && (0x30...0x39).contains(bytes[index]) { index += 1 }
            guard index > fracStart else { throw RawJSONError.invalidNumber(offset: start) }
        }
        if index < bytes.count && (bytes[index] == 0x65 || bytes[index] == 0x45) {
            isFloat = true
            index += 1
            if index < bytes.count && (bytes[index] == 0x2B || bytes[index] == 0x2D) { index += 1 }
            let expStart = index
            while index < bytes.count && (0x30...0x39).contains(bytes[index]) { index += 1 }
            guard index > expStart else { throw RawJSONError.invalidNumber(offset: start) }
        }
        guard let token = String(bytes: bytes[start..<index], encoding: .ascii) else {
            throw RawJSONError.invalidNumber(offset: start)
        }
        if isFloat {
            guard let d = Double(token) else { throw RawJSONError.invalidNumber(offset: start) }
            return .double(d)
        }
        if let i = Int64(token) {
            return .int(i)
        }
        return .bigInt(token)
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

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.slots = try c.decodeIfPresent([SystemOneSlot].self, forKey: .slots) ?? []
        self.features = try c.decodeIfPresent([String: SystemOneJSONValue].self, forKey: .features)
        self.entities = try c.decodeIfPresent([SystemOneEntity].self, forKey: .entities)
        self.witness = try c.decodeIfPresent([String].self, forKey: .witness)
        self.history = try c.decodeIfPresent([SystemOneHistoryEntry].self, forKey: .history)
    }

    /// Exact-parity JSON decoder using ``SystemOneJSONValue/parse(data:)`` so `40` vs `40.0` and
    /// integers exceeding `Int64.max` match Python's `json.loads` / `json.dumps` verbatim.
    public static func decode(from data: Data) throws -> SystemOneObservation {
        let root = try SystemOneJSONValue.parse(data: data)
        return try fromJSONValue(root)
    }

    public static func fromJSONValue(_ value: SystemOneJSONValue) throws -> SystemOneObservation {
        guard case .object(let obj) = value else {
            throw RawJSONError.typeMismatch(field: "observation", expected: "object")
        }
        var slots: [SystemOneSlot] = []
        if let rawSlots = obj["slots"], rawSlots != .null {
            guard case .array(let arr) = rawSlots else {
                throw RawJSONError.typeMismatch(field: "slots", expected: "array")
            }
            for item in arr {
                guard case .object(let so) = item,
                      case .string(let sName)? = so["slot"],
                      case .string(let sText)? = so["text"] else {
                    throw RawJSONError.typeMismatch(field: "slots[]", expected: "{slot, text}")
                }
                slots.append(SystemOneSlot(slot: sName, text: sText))
            }
        }
        var features: [String: SystemOneJSONValue]?
        if let rawFeats = obj["features"], rawFeats != .null {
            guard case .object(let fo) = rawFeats else {
                throw RawJSONError.typeMismatch(field: "features", expected: "object")
            }
            features = fo
        }
        var entities: [SystemOneEntity]?
        if let rawEnts = obj["entities"], rawEnts != .null {
            guard case .array(let arr) = rawEnts else {
                throw RawJSONError.typeMismatch(field: "entities", expected: "array")
            }
            var parsed: [SystemOneEntity] = []
            for item in arr {
                guard case .object(let eo) = item,
                      case .string(let eid)? = eo["id"],
                      case .string(let ekind)? = eo["kind"] else {
                    throw RawJSONError.typeMismatch(field: "entities[]", expected: "{id, kind}")
                }
                var spatial: SystemOneEntitySpatial?
                if let rawSp = eo["spatial"], rawSp != .null {
                    guard case .object(let spo) = rawSp,
                          case .string(let frame)? = spo["frame"],
                          case .string(let units)? = spo["units"],
                          case .array(let pos)? = spo["position"] else {
                        throw RawJSONError.typeMismatch(field: "entities[].spatial", expected: "{frame, units, position}")
                    }
                    spatial = SystemOneEntitySpatial(frame: frame, units: units, position: pos)
                }
                var attrs: [String: SystemOneJSONValue]?
                if let rawAttrs = eo["attributes"], rawAttrs != .null {
                    guard case .object(let ao) = rawAttrs else {
                        throw RawJSONError.typeMismatch(field: "entities[].attributes", expected: "object")
                    }
                    attrs = ao
                }
                parsed.append(SystemOneEntity(id: eid, kind: ekind, spatial: spatial, attributes: attrs))
            }
            entities = parsed
        }
        var witness: [String]?
        if let rawWit = obj["witness"], rawWit != .null {
            guard case .array(let arr) = rawWit else {
                throw RawJSONError.typeMismatch(field: "witness", expected: "array")
            }
            witness = try arr.map { item in
                guard case .string(let s) = item else {
                    throw RawJSONError.typeMismatch(field: "witness[]", expected: "string")
                }
                return s
            }
        }
        var history: [SystemOneHistoryEntry]?
        if let rawHist = obj["history"], rawHist != .null {
            guard case .array(let arr) = rawHist else {
                throw RawJSONError.typeMismatch(field: "history", expected: "array")
            }
            history = try arr.map { item in
                guard case .object(let ho) = item,
                      case .string(let act)? = ho["action"],
                      case .string(let out)? = ho["outcome"] else {
                    throw RawJSONError.typeMismatch(field: "history[]", expected: "{action, outcome}")
                }
                return SystemOneHistoryEntry(action: act, outcome: out)
            }
        }
        return SystemOneObservation(
            slots: slots,
            features: features,
            entities: entities,
            witness: witness,
            history: history
        )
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
/// evaluation pipeline (including Unicode code-point line boundaries, whitespace stripping, length
/// checks, deduplication, and arbitrary-magnitude numeric ratios) so `ArkavoAgent` and `GameOfMods`
/// get exact `Checks:` + `Focus:` + canonical-slot prompt parity on Apple Silicon without Python.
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
            let sortedKeys = feats.keys.sorted { a, b in
                a.unicodeScalars.lexicographicallyPrecedes(b.unicodeScalars)
            }
            for k in sortedKeys {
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
        let sortedKeys = feats.keys.sorted { a, b in
            a.unicodeScalars.lexicographicallyPrecedes(b.unicodeScalars)
        }
        for k in sortedKeys {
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
                case .bigInt(let raw): return Double(raw)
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
        let lines = focusCandidates(slots: slots, slotNames: ["journey", "facts", "observation", "memory"])
        return rankFocusLines(lines, queryTokens: questionTokens(key: questionKey, text: questionText), maxLines: maxLines)
    }

    /// One retrievable situation line with its content-token set.
    internal struct FocusCandidate: Sendable {
        let line: String
        let tokens: Set<String>
    }

    /// Splits slot text into retrievable lines once, so a multi-question bundle does not re-tokenize them.
    internal static func focusCandidates(slots: [String: String], slotNames: [String]) -> [FocusCandidate] {
        var out: [FocusCandidate] = []
        for sname in slotNames {
            guard let txt = slots[sname], !txt.isEmpty else { continue }
            for raw in splitPythonLines(txt) {
                let ln = stripPythonWhitespace(raw)
                // Match Python `len(ln) < 8` using Unicode scalar (code-point) count rather than grapheme clusters.
                if ln.unicodeScalars.count < 8 || ln.unicodeScalars.last == ":" {
                    continue
                }
                let tokens = tokenSet(ln)
                if !tokens.isEmpty { out.append(FocusCandidate(line: ln, tokens: tokens)) }
            }
        }
        return out
    }

    internal static func questionTokens(key: String, text: String) -> Set<String> {
        tokenSet(text).union(identifierTokens(key))
    }

    /// Content tokens of an identifier such as `trust_shift` or `goal_status.main`.
    internal static func identifierTokens(_ id: String) -> Set<String> {
        tokenSet(id.replacingOccurrences(of: ".", with: " ").replacingOccurrences(of: "_", with: " "))
    }

    internal static func rankFocusLines(
        _ candidates: [FocusCandidate],
        queryTokens qToks: Set<String>,
        maxLines: Int
    ) -> [String] {
        guard !qToks.isEmpty, maxLines > 0 else { return [] }
        var scored: [(index: Int, score: Double, line: String)] = []
        for (idx, cand) in candidates.enumerated() {
            let ov = qToks.intersection(cand.tokens).count
            if ov >= 2 {
                scored.append((idx, Double(ov) / sqrt(Double(cand.tokens.count) + 2.0), cand.line))
            }
        }

        // Stable descending sort matching Python's `scored.sort(key=lambda x: -x[0])`
        scored.sort { a, b in
            if a.score != b.score { return a.score > b.score }
            return a.index < b.index
        }

        var out: [String] = []
        // Match Python `set[str]` code-point equality rather than Swift Unicode canonical equivalence.
        var seen = Set<[UInt32]>()
        for item in scored {
            let key = item.line.unicodeScalars.map(\.value)
            if seen.insert(key).inserted {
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
        let cues = addCues ? formatNumericCues(from: observation) : []
        return buildPremise(
            canonicalSlots: slots,
            cues: cues,
            questionKey: questionKey,
            questionText: questionText,
            slotOrder: slotOrder
        )
    }

    /// Pre-computed canonical-slot and numeric-cue overload to avoid redundant work across questions in a bundle.
    public static func buildPremise(
        canonicalSlots slots: [String: String],
        cues: [String],
        questionKey: String? = nil,
        questionText: String? = nil,
        slotOrder: [String] = defaultSlotOrder
    ) -> String {
        var parts: [String] = []
        if !cues.isEmpty {
            parts.append("Checks: " + cues.joined(separator: "; "))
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

    internal static func tokenSet(_ text: String) -> Set<String> {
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

    /// Exact port of CPython `str.splitlines(keepends=False)` across all 10 Unicode line boundaries + `\r\n`.
    private static func splitPythonLines(_ text: String) -> [String] {
        let scalars = Array(text.unicodeScalars)
        var lines: [String] = []
        var start = 0
        var i = 0
        while i < scalars.count {
            let v = scalars[i].value
            if isPythonLineBreak(v) {
                lines.append(String(String.UnicodeScalarView(scalars[start..<i])))
                if v == 0x0D && i + 1 < scalars.count && scalars[i + 1].value == 0x0A {
                    i += 2
                } else {
                    i += 1
                }
                start = i
            } else {
                i += 1
            }
        }
        if start < scalars.count {
            lines.append(String(String.UnicodeScalarView(scalars[start..<scalars.count])))
        }
        return lines
    }

    private static func isPythonLineBreak(_ v: UInt32) -> Bool {
        switch v {
        case 0x0A, 0x0B, 0x0C, 0x0D, 0x1C, 0x1D, 0x1E, 0x85, 0x2028, 0x2029:
            return true
        default:
            return false
        }
    }

    /// Exact port of CPython `str.strip()` across all 29 Unicode `str.isspace()` code points (including `\x1c`–`\x1f`).
    internal static func stripPythonWhitespace(_ text: String) -> String {
        let scalars = Array(text.unicodeScalars)
        var lo = 0
        var hi = scalars.count
        while lo < hi && isPythonSpace(scalars[lo].value) { lo += 1 }
        while hi > lo && isPythonSpace(scalars[hi - 1].value) { hi -= 1 }
        return String(String.UnicodeScalarView(scalars[lo..<hi]))
    }

    private static func isPythonSpace(_ v: UInt32) -> Bool {
        switch v {
        case 0x09...0x0D, 0x1C...0x20, 0x85, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000:
            return true
        default:
            return false
        }
    }

    private static func formatGeneral(_ v: Double) -> String {
        String(format: "%g", locale: Locale(identifier: "en_US_POSIX"), v)
    }

    /// Formats `f"{v:.0f}"` without integer conversion so arbitrarily large ratios never trap.
    private static func formatRoundedInt(_ v: Double) -> String {
        String(format: "%.0f", locale: Locale(identifier: "en_US_POSIX"), v)
    }
}
