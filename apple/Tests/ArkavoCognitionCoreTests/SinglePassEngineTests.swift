import CoreML
import Foundation
import Testing
@testable import ArkavoCognitionCore

/// Request file written by `system-one/single_pass_parity.py`.
private struct GoldenFile: Decodable {
    struct Option: Decodable { let id: String; let text: String }
    struct Question: Decodable {
        let key: String
        let primitive: SystemOnePrimitive
        let text: String
        let options: [Option]
        let expected_ids: [Int32]
        let expected_segment_a: Int
        let expected_spans: [[Int]]

        var question: SystemOneQuestion {
            SystemOneQuestion(
                key: key, questionText: text,
                options: options.map { SystemOneOption(id: $0.id, text: $0.text) }, primitive: primitive)
        }

        func matches(_ p: SinglePassPrompt) -> Bool {
            p.inputIDs == expected_ids
                && p.tokenTypeIDs == expected_ids.indices.map { $0 < expected_segment_a ? 0 : 1 }
                && p.optionSpans.map { [$0.lowerBound, $0.upperBound] } == expected_spans
        }
    }
    struct Request: Decodable {
        let request_id: String
        let max_tokens: Int
        let questions: [Question]
    }
    let vocab: [String: Int32]?
    let requests: [Request]

    /// Observations go through the library's own parser, because `JSONDecoder` cannot tell `40.0` from `40`.
    static func load(_ url: URL) throws -> (file: GoldenFile, observations: [SystemOneObservation]) {
        let data = try Data(contentsOf: url)
        guard case .object(let root) = try SystemOneJSONValue.parse(data: data), case .array(let rows)? = root["requests"] else {
            throw CocoaError(.fileReadCorruptFile)
        }
        let observations = try rows.map { row in
            guard case .object(let r) = row, let o = r["observation"] else { throw CocoaError(.fileReadCorruptFile) }
            return try SystemOneObservation.fromJSONValue(o)
        }
        return (try JSONDecoder().decode(GoldenFile.self, from: data), observations)
    }
}

/// Returns scripted logits and records the batch sizes it was asked for.
private final class ScriptedBackend: SinglePassScoringBackend, @unchecked Sendable {
    let logits: [[Double]]
    private(set) var batches: [Int] = []
    init(_ logits: [[Double]]) { self.logits = logits }

    func score(_ prompts: [SinglePassPrompt]) throws -> [(logits: [Double], pooled: [Double])] {
        let start = batches.reduce(0, +)
        batches.append(prompts.count)
        return prompts.indices.map { (logits[start + $0], [0.5, -0.25]) }
    }
}

@Suite("Single-pass System One (N1)")
struct SinglePassEngineTests {
    private static let words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "a", "b", "-", ":", "question", "options", "yes", "no"]
    private static let tokenizer = WordPieceTokenizer(vocabText: words.joined(separator: "\n"))
    private static let head = EscalationHeadWeights(
        logTemp: 0, temp: 1, escFc1Weight: [[1, 0, 0, 1, 0]], escFc1Bias: [0], escFc2Weight: [[2]], escFc2Bias: [-1])
    private static let temps = CoreMLSinglePassEngine.Calibration(
        calibrated: true, tempsByPrim: ["noul": 2, "choice": 2, "score": 4])
    private static let ab = [SystemOneOption(id: "a", text: "a"), SystemOneOption(id: "b", text: "b")]

    private func engine(
        _ backend: ScriptedBackend, batch: Int = 5,
        calibration: CoreMLSinglePassEngine.Calibration = temps
    ) throws -> CoreMLSinglePassEngine {
        try CoreMLSinglePassEngine(
            backend: backend, tokenizer: Self.tokenizer, escHead: Self.head, calibration: calibration,
            seqLen: 320, fixedBatch: batch)
    }

    private func request(_ questions: [SystemOneQuestion]) -> SystemOneRequest {
        SystemOneRequest(observation: SystemOneObservation(slots: [SystemOneSlot(slot: "context", text: "a b")]), questions: questions)
    }

    @Test("Prompts match the Python training pipeline token for token")
    func goldenPrompts() throws {
        let url = try #require(Bundle.module.url(forResource: "single_pass_golden", withExtension: "json", subdirectory: "Fixtures"))
        let (golden, observations) = try GoldenFile.load(url)
        let tokenizer = WordPieceTokenizer(vocab: try #require(golden.vocab))
        var checked = 0
        for (r, observation) in zip(golden.requests, observations) {
            let builder = SinglePassPromptBuilder(tokenizer: tokenizer, observation: observation, maxTokens: r.max_tokens)
            for q in r.questions {
                #expect(q.matches(try builder.build(q.question)), "\(r.request_id)/\(q.key) at T=\(r.max_tokens)")
                checked += 1
            }
        }
        #expect(checked == 42)
    }

    @Test("Tokenizer limit returns a prefix and special-token text stays inert")
    func tokenizerLimitAndInjection() {
        let t = Self.tokenizer
        #expect(t.encode("a b yes no", limit: 2) == t.encode("a b").prefix(2).map { $0 })
        #expect(t.encode("a b", limit: 0).isEmpty)
        #expect(!t.encode("a [SEP] b [CLS]").contains(where: { $0 == t.sepID || $0 == t.clsID }))
    }

    @Test("Noul and Choice take the top logit, Score takes the raw median, and probabilities are calibrated")
    func decoding() async throws {
        let levels = ["l0", "l1", "l2", "l3"].map { SystemOneOption(id: $0, text: "a") }
        // Raw Score distribution 0.45 / 0 / 0.25 / 0.30: the top level is l0, the median is l2.
        let score = [0.45, 1e-9, 0.25, 0.30].map { log($0) }
        let backend = ScriptedBackend([[0, 1], [2, 1], score])
        let out = try await engine(backend).decideBatch(request: request([
            SystemOneQuestion(key: "n", questionText: "a", options: [], primitive: .noul),
            SystemOneQuestion(key: "c", questionText: "a", options: Self.ab, primitive: .choice),
            SystemOneQuestion(key: "s", questionText: "a", options: levels, primitive: .score),
        ]))
        #expect(out.map(\.choice) == ["no", "a", "l2"])
        #expect(abs(out[0].optionProbs["no"]! - 1 / (1 + exp(-0.5))) < 1e-12)
        #expect(abs(out[1].optionProbs["a"]! - 1 / (1 + exp(-0.5))) < 1e-12)
        #expect(abs(out[2].optionProbs.values.reduce(0, +) - 1) < 1e-12)

        // Escalation reads raw, not calibrated, probabilities.
        let p = 1 / (1 + exp(-1.0)), entropy = -(p * log(p) + (1 - p) * log(1 - p)) / log(2)
        let x = entropy + 0.5
        let expected = 1 / (1 + exp(-(2 * 0.5 * x * (1 + erf(x / 2.0.squareRoot())) - 1)))
        #expect(abs(out[1].escalateP - expected) < 1e-9)
    }

    @Test("Ties resolve to the first option, as in NumPy argmax")
    func ties() {
        #expect(CoreMLSinglePassEngine.answerIndex(rawProbs: [0.2, 0.4, 0.4], primitive: .choice) == 1)
        #expect(CoreMLSinglePassEngine.answerIndex(rawProbs: [0.5, 0.5], primitive: .score) == 0)
    }

    @Test("Bundles larger than the fixed batch run in several dispatches, in order")
    func chunking() async throws {
        let backend = ScriptedBackend((0..<7).map { $0.isMultiple(of: 2) ? [1, 0] : [0, 1] })
        let questions = (0..<7).map { SystemOneQuestion(key: "q\($0)", questionText: "a", options: Self.ab, primitive: .choice) }
        let out = try await engine(backend).decideBatch(request: request(questions))
        #expect(backend.batches == [5, 2])
        #expect(out.map(\.key) == questions.map(\.key))
        #expect(out.map(\.choice) == ["a", "b", "a", "b", "a", "b", "a"])
    }

    @Test("Invalid questions, uncalibrated packs and non-finite outputs throw")
    func errors() async throws {
        func error(_ q: SystemOneQuestion, logits: [Double] = [0, 0]) async -> CoreMLSystemOneError? {
            do {
                _ = try await engine(ScriptedBackend([logits])).decideBatch(request: request([q]))
                return nil
            } catch { return error as? CoreMLSystemOneError }
        }
        let many = (0..<13).map { SystemOneOption(id: "o\($0)", text: "a") }
        #expect(await error(.init(key: "k", questionText: "a", options: [], primitive: .choice)) == .emptyOptions(key: "k"))
        #expect(await error(.init(key: "k", questionText: "a", options: many, primitive: .choice)) == .tooManyOptions(key: "k", count: 13, limit: 12))
        #expect(await error(.init(key: "k", questionText: "a", options: [Self.ab[0], Self.ab[0]], primitive: .choice)) == .duplicateOptionIDs(key: "k", duplicateID: "a"))
        #expect(await error(.init(key: "k", questionText: "a", options: Self.ab, primitive: .noul)) == .incompatibleNoulOptions(key: "k"))
        #expect(await error(.init(key: "k", questionText: "a", options: Self.ab, primitive: .choice, premise: "x")) == .unsupportedPremiseOverride(key: "k"))
        #expect(await error(.init(key: "k", questionText: "a", options: Self.ab, primitive: .choice), logits: [.nan, 0]) == .nonFiniteOutput(key: "k"))
        // The old initializer cannot tell a Score from a Choice, so guessing would decode a Score wrongly.
        #expect(await error(.init(key: "k", questionText: "a", options: Self.ab)) == .undeclaredPrimitive(key: "k"))
        #expect(await error(.init(key: "k", questionText: "a", options: [], isNoul: true)) == nil)
        #expect(throws: CoreMLSystemOneError.self) {
            try engine(ScriptedBackend([]), calibration: .init(calibrated: false, tempsByPrim: ["noul": 1, "choice": 1, "score": 1]))
        }
    }

    @Test("An option without text is shown by its id")
    func emptyOptionText() throws {
        let builder = SinglePassPromptBuilder(tokenizer: Self.tokenizer, observation: request([]).observation, maxTokens: 320)
        func ids(_ text: String) throws -> [Int32] {
            try builder.build(.init(key: "a", questionText: "a", options: [.init(id: "a_b", text: text), Self.ab[0]], primitive: .choice)).inputIDs
        }
        #expect(try ids("") == ids("a b"))
        #expect(try ids("") != ids("a"))
    }

    @Test("An escalation head of the wrong width is rejected")
    func escalationHeadShape() {
        #expect(Self.head.accepts(featureCount: 5))
        #expect(!Self.head.accepts(featureCount: 4))
        #expect(!Self.head.accepts(featureCount: 6))
    }

    @Test("Cache pruning removes only old entries of the same pack")
    func cachePruning() throws {
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: dir) }
        for (name, age) in [("p-1-old.mlmodelc", 90_000.0), ("p-1-recent.mlmodelc", 60), ("p-2-old.mlmodelc", 90_000)] {
            let entry = dir.appendingPathComponent(name)
            try fm.createDirectory(at: entry, withIntermediateDirectories: true)
            try fm.setAttributes([.modificationDate: Date(timeIntervalSinceNow: -age)], ofItemAtPath: entry.path)
        }
        CoreMLSystemOneEngine.pruneCompiledModels(in: dir, prefix: "p-1", unusedSince: Date(timeIntervalSinceNow: -86_400))
        #expect(try fm.contentsOfDirectory(atPath: dir.path).sorted() == ["p-1-recent.mlmodelc", "p-2-old.mlmodelc"])
    }

    @Test("Questions compare by content, not by initializer")
    func questionEquality() {
        #expect(SystemOneQuestion(key: "k", questionText: "a", options: Self.ab)
            == SystemOneQuestion(key: "k", questionText: "a", options: Self.ab, primitive: .choice))
        #expect(SystemOneQuestion(key: "k", questionText: "a", options: Self.ab)
            != SystemOneQuestion(key: "k", questionText: "a", options: Self.ab, primitive: .score))
    }

    @Test("Replacing a pack with same-size, older files changes its cache key")
    func packageDigestIgnoresDates() throws {
        let fm = FileManager.default
        let package = fm.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).mlpackage")
        let weights = package.appendingPathComponent("Data/weights/weight.bin")
        try fm.createDirectory(at: weights.deletingLastPathComponent(), withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: package) }
        try Data("one".utf8).write(to: weights)
        let first = try CoreMLSystemOneEngine.packageDigest(of: package)
        try Data("two".utf8).write(to: weights)
        try fm.setAttributes([.modificationDate: Date(timeIntervalSince1970: 0)], ofItemAtPath: weights.path)
        #expect(try CoreMLSystemOneEngine.packageDigest(of: package) != first)
        try Data("one".utf8).write(to: weights)
        #expect(try CoreMLSystemOneEngine.packageDigest(of: package) == first)
    }

    /// Characters added after Unicode 8 are skipped: the mismatches suggest Hugging Face `tokenizers` uses category
    /// tables from about that version.
    /// Inputs: `ARKAVO_HF_SCALARS` (one `codepoint id id...` line per Unicode scalar) and `ARKAVO_VOCAB_TXT`.
    @Test("Tokenizer matches Hugging Face on every Unicode 8 scalar",
          .enabled(if: ProcessInfo.processInfo.environment["ARKAVO_HF_SCALARS"] != nil))
    func everyScalar() throws {
        let env = ProcessInfo.processInfo.environment
        let t = try WordPieceTokenizer(vocabURL: URL(fileURLWithPath: try #require(env["ARKAVO_VOCAB_TXT"])))
        var bad: [String] = []
        for line in try String(contentsOfFile: env["ARKAVO_HF_SCALARS"]!, encoding: .utf8).split(separator: "\n") {
            let f = line.split(separator: " ").map { Int32($0)! }
            let scalar = Unicode.Scalar(UInt32(f[0]))!
            guard let age = scalar.properties.age, age.major <= 8 else { continue }
            if t.encode("a\(String(scalar))b") != Array(f.dropFirst()) {
                bad.append(String(format: "U+%04X %@", scalar.value, "\(scalar.properties.generalCategory)"))
            }
        }
        // Rare-script characters whose category changed after Unicode 8.
        #expect(bad.map { String($0.prefix(while: { $0 != " " })) }
            == ["U+166D", "U+1734", "U+1885", "U+1886", "U+A9BD", "U+111C9", "U+1171E"])
    }

    /// Held-out parity and Mac latency: `ARKAVO_N1_PACK`, `ARKAVO_N1_CASES`, `ARKAVO_N1_OUT`.
    @Test("Held-out run against a local pack", .enabled(if: ProcessInfo.processInfo.environment["ARKAVO_N1_PACK"] != nil))
    func heldOutRun() async throws {
        let env = ProcessInfo.processInfo.environment
        let pack = URL(fileURLWithPath: env["ARKAVO_N1_PACK"]!)
        let (golden, observations) = try GoldenFile.load(URL(fileURLWithPath: try #require(env["ARKAVO_N1_CASES"])))
        let engine = try CoreMLSinglePassEngine(packDirectory: pack)
        let tokenizer = try WordPieceTokenizer(vocabURL: pack.appendingPathComponent("vocab.txt"))
        var rows: [[String: Any]] = []
        var ms: [Double] = []
        for (r, observation) in zip(golden.requests, observations) {
            let builder = SinglePassPromptBuilder(tokenizer: tokenizer, observation: observation, maxTokens: r.max_tokens)
            let t0 = ProcessInfo.processInfo.systemUptime
            let out = try await engine.decideBatch(request: .init(observation: observation, questions: r.questions.map(\.question)))
            ms.append((ProcessInfo.processInfo.systemUptime - t0) * 1000)
            for (q, d) in zip(r.questions, out) {
                rows.append([
                    "request_id": r.request_id, "key": q.key, "choice": d.choice, "probs": d.optionProbs,
                    "escalate_p": d.escalateP, "prompt_exact": q.matches(try builder.build(q.question)),
                ])
            }
        }
        ms = ms.dropFirst(5).sorted()
        let latency = ["n": Double(ms.count), "p50_ms": ms[ms.count / 2], "p95_ms": ms[Int(Double(ms.count) * 0.95)]]
        print("whole-decision latency:", latency)
        try JSONSerialization.data(withJSONObject: ["rows": rows, "latency": latency])
            .write(to: URL(fileURLWithPath: try #require(env["ARKAVO_N1_OUT"])))
    }
}
