import CoreML
import Foundation

/// Runs one fixed-size batch of encoded single-pass prompts. Abstracted so tests need no model weights.
internal protocol SinglePassScoringBackend: Sendable {
    /// Returns, for each prompt, one raw logit per option and the pooled `[CLS]` vector.
    func score(_ prompts: [SinglePassPrompt]) throws -> [(logits: [Double], pooled: [Double])]
}

/// Core ML backend for packs written by `system-one/export_coreml_single_pass.py --fixed-batch N`.
///
/// Input buffers are reused between calls, so one instance must not be used concurrently.
/// ``CoreMLSinglePassEngine`` owns its instance privately and calls it only on the actor.
internal final class CoreMLSinglePassBackend: SinglePassScoringBackend, @unchecked Sendable {
    private let model: MLModel
    private let batch: Int
    private let seqLen: Int
    private let padID: Int32
    private let ids: MLMultiArray
    private let types: MLMultiArray
    private let mask: MLMultiArray
    private let pool: MLMultiArray
    private let inputs: MLDictionaryFeatureProvider

    init(model: MLModel, batch: Int, seqLen: Int, padID: Int32) throws {
        self.model = model
        self.batch = batch
        self.seqLen = seqLen
        self.padID = padID
        let shape = [batch, seqLen] as [NSNumber]
        ids = try MLMultiArray(shape: shape, dataType: .int32)
        types = try MLMultiArray(shape: shape, dataType: .int32)
        mask = try MLMultiArray(shape: shape, dataType: .float32)
        pool = try MLMultiArray(
            shape: [batch, SinglePassPromptBuilder.maxOptions, seqLen] as [NSNumber], dataType: .float32)
        inputs = try MLDictionaryFeatureProvider(dictionary: [
            "input_ids": ids, "token_type_ids": types, "attention_mask": mask, "opt_pool": pool,
        ])
    }

    func score(_ prompts: [SinglePassPrompt]) throws -> [(logits: [Double], pooled: [Double])] {
        precondition(prompts.count <= batch)
        let maxOptions = SinglePassPromptBuilder.maxOptions
        let (batch, seqLen) = (batch, seqLen)
        // Every buffer is fully rewritten, so nothing carries over from the previous decision.
        try Self.rewrite(ids, padding: padID) { buf in
            for (row, p) in prompts.enumerated() { _ = buf[(row * seqLen)...].update(fromContentsOf: p.inputIDs) }
        }
        try Self.rewrite(types, padding: Int32(0)) { buf in
            for (row, p) in prompts.enumerated() { _ = buf[(row * seqLen)...].update(fromContentsOf: p.tokenTypeIDs) }
        }
        try Self.rewrite(mask, padding: Float(0)) { buf in
            for (row, p) in prompts.enumerated() {
                let start = row * seqLen
                buf[start..<(start + p.inputIDs.count)].update(repeating: 1)
            }
        }
        try Self.rewrite(pool, padding: Float(0)) { buf in
            for (row, p) in prompts.enumerated() {
                for (k, span) in p.optionSpans.enumerated() {
                    let start = (row * maxOptions + k) * seqLen
                    buf[(start + span.lowerBound)..<(start + span.upperBound)].update(repeating: 1 / Float(span.count))
                }
            }
        }
        let out = try model.prediction(from: inputs)
        guard let logitArray = out.featureValue(for: "logits")?.multiArrayValue,
              let pooledArray = out.featureValue(for: "pooled")?.multiArrayValue else {
            throw CoreMLSystemOneError.missingModelOutputs
        }
        let logits = try CoreMLPairScoringBackend.readDoubles(from: logitArray, count: batch * maxOptions)
        let dim = pooledArray.shape.last?.intValue ?? 0
        let pooled = try CoreMLPairScoringBackend.readDoubles(from: pooledArray, count: batch * dim)
        return prompts.enumerated().map { row, p in
            let base = row * maxOptions
            return (Array(logits[base..<(base + p.optionSpans.count)]), Array(pooled[(row * dim)..<((row + 1) * dim)]))
        }
    }

    /// Fills a whole buffer with `padding`, then lets `body` write into it. Core ML may hand back a buffer with a
    /// different layout, so this throws unless rows are contiguous.
    private static func rewrite<T: MLShapedArrayScalar>(
        _ array: MLMultiArray, padding: T, _ body: (UnsafeMutableBufferPointer<T>) -> Void
    ) throws {
        var contiguous = [Int](repeating: 1, count: array.shape.count)
        for i in contiguous.indices.dropLast().reversed() { contiguous[i] = contiguous[i + 1] * array.shape[i + 1].intValue }
        try array.withUnsafeMutableBufferPointer(ofType: T.self) { buf, strides in
            guard strides == contiguous else {
                throw CoreMLSystemOneError.unsupportedPack(reason: "input buffer strides \(strides), expected \(contiguous)")
            }
            buf.update(repeating: padding)
            body(buf)
        }
    }
}

/// Single-pass System One engine (`SinglePassSystemOne`, the `N1` architecture).
///
/// Encodes each question with all of its options into one sequence, so a whole decision of up to
/// ``fixedBatch`` questions is a single Neural Engine dispatch. Larger bundles run in several.
///
/// Answers follow the pack's `decode_rule`: Noul and Choice take the top logit, Score takes the median
/// of the raw-logit distribution, and reported probabilities are temperature-calibrated per primitive.
public actor CoreMLSinglePassEngine {
    /// `manifest.json` architecture tag this engine accepts.
    public static let architecture = "single-pass-bert"

    private struct Manifest: Decodable {
        let architecture: String
        let package: String
        let seqLen: Int
        let fixedBatch: Int
        let maxOptions: Int
        let addCues: Bool
        let optionFocus: Bool

        enum CodingKeys: String, CodingKey {
            case architecture, package
            case seqLen = "seq_len"
            case fixedBatch = "fixed_batch"
            case maxOptions = "max_options"
            case addCues = "add_cues"
            case optionFocus = "option_focus"
        }
    }

    internal struct Calibration: Decodable, Sendable {
        let calibrated: Bool
        let tempsByPrim: [String: Double]

        enum CodingKeys: String, CodingKey {
            case calibrated
            case tempsByPrim = "temps_by_prim"
        }
    }

    public nonisolated let seqLen: Int
    public nonisolated let fixedBatch: Int
    public nonisolated let addCues: Bool
    public nonisolated let optionFocus: Bool
    public nonisolated let modelID: String
    public nonisolated let backendName: String

    private let backend: any SinglePassScoringBackend
    private let tokenizer: WordPieceTokenizer
    private let escHead: EscalationHeadWeights
    private let temps: [SystemOnePrimitive: Double]

    public init(packDirectory: URL, computeUnits: MLComputeUnits = .cpuAndNeuralEngine) throws {
        let manifest = try JSONDecoder().decode(
            Manifest.self, from: Data(contentsOf: packDirectory.appendingPathComponent("manifest.json")))
        guard manifest.architecture == Self.architecture else {
            throw CoreMLSystemOneError.unsupportedPack(reason: "architecture '\(manifest.architecture)'")
        }
        guard manifest.fixedBatch >= 1, manifest.maxOptions == SinglePassPromptBuilder.maxOptions else {
            throw CoreMLSystemOneError.unsupportedPack(
                reason: "fixed_batch \(manifest.fixedBatch), max_options \(manifest.maxOptions)")
        }
        let headData = try Data(contentsOf: packDirectory.appendingPathComponent("esc_head.json"))
        let tokenizer = try WordPieceTokenizer(vocabURL: packDirectory.appendingPathComponent("vocab.txt"))
        let packageURL = CoreMLSystemOneEngine.resolvePackageURL(
            in: packDirectory, manifestPackageName: URL(fileURLWithPath: manifest.package).lastPathComponent)
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        let model = try MLModel(
            contentsOf: CoreMLSystemOneEngine.compiledModelURL(for: packageURL), configuration: configuration)

        try self.init(
            backend: CoreMLSinglePassBackend(
                model: model, batch: manifest.fixedBatch, seqLen: manifest.seqLen, padID: tokenizer.padID),
            tokenizer: tokenizer,
            escHead: JSONDecoder().decode(EscalationHeadWeights.self, from: headData),
            calibration: JSONDecoder().decode(Calibration.self, from: headData),
            seqLen: manifest.seqLen,
            fixedBatch: manifest.fixedBatch,
            addCues: manifest.addCues,
            optionFocus: manifest.optionFocus,
            modelID: packageURL.deletingPathExtension().lastPathComponent,
            backendName: CoreMLSystemOneEngine.backendLabel(for: computeUnits)
        )
    }

    internal init(
        backend: any SinglePassScoringBackend,
        tokenizer: WordPieceTokenizer,
        escHead: EscalationHeadWeights,
        calibration: Calibration,
        seqLen: Int,
        fixedBatch: Int,
        addCues: Bool = true,
        optionFocus: Bool = true,
        modelID: String = "mock-n1",
        backendName: String = "mock"
    ) throws {
        var temps: [SystemOnePrimitive: Double] = [:]
        for primitive in [SystemOnePrimitive.noul, .choice, .score] {
            guard calibration.calibrated, let t = calibration.tempsByPrim[primitive.rawValue], t.isFinite, t > 0 else {
                throw CoreMLSystemOneError.unsupportedPack(reason: "no calibrated temperature for \(primitive.rawValue)")
            }
            temps[primitive] = t
        }
        self.backend = backend
        self.tokenizer = tokenizer
        self.escHead = escHead
        self.temps = temps
        self.seqLen = seqLen
        self.fixedBatch = fixedBatch
        self.addCues = addCues
        self.optionFocus = optionFocus
        self.modelID = modelID
        self.backendName = backendName
    }

    /// Answers every question of one situation.
    ///
    /// ``SystemOneDecision/latencyMs`` is the whole call (prompt building, tokenization, inference and
    /// decoding) divided by the number of questions.
    public func decideBatch(request: SystemOneRequest) throws -> [SystemOneDecision] {
        guard !request.questions.isEmpty else { return [] }
        let started = ProcessInfo.processInfo.systemUptime
        for q in request.questions where q.premise != nil {
            throw CoreMLSystemOneError.unsupportedPremiseOverride(key: q.key)
        }
        for q in request.questions where !q.declaresPrimitive {
            throw CoreMLSystemOneError.undeclaredPrimitive(key: q.key)
        }
        let builder = SinglePassPromptBuilder(
            tokenizer: tokenizer,
            observation: request.observation,
            maxTokens: seqLen,
            addCues: addCues,
            optionFocus: optionFocus
        )
        let prompts = try request.questions.map(builder.build)
        var outputs: [(logits: [Double], pooled: [Double])] = []
        outputs.reserveCapacity(prompts.count)
        for start in stride(from: 0, to: prompts.count, by: fixedBatch) {
            outputs += try backend.score(Array(prompts[start..<min(start + fixedBatch, prompts.count)]))
        }

        let decoded = try zip(request.questions, outputs).map { question, output in
            guard output.logits.allSatisfy(\.isFinite), output.pooled.allSatisfy(\.isFinite) else {
                throw CoreMLSystemOneError.nonFiniteOutput(key: question.key)
            }
            guard escHead.accepts(featureCount: 3 + output.pooled.count) else {
                throw CoreMLSystemOneError.unsupportedPack(reason: "esc_head.json does not fit \(output.pooled.count) pooled values")
            }
            let ids = try SinglePassPromptBuilder.effectiveOptions(of: question).map(\.id)
            let raw = Self.softmax(output.logits, temperature: 1)
            let calibrated = Self.softmax(output.logits, temperature: temps[question.primitive]!)
            return (
                key: question.key,
                choice: ids[Self.answerIndex(rawProbs: raw, primitive: question.primitive)],
                probs: Dictionary(uniqueKeysWithValues: zip(ids, calibrated)),
                escalateP: CoreMLSystemOneEngine.computeEscalateP(probs: raw, hCtx: output.pooled, head: escHead)
            )
        }
        let perQuestionMs = (ProcessInfo.processInfo.systemUptime - started) * 1000 / Double(request.questions.count)
        return decoded.map {
            SystemOneDecision(
                key: $0.key, choice: $0.choice, optionProbs: $0.probs, escalateP: $0.escalateP,
                latencyMs: perQuestionMs, backend: backendName)
        }
    }

    /// Index of the top option, or of the distribution median for an ordinal Score.
    internal static func answerIndex(rawProbs: [Double], primitive: SystemOnePrimitive) -> Int {
        if primitive == .score {
            var cumulative = 0.0
            for (k, p) in rawProbs.enumerated() {
                cumulative += p
                if cumulative >= 0.5 - 1e-9 { return k }
            }
            return rawProbs.count - 1
        }
        return rawProbs.indices.max { rawProbs[$0] < rawProbs[$1] || (rawProbs[$0] == rawProbs[$1] && $0 > $1) }!
    }

    internal static func softmax(_ logits: [Double], temperature: Double) -> [Double] {
        let top = logits.max() ?? 0
        let exps = logits.map { exp(($0 - top) / temperature) }
        let total = exps.reduce(0, +)
        return exps.map { $0 / total }
    }
}
