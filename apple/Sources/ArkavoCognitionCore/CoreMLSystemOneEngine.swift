import CoreML
import CryptoKit
import Foundation

/// Typed errors thrown by ``CoreMLSystemOneEngine`` (never trapping the host app on invalid runtime inputs).
public enum CoreMLSystemOneError: Error, Equatable, Sendable, LocalizedError {
    case emptyOptions(key: String)
    case duplicateOptionIDs(key: String, duplicateID: String)
    case incompatibleNoulOptions(key: String)
    case missingModelOutputs
    case invalidOutputShape(expected: Int, actual: Int)
    case tooManyOptions(key: String, count: Int, limit: Int)
    case unsupportedPack(reason: String)
    case unsupportedPremiseOverride(key: String)
    case nonFiniteOutput(key: String)
    case undeclaredPrimitive(key: String)

    public var errorDescription: String? {
        switch self {
        case .emptyOptions(let key):
            return "Question '\(key)' requires at least one option"
        case .duplicateOptionIDs(let key, let dup):
            return "Question '\(key)' contains duplicate option id '\(dup)'"
        case .incompatibleNoulOptions(let key):
            return "Single-pair Noul question '\(key)' only supports yes/no options"
        case .missingModelOutputs:
            return "Core ML System One output missing scaled_margin or pooled"
        case .invalidOutputShape(let expected, let actual):
            return "Core ML System One output has \(actual) elements, expected at least \(expected)"
        case .tooManyOptions(let key, let count, let limit):
            return "Question '\(key)' has \(count) options; this pack supports at most \(limit)"
        case .unsupportedPack(let reason):
            return "Unsupported System One pack: \(reason)"
        case .unsupportedPremiseOverride(let key):
            return "Question '\(key)' sets a premise override, which single-pass packs do not support"
        case .undeclaredPrimitive(let key):
            return "Question '\(key)' must say whether it is a Choice or a Score: use init(key:questionText:options:primitive:)"
        case .nonFiniteOutput(let key):
            return "Core ML System One returned NaN or infinite values for question '\(key)'"
        }
    }
}

/// Single candidate option for a System One decision question.
public struct SystemOneOption: Sendable, Equatable {
    public let id: String
    public let text: String

    public init(id: String, text: String) {
        self.id = id
        self.text = text
    }
}

/// Decision primitive. It fixes how option logits become an answer.
public enum SystemOnePrimitive: String, Sendable, Equatable, Codable {
    /// Binary yes/no.
    case noul
    /// One of several unordered options.
    case choice
    /// One of several ordered levels. Options must be listed lowest to highest.
    case score
}

/// Question specification for batched whole-situation inference via ``CoreMLSystemOneEngine/decideBatch(premise:questions:)``.
public struct SystemOneQuestion: Sendable, Equatable {
    public let key: String
    public let questionText: String
    public let options: [SystemOneOption]
    public let primitive: SystemOnePrimitive
    public var isNoul: Bool { primitive == .noul }
    /// False when the question came from the `isNoul:` initializer, which cannot tell a Score from a Choice.
    internal let declaresPrimitive: Bool
    /// Optional caller-supplied per-question premise override (e.g., `Focus:` / `Checks:` text built by
    /// ``SystemOnePremiseBuilder/buildPremise(observation:questionKey:questionText:addCues:slotOrder:)``).
    /// When `nil`, ``CoreMLSystemOneEngine/decideBatch(premise:questions:)`` uses the shared `premise` argument.
    public let premise: String?

    /// For ``CoreMLSystemOneEngine`` only, which treats Choice and Score alike. ``CoreMLSinglePassEngine`` decodes
    /// them differently and rejects a multi-option question built this way.
    public init(
        key: String,
        questionText: String,
        options: [SystemOneOption],
        isNoul: Bool = false,
        premise: String? = nil
    ) {
        self.key = key
        self.questionText = questionText
        self.options = options
        self.primitive = isNoul ? .noul : .choice
        self.declaresPrimitive = isNoul
        self.premise = premise
    }

    public init(
        key: String,
        questionText: String,
        options: [SystemOneOption],
        primitive: SystemOnePrimitive,
        premise: String? = nil
    ) {
        self.key = key
        self.questionText = questionText
        self.options = options
        self.primitive = primitive
        self.declaresPrimitive = true
        self.premise = premise
    }

    /// Compares what the question asks, not which initializer made it.
    public static func == (a: Self, b: Self) -> Bool {
        a.key == b.key && a.questionText == b.questionText && a.options == b.options
            && a.primitive == b.primitive && a.premise == b.premise
    }
}

/// Planned ANE dispatch slice for ``CoreMLSystemOneEngine/tilePlan(pairCount:tileSize:padPartialTiles:padBatch3To4:)``.
public struct ANETileSlice: Sendable, Equatable {
    public let start: Int
    public let realCount: Int
    public let batchCount: Int

    public init(start: Int, realCount: Int, batchCount: Int) {
        self.start = start
        self.realCount = realCount
        self.batchCount = batchCount
    }
}

/// Decision output from ``CoreMLSystemOneEngine`` running on the Apple Neural Engine.
///
/// Note: when returned by ``CoreMLSystemOneEngine/decideBatch(premise:questions:)``, `latencyMs`
/// is the total bundle wall time amortized across `questions.count` (`totalMs / questions.count`).
public struct SystemOneDecision: Sendable, Equatable {
    public let key: String
    public let choice: String
    public let optionProbs: [String: Double]
    public let escalateP: Double
    public let latencyMs: Double
    public let backend: String
}

/// Weights for the lightweight 2-layer GELU escalation head (`esc_head.json`).
internal struct EscalationHeadWeights: Codable, Sendable {
    let logTemp: Double
    let temp: Double
    let escFc1Weight: [[Double]]
    let escFc1Bias: [Double]
    let escFc2Weight: [[Double]]
    let escFc2Bias: [Double]

    enum CodingKeys: String, CodingKey {
        case logTemp = "log_temp"
        case temp
        case escFc1Weight = "esc_fc1_weight"
        case escFc1Bias = "esc_fc1_bias"
        case escFc2Weight = "esc_fc2_weight"
        case escFc2Bias = "esc_fc2_bias"
    }

    /// Whether the layer shapes agree with each other and with an input of `featureCount` values.
    func accepts(featureCount: Int) -> Bool {
        !escFc1Weight.isEmpty && escFc1Weight.allSatisfy { $0.count == featureCount }
            && escFc1Bias.count == escFc1Weight.count
            && escFc2Weight.count == 1 && escFc2Weight[0].count == escFc1Weight.count && escFc2Bias.count == 1
    }
}

/// Internal abstraction allowing pack-free unit tests to verify tiling, padding, slicing, and escalation math
/// without external `.mlpackage` weights.
internal protocol SystemOnePairScoringBackend: Sendable {
    func scoreTile(
        inputIDs: [Int32],
        tokenTypeIDs: [Int32],
        attentionMask: [Float],
        batchCount: Int,
        seqLen: Int
    ) throws -> (margins: [Double], pooled: [[Double]])
}

/// Core ML implementation of ``SystemOnePairScoringBackend`` with fast typed buffer extraction.
internal final class CoreMLPairScoringBackend: SystemOnePairScoringBackend, @unchecked Sendable {
    private let model: MLModel

    init(model: MLModel) {
        self.model = model
    }

    func scoreTile(
        inputIDs: [Int32],
        tokenTypeIDs: [Int32],
        attentionMask: [Float],
        batchCount: Int,
        seqLen: Int
    ) throws -> (margins: [Double], pooled: [[Double]]) {
        let idsArray = try MLMultiArray(shape: [NSNumber(value: batchCount), NSNumber(value: seqLen)], dataType: .int32)
        let ttArray = try MLMultiArray(shape: [NSNumber(value: batchCount), NSNumber(value: seqLen)], dataType: .int32)
        let maskArray = try MLMultiArray(shape: [NSNumber(value: batchCount), NSNumber(value: seqLen)], dataType: .float32)

        let idsPtr = idsArray.dataPointer.assumingMemoryBound(to: Int32.self)
        let ttPtr = ttArray.dataPointer.assumingMemoryBound(to: Int32.self)
        let maskPtr = maskArray.dataPointer.assumingMemoryBound(to: Float.self)
        let total = batchCount * seqLen
        for i in 0..<total {
            idsPtr[i] = inputIDs[i]
            ttPtr[i] = tokenTypeIDs[i]
            maskPtr[i] = attentionMask[i]
        }

        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "input_ids": MLFeatureValue(multiArray: idsArray),
            "token_type_ids": MLFeatureValue(multiArray: ttArray),
            "attention_mask": MLFeatureValue(multiArray: maskArray),
        ])
        let out = try model.prediction(from: provider)

        guard let marginArr = out.featureValue(for: "scaled_margin")?.multiArrayValue,
              let pooledArr = out.featureValue(for: "pooled")?.multiArrayValue else {
            throw CoreMLSystemOneError.missingModelOutputs
        }

        let margins = try Self.readDoubles(from: marginArr, count: batchCount)
        let hiddenDim = pooledArr.shape.last?.intValue ?? 256
        let flatPooled = try Self.readDoubles(from: pooledArr, count: batchCount * hiddenDim)
        var pooled: [[Double]] = []
        pooled.reserveCapacity(batchCount)
        for row in 0..<batchCount {
            let off = row * hiddenDim
            pooled.append(Array(flatPooled[off..<(off + hiddenDim)]))
        }
        return (margins, pooled)
    }

    /// Reads contiguous 1D/2D `MLMultiArray` values via bounds-checked typed buffer pointers when strides
    /// are packed, avoiding per-element `NSNumber` boxing allocations.
    internal static func readDoubles(from arr: MLMultiArray, count: Int) throws -> [Double] {
        guard arr.count >= count else {
            throw CoreMLSystemOneError.invalidOutputShape(expected: count, actual: arr.count)
        }
        let isContiguous: Bool = {
            if arr.strides.count == 1 {
                return arr.strides[0].intValue == 1
            }
            if arr.strides.count == 2 {
                let cols = arr.shape[1].intValue
                return arr.strides[1].intValue == 1 && arr.strides[0].intValue == cols
            }
            return false
        }()
        if isContiguous {
            switch arr.dataType {
            case .float32:
                return arr.withUnsafeBufferPointer(ofType: Float.self) { buf in
                    (0..<count).map { Double(buf[$0]) }
                }
            #if arch(arm64)
            case .float16:
                return arr.withUnsafeBufferPointer(ofType: Float16.self) { buf in
                    (0..<count).map { Double(buf[$0]) }
                }
            #endif
            case .double:
                return arr.withUnsafeBufferPointer(ofType: Double.self) { buf in
                    Array(buf.prefix(count))
                }
            default:
                break
            }
        }
        var out = [Double](repeating: 0, count: count)
        for i in 0..<count {
            out[i] = arr[i].doubleValue
        }
        return out
    }
}

/// Pure-Swift Core ML System One inference engine (`h256_base_int8.mlpackage` / `l6_h384_int8.mlpackage`).
///
/// Runs pairwise NLI `.mlpackage` packs (e.g. XtremeDistil-L6-H256 / L6-H384) directly on Apple Neural Engine
/// (`MLComputeUnits.cpuAndNeuralEngine`) with zero GPU contention and zero Python dependency.
/// Under `.cpuAndNeuralEngine`, tiles option pairs into ANE-optimal chunks (`aneTileSize = 4` by
/// default, auto-padding `batch=3 -> 4`) to avoid the ~2x ANE latency cliff at `batch >= 5`
/// observed on A18 Pro and M1, cutting 4-question bundle latency ~1.68-1.70x at default settings
/// (up to ~1.80x with `padPartialTiles` on M1) and supporting arbitrary option counts and
/// whole-situation multi-question batching via ``decideBatch(premise:questions:)``.
public actor CoreMLSystemOneEngine {
    public let seqLen: Int
    public let noulPaired: Bool
    public let addCues: Bool
    public let maxBatch: Int
    public let aneTileSize: Int
    public let padPartialTiles: Bool
    public let padBatch3To4: Bool
    public let modelID: String
    public let backendName: String

    private let backend: any SystemOnePairScoringBackend
    private let tokenizer: WordPieceTokenizer
    private let escHead: EscalationHeadWeights

    public init(
        packDirectory: URL,
        computeUnits: MLComputeUnits = .cpuAndNeuralEngine,
        seqLen: Int? = nil,
        aneTileSize: Int? = nil,
        padPartialTiles: Bool = false,
        padBatch3To4: Bool? = nil
    ) throws {
        let manifestURL = packDirectory.appendingPathComponent("manifest.json")
        var resolvedSeqLen = seqLen ?? 384
        var resolvedNoulPaired = false
        var resolvedAddCues = true
        var resolvedMaxBatch = 12
        var manifestPackageName: String?
        if let mData = try? Data(contentsOf: manifestURL),
           let mObj = try? JSONSerialization.jsonObject(with: mData) as? [String: Any] {
            if seqLen == nil, let manifestSeq = mObj["seq_len"] as? Int {
                resolvedSeqLen = manifestSeq
            }
            if let paired = mObj["noul_paired"] as? Bool {
                resolvedNoulPaired = paired
            }
            if let cues = mObj["add_cues"] as? Bool {
                resolvedAddCues = cues
            }
            if let mb = mObj["max_batch"] as? Int, mb >= 1 {
                resolvedMaxBatch = mb
            }
            if mObj["architecture"] as? String == CoreMLSinglePassEngine.architecture {
                throw CoreMLSystemOneError.unsupportedPack(reason: "single-pass pack; load it with CoreMLSinglePassEngine")
            }
            if let pkg = mObj["package"] as? String, !pkg.isEmpty {
                manifestPackageName = URL(fileURLWithPath: pkg).lastPathComponent
            }
        }
        self.seqLen = resolvedSeqLen
        self.noulPaired = resolvedNoulPaired
        self.addCues = resolvedAddCues
        self.maxBatch = resolvedMaxBatch
        let isANE = (computeUnits == .cpuAndNeuralEngine)
        let defaultTile = isANE ? 4 : resolvedMaxBatch
        let resolvedTile = max(1, min(aneTileSize ?? defaultTile, resolvedMaxBatch))
        self.aneTileSize = resolvedTile
        self.padPartialTiles = padPartialTiles
        self.padBatch3To4 = padBatch3To4 ?? Self.defaultPadBatch3To4(computeUnits: computeUnits, tileSize: resolvedTile)

        let vocabURL = packDirectory.appendingPathComponent("vocab.txt")
        let escURL = packDirectory.appendingPathComponent("esc_head.json")
        self.tokenizer = try WordPieceTokenizer(vocabURL: vocabURL)
        let escData = try Data(contentsOf: escURL)
        self.escHead = try JSONDecoder().decode(EscalationHeadWeights.self, from: escData)

        let pkgURL = Self.resolvePackageURL(in: packDirectory, manifestPackageName: manifestPackageName)
        self.modelID = pkgURL.deletingPathExtension().lastPathComponent
        self.backendName = Self.backendLabel(for: computeUnits)

        let compiledURL = try Self.compiledModelURL(for: pkgURL)
        let cfg = MLModelConfiguration()
        cfg.computeUnits = computeUnits
        let model = try MLModel(contentsOf: compiledURL, configuration: cfg)
        self.backend = CoreMLPairScoringBackend(model: model)
    }

    internal init(
        backend: any SystemOnePairScoringBackend,
        tokenizer: WordPieceTokenizer,
        escHead: EscalationHeadWeights,
        seqLen: Int = 64,
        noulPaired: Bool = true,
        addCues: Bool = true,
        maxBatch: Int = 12,
        aneTileSize: Int = 4,
        padPartialTiles: Bool = false,
        padBatch3To4: Bool = true,
        modelID: String = "mock-s1",
        backendName: String = "coreml-ane"
    ) {
        self.backend = backend
        self.tokenizer = tokenizer
        self.escHead = escHead
        self.seqLen = seqLen
        self.noulPaired = noulPaired
        self.addCues = addCues
        self.maxBatch = maxBatch
        self.aneTileSize = max(1, min(aneTileSize, maxBatch))
        self.padPartialTiles = padPartialTiles
        self.padBatch3To4 = padBatch3To4
        self.modelID = modelID
        self.backendName = backendName
    }

    /// Default `batch=3 -> 4` auto-padding policy: enabled strictly under `.cpuAndNeuralEngine` with
    /// `tileSize == 4`, leaving explicit untiled configs (e.g. `aneTileSize: 12`) as true unpadded baselines.
    public static func defaultPadBatch3To4(computeUnits: MLComputeUnits, tileSize: Int) -> Bool {
        computeUnits == .cpuAndNeuralEngine && tileSize == 4
    }

    /// Computes deterministic ANE dispatch tiles for `pairCount` option pairs.
    ///
    /// - Chunking by `tileSize` (default 4 on `.cpuAndNeuralEngine`) avoids the ~2x ANE cliff at
    ///   `batch >= 5` on A18 Pro and M1, and safely handles `pairCount > maxBatch`.
    /// - When `padBatch3To4` is `nil` (default), `3 -> 4` auto-padding applies iff `tileSize == 4`
    ///   (matching ``defaultPadBatch3To4(computeUnits:tileSize:)`` for ANE batch-4 tiling). When
    ///   explicitly `true`, `realCount == 3` is padded to `batchCount = 4` whenever `tileSize >= 4`,
    ///   because `batch=4` is strictly faster than `batch=3` on both A18 Pro (`6.54` vs `8.16 ms`)
    ///   and M1 (`8.61` vs `12.50 ms`), while `batch=1` and `batch=2` stay unpadded unless
    ///   `padPartialTiles` is explicitly requested.
    public static func tilePlan(
        pairCount: Int,
        tileSize: Int,
        padPartialTiles: Bool = false,
        padBatch3To4: Bool? = nil
    ) -> [ANETileSlice] {
        guard pairCount > 0 else { return [] }
        let clampedTile = max(1, tileSize)
        let effPad3To4 = padBatch3To4 ?? (clampedTile == 4)
        var slices: [ANETileSlice] = []
        var start = 0
        while start < pairCount {
            let realCount = min(clampedTile, pairCount - start)
            let batchCount: Int
            if padPartialTiles && realCount < clampedTile {
                batchCount = clampedTile
            } else if effPad3To4 && realCount == 3 && clampedTile >= 4 {
                batchCount = 4
            } else {
                batchCount = realCount
            }
            slices.append(ANETileSlice(start: start, realCount: realCount, batchCount: batchCount))
            start += realCount
        }
        return slices
    }

    /// Compute-unit-aware overload of ``tilePlan(pairCount:tileSize:padPartialTiles:padBatch3To4:)``
    /// that derives `padBatch3To4` via ``defaultPadBatch3To4(computeUnits:tileSize:)``.
    public static func tilePlan(
        pairCount: Int,
        tileSize: Int,
        computeUnits: MLComputeUnits,
        padPartialTiles: Bool = false
    ) -> [ANETileSlice] {
        let clampedTile = max(1, tileSize)
        return tilePlan(
            pairCount: pairCount,
            tileSize: clampedTile,
            padPartialTiles: padPartialTiles,
            padBatch3To4: defaultPadBatch3To4(computeUnits: computeUnits, tileSize: clampedTile)
        )
    }

    /// Executes one or more tiled forward passes over pre-encoded token pairs.
    private func scoreEncodedPairs(
        _ pairs: [(inputIDs: [Int32], tokenTypeIDs: [Int32], attentionMask: [Float])]
    ) throws -> (margins: [Double], pooled: [[Double]]) {
        guard !pairs.isEmpty else { return ([], []) }
        let slices = Self.tilePlan(
            pairCount: pairs.count,
            tileSize: aneTileSize,
            padPartialTiles: padPartialTiles,
            padBatch3To4: padBatch3To4
        )
        var allMargins: [Double] = []
        allMargins.reserveCapacity(pairs.count)
        var allPooled: [[Double]] = []
        allPooled.reserveCapacity(pairs.count)

        for slice in slices {
            let total = slice.batchCount * seqLen
            var flatIDs = [Int32](repeating: 0, count: total)
            var flatTT = [Int32](repeating: 0, count: total)
            var flatMask = [Float](repeating: 0, count: total)

            for row in 0..<slice.batchCount {
                let src = pairs[slice.start + min(row, slice.realCount - 1)]
                let base = row * seqLen
                for i in 0..<seqLen {
                    flatIDs[base + i] = src.inputIDs[i]
                    flatTT[base + i] = src.tokenTypeIDs[i]
                    flatMask[base + i] = src.attentionMask[i]
                }
            }

            let (margins, pooled) = try backend.scoreTile(
                inputIDs: flatIDs,
                tokenTypeIDs: flatTT,
                attentionMask: flatMask,
                batchCount: slice.batchCount,
                seqLen: seqLen
            )
            allMargins.append(contentsOf: margins.prefix(slice.realCount))
            allPooled.append(contentsOf: pooled.prefix(slice.realCount))
        }
        return (allMargins, allPooled)
    }

    /// Scores a multi-option decision question using ANE-tiled Core ML forward passes.
    public func decide(
        key: String,
        questionText: String,
        premise: String,
        options: [(id: String, text: String)]
    ) throws -> SystemOneDecision {
        guard !options.isEmpty else {
            throw CoreMLSystemOneError.emptyOptions(key: key)
        }
        let q = SystemOneQuestion(
            key: key,
            questionText: questionText,
            options: options.map { SystemOneOption(id: $0.id, text: $0.text) },
            isNoul: false
        )
        return try decideBatch(premise: premise, questions: [q])[0]
    }

    /// Scores an entire bundle of questions for one situation by packing all option pairs densely
    /// into ``aneTileSize`` ANE tiles (cutting 4-question bundle latency ~1.68-1.70x at default
    /// settings on A18 Pro / M1, up to ~1.80x with `padPartialTiles` on M1).
    ///
    /// Premise tokenization is cached across options sharing the same premise string; individual
    /// questions may pass a per-question premise override via ``SystemOneQuestion/premise`` (or use
    /// ``decideBatch(request:addCues:slotOrder:)`` to build exact `Checks:` / `Focus:` premises
    /// automatically via ``SystemOnePremiseBuilder``). Returned ``SystemOneDecision/latencyMs``
    /// values reflect total batch wall time amortized across `questions.count`.
    public func decideBatch(
        premise: String,
        questions: [SystemOneQuestion]
    ) throws -> [SystemOneDecision] {
        guard !questions.isEmpty else { return [] }
        let t0 = ProcessInfo.processInfo.systemUptime

        var premiseTokenCache: [String: [Int32]] = [:]
        var encodedPairs: [(inputIDs: [Int32], tokenTypeIDs: [Int32], attentionMask: [Float])] = []
        var ranges: [(start: Int, count: Int, singlePairNoul: Bool, optionIDs: [String])] = []
        ranges.reserveCapacity(questions.count)

        for q in questions {
            let effPremise = q.premise ?? premise
            let premToks: [Int32]
            if let cached = premiseTokenCache[effPremise] {
                premToks = cached
            } else {
                let toks = tokenizer.encode(effPremise)
                premiseTokenCache[effPremise] = toks
                premToks = toks
            }

            let start = encodedPairs.count
            if q.isNoul && !noulPaired {
                if !q.options.isEmpty && Set(q.options.map(\.id)) != Set(["yes", "no"]) {
                    throw CoreMLSystemOneError.incompatibleNoulOptions(key: q.key)
                }
                encodedPairs.append(
                    tokenizer.encodePair(premiseTokens: premToks, hypothesis: q.questionText, seqLen: seqLen)
                )
                ranges.append((start, 1, true, ["yes", "no"]))
            } else {
                let opts = (q.isNoul && q.options.isEmpty)
                    ? [SystemOneOption(id: "yes", text: "Yes"), SystemOneOption(id: "no", text: "No")]
                    : q.options
                guard !opts.isEmpty else {
                    throw CoreMLSystemOneError.emptyOptions(key: q.key)
                }
                var seenIDs = Set<String>()
                for opt in opts {
                    if !seenIDs.insert(opt.id).inserted {
                        throw CoreMLSystemOneError.duplicateOptionIDs(key: q.key, duplicateID: opt.id)
                    }
                }
                let qToks = tokenizer.encode(q.questionText)
                for opt in opts {
                    encodedPairs.append(
                        tokenizer.encodePair(
                            premiseTokens: premToks,
                            questionTokens: qToks,
                            option: opt.text,
                            seqLen: seqLen
                        )
                    )
                }
                ranges.append((start, opts.count, false, opts.map(\.id)))
            }
        }

        let (allMargins, allPooled) = try scoreEncodedPairs(encodedPairs)
        let totalDtMs = (ProcessInfo.processInfo.systemUptime - t0) * 1000.0
        let perQuestionMs = totalDtMs / Double(questions.count)

        var decisions: [SystemOneDecision] = []
        decisions.reserveCapacity(questions.count)

        for (q, r) in zip(questions, ranges) {
            let probs: [Double]
            let bestChoice: String
            var probDict: [String: Double] = [:]

            if r.singlePairNoul {
                let margin = allMargins[r.start]
                let pYes = 1.0 / (1.0 + exp(-max(-30.0, min(30.0, margin))))
                probs = [pYes, 1.0 - pYes]
                probDict["yes"] = pYes
                probDict["no"] = 1.0 - pYes
                bestChoice = pYes >= 0.5 ? "yes" : "no"
            } else {
                let logits = Array(allMargins[r.start..<(r.start + r.count)])
                let maxLogit = logits.max() ?? 0
                let exps = logits.map { exp($0 - maxLogit) }
                let sumExp = max(exps.reduce(0, +), 1e-12)
                probs = exps.map { $0 / sumExp }
                var bestIdx = 0
                for i in 0..<r.optionIDs.count {
                    probDict[r.optionIDs[i]] = probs[i]
                    if probs[i] > probs[bestIdx] { bestIdx = i }
                }
                bestChoice = r.optionIDs[bestIdx]
            }

            let hiddenDim = allPooled[r.start].count
            var hCtx = [Double](repeating: 0, count: hiddenDim)
            for row in r.start..<(r.start + r.count) {
                let vec = allPooled[row]
                for d in 0..<hiddenDim { hCtx[d] += vec[d] }
            }
            let invCnt = 1.0 / Double(r.count)
            for d in 0..<hiddenDim { hCtx[d] *= invCnt }

            let escP = Self.computeEscalateP(probs: probs, hCtx: hCtx, head: escHead)
            decisions.append(
                SystemOneDecision(
                    key: q.key,
                    choice: bestChoice,
                    optionProbs: probDict,
                    escalateP: escP,
                    latencyMs: perQuestionMs,
                    backend: backendName
                )
            )
        }
        return decisions
    }

    /// Scores a structured multi-question ``SystemOneRequest`` with automatic `Checks:` numeric cues
    /// (defaulting to the pack manifest's ``addCues`` setting), per-question `Focus:` line retrieval,
    /// and canonical slot ordering matching `system-one/train_nli.py`.
    public func decideBatch(
        request: SystemOneRequest,
        addCues: Bool? = nil,
        slotOrder: [String] = SystemOnePremiseBuilder.defaultSlotOrder
    ) throws -> [SystemOneDecision] {
        guard !request.questions.isEmpty else { return [] }
        let effAddCues = addCues ?? self.addCues
        let slots = SystemOnePremiseBuilder.canonicalSlots(from: request.observation)
        let cues = effAddCues ? SystemOnePremiseBuilder.formatNumericCues(from: request.observation) : []
        let prepared = request.questions.map { q -> SystemOneQuestion in
            if q.premise != nil { return q }
            let qPremise = SystemOnePremiseBuilder.buildPremise(
                canonicalSlots: slots,
                cues: cues,
                questionKey: q.key,
                questionText: q.questionText,
                slotOrder: slotOrder
            )
            return SystemOneQuestion(
                key: q.key,
                questionText: q.questionText,
                options: q.options,
                primitive: q.primitive,
                premise: qPremise
            )
        }
        return try decideBatch(premise: "", questions: prepared)
    }

    /// Scores a binary yes/no (`noul`) question, matching the pack's `noul_paired` manifest mode.
    public func decideNoul(
        key: String,
        questionText: String,
        premise: String
    ) throws -> SystemOneDecision {
        let q = SystemOneQuestion(
            key: key,
            questionText: questionText,
            options: [SystemOneOption(id: "yes", text: "Yes"), SystemOneOption(id: "no", text: "No")],
            isNoul: true
        )
        return try decideBatch(premise: premise, questions: [q])[0]
    }

    /// Standard attention-routing decision matching `perception/live_vjepa_demo.py`.
    public func decideAttentionAction(premise: String) throws -> SystemOneDecision {
        try decide(
            key: "attention_action",
            questionText: "What attention action should the assistant take?",
            premise: premise,
            options: [
                ("ignore", "ignore routine motion"),
                ("log_event", "log unexpected event quietly"),
                ("notify_user", "notify the user now"),
                ("escalate_s2", "escalate to System Two reasoning"),
            ]
        )
    }

    internal static func backendLabel(for computeUnits: MLComputeUnits) -> String {
        switch computeUnits {
        case .cpuAndNeuralEngine: return "coreml-ane"
        case .cpuOnly: return "coreml-cpu"
        case .cpuAndGPU: return "coreml-gpu"
        case .all: return "coreml-all"
        @unknown default: return "coreml-all"
        }
    }

    /// Resolves the model package URL. A compiled `.mlmodelc` is used only when its `.mlpackage` is absent (as in an
    /// app bundle): with both present nothing proves they match, and dates do not survive every copy.
    internal static func resolvePackageURL(in packDirectory: URL, manifestPackageName: String?) -> URL {
        let fm = FileManager.default
        func pickFresh(_ pkgURL: URL) -> URL? {
            let compiled = pkgURL.deletingPathExtension().appendingPathExtension("mlmodelc")
            if fm.fileExists(atPath: pkgURL.path) { return pkgURL }
            return fm.fileExists(atPath: compiled.path) ? compiled : nil
        }

        if let pkgName = manifestPackageName {
            let candidate = packDirectory.appendingPathComponent(pkgName)
            return pickFresh(candidate) ?? candidate
        }
        let int8Pkg = packDirectory.appendingPathComponent("h256_base_int8.mlpackage")
        if let chosen = pickFresh(int8Pkg) { return chosen }
        let fp16Pkg = packDirectory.appendingPathComponent("h256_base_fp16.mlpackage")
        if let chosen = pickFresh(fp16Pkg) { return chosen }
        // Generic fallback for non-H256 packs (e.g. l6_h384_int8.mlpackage) when manifest.json is absent.
        // Preserves the INT8-over-FP16 preference of the H256 path rather than pure alphabetical order.
        if let entries = try? fm.contentsOfDirectory(at: packDirectory, includingPropertiesForKeys: nil) {
            func preferInt8(_ a: URL, _ b: URL) -> Bool {
                let aInt8 = a.lastPathComponent.lowercased().contains("int8")
                let bInt8 = b.lastPathComponent.lowercased().contains("int8")
                if aInt8 != bInt8 { return aInt8 }
                return a.lastPathComponent < b.lastPathComponent
            }
            let pkgs = entries
                .filter { $0.pathExtension == "mlpackage" }
                .sorted(by: preferInt8)
            if let firstPkg = pkgs.first, let chosen = pickFresh(firstPkg) {
                return chosen
            }
            let compiled = entries
                .filter { $0.pathExtension == "mlmodelc" }
                .sorted(by: preferInt8)
            if let firstCompiled = compiled.first {
                return firstCompiled
            }
        }
        return fp16Pkg
    }

    internal static func computeEscalateP(
        probs: [Double],
        hCtx: [Double],
        head: EscalationHeadWeights
    ) -> Double {
        let nOpts = max(2.0, Double(probs.count))
        var ent = 0.0
        for p in probs {
            ent -= p * log(max(p, 1e-6))
        }
        ent /= log(nOpts)

        let sorted = probs.sorted()
        let maxP = sorted.last ?? 0
        let secondP = sorted.count >= 2 ? sorted[sorted.count - 2] : 0
        let margin = maxP - secondP

        var feat = [Double]()
        feat.reserveCapacity(3 + hCtx.count)
        feat.append(ent)
        feat.append(maxP)
        feat.append(margin)
        feat.append(contentsOf: hCtx)

        // fc1 + GELU
        let h1Count = min(head.escFc1Bias.count, head.escFc1Weight.count)
        var h1 = [Double](repeating: 0, count: h1Count)
        for o in 0..<h1Count {
            var acc = head.escFc1Bias[o]
            let wRow = head.escFc1Weight[o]
            let n = min(wRow.count, feat.count)
            for i in 0..<n { acc += wRow[i] * feat[i] }
            h1[o] = gelu(acc)
        }

        // fc2 + sigmoid
        var logit = head.escFc2Bias.first ?? 0
        if let w2 = head.escFc2Weight.first {
            let n = min(w2.count, h1.count)
            for i in 0..<n { logit += w2[i] * h1[i] }
        }
        return 1.0 / (1.0 + exp(-max(-30.0, min(30.0, logit))))
    }

    private static func gelu(_ x: Double) -> Double {
        0.5 * x * (1.0 + erf(x / sqrt(2.0)))
    }

    /// Compiles `.mlpackage` once per content into the cache directory.
    ///
    /// The cache key covers the package's path and bytes. Modification dates are not used: a pack replaced by files
    /// with older dates (`cp -p`, `rsync -a`, `unzip`) must not keep running the previous weights.
    public static func compiledModelURL(for packageURL: URL) throws -> URL {
        if packageURL.pathExtension == "mlmodelc" {
            return packageURL
        }
        let fm = FileManager.default
        let cacheRoot = fm.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? fm.temporaryDirectory
        let cacheDir = cacheRoot.appendingPathComponent("ArkavoCoreMLCache", isDirectory: true)
        try fm.createDirectory(at: cacheDir, withIntermediateDirectories: true)
        let prefix = "\(packageURL.deletingPathExtension().lastPathComponent)-"
            + hexPrefix(SHA256.hash(data: Data(packageURL.standardizedFileURL.path.utf8)))
        var digest = try packageDigest(of: packageURL)
        for _ in 0..<3 {
            let cached = cacheDir.appendingPathComponent("\(prefix)-\(digest).mlmodelc")
            if fm.fileExists(atPath: cached.path) {
                try? fm.setAttributes([.modificationDate: Date()], ofItemAtPath: cached.path)  // last use, for pruning
                return cached
            }
            let compiled = try MLModel.compileModel(at: packageURL)
            let after = try packageDigest(of: packageURL)
            guard after == digest else {
                // The package was replaced while it compiled, so the result may belong to either version.
                try? fm.removeItem(at: compiled)
                digest = after
                continue
            }
            pruneCompiledModels(in: cacheDir, prefix: prefix, unusedSince: Date(timeIntervalSinceNow: -86_400))
            do {
                try fm.moveItem(at: compiled, to: cached)
            } catch where fm.fileExists(atPath: cached.path) {
                try? fm.removeItem(at: compiled)  // another process compiled the same content first
            }
            return cached
        }
        throw CoreMLSystemOneError.unsupportedPack(reason: "\(packageURL.lastPathComponent) kept changing while it compiled")
    }

    /// Removes what earlier packs at the same path compiled to. Recently used entries stay: deleting one while
    /// another process loads it can crash that process inside Core ML.
    internal static func pruneCompiledModels(in cacheDir: URL, prefix: String, unusedSince cutoff: Date) {
        let fm = FileManager.default
        for name in (try? fm.contentsOfDirectory(atPath: cacheDir.path)) ?? [] where name.hasPrefix(prefix) {
            let entry = cacheDir.appendingPathComponent(name)
            if let used = try? fm.attributesOfItem(atPath: entry.path)[.modificationDate] as? Date, used < cutoff {
                try? fm.removeItem(at: entry)
            }
        }
    }

    /// Digest of every file in a package: relative path, size and bytes.
    internal static func packageDigest(of packageURL: URL) throws -> String {
        let root = packageURL.resolvingSymlinksInPath()
        var hasher = SHA256()
        for path in try FileManager.default.subpathsOfDirectory(atPath: root.path).sorted() {
            let file = root.appendingPathComponent(path)
            guard try file.resourceValues(forKeys: [.isDirectoryKey]).isDirectory != true else { continue }
            let bytes = try Data(contentsOf: file, options: .mappedIfSafe)
            hasher.update(data: Data("\(path)\0\(bytes.count)\0".utf8))
            hasher.update(data: bytes)
        }
        return hexPrefix(hasher.finalize())
    }

    private static func hexPrefix(_ digest: SHA256.Digest) -> String {
        digest.prefix(8).map { String(format: "%02x", $0) }.joined()
    }
}
