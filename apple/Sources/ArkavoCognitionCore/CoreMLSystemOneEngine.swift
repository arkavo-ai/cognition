import CoreML
import CryptoKit
import Foundation

/// Single candidate option for a System One decision question.
public struct SystemOneOption: Sendable, Equatable {
    public let id: String
    public let text: String

    public init(id: String, text: String) {
        self.id = id
        self.text = text
    }
}

/// Question specification for batched whole-situation inference via ``CoreMLSystemOneEngine/decideBatch(premise:questions:)``.
public struct SystemOneQuestion: Sendable, Equatable {
    public let key: String
    public let questionText: String
    public let options: [SystemOneOption]
    public let isNoul: Bool

    public init(
        key: String,
        questionText: String,
        options: [SystemOneOption],
        isNoul: Bool = false
    ) {
        self.key = key
        self.questionText = questionText
        self.options = options
        self.isNoul = isNoul
    }
}

/// Decision output from ``CoreMLSystemOneEngine`` running on the Apple Neural Engine.
public struct SystemOneDecision: Sendable, Equatable {
    public let key: String
    public let choice: String
    public let optionProbs: [String: Double]
    public let escalateP: Double
    public let latencyMs: Double
    public let backend: String
}

/// Weights for the lightweight 2-layer GELU escalation head (`esc_head.json`).
private struct EscalationHeadWeights: Codable, Sendable {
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
}

/// Pure-Swift Core ML System One inference engine (`h256_base_int8.mlpackage`, 12.30 MiB).
///
/// Runs the clean-MIT XtremeDistil-L6-H256 pairwise NLI model directly on Apple Neural Engine
/// (`MLComputeUnits.cpuAndNeuralEngine`) with zero GPU contention and zero Python dependency.
/// Tiles option pairs into fixed ANE-optimal chunks (`aneTileSize = 4` by default) to avoid the
/// ~2x ANE latency cliff at `batch >= 5` observed on A18 Pro and M1, and supports arbitrary option
/// counts and whole-situation multi-question batching via ``decideBatch(premise:questions:)``.
public actor CoreMLSystemOneEngine {
    public let seqLen: Int
    public let noulPaired: Bool
    public let maxBatch: Int
    public let aneTileSize: Int
    public let padPartialTiles: Bool
    public let modelID: String
    public let backendName: String

    private let model: MLModel
    private let tokenizer: WordPieceTokenizer
    private let escHead: EscalationHeadWeights

    public init(
        packDirectory: URL,
        computeUnits: MLComputeUnits = .cpuAndNeuralEngine,
        seqLen: Int? = nil,
        aneTileSize: Int = 4,
        padPartialTiles: Bool = false
    ) throws {
        let manifestURL = packDirectory.appendingPathComponent("manifest.json")
        var resolvedSeqLen = seqLen ?? 384
        var resolvedNoulPaired = false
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
            if let mb = mObj["max_batch"] as? Int, mb >= 1 {
                resolvedMaxBatch = mb
            }
            if let pkg = mObj["package"] as? String, !pkg.isEmpty {
                manifestPackageName = URL(fileURLWithPath: pkg).lastPathComponent
            }
        }
        self.seqLen = resolvedSeqLen
        self.noulPaired = resolvedNoulPaired
        self.maxBatch = resolvedMaxBatch
        self.aneTileSize = max(1, min(aneTileSize, resolvedMaxBatch))
        self.padPartialTiles = padPartialTiles
        let vocabURL = packDirectory.appendingPathComponent("vocab.txt")
        let escURL = packDirectory.appendingPathComponent("esc_head.json")
        self.tokenizer = try WordPieceTokenizer(vocabURL: vocabURL)
        let escData = try Data(contentsOf: escURL)
        self.escHead = try JSONDecoder().decode(EscalationHeadWeights.self, from: escData)

        let int8Pkg = packDirectory.appendingPathComponent("h256_base_int8.mlpackage")
        let fp16Pkg = packDirectory.appendingPathComponent("h256_base_fp16.mlpackage")
        let rawPkgURL: URL
        if let pkgName = manifestPackageName {
            rawPkgURL = packDirectory.appendingPathComponent(pkgName)
        } else {
            rawPkgURL = FileManager.default.fileExists(atPath: int8Pkg.path) ? int8Pkg : fp16Pkg
        }
        // Prefer Xcode pre-compiled `.mlmodelc` when shipped inside an iOS/macOS app bundle.
        let compiledSibling = rawPkgURL.deletingPathExtension().appendingPathExtension("mlmodelc")
        let pkgURL = FileManager.default.fileExists(atPath: compiledSibling.path) ? compiledSibling : rawPkgURL
        self.modelID = pkgURL.deletingPathExtension().lastPathComponent
        self.backendName = (computeUnits == .cpuAndNeuralEngine) ? "coreml-ane" : "coreml-all"

        let compiledURL = try Self.compiledModelURL(for: pkgURL)
        let cfg = MLModelConfiguration()
        cfg.computeUnits = computeUnits
        self.model = try MLModel(contentsOf: compiledURL, configuration: cfg)
    }

    /// Executes one or more ANE-tiled Core ML forward passes over pre-encoded token pairs.
    ///
    /// Chunking at ``aneTileSize`` (default 4) keeps every ANE dispatch inside the batch-4 fast
    /// path measured on A18 Pro / M1 / M4 Max and safely handles arbitrary pair counts (> `maxBatch`).
    private func scoreEncodedPairs(
        _ pairs: [(inputIDs: [Int32], tokenTypeIDs: [Int32], attentionMask: [Float])]
    ) throws -> (margins: [Double], pooled: [[Double]]) {
        guard !pairs.isEmpty else { return ([], []) }
        var allMargins: [Double] = []
        allMargins.reserveCapacity(pairs.count)
        var allPooled: [[Double]] = []
        allPooled.reserveCapacity(pairs.count)

        var start = 0
        while start < pairs.count {
            let end = min(start + aneTileSize, pairs.count)
            let realCount = end - start
            // On A18 Pro and M1 ANE, batch=4 is strictly faster than batch=3 (6.54 vs 8.16 ms on A18 Pro;
            // 8.61 vs 12.50 ms on M1), while batch=1/2 are faster unpadded unless full tile padding is requested.
            let batchCount: Int
            if padPartialTiles && realCount < aneTileSize {
                batchCount = aneTileSize
            } else if realCount == 3 && aneTileSize >= 4 {
                batchCount = 4
            } else {
                batchCount = realCount
            }

            let idsArray = try MLMultiArray(shape: [NSNumber(value: batchCount), NSNumber(value: seqLen)], dataType: .int32)
            let ttArray = try MLMultiArray(shape: [NSNumber(value: batchCount), NSNumber(value: seqLen)], dataType: .int32)
            let maskArray = try MLMultiArray(shape: [NSNumber(value: batchCount), NSNumber(value: seqLen)], dataType: .float32)

            let idsPtr = idsArray.dataPointer.assumingMemoryBound(to: Int32.self)
            let ttPtr = ttArray.dataPointer.assumingMemoryBound(to: Int32.self)
            let maskPtr = maskArray.dataPointer.assumingMemoryBound(to: Float.self)

            for row in 0..<batchCount {
                let src = pairs[start + min(row, realCount - 1)]
                let base = row * seqLen
                for i in 0..<seqLen {
                    idsPtr[base + i] = src.inputIDs[i]
                    ttPtr[base + i] = src.tokenTypeIDs[i]
                    maskPtr[base + i] = src.attentionMask[i]
                }
            }

            let provider = try MLDictionaryFeatureProvider(dictionary: [
                "input_ids": MLFeatureValue(multiArray: idsArray),
                "token_type_ids": MLFeatureValue(multiArray: ttArray),
                "attention_mask": MLFeatureValue(multiArray: maskArray),
            ])
            let out = try model.prediction(from: provider)

            guard let marginArr = out.featureValue(for: "scaled_margin")?.multiArrayValue,
                  let pooledArr = out.featureValue(for: "pooled")?.multiArrayValue else {
                throw NSError(
                    domain: "ArkavoCognitionCore",
                    code: 101,
                    userInfo: [NSLocalizedDescriptionKey: "Core ML System One output missing scaled_margin or pooled"]
                )
            }

            let hiddenDim = pooledArr.shape.last?.intValue ?? 256
            for row in 0..<realCount {
                allMargins.append(marginArr[row].doubleValue)
                var vec = [Double](repeating: 0, count: hiddenDim)
                let rowOff = row * hiddenDim
                for d in 0..<hiddenDim {
                    vec[d] = pooledArr[rowOff + d].doubleValue
                }
                allPooled.append(vec)
            }
            start = end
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
        precondition(!options.isEmpty, "At least one option is required")
        let q = SystemOneQuestion(
            key: key,
            questionText: questionText,
            options: options.map { SystemOneOption(id: $0.id, text: $0.text) },
            isNoul: false
        )
        return try decideBatch(premise: premise, questions: [q])[0]
    }

    /// Scores an entire bundle of questions for one situation by packing all option pairs densely
    /// into ``aneTileSize`` ANE tiles (cutting 4-question bundle latency ~2x vs unaligned calls).
    public func decideBatch(
        premise: String,
        questions: [SystemOneQuestion]
    ) throws -> [SystemOneDecision] {
        guard !questions.isEmpty else { return [] }
        let t0 = ProcessInfo.processInfo.systemUptime

        var encodedPairs: [(inputIDs: [Int32], tokenTypeIDs: [Int32], attentionMask: [Float])] = []
        var ranges: [(start: Int, count: Int, singlePairNoul: Bool, optionIDs: [String])] = []
        ranges.reserveCapacity(questions.count)

        for q in questions {
            let start = encodedPairs.count
            if q.isNoul && !noulPaired {
                encodedPairs.append(
                    tokenizer.encodePair(premise: premise, hypothesis: q.questionText, seqLen: seqLen)
                )
                ranges.append((start, 1, true, ["yes", "no"]))
            } else {
                let opts = q.isNoul && q.options.isEmpty
                    ? [SystemOneOption(id: "yes", text: "Yes"), SystemOneOption(id: "no", text: "No")]
                    : q.options
                precondition(!opts.isEmpty, "Question \(q.key) requires at least one option")
                for opt in opts {
                    encodedPairs.append(
                        tokenizer.encodePair(
                            premise: premise,
                            question: q.questionText,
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

    private static func computeEscalateP(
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

    /// Compiles `.mlpackage` once into a deterministic cache directory, invalidating if source `.mlpackage` is newer.
    public static func compiledModelURL(for packageURL: URL) throws -> URL {
        if packageURL.pathExtension == "mlmodelc" {
            return packageURL
        }
        let fm = FileManager.default
        let cacheRoot = fm.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? fm.temporaryDirectory
        let cacheDir = cacheRoot.appendingPathComponent("ArkavoCoreMLCache", isDirectory: true)
        try fm.createDirectory(at: cacheDir, withIntermediateDirectories: true)
        let pathDigest = SHA256.hash(data: Data(packageURL.standardizedFileURL.path.utf8))
            .prefix(8)
            .map { String(format: "%02x", $0) }
            .joined()
        let cached = cacheDir.appendingPathComponent(
            "\(packageURL.deletingPathExtension().lastPathComponent)-\(pathDigest).mlmodelc"
        )
        if fm.fileExists(atPath: cached.path) {
            let innerModel = packageURL.appendingPathComponent("Data/com.apple.CoreML/model.mlmodel")
            let srcProbe = fm.fileExists(atPath: innerModel.path) ? innerModel : packageURL
            let srcDate = (try? fm.attributesOfItem(atPath: srcProbe.path)[.modificationDate] as? Date) ?? .distantFuture
            let cacheDate = (try? fm.attributesOfItem(atPath: cached.path)[.modificationDate] as? Date) ?? .distantPast
            if cacheDate >= srcDate {
                return cached
            }
            try? fm.removeItem(at: cached)
        }
        let tempCompiled = try MLModel.compileModel(at: packageURL)
        if fm.fileExists(atPath: cached.path) {
            try? fm.removeItem(at: cached)
        }
        try fm.moveItem(at: tempCompiled, to: cached)
        return cached
    }
}
