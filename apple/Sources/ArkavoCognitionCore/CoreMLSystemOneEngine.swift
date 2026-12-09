import CoreML
import CryptoKit
import Foundation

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

/// Pure-Swift Core ML System One inference engine (`h256_base_int8.mlpackage`, 12.28 MiB).
///
/// Runs the clean-MIT XtremeDistil-L6-H256 pairwise NLI model directly on Apple Neural Engine
/// (`MLComputeUnits.cpuAndNeuralEngine`, ~4.3 ms p50 for batch=4, seq=256) with zero GPU contention
/// and zero Python dependency.
public actor CoreMLSystemOneEngine {
    public let seqLen: Int
    public let noulPaired: Bool
    public let modelID: String
    public let backendName: String

    private let model: MLModel
    private let tokenizer: WordPieceTokenizer
    private let escHead: EscalationHeadWeights

    public init(
        packDirectory: URL,
        computeUnits: MLComputeUnits = .cpuAndNeuralEngine,
        seqLen: Int? = nil
    ) throws {
        let manifestURL = packDirectory.appendingPathComponent("manifest.json")
        var resolvedSeqLen = seqLen ?? 384
        var resolvedNoulPaired = false
        var manifestPackageName: String?
        if let mData = try? Data(contentsOf: manifestURL),
           let mObj = try? JSONSerialization.jsonObject(with: mData) as? [String: Any] {
            if seqLen == nil, let manifestSeq = mObj["seq_len"] as? Int {
                resolvedSeqLen = manifestSeq
            }
            if let paired = mObj["noul_paired"] as? Bool {
                resolvedNoulPaired = paired
            }
            if let pkg = mObj["package"] as? String, !pkg.isEmpty {
                manifestPackageName = URL(fileURLWithPath: pkg).lastPathComponent
            }
        }
        self.seqLen = resolvedSeqLen
        self.noulPaired = resolvedNoulPaired
        let vocabURL = packDirectory.appendingPathComponent("vocab.txt")
        let escURL = packDirectory.appendingPathComponent("esc_head.json")
        self.tokenizer = try WordPieceTokenizer(vocabURL: vocabURL)
        let escData = try Data(contentsOf: escURL)
        self.escHead = try JSONDecoder().decode(EscalationHeadWeights.self, from: escData)

        let int8Pkg = packDirectory.appendingPathComponent("h256_base_int8.mlpackage")
        let fp16Pkg = packDirectory.appendingPathComponent("h256_base_fp16.mlpackage")
        let pkgURL: URL
        if let pkgName = manifestPackageName {
            pkgURL = packDirectory.appendingPathComponent(pkgName)
        } else {
            pkgURL = FileManager.default.fileExists(atPath: int8Pkg.path) ? int8Pkg : fp16Pkg
        }
        self.modelID = pkgURL.deletingPathExtension().lastPathComponent
        self.backendName = (computeUnits == .cpuAndNeuralEngine) ? "coreml-ane" : "coreml-all"

        let compiledURL = try Self.compiledModelURL(for: pkgURL)
        let cfg = MLModelConfiguration()
        cfg.computeUnits = computeUnits
        self.model = try MLModel(contentsOf: compiledURL, configuration: cfg)
    }

    /// Scores a multi-option decision question in a single batched ANE forward pass.
    public func decide(
        key: String,
        questionText: String,
        premise: String,
        options: [(id: String, text: String)]
    ) throws -> SystemOneDecision {
        precondition(!options.isEmpty, "At least one option is required")
        let t0 = ProcessInfo.processInfo.systemUptime
        let b = options.count

        let idsArray = try MLMultiArray(shape: [NSNumber(value: b), NSNumber(value: seqLen)], dataType: .int32)
        let ttArray = try MLMultiArray(shape: [NSNumber(value: b), NSNumber(value: seqLen)], dataType: .int32)
        let maskArray = try MLMultiArray(shape: [NSNumber(value: b), NSNumber(value: seqLen)], dataType: .float32)

        let idsPtr = idsArray.dataPointer.assumingMemoryBound(to: Int32.self)
        let ttPtr = ttArray.dataPointer.assumingMemoryBound(to: Int32.self)
        let maskPtr = maskArray.dataPointer.assumingMemoryBound(to: Float.self)

        for (row, opt) in options.enumerated() {
            let enc = tokenizer.encodePair(
                premise: premise,
                question: questionText,
                option: opt.text,
                seqLen: seqLen
            )
            let base = row * seqLen
            for i in 0..<seqLen {
                idsPtr[base + i] = enc.inputIDs[i]
                ttPtr[base + i] = enc.tokenTypeIDs[i]
                maskPtr[base + i] = enc.attentionMask[i]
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

        var logits = [Double](repeating: 0, count: b)
        for i in 0..<b {
            logits[i] = marginArr[i].doubleValue
        }

        // Softmax over options
        let maxLogit = logits.max() ?? 0
        let exps = logits.map { exp($0 - maxLogit) }
        let sumExp = max(exps.reduce(0, +), 1e-12)
        let probs = exps.map { $0 / sumExp }

        var probDict: [String: Double] = [:]
        var bestIdx = 0
        for i in 0..<b {
            probDict[options[i].id] = probs[i]
            if probs[i] > probs[bestIdx] { bestIdx = i }
        }

        // Mean pooled context vector across batch options -> exact 2-layer GELU escalation head
        let hiddenDim = pooledArr.shape.last?.intValue ?? 256
        var hCtx = [Double](repeating: 0, count: hiddenDim)
        for row in 0..<b {
            for d in 0..<hiddenDim {
                hCtx[d] += pooledArr[row * hiddenDim + d].doubleValue
            }
        }
        let invB = 1.0 / Double(b)
        for d in 0..<hiddenDim { hCtx[d] *= invB }

        let escP = Self.computeEscalateP(probs: probs, hCtx: hCtx, head: escHead)
        let dtMs = (ProcessInfo.processInfo.systemUptime - t0) * 1000.0

        return SystemOneDecision(
            key: key,
            choice: options[bestIdx].id,
            optionProbs: probDict,
            escalateP: escP,
            latencyMs: dtMs,
            backend: backendName
        )
    }

    /// Scores a binary yes/no (`noul`) question, matching the pack's `noul_paired` manifest mode.
    public func decideNoul(
        key: String,
        questionText: String,
        premise: String
    ) throws -> SystemOneDecision {
        if noulPaired {
            return try decide(
                key: key,
                questionText: questionText,
                premise: premise,
                options: [("yes", "Yes"), ("no", "No")]
            )
        }
        // Legacy single-pair Noul: logits = [scaled_margin, 0.0]
        let t0 = ProcessInfo.processInfo.systemUptime
        let idsArray = try MLMultiArray(shape: [1, NSNumber(value: seqLen)], dataType: .int32)
        let ttArray = try MLMultiArray(shape: [1, NSNumber(value: seqLen)], dataType: .int32)
        let maskArray = try MLMultiArray(shape: [1, NSNumber(value: seqLen)], dataType: .float32)
        let enc = tokenizer.encodePair(premise: premise, hypothesis: questionText, seqLen: seqLen)
        let idsPtr = idsArray.dataPointer.assumingMemoryBound(to: Int32.self)
        let ttPtr = ttArray.dataPointer.assumingMemoryBound(to: Int32.self)
        let maskPtr = maskArray.dataPointer.assumingMemoryBound(to: Float.self)
        for i in 0..<seqLen {
            idsPtr[i] = enc.inputIDs[i]
            ttPtr[i] = enc.tokenTypeIDs[i]
            maskPtr[i] = enc.attentionMask[i]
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
        let margin = marginArr[0].doubleValue
        let pYes = 1.0 / (1.0 + exp(-max(-30.0, min(30.0, margin))))
        let probs = [pYes, 1.0 - pYes]
        let hiddenDim = pooledArr.shape.last?.intValue ?? 256
        var hCtx = [Double](repeating: 0, count: hiddenDim)
        for d in 0..<hiddenDim { hCtx[d] = pooledArr[d].doubleValue }
        let escP = Self.computeEscalateP(probs: probs, hCtx: hCtx, head: escHead)
        let dtMs = (ProcessInfo.processInfo.systemUptime - t0) * 1000.0
        return SystemOneDecision(
            key: key,
            choice: pYes >= 0.5 ? "yes" : "no",
            optionProbs: ["yes": pYes, "no": 1.0 - pYes],
            escalateP: escP,
            latencyMs: dtMs,
            backend: backendName
        )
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
