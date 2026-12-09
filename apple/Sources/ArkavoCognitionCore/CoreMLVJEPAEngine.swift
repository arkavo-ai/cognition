import CoreGraphics
import CoreML
import Foundation
import ImageIO
import Vision

/// Output of one V-JEPA 2.1 (or Vision ANE fallback) frame encoding step.
public struct VJEPAEncodingResult: Sendable {
    public let pooledEmbedding: [Float]
    public let spatialBlocks: [[Float]]?
    public let encodeMs: Double
    public let backend: String
}

/// Native Swift 6 Core ML encoder for Meta V-JEPA 2.1 ViT-B/16 (`T=2, 384x384`, `.mlpackage`).
///
/// Decodes JPEG frames via `ImageIO` / `CoreGraphics`, maintains a per-camera 2-frame sliding
/// window of ImageNet-normalized `(3, 384, 384)` CHW tensors, and executes `vjepa2_1_vitb_t2.mlpackage`
/// directly on Apple Silicon GPU (`~13.1 ms p50`) or Neural Engine (`~26.6 ms p50`).
///
/// If no V-JEPA `.mlpackage` is supplied on disk, explicitly falls back to Apple Vision's
/// `VNGenerateImageFeaturePrintRequest` (ANE) and labels `backend = "vision-ane-fallback"`.
public actor CoreMLVJEPAEngine {
    public let imageSize: Int
    public let backendName: String

    private let model: MLModel?
    private var prevFrameCHWByCamera: [String: [Float]] = [:]

    private static let mean: (Float, Float, Float) = (0.485, 0.456, 0.406)
    private static let invStd: (Float, Float, Float) = (1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225)

    /// Initializes with an optional V-JEPA 2.1 Core ML `.mlpackage` (or `.mlmodelc`).
    /// Pass `nil` to run explicitly in `vision-ane-fallback` mode.
    public init(
        modelURL: URL?,
        computeUnits: MLComputeUnits = .cpuAndGPU,
        imageSize: Int = 384
    ) throws {
        self.imageSize = imageSize
        if let modelURL, FileManager.default.fileExists(atPath: modelURL.path) {
            let compiled = try CoreMLSystemOneEngine.compiledModelURL(for: modelURL)
            let cfg = MLModelConfiguration()
            cfg.computeUnits = computeUnits
            self.model = try MLModel(contentsOf: compiled, configuration: cfg)
            switch computeUnits {
            case .cpuAndNeuralEngine:
                self.backendName = "vjepa2.1-coreml-ane"
            case .cpuAndGPU:
                self.backendName = "vjepa2.1-coreml-gpu"
            default:
                self.backendName = "vjepa2.1-coreml-all"
            }
        } else {
            self.model = nil
            self.backendName = "vision-ane-fallback"
        }
    }

    public func resetCamera(_ camID: String) {
        prevFrameCHWByCamera.removeValue(forKey: camID)
    }

    /// Encodes a JPEG frame for `camID` into an L2-normalized global embedding and 4×4 spatial blocks.
    public func encodeJPEG(_ jpegData: Data, camID: String) throws -> VJEPAEncodingResult {
        let t0 = ProcessInfo.processInfo.systemUptime
        guard let src = CGImageSourceCreateWithData(jpegData as CFData, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            throw NSError(
                domain: "ArkavoCognitionCore",
                code: 201,
                userInfo: [NSLocalizedDescriptionKey: "Failed to decode JPEG camera frame"]
            )
        }

        if let model {
            let curCHW = try Self.preprocessToCHW(cgImage: cgImage, size: imageSize)
            let prevCHW = prevFrameCHWByCamera[camID] ?? curCHW
            prevFrameCHWByCamera[camID] = curCHW

            let hw = imageSize * imageSize
            let shape: [NSNumber] = [1, 3, 2, NSNumber(value: imageSize), NSNumber(value: imageSize)]
            let clipArray = try MLMultiArray(shape: shape, dataType: .float32)
            let dst = clipArray.dataPointer.assumingMemoryBound(to: Float.self)

            // Layout: (1, C=3, T=2, H, W) -> channel c has [t=0 (hw floats), t=1 (hw floats)]
            for c in 0..<3 {
                let srcOffset = c * hw
                let dstT0 = (c * 2) * hw
                let dstT1 = (c * 2 + 1) * hw
                prevCHW.withUnsafeBufferPointer { buf in
                    guard let base = buf.baseAddress else { return }
                    dst.advanced(by: dstT0).update(from: base.advanced(by: srcOffset), count: hw)
                }
                curCHW.withUnsafeBufferPointer { buf in
                    guard let base = buf.baseAddress else { return }
                    dst.advanced(by: dstT1).update(from: base.advanced(by: srcOffset), count: hw)
                }
            }

            let provider = try MLDictionaryFeatureProvider(dictionary: [
                "clip": MLFeatureValue(multiArray: clipArray),
            ])
            let out = try model.prediction(from: provider)
            guard let pooledArr = out.featureValue(for: "pooled_embedding")?.multiArrayValue,
                  let blocksArr = out.featureValue(for: "spatial_blocks")?.multiArrayValue else {
                throw NSError(
                    domain: "ArkavoCognitionCore",
                    code: 202,
                    userInfo: [NSLocalizedDescriptionKey: "Core ML V-JEPA output missing pooled_embedding or spatial_blocks"]
                )
            }

            let d = pooledArr.count
            var pooled = [Float](repeating: 0, count: d)
            for i in 0..<d { pooled[i] = pooledArr[i].floatValue }

            var blocks: [[Float]] = []
            blocks.reserveCapacity(16)
            for b in 0..<16 {
                var row = [Float](repeating: 0, count: d)
                let base = b * d
                for i in 0..<d { row[i] = blocksArr[base + i].floatValue }
                blocks.append(row)
            }

            let dtMs = (ProcessInfo.processInfo.systemUptime - t0) * 1000.0
            return VJEPAEncodingResult(
                pooledEmbedding: pooled,
                spatialBlocks: blocks,
                encodeMs: dtMs,
                backend: backendName
            )
        } else {
            let emb = try Self.visionFeaturePrint(cgImage: cgImage)
            let dtMs = (ProcessInfo.processInfo.systemUptime - t0) * 1000.0
            return VJEPAEncodingResult(
                pooledEmbedding: emb,
                spatialBlocks: nil,
                encodeMs: dtMs,
                backend: backendName
            )
        }
    }

    private static func preprocessToCHW(cgImage: CGImage, size: Int) throws -> [Float] {
        let bytesPerRow = size * 4
        var rgba = [UInt8](repeating: 0, count: size * bytesPerRow)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        let drew: Bool = rgba.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress,
                  let ctx = CGContext(
                      data: base,
                      width: size,
                      height: size,
                      bitsPerComponent: 8,
                      bytesPerRow: bytesPerRow,
                      space: colorSpace,
                      bitmapInfo: bitmapInfo
                  ) else {
                return false
            }
            ctx.interpolationQuality = .medium
            ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: size, height: size))
            return true
        }
        guard drew else {
            throw NSError(
                domain: "ArkavoCognitionCore",
                code: 203,
                userInfo: [NSLocalizedDescriptionKey: "Could not allocate CGContext for V-JEPA resize"]
            )
        }

        let hw = size * size
        var chw = [Float](repeating: 0, count: 3 * hw)
        let inv255: Float = 1.0 / 255.0
        for i in 0..<hw {
            let p = i * 4
            let r = Float(rgba[p]) * inv255
            let g = Float(rgba[p + 1]) * inv255
            let b = Float(rgba[p + 2]) * inv255
            chw[i] = (r - mean.0) * invStd.0
            chw[hw + i] = (g - mean.1) * invStd.1
            chw[2 * hw + i] = (b - mean.2) * invStd.2
        }
        return chw
    }

    private static func visionFeaturePrint(cgImage: CGImage) throws -> [Float] {
        let req = VNGenerateImageFeaturePrintRequest()
        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
        try handler.perform([req])
        guard let obs = req.results?.first as? VNFeaturePrintObservation else {
            return Array(repeating: 0, count: 768)
        }
        let count = obs.elementCount
        var floats = [Float](repeating: 0, count: count)
        obs.data.withUnsafeBytes { raw in
            if obs.elementType == .float {
                let src = raw.bindMemory(to: Float.self)
                for i in 0..<min(count, src.count) { floats[i] = src[i] }
            }
        }
        return floats
    }
}
