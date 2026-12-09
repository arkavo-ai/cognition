import Foundation

/// Attention state emitted by ``OnlineIMUSurpriseDetector`` for a single camera.
public enum AttentionState: String, Sendable, Codable, Equatable {
    case calm = "CALM"
    case egoMotion = "EGO_MOTION"
    case surprise = "SURPRISE"
}

/// Output of one step of ``OnlineIMUSurpriseDetector``.
public struct SurpriseUpdate: Sendable, Equatable {
    public let state: AttentionState
    public let surpriseScore: Double
    public let visualDelta: Double
    public let imuExplained: Double
    public let residual: Double
    public let heatmap: [Double]  // 16 elements (4x4 spatial blocks)
    public let peakRow: Int
    public let peakCol: Int
    public let baseVerdict: String
}

/// Native Swift 6 online IMU-compensated visual surprise detector.
///
/// Mirrors `perception/live_vjepa_demo.py::OnlineIMUSurpriseDetector`:
/// - Combines global embedding cosine distance with the top-2 of 16 (4x4) spatial
///   block cosine distances to detect localized unexpected motion without patch noise.
/// - Self-calibrates the static camera noise floor over the first 5 still frames.
/// - Adapts the IMU-to-visual ego-motion coupling slope `beta` during camera panning
///   so pans/tilts are suppressed as `.egoMotion` instead of false surprise alarms.
public final class OnlineIMUSurpriseDetector: @unchecked Sendable {
    public let surpriseScale: Double
    public let surpriseThreshold: Double
    public let egoIMUThreshold: Double

    public private(set) var beta: Double
    public private(set) var visualFloor: Double
    public private(set) var smoothedSurprise: Double = 0
    public private(set) var smoothedHeatmap: [Double] = Array(repeating: 0, count: 16)
    public private(set) var peakRow: Int = 1
    public private(set) var peakCol: Int = 1
    public private(set) var steps: Int = 0

    private var prevGlobal: [Float]?
    private var prevBlocks: [[Float]]?
    private var calibStill: [Double] = []

    public init(
        surpriseScale: Double = 0.030,
        surpriseThreshold: Double = 0.45,
        egoIMUThreshold: Double = 0.22,
        initBeta: Double = 0.045,
        initFloor: Double = 0.008
    ) {
        self.surpriseScale = surpriseScale
        self.surpriseThreshold = surpriseThreshold
        self.egoIMUThreshold = egoIMUThreshold
        self.beta = initBeta
        self.visualFloor = initFloor
    }

    /// Updates detector with one L2-normalized global embedding, optional 16 spatial block
    /// embeddings (4x4), and Core Motion gyro/accelerometer RMS over the frame window.
    public func update(
        globalEmbedding: [Float],
        spatialBlocks: [[Float]]? = nil,
        gyroRMS: Double,
        accelRMS: Double
    ) -> SurpriseUpdate {
        let z = Self.normalize(globalEmbedding)
        let blocks = spatialBlocks?.count == 16 ? spatialBlocks?.map(Self.normalize) : nil
        let imuMag = gyroRMS + 2.0 * accelRMS

        guard let prevZ = prevGlobal else {
            prevGlobal = z
            prevBlocks = blocks
            steps = 1
            return SurpriseUpdate(
                state: .calm, surpriseScore: 0, visualDelta: 0, imuExplained: 0,
                residual: 0, heatmap: smoothedHeatmap, peakRow: peakRow, peakCol: peakCol,
                baseVerdict: "IDLE"
            )
        }

        let globalDelta = max(0.0, 1.0 - Self.dot(z, prevZ))
        var blockDeltas: [Double]?
        let visualDelta: Double
        if let blocks, let prevB = prevBlocks, blocks.count == 16, prevB.count == 16 {
            let deltas = (0..<16).map { i in max(0.0, 1.0 - Self.dot(blocks[i], prevB[i])) }
            blockDeltas = deltas
            let sorted = deltas.sorted()
            let top2 = 0.5 * (sorted[14] + sorted[15])
            visualDelta = 0.5 * globalDelta + 0.5 * top2
        } else {
            visualDelta = globalDelta
        }

        prevGlobal = z
        prevBlocks = blocks
        steps += 1

        // Self-calibrate room/camera static noise floor on the first 5 still frames
        if imuMag < 0.08 && calibStill.count < 5 {
            calibStill.append(visualDelta)
            let s = calibStill.sorted()
            let med = s[s.count / 2]
            visualFloor = min(0.12, max(0.004, med * 1.4 + 0.004))
            smoothedHeatmap = Array(repeating: 0, count: 16)
            return SurpriseUpdate(
                state: .calm, surpriseScore: 0, visualDelta: visualDelta, imuExplained: 0,
                residual: 0, heatmap: smoothedHeatmap, peakRow: peakRow, peakCol: peakCol,
                baseVerdict: "IDLE"
            )
        }

        if imuMag < 0.08 && visualDelta < visualFloor * 1.35 {
            visualFloor = min(0.12, max(0.004, 0.95 * visualFloor + 0.05 * (visualDelta * 1.3 + 0.003)))
        }

        let expectedEgo = beta * imuMag
        let imuExplained = min(visualDelta, expectedEgo)
        let residual = max(0.0, visualDelta - visualFloor - expectedEgo)

        if imuMag >= 0.25 && imuMag <= 3.5 && visualDelta > visualFloor {
            let instBeta = (visualDelta - visualFloor) / imuMag
            if instBeta >= 0.01 && instBeta <= 0.35 {
                beta = min(0.30, max(0.02, 0.94 * beta + 0.06 * instBeta))
            }
        }

        if let bDeltas = blockDeltas {
            let denom = max(surpriseScale * 1.4, 1e-6)
            var bestIdx = 0
            var bestVal = -1.0
            for i in 0..<16 {
                let raw = min(1.0, max(0.0, (bDeltas[i] - visualFloor - expectedEgo) / denom))
                smoothedHeatmap[i] = 0.65 * raw + 0.35 * smoothedHeatmap[i]
                if smoothedHeatmap[i] > bestVal {
                    bestVal = smoothedHeatmap[i]
                    bestIdx = i
                }
            }
            peakRow = bestIdx / 4
            peakCol = bestIdx % 4
        }

        let rawSurprise = min(1.0, residual / max(surpriseScale, 1e-6))
        let alpha = (rawSurprise > smoothedSurprise) ? 0.70 : 0.35
        smoothedSurprise = alpha * rawSurprise + (1.0 - alpha) * smoothedSurprise

        let state: AttentionState
        let verdict: String
        if smoothedSurprise >= surpriseThreshold {
            state = .surprise
            verdict = "ATTEND_AND_LOG"
        } else if imuMag >= egoIMUThreshold {
            state = .egoMotion
            verdict = "SUPPRESS_EGO_MOTION"
        } else {
            state = .calm
            verdict = "IDLE"
        }

        return SurpriseUpdate(
            state: state,
            surpriseScore: smoothedSurprise,
            visualDelta: visualDelta,
            imuExplained: imuExplained,
            residual: residual,
            heatmap: smoothedHeatmap,
            peakRow: peakRow,
            peakCol: peakCol,
            baseVerdict: verdict
        )
    }

    private static func normalize(_ v: [Float]) -> [Float] {
        var sumSq: Float = 0
        for x in v { sumSq += x * x }
        let norm = sqrt(sumSq)
        guard norm > 1e-8 else { return v }
        let inv = 1.0 / norm
        return v.map { $0 * inv }
    }

    private static func dot(_ a: [Float], _ b: [Float]) -> Double {
        let n = min(a.count, b.count)
        var s: Double = 0
        for i in 0..<n { s += Double(a[i]) * Double(b[i]) }
        return s
    }
}
