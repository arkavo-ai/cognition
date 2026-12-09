import Foundation

public struct CameraSnapshot: Sendable, Equatable, Identifiable {
    public var id: String { camID }
    public let camID: String
    public let label: String
    public let t: Double
    public let wallT: Double
    public let state: AttentionState
    public let surpriseScore: Double
    public let visualDelta: Double
    public let imuExplained: Double
    public let residual: Double
    public let gyroRadS: Double
    public let accelG: Double
    public let audioRMS: Double
    public let encodeMs: Double
    public let e2eMs: Double
    public let fps: Double
    public let heatmap: [Double]
    public let peakRow: Int
    public let peakCol: Int
    public let anePeople: Int
    public let aneFaces: Int
    public let aneMs: Double
    public let hasIMU: Bool

    public init(
        camID: String,
        label: String,
        t: Double,
        wallT: Double,
        state: AttentionState,
        surpriseScore: Double,
        visualDelta: Double,
        imuExplained: Double,
        residual: Double,
        gyroRadS: Double,
        accelG: Double,
        audioRMS: Double,
        encodeMs: Double,
        e2eMs: Double,
        fps: Double,
        heatmap: [Double],
        peakRow: Int,
        peakCol: Int,
        anePeople: Int = 0,
        aneFaces: Int = 0,
        aneMs: Double = 0,
        hasIMU: Bool = true
    ) {
        self.camID = camID
        self.label = label
        self.t = t
        self.wallT = wallT
        self.state = state
        self.surpriseScore = surpriseScore
        self.visualDelta = visualDelta
        self.imuExplained = imuExplained
        self.residual = residual
        self.gyroRadS = gyroRadS
        self.accelG = accelG
        self.audioRMS = audioRMS
        self.encodeMs = encodeMs
        self.e2eMs = e2eMs
        self.fps = fps
        self.heatmap = heatmap
        self.peakRow = peakRow
        self.peakCol = peakCol
        self.anePeople = anePeople
        self.aneFaces = aneFaces
        self.aneMs = aneMs
        self.hasIMU = hasIMU
    }
}

public enum FusedEnvState: String, Sendable, Codable, Equatable {
    case calm = "CALM"
    case egoMotion = "EGO_MOTION"
    case surprise = "SURPRISE"
    case corroboratedSurprise = "CORROBORATED_SURPRISE"
}

public struct FusedEnvironmentState: Sendable, Equatable {
    public let wallT: Double
    public let envState: FusedEnvState
    public let envSurpriseScore: Double
    public let corroborated: Bool
    public let activeCameras: [String]
    public let surpriseCameras: [String]
    public let egoCameras: [String]
    public let totalANEPeople: Int
    public let totalANEFaces: Int
    public let summaryText: String
    public let cameras: [String: CameraSnapshot]
}

/// Fuses N live camera feeds in one physical environment with cross-view corroboration.
public final class EnvironmentStateFuser: @unchecked Sendable {
    public let staleAfterSeconds: Double
    public let corroborateWindowSeconds: Double

    private var cameras: [String: CameraSnapshot] = [:]
    private var lastSurpriseWallT: [String: Double] = [:]

    public init(staleAfterSeconds: Double = 4.5, corroborateWindowSeconds: Double = 1.5) {
        self.staleAfterSeconds = staleAfterSeconds
        self.corroborateWindowSeconds = corroborateWindowSeconds
    }

    public func removeCamera(_ camID: String) {
        cameras.removeValue(forKey: camID)
        lastSurpriseWallT.removeValue(forKey: camID)
    }

    public func update(_ snap: CameraSnapshot) -> FusedEnvironmentState {
        cameras[snap.camID] = snap
        if snap.state == .surprise {
            lastSurpriseWallT[snap.camID] = snap.wallT
        }
        return fuse(nowWallT: snap.wallT)
    }

    public func fuse(nowWallT: Double = ProcessInfo.processInfo.systemUptime) -> FusedEnvironmentState {
        for (cid, s) in cameras where (nowWallT - s.wallT) > staleAfterSeconds {
            removeCamera(cid)
        }

        let snaps = cameras.values.sorted { $0.camID < $1.camID }
        let activeLabels = snaps.map(\.label)
        let surpriseLabels = snaps.filter { s in
            s.state == .surprise || (nowWallT - (lastSurpriseWallT[s.camID] ?? -999.0)) <= corroborateWindowSeconds
        }.map(\.label)
        let egoLabels = snaps.filter { $0.state == .egoMotion }.map(\.label)

        let maxScore = snaps.map(\.surpriseScore).max() ?? 0.0
        let corroborated = surpriseLabels.count >= 2
        let envState: FusedEnvState
        let envScore: Double
        if corroborated {
            envState = .corroboratedSurprise
            envScore = min(1.0, maxScore * 1.15 + 0.12)
        } else if !surpriseLabels.isEmpty {
            envState = .surprise
            envScore = maxScore
        } else if !egoLabels.isEmpty {
            envState = .egoMotion
            envScore = maxScore
        } else {
            envState = .calm
            envScore = maxScore
        }

        let totalPeople = snaps.reduce(0) { $0 + $1.anePeople }
        let totalFaces = snaps.reduce(0) { $0 + $1.aneFaces }
        let perCam = snaps.map { s in
            String(
                format: "%@: %@ (sur=%.2f, gyro=%.2fr/s, ANE=%dP/%dF)",
                s.label, s.state.rawValue, s.surpriseScore, s.gyroRadS, s.anePeople, s.aneFaces
            )
        }.joined(separator: "; ")

        let summary = "Multi-camera environment (\(snaps.count) active: \(activeLabels.joined(separator: ", "))) -> \(envState.rawValue) (corroborated=\(corroborated)). \(perCam)"
        return FusedEnvironmentState(
            wallT: nowWallT,
            envState: envState,
            envSurpriseScore: envScore,
            corroborated: corroborated,
            activeCameras: activeLabels,
            surpriseCameras: surpriseLabels,
            egoCameras: egoLabels,
            totalANEPeople: totalPeople,
            totalANEFaces: totalFaces,
            summaryText: summary,
            cameras: cameras
        )
    }
}

public struct InterestingClip: Sendable, Codable, Equatable, Identifiable {
    public var id: String { clipID }
    public let clipID: String
    public var tStart: Double
    public var tEnd: Double
    public let category: String
    public let recommendedDataset: String
    public var curiosityScore: Double
    public var cameras: [String]
    public var reason: String
    public var auditDigest: String
}

/// Real-time dataset curation engine flagging high-value segments across 5 ML signals.
public final class RealTimeDatasetAnalyzer: @unchecked Sendable {
    public static let categoryDataset: [String: String] = [
        "corroborated_anomaly": "world-model-positives",
        "ego_vs_scene_disagreement": "world-model-hard-negatives",
        "ane_jepa_divergence": "jepa-beyond-person-detector",
        "high_s1_uncertainty": "system-one-active-learning",
        "policy_gate_conflict": "policy-gate-edge-cases",
    ]

    public let mergeGapSeconds: Double
    private var startWallT: Double?
    private var clipSeq = 0
    private var activeIndexByCat: [String: Int] = [:]
    public private(set) var clips: [InterestingClip] = []
    public private(set) var countsByDataset: [String: Int] = [:]

    public init(mergeGapSeconds: Double = 2.5) {
        self.mergeGapSeconds = mergeGapSeconds
    }

    public static func normalizedEntropy(_ probs: [String: Double]) -> Double {
        let vals = probs.values.map { max(0.0, $0) }
        let total = vals.reduce(0, +)
        guard total > 0, vals.count > 1 else { return 0 }
        var h = 0.0
        for v in vals {
            let p = v / total
            if p > 1e-12 { h -= p * log(p) }
        }
        return min(1.0, h / log(Double(vals.count)))
    }

    private func relT(_ wallT: Double) -> Double {
        if startWallT == nil { startWallT = wallT }
        return max(0.0, wallT - (startWallT ?? wallT))
    }

    private func record(
        relT: Double,
        category: String,
        curiosity: Double,
        cameras: [String],
        reason: String,
        auditDigest: String
    ) -> InterestingClip? {
        let dataset = Self.categoryDataset[category] ?? "misc"
        if let idx = activeIndexByCat[category], (relT - clips[idx].tEnd) <= mergeGapSeconds {
            clips[idx].tEnd = relT
            clips[idx].curiosityScore = max(clips[idx].curiosityScore, curiosity)
            clips[idx].cameras = Array(Set(clips[idx].cameras).union(cameras)).sorted()
            clips[idx].reason = reason
            if !auditDigest.isEmpty { clips[idx].auditDigest = auditDigest }
            return nil
        }

        clipSeq += 1
        let clip = InterestingClip(
            clipID: String(format: "clip-%03d", clipSeq),
            tStart: relT,
            tEnd: relT,
            category: category,
            recommendedDataset: dataset,
            curiosityScore: curiosity,
            cameras: cameras.sorted(),
            reason: reason,
            auditDigest: auditDigest
        )
        activeIndexByCat[category] = clips.count
        clips.append(clip)
        countsByDataset[dataset, default: 0] += 1
        return clip
    }

    @discardableResult
    public func analyze(
        fused: FusedEnvironmentState,
        s1Probs: [String: Double],
        s1EscalateP: Double,
        policyVerdict: String,
        auditDigest: String = ""
    ) -> [InterestingClip] {
        let rt = relT(fused.wallT)
        var opened: [InterestingClip] = []

        if fused.corroborated {
            if let c = record(
                relT: rt,
                category: "corroborated_anomaly",
                curiosity: min(1.0, 0.70 + 0.30 * fused.envSurpriseScore),
                cameras: fused.surpriseCameras,
                reason: "\(fused.surpriseCameras.count) cameras corroborated unexpected motion (\(fused.surpriseCameras.joined(separator: ", ")))",
                auditDigest: auditDigest
            ) { opened.append(c) }
        }

        if !fused.egoCameras.isEmpty && fused.activeCameras.count >= 2 {
            let stationarySurprise = fused.surpriseCameras.filter { !fused.egoCameras.contains($0) }
            let stationaryCalm = fused.cameras.values
                .filter { $0.state == .calm && !fused.egoCameras.contains($0.label) }
                .map(\.label)
            if !stationarySurprise.isEmpty {
                if let c = record(
                    relT: rt,
                    category: "ego_vs_scene_disagreement",
                    curiosity: 0.92,
                    cameras: fused.egoCameras + stationarySurprise,
                    reason: "Blind-spot save: \(fused.egoCameras.joined(separator: ", ")) panning while \(stationarySurprise.joined(separator: ", ")) caught surprise",
                    auditDigest: auditDigest
                ) { opened.append(c) }
            } else if !stationaryCalm.isEmpty && fused.cameras.values.contains(where: { $0.gyroRadS >= 0.65 }) {
                if let c = record(
                    relT: rt,
                    category: "ego_vs_scene_disagreement",
                    curiosity: 0.72,
                    cameras: fused.egoCameras + stationaryCalm,
                    reason: "Hard-negative pan pair: \(fused.egoCameras.joined(separator: ", ")) high-gyro pan while \(stationaryCalm.joined(separator: ", ")) confirms static room",
                    auditDigest: auditDigest
                ) { opened.append(c) }
            }
        }

        if !fused.surpriseCameras.isEmpty && fused.totalANEPeople == 0 && fused.totalANEFaces == 0 {
            if let c = record(
                relT: rt,
                category: "ane_jepa_divergence",
                curiosity: min(1.0, 0.55 + 0.45 * fused.envSurpriseScore),
                cameras: fused.surpriseCameras,
                reason: String(format: "V-JEPA surprise (%.2f) with 0 Vision ANE people/faces — non-human object event", fused.envSurpriseScore),
                auditDigest: auditDigest
            ) { opened.append(c) }
        }

        let ent = Self.normalizedEntropy(s1Probs)
        if s1EscalateP >= 0.45 || (ent >= 0.72 && fused.envState != .calm) {
            if let c = record(
                relT: rt,
                category: "high_s1_uncertainty",
                curiosity: min(1.0, max(s1EscalateP, ent)),
                cameras: fused.activeCameras,
                reason: String(format: "System One uncertain (entropy=%.2f, escalate_p=%.2f) — active-learning candidate", ent, s1EscalateP),
                auditDigest: auditDigest
            ) { opened.append(c) }
        }

        if policyVerdict.hasPrefix("DENIED") {
            if let c = record(
                relT: rt,
                category: "policy_gate_conflict",
                curiosity: 0.88,
                cameras: fused.surpriseCameras.isEmpty ? fused.activeCameras : fused.surpriseCameras,
                reason: "Deterministic Policy Gate blocked alert (\(policyVerdict)) — policy edge case",
                auditDigest: auditDigest
            ) { opened.append(c) }
        }

        return opened
    }

    public func writeJSONL(to directory: URL) throws {
        guard !clips.isEmpty else { return }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys]
        var lines: [String] = []
        for clip in clips {
            let data = try enc.encode(clip)
            if let s = String(data: data, encoding: .utf8) {
                lines.append(s)
            }
        }
        let url = directory.appendingPathComponent("interesting_clips.jsonl")
        try (lines.joined(separator: "\n") + "\n").write(to: url, atomically: true, encoding: .utf8)
    }
}
