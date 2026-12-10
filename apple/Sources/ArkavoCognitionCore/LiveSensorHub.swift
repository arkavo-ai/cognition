import CoreML
import Foundation
@preconcurrency import Network
import os.log
import ArkavoSensorStream

/// Live per-camera view model published to SwiftUI on the MainActor.
public struct LiveCameraFeed: Identifiable, Sendable {
    public let id: String
    public var label: String
    public var connected: Bool
    public var latestJPEG: Data?
    public var snapshot: CameraSnapshot?
    public var camFrames: Int = 0
    public var imuSamples: Int = 0
    public var audioChunks: Int = 0
    public var lastSeenWallT: Double = 0
}

/// One scrolling row in the Policy Gate cryptographic audit log.
public struct PolicyAuditEntry: Identifiable, Sendable {
    public let id: Int
    public let timestamp: Date
    public let envState: FusedEnvState
    public let s1Choice: String
    public let executedAction: String
    public let policyVerdict: String
    public let auditDigest: String
    public let s1LatencyMs: Double
}

/// Native Apple Silicon Multi-Camera Perception Hub (`Network.framework` + Core ML ANE/GPU).
///
/// Replaces Python `live_vjepa_demo.py` + `live_dashboard.py` with 100% native Swift 6:
/// - Discovers all `_arkavo-sensor._tcp` iPhones & iPads simultaneously via `NWBrowser`.
/// - Streams binary `IMU1` / `CAM1` / `AUD1` / `eventMarker` over `NWConnection` WebSockets.
/// - Runs Meta V-JEPA 2.1 (`CoreMLVJEPAEngine`), IMU-compensated surprise (`OnlineIMUSurpriseDetector`),
///   cross-camera fusion (`EnvironmentStateFuser`), clean-MIT System One (`CoreMLSystemOneEngine` on ANE),
///   `DeterministicPolicyGate`, and `RealTimeDatasetAnalyzer`.
/// - Pushes `0x16` `.perceptionFeedback` JSON back to every connected iOS/iPadOS device in real time.
@MainActor
@Observable
public final class LiveSensorHub {
    public private(set) var isRunning = false
    public private(set) var cameras: [String: LiveCameraFeed] = [:]
    public private(set) var fusedState: FusedEnvironmentState?
    public private(set) var lastS1Decision: SystemOneDecision?
    public private(set) var lastGateVerdict: GateVerdict?
    public private(set) var interestingClips: [InterestingClip] = []
    public private(set) var countsByDataset: [String: Int] = [:]
    public private(set) var auditLog: [PolicyAuditEntry] = []
    public private(set) var vjepaBackend: String = "uninitialized"
    public private(set) var worldModelBackend: String = "uninitialized"
    public private(set) var s1Backend: String = "uninitialized"
    public private(set) var lastWorldModelSurprise: WorldModelSurprise?
    public private(set) var statusMessage: String = "Ready"
    public var quietHoursActive: Bool = false {
        didSet {
            Task { await pipeline.setQuietHours(quietHoursActive) }
        }
    }

    private let pipeline: PerceptionPipelineActor
    private var browser: NWBrowser?
    private var startTask: Task<Void, Never>?
    private var activeClients: [String: DeviceWebSocketClient] = [:]
    private let log = Logger(subsystem: "com.arkavo.cognition", category: "LiveSensorHub")

    public init(
        vjepaModelURL: URL? = nil,
        vjepaComputeUnits: MLComputeUnits = .cpuAndGPU,
        predictorModelURL: URL? = nil,
        predictorComputeUnits: MLComputeUnits = .cpuAndNeuralEngine,
        systemOnePackURL: URL? = nil,
        systemOneComputeUnits: MLComputeUnits = .cpuAndNeuralEngine,
        allowRemotePolicyControl: Bool = false
    ) {
        self.pipeline = PerceptionPipelineActor(
            vjepaModelURL: vjepaModelURL,
            vjepaComputeUnits: vjepaComputeUnits,
            predictorModelURL: predictorModelURL,
            predictorComputeUnits: predictorComputeUnits,
            systemOnePackURL: systemOnePackURL,
            systemOneComputeUnits: systemOneComputeUnits,
            allowRemotePolicyControl: allowRemotePolicyControl
        )
    }

    /// Starts Core ML engines and Bonjour discovery of all nearby Arkavo sensor cameras.
    public func start() {
        guard !isRunning else { return }
        isRunning = true
        statusMessage = "Loading Core ML engines…"

        startTask?.cancel()
        startTask = Task { [weak self] in
            guard let self else { return }
            let backends = await self.pipeline.warmUp()
            guard self.isRunning, !Task.isCancelled else { return }
            self.vjepaBackend = backends.vjepa
            self.worldModelBackend = backends.worldModel
            self.s1Backend = backends.systemOne
            self.statusMessage = "Discovering _arkavo-sensor._tcp cameras via Bonjour…"
            self.startBonjourBrowser()
        }
    }

    public func stop() {
        isRunning = false
        startTask?.cancel()
        startTask = nil
        browser?.cancel()
        browser = nil
        for (_, client) in activeClients {
            Task { await client.disconnect() }
        }
        activeClients.removeAll()
        statusMessage = "Stopped"
    }

    /// Connects directly to a known host/port (useful for loopback tests or manual LAN IP).
    public func connectDirect(host: String, port: UInt16, label: String) {
        let camID = Self.slugify(label)
        guard activeClients[camID] == nil else { return }
        let encodedHost = host.contains("%")
            ? host.replacingOccurrences(of: "%", with: "%25")
            : host
        let formattedHost = (encodedHost.contains(":") && !encodedHost.hasPrefix("["))
            ? "[\(encodedHost)]"
            : encodedHost
        guard let wsURL = URL(string: "ws://\(formattedHost):\(port)/") else {
            log.error("connectDirect: invalid host '\(host, privacy: .public)'")
            statusMessage = "Invalid host: \(host)"
            return
        }
        if cameras[camID] == nil {
            cameras[camID] = LiveCameraFeed(id: camID, label: label, connected: false)
        }
        let endpoint = NWEndpoint.url(wsURL)
        let client = DeviceWebSocketClient(
            camID: camID,
            label: label,
            endpoint: endpoint,
            pipeline: pipeline
        ) { [weak self] event in
            Task { @MainActor [weak self] in
                self?.handleClientEvent(event)
            }
        }
        activeClients[camID] = client
        Task {
            _ = await pipeline.warmUp()
            await client.connect()
        }
    }

    /// Exports `interesting_clips.jsonl` and `curation_summary.json` for offline dataset training.
    public func exportCuration(to directory: URL) async throws {
        try await pipeline.exportCuration(to: directory)
    }

    private func startBonjourBrowser() {
        let params = NWParameters.tcp
        params.includePeerToPeer = true
        let browser = NWBrowser(
            for: .bonjour(type: LiveMotionPublisher.bonjourServiceType, domain: nil),
            using: params
        )
        browser.browseResultsChangedHandler = { [weak self] results, _ in
            Task { @MainActor [weak self] in
                self?.reconcileDiscoveredEndpoints(results)
            }
        }
        browser.stateUpdateHandler = { [weak self] state in
            Task { @MainActor [weak self] in
                if case .failed(let err) = state {
                    self?.statusMessage = "Bonjour error: \(err.localizedDescription)"
                }
            }
        }
        browser.start(queue: .global(qos: .userInitiated))
        self.browser = browser
    }

    private func reconcileDiscoveredEndpoints(_ results: Set<NWBrowser.Result>) {
        var seenIDs = Set<String>()
        for result in results {
            guard case .service(let name, _, _, _) = result.endpoint else { continue }
            let camID = Self.slugify(name)
            seenIDs.insert(camID)

            if activeClients[camID] == nil {
                log.info("Discovered Arkavo sensor device: \(name, privacy: .public) (\(camID, privacy: .public))")
                if cameras[camID] == nil {
                    cameras[camID] = LiveCameraFeed(
                        id: camID,
                        label: name,
                        connected: false,
                        latestJPEG: nil,
                        snapshot: nil
                    )
                }
                let client = DeviceWebSocketClient(
                    camID: camID,
                    label: name,
                    endpoint: result.endpoint,
                    pipeline: pipeline
                ) { [weak self] event in
                    Task { @MainActor [weak self] in
                        self?.handleClientEvent(event)
                    }
                }
                activeClients[camID] = client
                Task { await client.connect() }
            }
        }
        statusMessage = activeClients.isEmpty
            ? "Scanning Bonjour (_arkavo-sensor._tcp)…"
            : "Connected to \(activeClients.count) device(s) • \(vjepaBackend) + \(s1Backend)"
    }

    private func handleClientEvent(_ event: ClientHubEvent) {
        switch event {
        case .connected(let camID, let label):
            guard activeClients[camID] != nil else { return }
            var feed = cameras[camID] ?? LiveCameraFeed(id: camID, label: label, connected: true)
            feed.connected = true
            feed.lastSeenWallT = ProcessInfo.processInfo.systemUptime
            cameras[camID] = feed
            statusMessage = "Live: \(cameras.values.filter(\.connected).count) camera(s) streaming"

        case .disconnected(let camID):
            cameras[camID]?.connected = false
            activeClients.removeValue(forKey: camID)
            Task { await pipeline.removeCamera(camID) }

        case .quietHoursToggled(let enabled):
            if quietHoursActive != enabled {
                quietHoursActive = enabled
            }

        case .imuTick(let camID):
            cameras[camID]?.imuSamples += 1

        case .audioTick(let camID):
            cameras[camID]?.audioChunks += 1

        case .frameProcessed(let update):
            guard activeClients[update.camID] != nil else { return }
            var feed = cameras[update.camID] ?? LiveCameraFeed(id: update.camID, label: update.label, connected: true)
            feed.latestJPEG = update.jpegData
            feed.snapshot = update.snapshot
            feed.camFrames += 1
            feed.lastSeenWallT = update.snapshot.wallT
            cameras[update.camID] = feed

            self.fusedState = update.fused
            self.lastS1Decision = update.s1Decision
            self.lastGateVerdict = update.gateVerdict
            if let wm = update.worldModelSurprise {
                self.lastWorldModelSurprise = wm
            }
            self.interestingClips = update.allClips
            self.countsByDataset = update.countsByDataset
            if let entry = update.auditEntry {
                self.auditLog.insert(entry, at: 0)
                if self.auditLog.count > 60 {
                    self.auditLog.removeLast(self.auditLog.count - 60)
                }
            }
        }
    }

    private static func slugify(_ name: String) -> String {
        let lower = name.lowercased()
        let allowed = lower.map { c -> Character in
            (c.isLetter || c.isNumber) ? c : "-"
        }
        return String(allowed).trimmingCharacters(in: CharacterSet(charactersIn: "-"))
    }
}

// MARK: - Internal Pipeline Types & Actors

private struct ProcessedFrameUpdate: Sendable {
    let camID: String
    let label: String
    let jpegData: Data
    let snapshot: CameraSnapshot
    let fused: FusedEnvironmentState
    let s1Decision: SystemOneDecision
    let gateVerdict: GateVerdict
    let worldModelSurprise: WorldModelSurprise?
    let allClips: [InterestingClip]
    let countsByDataset: [String: Int]
    let auditEntry: PolicyAuditEntry?
    let feedbackJSON: Data
}

private enum ClientHubEvent: Sendable {
    case connected(camID: String, label: String)
    case disconnected(camID: String)
    case quietHoursToggled(Bool)
    case imuTick(camID: String)
    case audioTick(camID: String)
    case frameProcessed(ProcessedFrameUpdate)
}

private struct IMUWindowSample {
    let wallT: Double
    let gyroMag: Double
    let accelMag: Double
}

private struct CameraDeviceState {
    let detector = OnlineIMUSurpriseDetector()
    var imuWindow: [IMUWindowSample] = []
    var lastFrameWallT: Double = 0
    var smoothedFPS: Double = 0
    var audioRMS: Double = 0
    var anePeople: Int = 0
    var aneFaces: Int = 0
    var aneMs: Double = 0
}

private actor PerceptionPipelineActor {
    private let vjepaURL: URL?
    private let vjepaComputeUnits: MLComputeUnits
    private let predictorURL: URL?
    private let predictorComputeUnits: MLComputeUnits
    private let systemOnePackURL: URL?
    private let systemOneComputeUnits: MLComputeUnits
    private let allowRemotePolicyControl: Bool

    private var vjepaEngine: CoreMLVJEPAEngine?
    private var worldModelPredictor: CoreMLFutureStatePredictor?
    private var s1Engine: CoreMLSystemOneEngine?
    private let fuser = EnvironmentStateFuser()
    private let gate = DeterministicPolicyGate()
    private let analyzer = RealTimeDatasetAnalyzer()

    private var devices: [String: CameraDeviceState] = [:]
    private var activeCameraIDs: Set<String> = []
    private var quietHoursActive = false
    private var auditSeq = 0
    private var lastS1WallT: Double = 0
    private var cachedS1 = SystemOneDecision(
        key: "attention_action",
        choice: "ignore",
        optionProbs: ["ignore": 0.9, "log_event": 0.05, "notify_user": 0.03, "escalate_s2": 0.02],
        escalateP: 0.05,
        latencyMs: 0,
        backend: "heuristic-fallback"
    )

    init(
        vjepaModelURL: URL?,
        vjepaComputeUnits: MLComputeUnits,
        predictorModelURL: URL?,
        predictorComputeUnits: MLComputeUnits,
        systemOnePackURL: URL?,
        systemOneComputeUnits: MLComputeUnits,
        allowRemotePolicyControl: Bool = false
    ) {
        self.vjepaURL = vjepaModelURL
        self.vjepaComputeUnits = vjepaComputeUnits
        self.predictorURL = predictorModelURL
        self.predictorComputeUnits = predictorComputeUnits
        self.systemOnePackURL = systemOnePackURL
        self.systemOneComputeUnits = systemOneComputeUnits
        self.allowRemotePolicyControl = allowRemotePolicyControl
    }

    func warmUp() async -> (vjepa: String, worldModel: String, systemOne: String) {
        if vjepaEngine == nil {
            vjepaEngine = try? CoreMLVJEPAEngine(
                modelURL: vjepaURL,
                computeUnits: vjepaComputeUnits
            )
        }
        if worldModelPredictor == nil, let predURL = predictorURL, FileManager.default.fileExists(atPath: predURL.path) {
            worldModelPredictor = try? CoreMLFutureStatePredictor(
                modelOrPackURL: predURL,
                computeUnits: predictorComputeUnits
            )
        }
        if s1Engine == nil, let pack = systemOnePackURL, FileManager.default.fileExists(atPath: pack.path) {
            s1Engine = try? CoreMLSystemOneEngine(
                packDirectory: pack,
                computeUnits: systemOneComputeUnits
            )
        }
        return (
            vjepa: vjepaEngine?.backendName ?? "vision-ane-fallback",
            worldModel: worldModelPredictor?.backendName ?? "online-imu-heuristic",
            systemOne: s1Engine?.backendName ?? "heuristic-fallback"
        )
    }

    func setQuietHours(_ active: Bool) {
        quietHoursActive = active
    }

    func registerCamera(_ camID: String) {
        activeCameraIDs.insert(camID)
    }

    func removeCamera(_ camID: String) async {
        activeCameraIDs.remove(camID)
        devices.removeValue(forKey: camID)
        fuser.removeCamera(camID)
        await vjepaEngine?.resetCamera(camID)
        await worldModelPredictor?.resetCamera(camID)
    }

    func recordIMU(camID: String, sample: IMUSample) async {
        guard activeCameraIDs.contains(camID) else { return }
        let now = ProcessInfo.processInfo.systemUptime
        let g = sample.rotationRate
        let a = sample.userAcceleration
        let gMag = sqrt(Double(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]))
        let aMag = sqrt(Double(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]))
        var state = devices[camID] ?? CameraDeviceState()
        state.imuWindow.append(IMUWindowSample(wallT: now, gyroMag: gMag, accelMag: aMag))
        let cutoff = now - 0.6
        if state.imuWindow.count > 120 {
            state.imuWindow.removeAll { $0.wallT < cutoff }
        }
        devices[camID] = state
        if let predictor = worldModelPredictor {
            await predictor.recordIMU(camID: camID, sample: IMUKinematicSample(from: sample))
        }
    }

    func recordAudio(camID: String, chunk: AudioChunkSample) {
        var sumSq = 0.0
        var count = 0
        switch chunk.format {
        case .pcmInt16LE:
            count = chunk.payload.count / 2
            guard count > 0 else { return }
            chunk.payload.withUnsafeBytes { raw in
                let ptr = raw.bindMemory(to: Int16.self)
                for i in 0..<min(count, ptr.count) {
                    let f = Double(Int16(littleEndian: ptr[i])) / 32768.0
                    sumSq += f * f
                }
            }
        case .pcmFloat32LE:
            count = chunk.payload.count / 4
            guard count > 0 else { return }
            chunk.payload.withUnsafeBytes { raw in
                let ptr = raw.bindMemory(to: Float.self)
                for i in 0..<min(count, ptr.count) {
                    let f = Double(ptr[i])
                    sumSq += f * f
                }
            }
        }
        var state = devices[camID] ?? CameraDeviceState()
        state.audioRMS = sqrt(sumSq / Double(max(1, count)))
        devices[camID] = state
    }

    func recordMarker(camID: String, marker: SessionEventMarker) -> Bool? {
        var state = devices[camID] ?? CameraDeviceState()
        if marker.label == "ane_vision",
           let note = marker.note,
           let data = note.data(using: .utf8),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            if let p = obj["people"] as? Int { state.anePeople = max(0, min(64, p)) }
            if let f = obj["faces"] as? Int { state.aneFaces = max(0, min(64, f)) }
            if let m = obj["ms"] as? Double, m.isFinite { state.aneMs = max(0, min(10_000, m)) }
            devices[camID] = state
            return nil
        }
        // Policy authority stays local to the Hub by default; untrusted LAN peers cannot flip
        // Quiet Hours unless explicitly opted in via `allowRemotePolicyControl`.
        guard allowRemotePolicyControl else { return nil }
        if marker.label == "policy_quiet_hours_on" {
            quietHoursActive = true
            return true
        }
        if marker.label == "policy_quiet_hours_off" {
            quietHoursActive = false
            return false
        }
        return nil
    }

    func processCameraFrame(camID: String, label: String, frame: CameraFrameSample) async throws -> ProcessedFrameUpdate? {
        guard activeCameraIDs.contains(camID) else { return nil }
        let tStart = ProcessInfo.processInfo.systemUptime
        let engine: CoreMLVJEPAEngine
        if let existing = vjepaEngine {
            engine = existing
        } else {
            let fallback = try CoreMLVJEPAEngine(modelURL: nil)
            vjepaEngine = fallback
            engine = fallback
        }
        let encoded = try await engine.encodeJPEG(frame.payload, camID: camID)
        // Re-check after suspension so a camera removed mid-encode is never resurrected in fuser/devices.
        guard activeCameraIDs.contains(camID) else { return nil }

        // Optional learned Core ML ShiftEquivariantPredictor (runs ~0.06 ms on ANE)
        var wmSurprise: WorldModelSurprise?
        if let predictor = worldModelPredictor {
            wmSurprise = try? await predictor.evaluateStep(
                camID: camID,
                t: frame.t,
                embedding: encoded.pooledEmbedding
            )
            guard activeCameraIDs.contains(camID) else { return nil }
        }

        var dev = devices[camID] ?? CameraDeviceState()
        let cutoff = tStart - 0.6
        dev.imuWindow.removeAll { $0.wallT < cutoff }
        let gyroRMS: Double
        let accelRMS: Double
        if !dev.imuWindow.isEmpty {
            let n = Double(dev.imuWindow.count)
            gyroRMS = sqrt(dev.imuWindow.reduce(0.0) { $0 + $1.gyroMag * $1.gyroMag } / n)
            accelRMS = sqrt(dev.imuWindow.reduce(0.0) { $0 + $1.accelMag * $1.accelMag } / n)
        } else {
            gyroRMS = 0
            accelRMS = 0
        }

        let sur = dev.detector.update(
            globalEmbedding: encoded.pooledEmbedding,
            spatialBlocks: encoded.spatialBlocks,
            gyroRMS: gyroRMS,
            accelRMS: accelRMS
        )

        let now = ProcessInfo.processInfo.systemUptime
        let fps: Double
        if dev.lastFrameWallT > 0 {
            let dt = max(0.001, now - dev.lastFrameWallT)
            let inst = 1.0 / dt
            fps = dev.smoothedFPS > 0 ? (0.75 * dev.smoothedFPS + 0.25 * inst) : inst
        } else {
            fps = 0
        }
        dev.lastFrameWallT = now
        dev.smoothedFPS = fps
        devices[camID] = dev

        let e2eMs = (now - tStart) * 1000.0
        let snap = CameraSnapshot(
            camID: camID,
            label: label,
            t: frame.t,
            wallT: now,
            state: sur.state,
            surpriseScore: sur.surpriseScore,
            visualDelta: sur.visualDelta,
            imuExplained: sur.imuExplained,
            residual: sur.residual,
            gyroRadS: gyroRMS,
            accelG: accelRMS,
            audioRMS: dev.audioRMS,
            encodeMs: encoded.encodeMs,
            e2eMs: e2eMs,
            fps: fps,
            heatmap: sur.heatmap,
            peakRow: sur.peakRow,
            peakCol: sur.peakCol,
            anePeople: dev.anePeople,
            aneFaces: dev.aneFaces,
            aneMs: dev.aneMs,
            hasIMU: !dev.imuWindow.isEmpty
        )

        let fused = fuser.update(snap)

        // Run Core ML System One on Apple Neural Engine (on non-calm events or every 1.0s)
        let shouldRunS1 = (fused.envState == .surprise || fused.envState == .corroboratedSurprise || (now - lastS1WallT) >= 1.0)
        if shouldRunS1 {
            lastS1WallT = now
            if let s1Engine {
                if let dec = try? await s1Engine.decideAttentionAction(premise: fused.summaryText) {
                    cachedS1 = dec
                }
            } else {
                let choice: String
                switch fused.envState {
                case .corroboratedSurprise: choice = "notify_user"
                case .surprise: choice = (fused.envSurpriseScore >= 0.72) ? "notify_user" : "log_event"
                case .egoMotion, .calm: choice = "ignore"
                }
                cachedS1 = SystemOneDecision(
                    key: "attention_action",
                    choice: choice,
                    optionProbs: [
                        "ignore": choice == "ignore" ? 0.85 : 0.05,
                        "log_event": choice == "log_event" ? 0.80 : 0.08,
                        "notify_user": choice == "notify_user" ? 0.82 : 0.05,
                        "escalate_s2": 0.02,
                    ],
                    escalateP: fused.corroborated ? 0.55 : 0.08,
                    latencyMs: 0.05,
                    backend: "heuristic-fallback"
                )
            }
        }

        // Evaluate Deterministic Policy Gate (authority strictly outside neural models)
        auditSeq += 1
        let gateReq = PolicyDecisionRequest(
            sessionID: "native-mac-hub",
            sequence: auditSeq,
            key: cachedS1.key,
            effect: "advisory_to_deterministic_code",
            offeredOptions: ["ignore", "log_event", "notify_user", "escalate_s2"],
            deadlineMs: 200,
            untrustedTexts: [label] + fused.activeCameras + [fused.summaryText]
        )
        let proposedAction: String
        if fused.envState == .corroboratedSurprise || (fused.envState == .surprise && fused.envSurpriseScore >= 0.65) {
            proposedAction = (cachedS1.choice == "ignore") ? "notify_user" : cachedS1.choice
        } else {
            proposedAction = cachedS1.choice
        }
        let proposal = ProposedDecision(
            key: cachedS1.key,
            modelID: cachedS1.backend,
            modelVersion: "coreml-v1",
            optionProbs: cachedS1.optionProbs,
            choice: proposedAction,
            latencyUs: Int(cachedS1.latencyMs * 1000.0)
        )
        let verdict = gate.evaluate(
            request: gateReq,
            proposal: proposal,
            context: PolicyContext(quietHoursActive: quietHoursActive)
        )

        analyzer.analyze(
            fused: fused,
            s1Probs: cachedS1.optionProbs,
            s1EscalateP: cachedS1.escalateP,
            policyVerdict: verdict.policyVerdict,
            auditDigest: verdict.auditDigest
        )

        let auditEntry: PolicyAuditEntry?
        if fused.envState != .calm || !verdict.allowed || auditSeq % 15 == 1 {
            auditEntry = PolicyAuditEntry(
                id: auditSeq,
                timestamp: Date(),
                envState: fused.envState,
                s1Choice: cachedS1.choice,
                executedAction: verdict.executedAction,
                policyVerdict: verdict.policyVerdict,
                auditDigest: verdict.auditDigest,
                s1LatencyMs: cachedS1.latencyMs
            )
        } else {
            auditEntry = nil
        }

        let peerSurprises = fused.surpriseCameras.filter { $0 != label }
        let peerAlert = peerSurprises.isEmpty ? nil : peerSurprises.joined(separator: ", ")

        var feedbackPayload: [String: Any] = [
            "t": snap.t,
            "state": snap.state.rawValue,
            "surprise_score": snap.surpriseScore,
            "visual_delta": snap.visualDelta,
            "imu_explained": snap.imuExplained,
            "residual": snap.residual,
            "gyro_rad_s": snap.gyroRadS,
            "accel_g": snap.accelG,
            "audio_rms": snap.audioRMS,
            "encode_ms": snap.encodeMs,
            "e2e_ms": snap.e2eMs,
            "fps": snap.fps,
            "s1_action": cachedS1.choice,
            "s1_escalate_p": cachedS1.escalateP,
            "s1_ms": cachedS1.latencyMs,
            "executed_action": verdict.executedAction,
            "policy_verdict": verdict.policyVerdict,
            "quiet_hours": quietHoursActive,
            "audit_digest": verdict.auditDigest,
            "heatmap": snap.heatmap,
            "peak_cell": [snap.peakRow, snap.peakCol],
            "env_state": fused.envState.rawValue,
            "env_corroborated": fused.corroborated,
            "env_cameras": fused.activeCameras.count,
            "interesting_clips": analyzer.clips.count,
            "backend": "\(encoded.backend)+\(cachedS1.backend)",
        ]
        if let peerAlert {
            feedbackPayload["env_peer_alert"] = peerAlert
        }
        if let wm = wmSurprise {
            feedbackPayload["wm_actual_l2"] = wm.actualL2
            feedbackPayload["wm_expected_err"] = wm.expectedErr
            feedbackPayload["wm_surprise_ratio"] = wm.normalizedRatio
            feedbackPayload["wm_gain_vs_persistence"] = wm.gainVsPersistence
            feedbackPayload["wm_latency_ms"] = wm.latencyMs
            feedbackPayload["wm_backend"] = wm.backend
        }
        let feedbackJSON = (try? JSONSerialization.data(withJSONObject: feedbackPayload, options: [.sortedKeys])) ?? Data()

        return ProcessedFrameUpdate(
            camID: camID,
            label: label,
            jpegData: frame.payload,
            snapshot: snap,
            fused: fused,
            s1Decision: cachedS1,
            gateVerdict: verdict,
            worldModelSurprise: wmSurprise,
            allClips: analyzer.clips,
            countsByDataset: analyzer.countsByDataset,
            auditEntry: auditEntry,
            feedbackJSON: feedbackJSON
        )
    }

    func exportCuration(to directory: URL) throws {
        try analyzer.writeJSONL(to: directory)
        let summary: [String: Any] = [
            "total_clips": analyzer.clips.count,
            "counts_by_dataset": analyzer.countsByDataset,
            "vjepa_backend": vjepaEngine?.backendName ?? "none",
            "world_model_backend": worldModelPredictor?.backendName ?? "online-imu-heuristic",
            "system_one_backend": s1Engine?.backendName ?? "none",
        ]
        let data = try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: directory.appendingPathComponent("curation_summary.json"))
    }
}

private actor DeviceWebSocketClient {
    private let camID: String
    private let label: String
    private let endpoint: NWEndpoint
    private let pipeline: PerceptionPipelineActor
    private let onEvent: @Sendable (ClientHubEvent) -> Void

    private var connection: NWConnection?
    private var feedbackSeq: UInt32 = 0
    private var pendingFrame: CameraFrameSample?
    private var frameWorkerTask: Task<Void, Never>?
    private var stopped = false

    init(
        camID: String,
        label: String,
        endpoint: NWEndpoint,
        pipeline: PerceptionPipelineActor,
        onEvent: @escaping @Sendable (ClientHubEvent) -> Void
    ) {
        self.camID = camID
        self.label = label
        self.endpoint = endpoint
        self.pipeline = pipeline
        self.onEvent = onEvent
    }

    func connect() {
        let params = NWParameters.tcp
        params.includePeerToPeer = !Self.isLoopbackEndpoint(endpoint)
        let wsOptions = NWProtocolWebSocket.Options()
        wsOptions.autoReplyPing = true
        params.defaultProtocolStack.applicationProtocols.insert(wsOptions, at: 0)

        let conn = NWConnection(to: endpoint, using: params)
        self.connection = conn

        conn.stateUpdateHandler = { [weak self] state in
            Task { await self?.handleStateChange(state) }
        }
        conn.start(queue: .global(qos: .userInitiated))
    }

    func disconnect() {
        stopped = true
        pendingFrame = nil
        frameWorkerTask?.cancel()
        frameWorkerTask = nil
        connection?.cancel()
        connection = nil
    }

    private func handleStateChange(_ state: NWConnection.State) async {
        switch state {
        case .ready:
            guard !stopped else { return }
            await pipeline.registerCamera(camID)
            guard !stopped else {
                await pipeline.removeCamera(camID)
                return
            }
            sendEnvelope(LiveEnvelope(type: .pairRequest, seq: 1, payload: Data()))
            onEvent(.connected(camID: camID, label: label))
            receiveLoop()
        case .failed, .cancelled:
            if !stopped {
                stopped = true
                pendingFrame = nil
                frameWorkerTask?.cancel()
                frameWorkerTask = nil
                onEvent(.disconnected(camID: camID))
            }
        default:
            break
        }
    }

    private func receiveLoop() {
        guard let conn = connection, !stopped else { return }
        conn.receiveMessage { [weak self] data, _, _, error in
            Task {
                guard let self else { return }
                if let data {
                    await self.handleBinaryMessage(data)
                }
                if error == nil {
                    await self.receiveLoop()
                } else {
                    await self.handleError()
                }
            }
        }
    }

    private func handleError() {
        guard !stopped else { return }
        stopped = true
        pendingFrame = nil
        frameWorkerTask?.cancel()
        frameWorkerTask = nil
        connection?.cancel()
        connection = nil
        onEvent(.disconnected(camID: camID))
    }

    private func handleBinaryMessage(_ data: Data) async {
        guard let env = try? LiveEnvelope.decode(data) else { return }
        switch env.type {
        case .imuSample:
            if let sample = try? SensorStreamCodec.decodeIMUFrameBody(env.payload) {
                await pipeline.recordIMU(camID: camID, sample: sample)
                onEvent(.imuTick(camID: camID))
            }

        case .audioChunk:
            if let chunk = try? SensorStreamCodec.decodeAudioChunkBody(env.payload) {
                await pipeline.recordAudio(camID: camID, chunk: chunk)
                onEvent(.audioTick(camID: camID))
            }

        case .eventMarker:
            if let marker = try? JSONDecoder().decode(SessionEventMarker.self, from: env.payload) {
                if let toggled = await pipeline.recordMarker(camID: camID, marker: marker) {
                    onEvent(.quietHoursToggled(toggled))
                }
            }

        case .cameraFrame:
            // Latest-frame wins: overwrite the single pending slot and return immediately so
            // `receiveLoop` never blocks on Core ML inference or builds a TCP latency backlog.
            guard let frame = try? SensorStreamCodec.decodeCameraFrameBody(env.payload) else { return }
            pendingFrame = frame
            if frameWorkerTask == nil {
                frameWorkerTask = Task { [weak self] in
                    await self?.drainPendingFrames()
                }
            }

        case .bye:
            handleError()

        default:
            break
        }
    }

    private func drainPendingFrames() async {
        while !stopped, !Task.isCancelled, let frame = pendingFrame {
            pendingFrame = nil
            if let update = try? await pipeline.processCameraFrame(camID: camID, label: label, frame: frame),
               !stopped, !Task.isCancelled {
                onEvent(.frameProcessed(update))
                if !update.feedbackJSON.isEmpty {
                    feedbackSeq &+= 1
                    sendEnvelope(LiveEnvelope(type: .perceptionFeedback, seq: feedbackSeq, payload: update.feedbackJSON))
                }
            }
        }
        frameWorkerTask = nil
        // Handle a frame that arrived right before clearing frameWorkerTask
        if !stopped, !Task.isCancelled, pendingFrame != nil {
            frameWorkerTask = Task { [weak self] in
                await self?.drainPendingFrames()
            }
        }
    }

    private func sendEnvelope(_ envelope: LiveEnvelope) {
        guard let conn = connection else { return }
        let meta = NWProtocolWebSocket.Metadata(opcode: .binary)
        let ctx = NWConnection.ContentContext(identifier: "arkavo-hub", metadata: [meta])
        conn.send(content: envelope.encoded(), contentContext: ctx, isComplete: true, completion: .contentProcessed { _ in })
    }

    private static func isLoopbackEndpoint(_ endpoint: NWEndpoint) -> Bool {
        switch endpoint {
        case .url(let url):
            let host = (url.host ?? "").lowercased()
            return host == "127.0.0.1" || host == "localhost" || host == "::1" || host == "[::1]"
        case .hostPort(let host, _):
            let raw = "\(host)".lowercased()
            return raw == "127.0.0.1" || raw == "localhost" || raw == "::1"
        default:
            return false
        }
    }
}
