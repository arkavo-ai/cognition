import AppKit
import ArkavoCognitionCore
import CoreML
import SwiftUI

@main
struct PerceptionHubMacApp: App {
    @State private var hub: LiveSensorHub

    init() {
        let env = ProcessInfo.processInfo.environment
        let vjepaURL = Self.resolveURL(
            envKey: "ARKAVO_VJEPA_COREML",
            defaultsKey: "vjepaModelPath"
        )
        let predictorURL = Self.resolveURL(
            envKey: "ARKAVO_WORLD_MODEL_COREML",
            defaultsKey: "worldModelPath"
        )
        let s1URL = Self.resolveURL(
            envKey: "ARKAVO_S1_COREML",
            defaultsKey: "systemOnePackPath"
        )
        let vjepaCU: MLComputeUnits = (env["ARKAVO_VJEPA_ANE"] == "1") ? .cpuAndNeuralEngine : .cpuAndGPU
        _hub = State(initialValue: LiveSensorHub(
            vjepaModelURL: vjepaURL,
            vjepaComputeUnits: vjepaCU,
            predictorModelURL: predictorURL,
            predictorComputeUnits: .cpuAndNeuralEngine,
            systemOnePackURL: s1URL,
            systemOneComputeUnits: .cpuAndNeuralEngine
        ))
    }

    var body: some Scene {
        WindowGroup("Arkavo Perception Hub (Native Core ML)") {
            HubDashboardView(hub: hub)
                .frame(minWidth: 1120, minHeight: 720)
                .onAppear {
                    hub.start()
                }
        }
        .windowStyle(.automatic)
    }

    private static func resolveURL(envKey: String, defaultsKey: String) -> URL? {
        if let raw = ProcessInfo.processInfo.environment[envKey], !raw.isEmpty {
            let u = URL(fileURLWithPath: raw)
            if FileManager.default.fileExists(atPath: u.path) { return u }
        }
        if let saved = UserDefaults.standard.string(forKey: defaultsKey), !saved.isEmpty {
            let u = URL(fileURLWithPath: saved)
            if FileManager.default.fileExists(atPath: u.path) { return u }
        }
        return nil
    }
}
