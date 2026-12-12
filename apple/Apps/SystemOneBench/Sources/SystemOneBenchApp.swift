import ArkavoCognitionCore
import CoreML
import SwiftUI

/// Times whole System One decisions (prompt building, tokenization, inference, decoding) for every staged pack,
/// prints one JSON report to the console, and exits.
@main
struct SystemOneBenchApp: App {
    var body: some Scene {
        WindowGroup {
            Text("System One bench running. Results go to the console.")
                .padding()
                .task {
                    UIApplication.shared.isIdleTimerDisabled = true
                    let report = await Task.detached { await Bench.run() }.value
                    print("BENCH_BEGIN\n\(report)\nBENCH_END")
                    exit(0)
                }
        }
    }
}

enum Bench {
    struct Question: Decodable {
        struct Option: Decodable { let id: String; let text: String }
        let key: String
        let primitive: SystemOnePrimitive
        let text: String
        let options: [Option]
    }
    struct Cases: Decodable {
        struct Request: Decodable { let request_id: String; let questions: [Question] }
        let requests: [Request]
    }

    static func run() async -> String {
        do {
            let data = Bundle.main.bundleURL.appendingPathComponent("BenchData")
            let requests = try loadRequests(data.appendingPathComponent("cases.json"))
            var packs: [[String: Any]] = []
            for name in try FileManager.default.contentsOfDirectory(atPath: data.appendingPathComponent("packs").path).sorted() {
                let directory = data.appendingPathComponent("packs/\(name)")
                packs.append(try await measure(name: name, directory: directory, requests: requests))
            }
            let report: [String: Any] = [
                "machine": machine(), "os_version": ProcessInfo.processInfo.operatingSystemVersionString,
                "configuration": "Release", "packs": packs,
            ]
            return String(decoding: try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]), as: UTF8.self)
        } catch {
            return "{\"error\": \"\(error)\"}"
        }
    }

    private static func loadRequests(_ url: URL) throws -> [SystemOneRequest] {
        let data = try Data(contentsOf: url)
        guard case .object(let root) = try SystemOneJSONValue.parse(data: data), case .array(let rows)? = root["requests"] else {
            throw CocoaError(.fileReadCorruptFile)
        }
        return try zip(JSONDecoder().decode(Cases.self, from: data).requests, rows).map { request, row in
            guard case .object(let r) = row, let o = r["observation"] else { throw CocoaError(.fileReadCorruptFile) }
            return SystemOneRequest(
                requestID: request.request_id,
                observation: try .fromJSONValue(o),
                questions: request.questions.map { q in
                    SystemOneQuestion(
                        key: q.key, questionText: q.text,
                        options: q.options.map { SystemOneOption(id: $0.id, text: $0.text) }, primitive: q.primitive)
                }
            )
        }
    }

    private static func measure(name: String, directory: URL, requests: [SystemOneRequest]) async throws -> [String: Any] {
        let clock = ContinuousClock()
        let loadStart = clock.now
        let engine = try CoreMLSinglePassEngine(packDirectory: directory)
        let loadMs = milliseconds(clock.now - loadStart)
        let thermalStart = thermal()
        for r in requests.prefix(20) { _ = try await engine.decideBatch(request: r) }

        var total: [Double] = []
        for r in requests {
            let t = clock.now
            _ = try await engine.decideBatch(request: r)
            total.append(milliseconds(clock.now - t))
        }
        // A game decides now and then, and a call after a pause is slower than a back-to-back one.
        let spacing = Duration.milliseconds(250)
        var spaced: [Double] = []
        for r in requests.prefix(100) {
            let t = clock.now
            _ = try await engine.decideBatch(request: r)
            spaced.append(milliseconds(clock.now - t))
            try await Task.sleep(until: t + spacing, clock: clock)
        }
        // Prompt building alone, to show what Swift adds on top of the model.
        let tokenizer = try WordPieceTokenizer(vocabURL: directory.appendingPathComponent("vocab.txt"))
        var prompt: [Double] = []
        for r in requests {
            let t = clock.now
            let builder = SinglePassPromptBuilder(tokenizer: tokenizer, observation: r.observation, maxTokens: engine.seqLen)
            for q in r.questions { _ = try builder.build(q) }
            prompt.append(milliseconds(clock.now - t))
        }
        return [
            "pack": name, "model": engine.modelID, "compute_units": engine.backendName, "load_ms": round2(loadMs),
            "decisions": requests.count, "whole_decision": summary(total),
            "whole_decision_every_250ms": summary(spaced), "spaced_decisions": spaced.count,
            // Far above any normal decision; probably another process using the Neural Engine.
            "stalls_over_50ms": (total + spaced).filter { $0 > 50 }.count, "prompt_only": summary(prompt),
            "thermal_start": thermalStart, "thermal_end": thermal(), "memory_mib": round2(footprintMiB()),
        ]
    }

    private static func summary(_ values: [Double]) -> [String: Double] {
        let s = values.sorted()
        func q(_ p: Double) -> Double { round2(s[min(s.count - 1, Int(Double(s.count) * p))]) }
        return ["p50_ms": q(0.5), "p95_ms": q(0.95), "p99_ms": q(0.99), "max_ms": round2(s.last!)]
    }

    private static func round2(_ v: Double) -> Double { (v * 100).rounded() / 100 }

    private static func milliseconds(_ d: Duration) -> Double {
        Double(d.components.seconds) * 1e3 + Double(d.components.attoseconds) / 1e15
    }

    private static func thermal() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }

    private static func footprintMiB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let ok = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return ok == KERN_SUCCESS ? Double(info.phys_footprint) / 1_048_576 : -1
    }

    private static func machine() -> String {
        var s = utsname()
        uname(&s)
        return withUnsafeBytes(of: &s.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
    }
}
