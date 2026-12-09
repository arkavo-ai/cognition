import AppKit
import ArkavoCognitionCore
import SwiftUI

struct HubDashboardView: View {
    @Bindable var hub: LiveSensorHub
    @State private var exportStatus: String?

    var body: some View {
        VStack(spacing: 0) {
            topHeaderBar
            Divider()
            HSplitView {
                cameraGridPane
                    .frame(minWidth: 640, maxWidth: .infinity, maxHeight: .infinity)
                inspectorPane
                    .frame(minWidth: 380, idealWidth: 420, maxWidth: 500, maxHeight: .infinity)
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private var topHeaderBar: some View {
        HStack(spacing: 16) {
            // Fused Environment State Pill
            HStack(spacing: 8) {
                Circle()
                    .fill(envColor)
                    .frame(width: 11, height: 11)
                Text(hub.fusedState?.envState.rawValue ?? "WAITING")
                    .font(.system(.headline, design: .monospaced).weight(.bold))
                    .foregroundStyle(envColor)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .background(envColor.opacity(0.14), in: Capsule())

            VStack(alignment: .leading, spacing: 2) {
                Text("Arkavo Native Multi-Camera Hub")
                    .font(.headline)
                Text("\(hub.statusMessage)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Spacer()

            // Backend hardware pills
            HStack(spacing: 6) {
                badge(text: hub.vjepaBackend, color: .cyan)
                badge(text: hub.s1Backend, color: .purple)
            }

            // Global Quiet Hours Policy Gate toggle
            Toggle(isOn: $hub.quietHoursActive) {
                Label("Quiet Hours", systemImage: hub.quietHoursActive ? "moon.fill" : "moon")
                    .font(.subheadline.weight(.medium))
            }
            .toggleStyle(.switch)
            .tint(.orange)

            Button {
                exportCuratedDataset()
            } label: {
                Label("Export Clips (\(hub.interestingClips.count))", systemImage: "square.and.arrow.up")
            }
            .disabled(hub.interestingClips.isEmpty)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(.bar)
    }

    private var cameraGridPane: some View {
        ScrollView {
            let feeds = hub.cameras.values.sorted { $0.id < $1.id }
            if feeds.isEmpty {
                ContentUnavailableView(
                    "Scanning Bonjour (_arkavo-sensor._tcp)",
                    systemImage: "video.badge.waveform",
                    description: Text("Launch Arkavo Sensor Demo on your iPhone or iPad on the same LAN. Cameras pair automatically over native Network.framework WebSockets.")
                )
                .frame(maxWidth: .infinity, minHeight: 520)
            } else {
                LazyVGrid(
                    columns: [GridItem(.adaptive(minimum: 340, maximum: 600), spacing: 14)],
                    spacing: 14
                ) {
                    ForEach(feeds) { feed in
                        CameraFeedCard(feed: feed)
                    }
                }
                .padding(14)
            }
        }
    }

    private var inspectorPane: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                systemOneCard
                policyGateCard
                curationFeedCard
                if let exportStatus {
                    Text(exportStatus)
                        .font(.caption.monospaced())
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 4)
                }
            }
            .padding(14)
        }
        .background(Color(nsColor: .controlBackgroundColor).opacity(0.45))
    }

    private var systemOneCard: some View {
        GroupBox {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text("Action:")
                        .foregroundStyle(.secondary)
                    Text(hub.lastS1Decision?.choice ?? "—")
                        .font(.system(.subheadline, design: .monospaced).weight(.bold))
                        .foregroundStyle(.purple)
                    Spacer()
                    if let s1 = hub.lastS1Decision {
                        Text(String(format: "%.1f ms • esc=%.2f", s1.latencyMs, s1.escalateP))
                            .font(.caption.monospaced())
                            .foregroundStyle(.secondary)
                    }
                }

                let orderedKeys = ["ignore", "log_event", "notify_user", "escalate_s2"]
                ForEach(orderedKeys, id: \.self) { key in
                    let prob = hub.lastS1Decision?.optionProbs[key] ?? 0
                    HStack(spacing: 8) {
                        Text(key)
                            .font(.caption.monospaced())
                            .frame(width: 92, alignment: .leading)
                        ProgressView(value: max(0, min(1, prob)))
                            .tint(key == "notify_user" ? .red : (key == "escalate_s2" ? .orange : .purple))
                        Text(String(format: "%3.0f%%", prob * 100))
                            .font(.caption.monospaced())
                            .frame(width: 38, alignment: .trailing)
                    }
                }
            }
            .padding(.top, 4)
        } label: {
            Label("System One (Core ML ANE)", systemImage: "cpu")
                .font(.subheadline.weight(.semibold))
        }
    }

    private var policyGateCard: some View {
        GroupBox {
            VStack(alignment: .leading, spacing: 8) {
                if let verdict = hub.lastGateVerdict {
                    HStack {
                        badge(
                            text: verdict.policyVerdict,
                            color: verdict.allowed ? .green : .orange
                        )
                        Spacer()
                        Text("exec: \(verdict.executedAction)")
                            .font(.caption.monospaced().weight(.semibold))
                    }
                    Text(verdict.auditDigest)
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                } else {
                    Text("Awaiting first gated decision…")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                Divider()

                ForEach(hub.auditLog.prefix(8)) { entry in
                    HStack(spacing: 6) {
                        Text(entry.policyVerdict)
                            .font(.system(size: 10, design: .monospaced).weight(.semibold))
                            .foregroundStyle(entry.policyVerdict.hasPrefix("ALLOW") ? .green : .orange)
                        Text(entry.executedAction)
                            .font(.system(size: 10, design: .monospaced))
                        Spacer()
                        Text(String(entry.auditDigest.prefix(16)))
                            .font(.system(size: 9, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                }
            }
            .padding(.top, 4)
        } label: {
            Label("Deterministic Policy Gate", systemImage: "checkmark.shield")
                .font(.subheadline.weight(.semibold))
        }
    }

    private var curationFeedCard: some View {
        GroupBox {
            VStack(alignment: .leading, spacing: 8) {
                if !hub.countsByDataset.isEmpty {
                    ForEach(hub.countsByDataset.sorted(by: { $0.key < $1.key }), id: \.key) { ds, cnt in
                        HStack {
                            Text(ds)
                                .font(.caption.monospaced())
                            Spacer()
                            Text("\(cnt)")
                                .font(.caption.monospaced().weight(.bold))
                                .padding(.horizontal, 6)
                                .padding(.vertical, 1)
                                .background(Color.accentColor.opacity(0.18), in: Capsule())
                        }
                    }
                    Divider()
                }

                if hub.interestingClips.isEmpty {
                    Text("No interesting dataset clips flagged yet. Move in front of both cameras, pan one device, or toggle Quiet Hours during surprise.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(hub.interestingClips.suffix(10).reversed()) { clip in
                        VStack(alignment: .leading, spacing: 2) {
                            HStack {
                                Text(clip.clipID)
                                    .font(.caption2.monospaced().weight(.bold))
                                Text(clip.recommendedDataset)
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.cyan)
                                Spacer()
                                Text(String(format: "c=%.2f", clip.curiosityScore))
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.orange)
                            }
                            Text(clip.reason)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                                .lineLimit(2)
                        }
                        .padding(.vertical, 2)
                    }
                }
            }
            .padding(.top, 4)
        } label: {
            Label("Real-Time Dataset Curation (\(hub.interestingClips.count))", systemImage: "sparkles")
                .font(.subheadline.weight(.semibold))
        }
    }

    private var envColor: Color {
        switch hub.fusedState?.envState {
        case .corroboratedSurprise: .red
        case .surprise: .orange
        case .egoMotion: .blue
        case .calm: .green
        case nil: .secondary
        }
    }

    private func badge(text: String, color: Color) -> some View {
        Text(text)
            .font(.system(size: 10, design: .monospaced).weight(.semibold))
            .foregroundStyle(color)
            .padding(.horizontal, 7)
            .padding(.vertical, 3)
            .background(color.opacity(0.14), in: Capsule())
    }

    private func exportCuratedDataset() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.prompt = "Export Curated Clips"
        if panel.runModal() == .OK, let dir = panel.url {
            Task {
                do {
                    try await hub.exportCuration(to: dir)
                    exportStatus = "Exported \(hub.interestingClips.count) clips to \(dir.lastPathComponent)/"
                } catch {
                    exportStatus = "Export error: \(error.localizedDescription)"
                }
            }
        }
    }
}

private struct CameraFeedCard: View {
    let feed: LiveCameraFeed

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Circle()
                    .fill(feed.connected ? stateColor : .gray)
                    .frame(width: 9, height: 9)
                Text(feed.label)
                    .font(.subheadline.weight(.semibold))
                Spacer()
                if let snap = feed.snapshot {
                    Text(snap.state.rawValue)
                        .font(.caption.monospaced().weight(.bold))
                        .foregroundStyle(stateColor)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(stateColor.opacity(0.15), in: Capsule())
                }
            }

            // Live JPEG frame + 4x4 V-JEPA surprise heatmap overlay
            ZStack {
                if let data = feed.latestJPEG, let nsImage = NSImage(data: data) {
                    Image(nsImage: nsImage)
                        .resizable()
                        .aspectRatio(contentMode: .fill)
                        .frame(height: 220)
                        .clipped()
                } else {
                    Rectangle()
                        .fill(Color.black.opacity(0.25))
                        .frame(height: 220)
                        .overlay {
                            ProgressView("Waiting for camera frames…")
                        }
                }

                if let snap = feed.snapshot, snap.heatmap.count == 16 {
                    HeatmapOverlay4x4(
                        heatmap: snap.heatmap,
                        peakRow: snap.peakRow,
                        peakCol: snap.peakCol,
                        isSurprise: snap.state == .surprise
                    )
                    .frame(height: 220)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 10))

            // Telemetry footer
            if let snap = feed.snapshot {
                HStack(spacing: 12) {
                    metric("SUR", String(format: "%.2f", snap.surpriseScore))
                    metric("GYRO", String(format: "%.2fr/s", snap.gyroRadS))
                    metric("ANE", "\(snap.anePeople)P/\(snap.aneFaces)F")
                    metric("ENC", String(format: "%.1fms", snap.encodeMs))
                    metric("FPS", String(format: "%.1f", snap.fps))
                    Spacer()
                    Text("\(feed.camFrames)f / \(feed.imuSamples)imu")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
            }
        }
        .padding(12)
        .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 12))
        .overlay(
            RoundedRectangle(cornerRadius: 12)
                .stroke(stateColor.opacity(feed.snapshot?.state == .surprise ? 0.75 : 0.18), lineWidth: 1.5)
        )
    }

    private var stateColor: Color {
        switch feed.snapshot?.state {
        case .surprise: .red
        case .egoMotion: .blue
        case .calm: .green
        case nil: .secondary
        }
    }

    private func metric(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label)
                .font(.system(size: 9, design: .monospaced))
                .foregroundStyle(.secondary)
            Text(value)
                .font(.system(size: 11, design: .monospaced).weight(.semibold))
        }
    }
}

private struct HeatmapOverlay4x4: View {
    let heatmap: [Double]
    let peakRow: Int
    let peakCol: Int
    let isSurprise: Bool

    var body: some View {
        VStack(spacing: 2) {
            ForEach(0..<4, id: \.self) { row in
                HStack(spacing: 2) {
                    ForEach(0..<4, id: \.self) { col in
                        let val = max(0, min(1, heatmap[row * 4 + col]))
                        let isPeak = isSurprise && row == peakRow && col == peakCol
                        Rectangle()
                            .fill(Color.red.opacity(val * 0.42))
                            .overlay(
                                Rectangle()
                                    .stroke(isPeak ? Color.yellow : Color.white.opacity(0.08), lineWidth: isPeak ? 2 : 0.5)
                            )
                    }
                }
            }
        }
        .allowsHitTesting(false)
    }
}
