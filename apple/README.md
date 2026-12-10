# apple/ — Native Swift 6 + Core ML Runtime

100% native Apple Silicon runtime for Arkavo Cognition (`ArkavoCognitionCore` + `PerceptionHubMac`), consuming [`arkavo-org/ArkavoSensorStream`](https://github.com/arkavo-org/ArkavoSensorStream) via SwiftPM.

## Contents
- [`Package.swift`](Package.swift): Swift 6 package exporting `ArkavoCognitionCore` (iOS 26 / macOS 26).
- `Sources/ArkavoCognitionCore/`:
  - `OnlineIMUSurpriseDetector.swift`: 4×4 spatial-block visual delta + self-calibrating 5-frame noise floor + adaptive IMU ego-motion suppression.
  - `EnvironmentFusion.swift`: Cross-camera `EnvironmentStateFuser` and 5-signal `RealTimeDatasetAnalyzer` (`interesting_clips.jsonl` exporter).
  - `DeterministicPolicyGate.swift`: Pure `Sendable` Policy Gate (§9.2–§9.4) with CryptoKit SHA-256 audit digests outside neural models.
  - `WordPieceTokenizer.swift`: Zero-dependency pure-Swift BERT WordPiece tokenizer (`vocab.txt`).
  - `CoreMLSystemOneEngine.swift`: Native Core ML actor executing clean-MIT `h256_base_int8.mlpackage` (`CPU_AND_NE`) + `esc_head.json`.
  - `CoreMLVJEPAEngine.swift`: Native Core ML actor for Meta V-JEPA 2.1 ViT-B/16 (`T=2, 384×384`) with explicit Vision ANE fallback (`vision-ane-fallback`) when weights are not present.
  - `CoreMLFutureStatePredictor.swift`: Native Core ML actor for `ShiftEquivariantPredictor` (`FutureStatePredictor.mlpackage`, `0.85 MiB`, `0.064 ms p95` on ANE) with pose-invariant `IMUKinematics` and causal world-model surprise telemetry.
  - `LiveSensorHub.swift`: `@MainActor @Observable` multi-camera hub using `Network.framework` `NWBrowser` (`_arkavo-sensor._tcp`) + `NWConnection` WebSockets with latest-frame draining and `0x16` JSON feedback.
- `Apps/PerceptionHubMac/`: Native macOS SwiftUI multi-camera dashboard (`project.yml`, XcodeGen).

## Running Tests
```bash
# CI / fallback mode (no local model weights required)
swift test --package-path apple

# Full Core ML ANE/GPU mode with locally exported models (use absolute paths)
ARKAVO_VJEPA_COREML="$PWD/checkpoints/vjepa2_1/vjepa2_1_vitb_t2.mlpackage" \
ARKAVO_WORLD_MODEL_COREML="$PWD/checkpoints/world_model/future-state-predictor-v2" \
ARKAVO_S1_COREML="$PWD/experiments/week2-h256-2026-12-12/packs/h256-base-coreml" \
swift test --package-path apple
```

## Building `PerceptionHubMac`
```bash
xcodegen generate --spec apple/Apps/PerceptionHubMac/project.yml --project apple/Apps/PerceptionHubMac
xcodebuild -project apple/Apps/PerceptionHubMac/PerceptionHubMac.xcodeproj \
  -scheme PerceptionHubMac -configuration Debug -destination platform=macOS,arch=arm64 \
  DEVELOPMENT_TEAM=<YOUR_TEAM_ID> build
```
