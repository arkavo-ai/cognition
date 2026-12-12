# apple/ — Native Swift 6 + Core ML Runtime

100% native Apple Silicon runtime for Arkavo Cognition (`ArkavoCognitionCore` + `PerceptionHubMac`), consuming [`arkavo-org/ArkavoSensorStream`](https://github.com/arkavo-org/ArkavoSensorStream) via SwiftPM.

## Contents
- [`Package.swift`](Package.swift): Swift 6 package exporting `ArkavoCognitionCore` (iOS 26 / macOS 26).
- `Sources/ArkavoCognitionCore/`:
  - `OnlineIMUSurpriseDetector.swift`: 4×4 spatial-block visual delta + self-calibrating 5-frame noise floor + adaptive IMU ego-motion suppression.
  - `EnvironmentFusion.swift`: Cross-camera `EnvironmentStateFuser` and 5-signal `RealTimeDatasetAnalyzer` (`interesting_clips.jsonl` exporter).
  - `DeterministicPolicyGate.swift`: Pure `Sendable` Policy Gate (§9.2–§9.4) with CryptoKit SHA-256 audit digests outside neural models.
  - `WordPieceTokenizer.swift`: Zero-dependency pure-Swift BERT WordPiece tokenizer (`vocab.txt`), matching Hugging Face on Unicode 8 text. Literal `[SEP]`/`[CLS]` in input text stays plain text.
  - `SystemOnePremiseBuilder.swift`: Pure-Swift port of `train_nli.py`'s `canonical_slots`, `format_numeric_cues` (`Checks:`), and `extract_focus_lines` (`Focus:`) premise builder for exact Python-to-Swift prompt parity.
  - `CoreMLSystemOneEngine.swift`: Native Core ML actor executing pairwise NLI `.mlpackage` packs (`CPU_AND_NE`, ANE batch-4 tiling, `decideBatch(request:)`) + `esc_head.json`.
  - `CoreMLSinglePassEngine.swift` + `SinglePassPromptBuilder.swift`: engine for single-pass (N1) packs. One fixed-batch Core ML call answers up to 5 questions. Prompts match `train_single_pass.py` token for token. Build observations with `SystemOneObservation.decode(from:)`, because `JSONDecoder` turns `40.0` into `40` and changes the prompt. Create questions with the `primitive:` initializer: Choice and Score are decoded differently, so a multi-option question from the older `isNoul:` initializer is rejected. Give every option its final text: Python builds missing text from an option's `params` and `flags`, which `SystemOneOption` does not carry. Replace a pack by swapping the whole directory while no engine is loading it, never by overwriting files in place.
  - `CoreMLVJEPAEngine.swift`: Native Core ML actor for Meta V-JEPA 2.1 ViT-B/16 (`T=2, 384×384`) with explicit Vision ANE fallback (`vision-ane-fallback`) when weights are not present.
  - `CoreMLFutureStatePredictor.swift`: Native Core ML actor for `ShiftEquivariantPredictor` (`FutureStatePredictor.mlpackage`, `0.85 MiB`, `0.064 ms p95` on ANE) with pose-invariant `IMUKinematics` and causal world-model surprise telemetry.
  - `LiveSensorHub.swift`: `@MainActor @Observable` multi-camera hub using `Network.framework` `NWBrowser` (`_arkavo-sensor._tcp`) + `NWConnection` WebSockets with latest-frame draining and `0x16` JSON feedback.
- `Apps/PerceptionHubMac/`: Native macOS SwiftUI multi-camera dashboard (`project.yml`, XcodeGen).

## Running Tests
```bash
# Pack-free mode (runs locally without external model weights)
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
