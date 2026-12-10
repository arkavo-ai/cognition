import CoreML
import Foundation
import ArkavoSensorStream

/// Compact 13-channel Core Motion IMU sample on the shared sensor clock.
public struct IMUKinematicSample: Sendable, Equatable {
    public let t: Double
    public let userAcceleration: (Float, Float, Float)
    public let gravity: (Float, Float, Float)
    public let rotationRate: (Float, Float, Float)
    public let attitudeQuaternion: (Float, Float, Float, Float) // (x, y, z, w)

    public init(
        t: Double,
        userAcceleration: (Float, Float, Float),
        gravity: (Float, Float, Float),
        rotationRate: (Float, Float, Float),
        attitudeQuaternion: (Float, Float, Float, Float)
    ) {
        self.t = t
        self.userAcceleration = userAcceleration
        self.gravity = gravity
        self.rotationRate = rotationRate
        self.attitudeQuaternion = attitudeQuaternion
    }

    public init(from sample: IMUSample) {
        let a = sample.userAcceleration
        let g = sample.gravity
        let r = sample.rotationRate
        let q = sample.attitudeQuaternion
        self.t = sample.t
        self.userAcceleration = (
            a.count > 0 ? a[0] : 0,
            a.count > 1 ? a[1] : 0,
            a.count > 2 ? a[2] : 0
        )
        self.gravity = (
            g.count > 0 ? g[0] : 0,
            g.count > 1 ? g[1] : -1,
            g.count > 2 ? g[2] : 0
        )
        self.rotationRate = (
            r.count > 0 ? r[0] : 0,
            r.count > 1 ? r[1] : 0,
            r.count > 2 ? r[2] : 0
        )
        self.attitudeQuaternion = (
            q.count > 0 ? q[0] : 0,
            q.count > 1 ? q[1] : 0,
            q.count > 2 ? q[2] : 0,
            q.count > 3 ? q[3] : 1
        )
    }

    public static func == (lhs: IMUKinematicSample, rhs: IMUKinematicSample) -> Bool {
        lhs.t == rhs.t
            && lhs.userAcceleration == rhs.userAcceleration
            && lhs.gravity == rhs.gravity
            && lhs.rotationRate == rhs.rotationRate
            && lhs.attitudeQuaternion == rhs.attitudeQuaternion
    }
}

/// Pose- and compass-invariant IMU kinematics matching `world-model/predictor.py` float-for-float.
public enum IMUKinematics {
    /// Body-frame relative rotation vector `2 * (conj(q0) * q1).xyz`, invariant to world orientation
    /// and quaternion double-cover sign (`q` vs `-q`).
    public static func relativeRotationVector(
        from q0: (Float, Float, Float, Float),
        to q1: (Float, Float, Float, Float)
    ) -> (Float, Float, Float) {
        let n0 = sqrt(Double(q0.0 * q0.0 + q0.1 * q0.1 + q0.2 * q0.2 + q0.3 * q0.3))
        let n1 = sqrt(Double(q1.0 * q1.0 + q1.1 * q1.1 + q1.2 * q1.2 + q1.3 * q1.3))
        guard n0 >= 1e-6, n1 >= 1e-6 else { return (0, 0, 0) }
        let x0 = Double(q0.0) / n0, y0 = Double(q0.1) / n0, z0 = Double(q0.2) / n0, w0 = Double(q0.3) / n0
        let x1 = Double(q1.0) / n1, y1 = Double(q1.1) / n1, z1 = Double(q1.2) / n1, w1 = Double(q1.3) / n1
        let cx = -x0, cy = -y0, cz = -z0, cw = w0
        var rx = cw * x1 + cx * w1 + cy * z1 - cz * y1
        var ry = cw * y1 - cx * z1 + cy * w1 + cz * x1
        var rz = cw * z1 + cx * y1 - cy * x1 + cz * w1
        let rw = cw * w1 - cx * x1 - cy * y1 - cz * z1
        if rw < 0.0 {
            rx = -rx
            ry = -ry
            rz = -rz
        }
        return (Float(2.0 * rx), Float(2.0 * ry), Float(2.0 * rz))
    }

    /// Computes the 20-dim pose-invariant kinematic summary over `[t0, t1]`:
    /// `int_gyro(3), mean_gyro(3), gyro_rms(1), int_accel(3), mean_accel(3), accel_rms(1), delta_gravity(3), rel_rotvec(3)`.
    /// All 20 values are identically `0` for a motionless device at any world orientation.
    public static func summarizeSpan(
        _ samples: [IMUKinematicSample],
        from t0: Double,
        to t1: Double
    ) -> [Float] {
        guard !samples.isEmpty, t1 > t0 else {
            return Array(repeating: 0, count: 20)
        }
        // Binary search [i0, i1) matching np.searchsorted(side="left") / side="right"
        var lo = 0
        var hi = samples.count
        while lo < hi {
            let mid = (lo + hi) >> 1
            if samples[mid].t < t0 { lo = mid + 1 } else { hi = mid }
        }
        let i0 = lo
        lo = 0
        hi = samples.count
        while lo < hi {
            let mid = (lo + hi) >> 1
            if samples[mid].t <= t1 { lo = mid + 1 } else { hi = mid }
        }
        let i1 = lo

        let slice: ArraySlice<IMUKinematicSample>
        if i1 <= i0 {
            let idx = min(samples.count - 1, max(0, i0))
            slice = samples[idx..<(idx + 1)]
        } else {
            slice = samples[i0..<i1]
        }

        let dtFallback = max(1e-3, t1 - t0)
        var intAx = 0.0, intAy = 0.0, intAz = 0.0
        var intGx = 0.0, intGy = 0.0, intGz = 0.0
        var sumAx = 0.0, sumAy = 0.0, sumAz = 0.0
        var sumGx = 0.0, sumGy = 0.0, sumGz = 0.0
        var sumGSq = 0.0, sumASq = 0.0

        let first = slice.first!
        let last = slice.last!
        if slice.count >= 2 {
            var prevT = first.t
            for s in slice {
                let dt = s.t - prevT
                prevT = s.t
                let ax = Double(s.userAcceleration.0), ay = Double(s.userAcceleration.1), az = Double(s.userAcceleration.2)
                let gx = Double(s.rotationRate.0), gy = Double(s.rotationRate.1), gz = Double(s.rotationRate.2)
                intAx += ax * dt; intAy += ay * dt; intAz += az * dt
                intGx += gx * dt; intGy += gy * dt; intGz += gz * dt
                sumAx += ax; sumAy += ay; sumAz += az
                sumGx += gx; sumGy += gy; sumGz += gz
                sumASq += ax * ax + ay * ay + az * az
                sumGSq += gx * gx + gy * gy + gz * gz
            }
        } else {
            let ax = Double(first.userAcceleration.0), ay = Double(first.userAcceleration.1), az = Double(first.userAcceleration.2)
            let gx = Double(first.rotationRate.0), gy = Double(first.rotationRate.1), gz = Double(first.rotationRate.2)
            intAx = ax * dtFallback; intAy = ay * dtFallback; intAz = az * dtFallback
            intGx = gx * dtFallback; intGy = gy * dtFallback; intGz = gz * dtFallback
            sumAx = ax; sumAy = ay; sumAz = az
            sumGx = gx; sumGy = gy; sumGz = gz
            sumASq = ax * ax + ay * ay + az * az
            sumGSq = gx * gx + gy * gy + gz * gz
        }

        let invN = 1.0 / Double(slice.count)
        let dGravX = last.gravity.0 - first.gravity.0
        let dGravY = last.gravity.1 - first.gravity.1
        let dGravZ = last.gravity.2 - first.gravity.2
        let relRot = relativeRotationVector(from: first.attitudeQuaternion, to: last.attitudeQuaternion)

        return [
            Float(intGx), Float(intGy), Float(intGz),
            Float(sumGx * invN), Float(sumGy * invN), Float(sumGz * invN),
            Float(sqrt(sumGSq * invN)),
            Float(intAx), Float(intAy), Float(intAz),
            Float(sumAx * invN), Float(sumAy * invN), Float(sumAz * invN),
            Float(sqrt(sumASq * invN)),
            dGravX, dGravY, dGravZ,
            relRot.0, relRot.1, relRot.2,
        ]
    }

    /// Builds the 62-dim action-conditioned kinematic vector:
    /// `past_window(20) + past_step(20) + action_span(20) + [gyro_align, speed_ratio]`.
    public static func buildActionKinematics(
        samples: [IMUKinematicSample],
        ctxStart: Double,
        prevT: Double,
        curT: Double,
        futT: Double
    ) -> [Float] {
        let pWin = summarizeSpan(samples, from: ctxStart, to: curT)
        let pStep = summarizeSpan(samples, from: prevT, to: curT)
        let act = summarizeSpan(samples, from: curT, to: futT)

        let pGx = Double(pStep[3]), pGy = Double(pStep[4]), pGz = Double(pStep[5])
        let aGx = Double(act[3]), aGy = Double(act[4]), aGz = Double(act[5])
        let pNorm = sqrt(pGx * pGx + pGy * pGy + pGz * pGz)
        let aNorm = sqrt(aGx * aGx + aGy * aGy + aGz * aGz)
        let gyroAlign = Float((pGx * aGx + pGy * aGy + pGz * aGz) / (pNorm * aNorm + 0.05))
        let speedRatio = Float(min(5.0, Double(act[6]) / (Double(pStep[6]) + 0.05)))

        var out: [Float] = []
        out.reserveCapacity(62)
        out.append(contentsOf: pWin)
        out.append(contentsOf: pStep)
        out.append(contentsOf: act)
        out.append(gyroAlign)
        out.append(speedRatio)
        return out
    }
}

/// Raw prediction emitted by ``CoreMLFutureStatePredictor``.
public struct FutureStatePrediction: Sendable, Equatable {
    public let zHat: [Float]
    public let expectedErr: Double
    public let filterWeights: [Float]
    public let latencyMs: Double
    public let backend: String
}

/// World-model surprise evaluation comparing actual `z(t)` against the causal IMU-conditioned
/// prediction `z_hat(t | z_{<=t-Δ}, imu_{[t-Δ, t]})`.
public struct WorldModelSurprise: Sendable, Equatable {
    public let horizonSeconds: Double
    public let actualL2: Double
    public let persistenceL2: Double
    public let actualCosineDistance: Double
    public let expectedErr: Double
    public let normalizedRatio: Double
    public let gainVsPersistence: Double
    public let latencyMs: Double
    public let backend: String
}

/// Native Swift 6 Core ML actor for `ShiftEquivariantPredictor` (`FutureStatePredictor.mlpackage`, ~0.85 MiB).
///
/// Runs on Apple Neural Engine (`MLComputeUnits.cpuAndNeuralEngine`, ~0.06 ms p50) to predict
/// L2-normalized future V-JEPA 2.1 embeddings and calibrated ego-motion-conditioned expected drift.
public actor CoreMLFutureStatePredictor {
    public let embedDim: Int
    public let ctxSteps: Int
    public let imuDim: Int
    public let backendName: String

    private let model: MLModel

    private struct EmbeddingEntry {
        let t: Double
        let z: [Float]
    }
    private var historyByCamera: [String: [EmbeddingEntry]] = [:]
    private var imuByCamera: [String: [IMUKinematicSample]] = [:]

    /// Initializes from either a `.mlpackage`/`.mlmodelc` URL or a pack directory containing
    /// `FutureStatePredictor.mlpackage` (and optional `manifest.json`).
    public init(
        modelOrPackURL: URL,
        computeUnits: MLComputeUnits = .cpuAndNeuralEngine
    ) throws {
        var resolvedEmbedDim = 768
        var resolvedCtxSteps = 4
        var resolvedImuDim = 62
        let pkgURL: URL

        var isDir: ObjCBool = false
        let exists = FileManager.default.fileExists(atPath: modelOrPackURL.path, isDirectory: &isDir)
        guard exists else {
            throw NSError(
                domain: "ArkavoCognitionCore",
                code: 301,
                userInfo: [NSLocalizedDescriptionKey: "FutureStatePredictor model not found at \(modelOrPackURL.path)"]
            )
        }

        if modelOrPackURL.pathExtension == "mlpackage" || modelOrPackURL.pathExtension == "mlmodelc" {
            pkgURL = modelOrPackURL
            let manifestURL = modelOrPackURL.deletingLastPathComponent().appendingPathComponent("manifest.json")
            if let data = try? Data(contentsOf: manifestURL),
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                if let d = obj["d_z"] as? Int { resolvedEmbedDim = d }
                if let k = obj["ctx_steps"] as? Int { resolvedCtxSteps = k }
                if let di = obj["d_imu"] as? Int { resolvedImuDim = di }
            }
        } else {
            let manifestURL = modelOrPackURL.appendingPathComponent("manifest.json")
            var pkgName = "FutureStatePredictor.mlpackage"
            if let data = try? Data(contentsOf: manifestURL),
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                if let d = obj["d_z"] as? Int { resolvedEmbedDim = d }
                if let k = obj["ctx_steps"] as? Int { resolvedCtxSteps = k }
                if let di = obj["d_imu"] as? Int { resolvedImuDim = di }
                if let p = obj["package"] as? String, !p.isEmpty {
                    pkgName = URL(fileURLWithPath: p).lastPathComponent
                }
            }
            pkgURL = modelOrPackURL.appendingPathComponent(pkgName)
        }

        self.embedDim = resolvedEmbedDim
        self.ctxSteps = resolvedCtxSteps
        self.imuDim = resolvedImuDim

        let compiled = try CoreMLSystemOneEngine.compiledModelURL(for: pkgURL)
        let cfg = MLModelConfiguration()
        cfg.computeUnits = computeUnits
        self.model = try MLModel(contentsOf: compiled, configuration: cfg)

        switch computeUnits {
        case .cpuAndNeuralEngine:
            self.backendName = "world-model-coreml-ane"
        case .cpuAndGPU:
            self.backendName = "world-model-coreml-gpu"
        default:
            self.backendName = "world-model-coreml-all"
        }
    }

    public func resetCamera(_ camID: String) {
        historyByCamera.removeValue(forKey: camID)
        imuByCamera.removeValue(forKey: camID)
    }

    public func recordIMU(camID: String, sample: IMUKinematicSample) {
        var buf = imuByCamera[camID] ?? []
        buf.append(sample)
        let cutoff = sample.t - 6.0
        if buf.count > 700 {
            buf.removeAll { $0.t < cutoff }
        }
        imuByCamera[camID] = buf
    }

    /// Low-level Core ML prediction matching `export_coreml.py` inputs/outputs 1:1.
    public func predict(
        ctxZ: [[Float]],
        horizonIndex: Int,
        imuKinematics: [Float]
    ) throws -> FutureStatePrediction {
        guard ctxZ.count == ctxSteps, ctxZ.allSatisfy({ $0.count == embedDim }) else {
            throw NSError(
                domain: "ArkavoCognitionCore",
                code: 302,
                userInfo: [NSLocalizedDescriptionKey: "Expected ctxZ shape (\(ctxSteps), \(embedDim))"]
            )
        }
        guard imuKinematics.count == imuDim else {
            throw NSError(
                domain: "ArkavoCognitionCore",
                code: 303,
                userInfo: [NSLocalizedDescriptionKey: "Expected imuKinematics length \(imuDim), got \(imuKinematics.count)"]
            )
        }

        let t0 = ProcessInfo.processInfo.systemUptime
        let ctxArr = try MLMultiArray(
            shape: [1, NSNumber(value: ctxSteps), NSNumber(value: embedDim)],
            dataType: .float32
        )
        let ctxPtr = ctxArr.dataPointer.assumingMemoryBound(to: Float.self)
        for k in 0..<ctxSteps {
            let row = ctxZ[k]
            let dstBase = k * embedDim
            for i in 0..<embedDim {
                ctxPtr[dstBase + i] = row[i]
            }
        }

        let hArr = try MLMultiArray(shape: [1], dataType: .int32)
        hArr.dataPointer.assumingMemoryBound(to: Int32.self)[0] = Int32(horizonIndex)

        let imuArr = try MLMultiArray(shape: [1, NSNumber(value: imuDim)], dataType: .float32)
        let imuPtr = imuArr.dataPointer.assumingMemoryBound(to: Float.self)
        for i in 0..<imuDim {
            imuPtr[i] = imuKinematics[i]
        }

        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "ctx_z": MLFeatureValue(multiArray: ctxArr),
            "h_idx": MLFeatureValue(multiArray: hArr),
            "imu_kin": MLFeatureValue(multiArray: imuArr),
        ])
        let out = try model.prediction(from: provider)
        guard let zArr = out.featureValue(for: "z_hat")?.multiArrayValue,
              let eArr = out.featureValue(for: "expected_err")?.multiArrayValue,
              let wArr = out.featureValue(for: "filter_weights")?.multiArrayValue else {
            throw NSError(
                domain: "ArkavoCognitionCore",
                code: 304,
                userInfo: [NSLocalizedDescriptionKey: "Core ML predictor output missing z_hat, expected_err, or filter_weights"]
            )
        }

        var zHat = [Float](repeating: 0, count: embedDim)
        for i in 0..<embedDim { zHat[i] = zArr[i].floatValue }
        let expErr = Double(eArr[0].floatValue)
        var weights = [Float](repeating: 0, count: max(1, ctxSteps - 1))
        for i in 0..<min(weights.count, wArr.count) { weights[i] = wArr[i].floatValue }

        let dtMs = (ProcessInfo.processInfo.systemUptime - t0) * 1000.0
        return FutureStatePrediction(
            zHat: zHat,
            expectedErr: expErr,
            filterWeights: weights,
            latencyMs: dtMs,
            backend: backendName
        )
    }

    /// Evaluates causal world-model surprise for arriving frame `(t, embedding)` by predicting
    /// `z_hat(t)` from context ending near `t - horizonSeconds` plus actual IMU over `[t - horizonSeconds, t]`.
    public func evaluateStep(
        camID: String,
        t: Double,
        embedding: [Float],
        horizonSeconds: Double = 0.5,
        horizonIndex: Int = 0,
        maxTimeErrorSeconds: Double = 0.25
    ) throws -> WorldModelSurprise? {
        guard embedding.count == embedDim else { return nil }
        let zNorm = Self.l2Normalize(embedding)

        var hist = historyByCamera[camID] ?? []
        hist.append(EmbeddingEntry(t: t, z: zNorm))
        if hist.count > 32 {
            hist.removeFirst(hist.count - 32)
        }
        historyByCamera[camID] = hist

        // Find the context end index `curIdx` closest to `t - horizonSeconds` with >= ctxSteps history
        let targetCurT = t - horizonSeconds
        var bestIdx = -1
        var bestErr = Double.greatestFiniteMagnitude
        if hist.count > ctxSteps {
            for idx in (ctxSteps - 1)..<(hist.count - 1) {
                let err = abs(hist[idx].t - targetCurT)
                if err < bestErr {
                    bestErr = err
                    bestIdx = idx
                }
            }
        }
        guard bestIdx >= ctxSteps - 1, bestErr <= maxTimeErrorSeconds else {
            return nil
        }

        let ctxSlice = hist[(bestIdx - ctxSteps + 1)...bestIdx]
        let ctxZ = ctxSlice.map(\.z)
        let tCtx0 = hist[bestIdx - ctxSteps + 1].t
        let tPrev = hist[bestIdx - 1].t
        let tCur = hist[bestIdx].t

        let imuSamples = imuByCamera[camID] ?? []
        let imuKin = IMUKinematics.buildActionKinematics(
            samples: imuSamples,
            ctxStart: tCtx0,
            prevT: tPrev,
            curT: tCur,
            futT: t
        )

        let pred = try predict(ctxZ: ctxZ, horizonIndex: horizonIndex, imuKinematics: imuKin)
        let actualL2 = Self.l2Distance(pred.zHat, zNorm)
        let persL2 = Self.l2Distance(hist[bestIdx].z, zNorm)
        let cosDist = Self.cosineDistance(pred.zHat, zNorm)
        let ratio = actualL2 / max(pred.expectedErr, 1e-4)
        let gain = 1.0 - actualL2 / max(persL2, 1e-6)

        return WorldModelSurprise(
            horizonSeconds: t - tCur,
            actualL2: actualL2,
            persistenceL2: persL2,
            actualCosineDistance: cosDist,
            expectedErr: pred.expectedErr,
            normalizedRatio: ratio,
            gainVsPersistence: gain,
            latencyMs: pred.latencyMs,
            backend: pred.backend
        )
    }

    private static func l2Normalize(_ v: [Float]) -> [Float] {
        var s: Double = 0
        for x in v { s += Double(x) * Double(x) }
        let n = Float(sqrt(s) + 1e-8)
        return v.map { $0 / n }
    }

    private static func l2Distance(_ a: [Float], _ b: [Float]) -> Double {
        var s: Double = 0
        for i in 0..<min(a.count, b.count) {
            let d = Double(a[i]) - Double(b[i])
            s += d * d
        }
        return sqrt(s)
    }

    private static func cosineDistance(_ a: [Float], _ b: [Float]) -> Double {
        var dot: Double = 0
        var na: Double = 0
        var nb: Double = 0
        for i in 0..<min(a.count, b.count) {
            let x = Double(a[i]), y = Double(b[i])
            dot += x * y
            na += x * x
            nb += y * y
        }
        let cosSim = dot / (sqrt(na) * sqrt(nb) + 1e-12)
        return 1.0 - max(-1.0, min(1.0, cosSim))
    }
}
