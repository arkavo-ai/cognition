"""Unit tests for perception/sensor_codec.py and world-model/predictor.py helpers.

Runs with plain stdlib + numpy (and optional MLX forward smoke test).
"""
from __future__ import annotations

import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "perception"))
sys.path.insert(0, str(ROOT / "world-model"))

import sensor_codec as sc  # noqa: E402


def test_imu_cam_aud_codec_roundtrip() -> None:
    imu = [
        sc.IMUSample(
            t=0.125,
            user_accel=(0.1, -0.2, 0.3),
            gravity=(0.0, -1.0, 0.0),
            rotation_rate=(0.5, -0.25, 0.125),
            attitude_quat=(0.0, 0.0, 0.0, 1.0),
        )
    ]
    blob = sc.encode_imu_stream(imu)
    assert blob[:4] == b"IMU1"
    body = sc.encode_imu_body(imu[0])
    assert len(body) == 60
    assert blob[12:] == body  # wire/stored byte identity
    dec_imu = sc.decode_imu_stream(blob)
    assert len(dec_imu) == 1
    assert abs(dec_imu[0].t - 0.125) < 1e-12
    assert abs(dec_imu[0].user_accel[0] - 0.1) < 1e-6

    cam = [
        sc.CameraFrameSample(
            t=0.25, width=384, height=384, encoding=sc.CAM_ENC_JPEG, exposure_duration=0.016, payload=b"\xff\xd8\xff\xd9"
        )
    ]
    c_blob = sc.encode_camera_stream(cam)
    assert c_blob[:4] == b"CAM1"
    assert c_blob[12:] == sc.encode_camera_body(cam[0])
    assert sc.decode_camera_stream(c_blob)[0].payload == b"\xff\xd8\xff\xd9"

    aud = [
        sc.AudioChunkSample(
            t=0.5, sample_rate=16000, channels=1, fmt=sc.AUD_FMT_PCM_INT16_LE, payload=b"\x01\x02\x03\x04"
        )
    ]
    a_blob = sc.encode_audio_stream(aud)
    assert a_blob[:4] == b"AUD1"
    assert a_blob[12:] == sc.encode_audio_body(aud[0])
    assert sc.decode_audio_stream(a_blob)[0] == aud[0]


def test_live_envelope_roundtrip() -> None:
    env = sc.LiveEnvelope(msg_type=sc.MSG_CAMERA_FRAME, seq=42, payload=b"hello")
    raw = env.encode()
    assert raw[:6] == bytes([0x13, 1, 0, 0, 0, 42])
    assert sc.LiveEnvelope.decode(raw) == env

    fb_env = sc.LiveEnvelope(msg_type=sc.MSG_PERCEPTION_FEEDBACK, seq=7, payload=b'{"state":"SURPRISE"}')
    fb_raw = fb_env.encode()
    assert fb_raw[:6] == bytes([0x16, 1, 0, 0, 0, 7])
    assert sc.LiveEnvelope.decode(fb_raw) == fb_env


def test_online_imu_surprise_detector() -> None:
    import numpy as np
    import live_vjepa_demo as demo

    det = demo.OnlineIMUSurpriseDetector(surprise_scale=0.030, surprise_threshold=0.45)
    z0 = np.zeros(16, dtype=np.float32)
    z0[0] = 1.0
    state, score, _, _, _, verdict = det.update(z0, gyro_rms=0.0, accel_rms=0.0)
    assert state == "CALM" and score == 0.0 and verdict == "IDLE"

    # 6 steady camera frames calibrate floor -> CALM
    for i in range(6):
        zi = z0.copy()
        zi[1] = 0.03 * ((i % 2) + 1)
        state, score, _, _, _, verdict = det.update(zi, gyro_rms=0.01, accel_rms=0.0)
    assert state == "CALM" and score < 0.2 and verdict == "IDLE"

    # Camera pan: visual embedding shifts (~0.05), AND gyro is 1.5 rad/s -> IMU explains it -> EGO_MOTION
    z2 = np.zeros(16, dtype=np.float32)
    z2[0] = 0.95
    z2[2] = 0.3122
    state, score, v_delta, imu_exp, _, verdict = det.update(z2, gyro_rms=1.5, accel_rms=0.05)
    assert state == "EGO_MOTION", f"Expected EGO_MOTION during pan, got {state} (score={score}, v={v_delta}, imu={imu_exp})"
    assert verdict == "SUPPRESS_EGO_MOTION"

    # Unexpected object enters frame while phone is still -> SURPRISE
    z3 = np.zeros(16, dtype=np.float32)
    z3[3] = 1.0
    state, score, _, _, _, verdict = det.update(z3, gyro_rms=0.01, accel_rms=0.0)
    assert state == "SURPRISE" and score >= 0.45 and verdict == "ATTEND_AND_LOG"


def test_multicam_fusion_and_dataset_analyzer() -> None:
    import env_fusion as ef

    fuser = ef.EnvironmentStateFuser(stale_after_s=4.0, corroborate_window_s=1.5)
    analyzer = ef.RealTimeDatasetAnalyzer(merge_gap_s=2.0)

    def snap(cid, label, state, score, wall_t, gyro=0.0, people=0):
        return ef.CameraSnapshot(
            cam_id=cid, label=label, t=wall_t, wall_t=wall_t, state=state,
            surprise_score=score, visual_delta=0.05, imu_explained=0.02, residual=0.03,
            gyro_rad_s=gyro, accel_g=0.01, audio_rms=0.0, encode_ms=25.0, e2e_ms=28.0,
            fps=4.0, heatmap=[0.0] * 16, peak_cell=[1, 1], ane_people=people, ane_faces=0,
        )

    # 1. iPhone panning (EGO_MOTION) while iPad stationary catches SURPRISE (0 people -> ANE/JEPA divergence + ego_vs_scene)
    fuser.update(snap("iphone", "iPhone", "EGO_MOTION", 0.05, wall_t=10.0, gyro=1.2, people=0))
    fused1 = fuser.update(snap("ipad", "iPad Pro", "SURPRISE", 0.80, wall_t=10.1, gyro=0.0, people=0))
    assert fused1.env_state == "SURPRISE" and not fused1.corroborated
    clips1 = analyzer.analyze(
        fused=fused1,
        s1_probs={"ignore": 0.25, "log_event": 0.25, "notify_user": 0.25, "escalate_s2": 0.25},
        s1_escalate_p=0.52,
        policy_verdict="DENIED_QUIET_HOURS",
        audit_digest="sha256:abc",
    )
    cats1 = {c.category for c in clips1}
    assert "ego_vs_scene_disagreement" in cats1
    assert "ane_jepa_divergence" in cats1
    assert "high_s1_uncertainty" in cats1
    assert "policy_gate_conflict" in cats1

    # 2. Both iPhone and iPad see SURPRISE within 1.5s -> CORROBORATED_SURPRISE
    fused2 = fuser.update(snap("iphone", "iPhone", "SURPRISE", 0.85, wall_t=10.5, gyro=0.01, people=1))
    assert fused2.env_state == "CORROBORATED_SURPRISE" and fused2.corroborated
    clips2 = analyzer.analyze(
        fused=fused2,
        s1_probs={"ignore": 0.02, "log_event": 0.08, "notify_user": 0.85, "escalate_s2": 0.05},
        s1_escalate_p=0.10,
        policy_verdict="CORROBORATED_ALERT",
    )
    assert any(c.category == "corroborated_anomaly" for c in clips2)
    summary = analyzer.summary()
    assert summary["total_interesting_clips"] == 5
    assert summary["counts_by_dataset"]["world-model-positives"] == 1
    assert summary["counts_by_dataset"]["world-model-hard-negatives"] == 1


def test_session_write_load_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "s01"
        imu = [sc.IMUSample(0.01, (0, 0, 0), (0, -1, 0), (0.1, 0, 0), (0, 0, 0, 1))]
        cam = [sc.CameraFrameSample(0.012, 64, 64, sc.CAM_ENC_JPEG, 0.01, b"\xff\xd8\xff\xd9")]
        aud = [sc.AudioChunkSample(0.015, 16000, 1, sc.AUD_FMT_PCM_INT16_LE, b"\x00\x00")]
        mk = [sc.SessionEventMarker(0.5, "unexpected_movement_start", "test")]
        manifest = sc.write_session(p, "s01", imu, cam, aud, mk)
        assert manifest["audit"]["crossModalityStartSpreadSeconds"] < 0.01
        loaded = sc.load_session(p)
        assert loaded.session_id == "s01"
        assert len(loaded.imu) == 1 and len(loaded.camera) == 1 and len(loaded.audio) == 1
        assert loaded.markers[0].label == "unexpected_movement_start"


def test_auroc_and_metrics() -> None:
    try:
        import numpy as np
        import predictor as pr
    except ImportError:
        return  # Skip numpy/mlx-dependent tests in bare stdlib python

    y = np.array([0, 0, 0, 1, 1, 1])
    s_perf = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 1.0])
    s_inv = np.array([1.0, 0.9, 0.8, 0.3, 0.2, 0.1])
    s_tie = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    assert pr.roc_auc_score(y, s_perf) == 1.0
    assert pr.roc_auc_score(y, s_inv) == 0.0
    assert pr.roc_auc_score(y, s_tie) == 0.5

    # Verify paired bootstrap CI on exact 50% reduction
    base = np.ones(100, dtype=np.float64) * 2.0
    mod = np.ones(100, dtype=np.float64) * 1.0
    res = pr.paired_pct_reduction_ci(base, mod)
    assert abs(res["pct_reduction"] - 50.0) < 1e-6


def test_pose_invariant_kinematics_and_v2_predictor() -> None:
    try:
        import mlx.core as mx
        import numpy as np
        import predictor as pr
    except ImportError:
        return  # Skip MLX/numpy checks in bare stdlib python

    # 1. Stationary device at arbitrary world tilt & quaternion -> exact zero kinematics
    t = np.linspace(0.0, 0.5, 51, dtype=np.float64)
    v = np.zeros((51, 13), dtype=np.float32)
    v[:, 3:6] = [0.4, -0.8, 0.447]  # arbitrary constant gravity
    v[:, 9:13] = [0.35, -0.42, 0.51, 0.664]  # arbitrary constant orientation
    kin = pr.summarize_kinematic_imu_span(t, v, 0.0, 0.5)
    assert kin.shape == (20,)
    assert float(np.max(np.abs(kin))) < 1e-5, f"Expected zero stationary kinematics, got max={np.max(np.abs(kin))}"

    # 2. Quaternion double-cover sign invariance: q and -q represent zero rotation
    q0 = np.array([0.35, -0.42, 0.51, 0.664], dtype=np.float32)
    rv = pr._quat_rel_rotvec(q0, -q0)
    assert float(np.max(np.abs(rv))) < 1e-5

    # 3. ShiftEquivariantPredictor exact translation invariance in z
    mx.random.seed(0)
    m = pr.ShiftEquivariantPredictor(d_z=16, d_imu=62, ctx_steps=4, n_horizons=3, d_r=8, d_g=16, l2_normalize_out=False)
    m.eval()
    rng = np.random.default_rng(1)
    cz = mx.array(rng.standard_normal((2, 4, 16)).astype(np.float32))
    hi = mx.array(np.array([0, 2], dtype=np.int32))
    im = mx.array(rng.standard_normal((2, 62)).astype(np.float32) * 0.1)
    shift = mx.array(rng.standard_normal((2, 1, 16)).astype(np.float32) * 5.0)
    z1, e1 = m(cz, hi, im)
    z2, e2 = m(cz + shift, hi, im)
    mx.eval(z1, e1, z2, e2)
    delta_diff = float(np.max(np.abs(np.array(z2 - shift[:, 0, :]) - np.array(z1))))
    err_diff = float(np.max(np.abs(np.array(e2) - np.array(e1))))
    assert delta_diff < 1e-4, f"Shift equivariance violated: {delta_diff}"
    assert err_diff < 1e-4, f"Expected error shift invariance violated: {err_diff}"


def main() -> None:
    tests = [
        test_imu_cam_aud_codec_roundtrip,
        test_live_envelope_roundtrip,
        test_online_imu_surprise_detector,
        test_multicam_fusion_and_dataset_analyzer,
        test_session_write_load_roundtrip,
        test_auroc_and_metrics,
        test_pose_invariant_kinematics_and_v2_predictor,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"All {len(tests)}/{len(tests)} perception/world-model tests passed.")


if __name__ == "__main__":
    main()
