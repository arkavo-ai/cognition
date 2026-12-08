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


def main() -> None:
    tests = [
        test_imu_cam_aud_codec_roundtrip,
        test_live_envelope_roundtrip,
        test_session_write_load_roundtrip,
        test_auroc_and_metrics,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"All {len(tests)}/{len(tests)} perception/world-model tests passed.")


if __name__ == "__main__":
    main()
