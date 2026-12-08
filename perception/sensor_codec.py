"""Byte-exact Python codec for ArkavoSensorStream binary streams (IMU1, CAM1, AUD1)
and LiveEnvelope (ADR-0045/0047).

Matches Sources/ArkavoSensorStream/Sensors/SensorStreamCodec.swift and
Sources/ArkavoSensorStream/Live/LiveStreamEnvelope.swift byte-for-byte.
"""
from __future__ import annotations

import dataclasses
import json
import pathlib
import struct
from typing import Any

# LiveMessageType wire bytes (LiveStreamEnvelope.swift)
MSG_HELLO = 0x01
MSG_PAIR_REQUEST = 0x02
MSG_PAIR_RESULT = 0x03
MSG_NAME_TABLE = 0x04
MSG_FACE_FRAME = 0x10
MSG_BODY_FRAME = 0x11
MSG_IMU_SAMPLE = 0x12
MSG_CAMERA_FRAME = 0x13
MSG_AUDIO_CHUNK = 0x14
MSG_EVENT_MARKER = 0x15
MSG_PERCEPTION_FEEDBACK = 0x16
MSG_BYE = 0x7F

LIVE_SCHEMA_VERSION = 1

CAM_ENC_JPEG = 1
CAM_ENC_BGRA8 = 2

AUD_FMT_PCM_INT16_LE = 1
AUD_FMT_PCM_FLOAT32_LE = 2

_IMU_STRUCT = struct.Struct(">d3f3f3f4f")  # 60 bytes
_CAM_HDR_STRUCT = struct.Struct(">dHHBfI")  # 21 bytes
_AUD_HDR_STRUCT = struct.Struct(">dIBBI")  # 18 bytes
_ENV_HDR_STRUCT = struct.Struct(">BBI")  # 6 bytes


@dataclasses.dataclass(frozen=True)
class IMUSample:
    t: float
    user_accel: tuple[float, float, float]
    gravity: tuple[float, float, float]
    rotation_rate: tuple[float, float, float]
    attitude_quat: tuple[float, float, float, float]

    def as_vector(self) -> list[float]:
        return [
            *self.user_accel,
            *self.gravity,
            *self.rotation_rate,
            *self.attitude_quat,
        ]


@dataclasses.dataclass(frozen=True)
class CameraFrameSample:
    t: float
    width: int
    height: int
    encoding: int
    exposure_duration: float
    payload: bytes


@dataclasses.dataclass(frozen=True)
class AudioChunkSample:
    t: float
    sample_rate: int
    channels: int
    fmt: int
    payload: bytes


@dataclasses.dataclass(frozen=True)
class SessionEventMarker:
    t: float
    label: str
    note: str | None = None


@dataclasses.dataclass(frozen=True)
class LiveEnvelope:
    msg_type: int
    seq: int
    payload: bytes
    schema_version: int = LIVE_SCHEMA_VERSION

    def encode(self) -> bytes:
        return _ENV_HDR_STRUCT.pack(self.msg_type, self.schema_version, self.seq) + self.payload

    @classmethod
    def decode(cls, data: bytes) -> LiveEnvelope:
        if len(data) < _ENV_HDR_STRUCT.size:
            raise ValueError("truncated live envelope")
        msg_type, version, seq = _ENV_HDR_STRUCT.unpack_from(data, 0)
        if version != LIVE_SCHEMA_VERSION:
            raise ValueError(f"unsupported live schema version: {version}")
        return cls(msg_type=msg_type, seq=seq, payload=data[_ENV_HDR_STRUCT.size :], schema_version=version)


# --- Single-frame body codecs (identical on wire and inside stored streams) ---


def encode_imu_body(s: IMUSample) -> bytes:
    return _IMU_STRUCT.pack(
        s.t,
        *s.user_accel,
        *s.gravity,
        *s.rotation_rate,
        *s.attitude_quat,
    )


def decode_imu_body(data: bytes) -> IMUSample:
    if len(data) != _IMU_STRUCT.size:
        raise ValueError(f"bad IMU body size: {len(data)} != {_IMU_STRUCT.size}")
    vals = _IMU_STRUCT.unpack(data)
    return IMUSample(
        t=vals[0],
        user_accel=(vals[1], vals[2], vals[3]),
        gravity=(vals[4], vals[5], vals[6]),
        rotation_rate=(vals[7], vals[8], vals[9]),
        attitude_quat=(vals[10], vals[11], vals[12], vals[13]),
    )


def encode_camera_body(f: CameraFrameSample) -> bytes:
    return _CAM_HDR_STRUCT.pack(
        f.t, f.width, f.height, f.encoding, f.exposure_duration, len(f.payload)
    ) + f.payload


def decode_camera_body(data: bytes) -> CameraFrameSample:
    if len(data) < _CAM_HDR_STRUCT.size:
        raise ValueError("truncated camera frame body")
    t, w, h, enc, exp, n = _CAM_HDR_STRUCT.unpack_from(data, 0)
    if enc not in (CAM_ENC_JPEG, CAM_ENC_BGRA8):
        raise ValueError(f"unknown camera encoding: {enc}")
    end = _CAM_HDR_STRUCT.size + n
    if len(data) != end:
        raise ValueError(f"camera body length mismatch: {len(data)} != {end}")
    return CameraFrameSample(
        t=t,
        width=w,
        height=h,
        encoding=enc,
        exposure_duration=exp,
        payload=data[_CAM_HDR_STRUCT.size : end],
    )


def encode_audio_body(c: AudioChunkSample) -> bytes:
    return _AUD_HDR_STRUCT.pack(
        c.t, c.sample_rate, c.channels, c.fmt, len(c.payload)
    ) + c.payload


def decode_audio_body(data: bytes) -> AudioChunkSample:
    if len(data) < _AUD_HDR_STRUCT.size:
        raise ValueError("truncated audio chunk body")
    t, sr, ch, fmt, n = _AUD_HDR_STRUCT.unpack_from(data, 0)
    if fmt not in (AUD_FMT_PCM_INT16_LE, AUD_FMT_PCM_FLOAT32_LE):
        raise ValueError(f"unknown audio format: {fmt}")
    end = _AUD_HDR_STRUCT.size + n
    if len(data) != end:
        raise ValueError(f"audio body length mismatch: {len(data)} != {end}")
    return AudioChunkSample(
        t=t,
        sample_rate=sr,
        channels=ch,
        fmt=fmt,
        payload=data[_AUD_HDR_STRUCT.size : end],
    )


# --- Stored stream container codecs (magic + count + length-prefixed bodies) ---


def _encode_stream(magic: bytes, bodies: list[bytes]) -> bytes:
    parts = [magic, struct.pack(">I", len(bodies))]
    for b in bodies:
        parts.append(struct.pack(">I", len(b)))
        parts.append(b)
    return b"".join(parts)


def _decode_stream(data: bytes, expected_magic: bytes) -> list[bytes]:
    if len(data) < 8 or data[:4] != expected_magic:
        raise ValueError(f"malformed header: expected {expected_magic!r}")
    (count,) = struct.unpack_from(">I", data, 4)
    offset = 8
    bodies: list[bytes] = []
    for _ in range(count):
        if offset + 4 > len(data):
            raise ValueError("truncated frame length")
        (n,) = struct.unpack_from(">I", data, offset)
        offset += 4
        if offset + n > len(data):
            raise ValueError("truncated frame body")
        bodies.append(data[offset : offset + n])
        offset += n
    return bodies


def encode_imu_stream(samples: list[IMUSample]) -> bytes:
    return _encode_stream(b"IMU1", [encode_imu_body(s) for s in samples])


def decode_imu_stream(data: bytes) -> list[IMUSample]:
    return [decode_imu_body(b) for b in _decode_stream(data, b"IMU1")]


def encode_camera_stream(frames: list[CameraFrameSample]) -> bytes:
    return _encode_stream(b"CAM1", [encode_camera_body(f) for f in frames])


def decode_camera_stream(data: bytes) -> list[CameraFrameSample]:
    return [decode_camera_body(b) for b in _decode_stream(data, b"CAM1")]


def encode_audio_stream(chunks: list[AudioChunkSample]) -> bytes:
    return _encode_stream(b"AUD1", [encode_audio_body(c) for c in chunks])


def decode_audio_stream(data: bytes) -> list[AudioChunkSample]:
    return [decode_audio_body(b) for b in _decode_stream(data, b"AUD1")]


# --- Session directory loader/writer ---


@dataclasses.dataclass
class SensorSession:
    session_id: str
    manifest: dict[str, Any]
    imu: list[IMUSample]
    camera: list[CameraFrameSample]
    audio: list[AudioChunkSample]
    markers: list[SessionEventMarker]


def write_session(
    session_dir: pathlib.Path,
    session_id: str,
    imu: list[IMUSample],
    camera: list[CameraFrameSample],
    audio: list[AudioChunkSample],
    markers: list[SessionEventMarker],
    *,
    device_model: str = "synthetic-sim",
    consent_policy: str = "internal_staged_research_only_no_bystanders",
    notes: str | None = None,
    config: dict[str, Any] | None = None,
    start_unix_s: float = 0.0,
    start_host_s: float = 0.0,
) -> dict[str, Any]:
    streams_dir = session_dir / "streams"
    streams_dir.mkdir(parents=True, exist_ok=True)
    stream_paths: dict[str, str] = {}

    if imu:
        (streams_dir / "imu.imu1").write_bytes(encode_imu_stream(imu))
        stream_paths["imu"] = "streams/imu.imu1"
    if camera:
        (streams_dir / "camera.cam1").write_bytes(encode_camera_stream(camera))
        stream_paths["camera"] = "streams/camera.cam1"
    if audio:
        (streams_dir / "audio.aud1").write_bytes(encode_audio_stream(audio))
        stream_paths["audio"] = "streams/audio.aud1"
    if markers:
        lines = [
            json.dumps(
                {k: v for k, v in {"t": m.t, "label": m.label, "note": m.note}.items() if v is not None},
                sort_keys=True,
            )
            for m in markers
        ]
        (streams_dir / "events.jsonl").write_text("\n".join(lines) + "\n")
        stream_paths["events"] = "streams/events.jsonl"

    all_t = [s.t for s in imu] + [f.t for f in camera] + [a.t for a in audio] + [m.t for m in markers]
    min_t = min(all_t) if all_t else None
    max_t = max(all_t) if all_t else None
    starts = [min(xs) for xs in ([s.t for s in imu], [f.t for f in camera], [a.t for a in audio]) if xs]
    spread = (max(starts) - min(starts)) if len(starts) >= 2 else None

    manifest = {
        "schema": "arkavo.sensor-session/0.1",
        "sessionId": session_id,
        "startUnixSeconds": start_unix_s,
        "startHostSeconds": start_host_s,
        "deviceModel": device_model,
        "consentPolicy": consent_policy,
        "notes": notes,
        "configuration": config or {
            "targetVideoFPS": 8.0,
            "maxVideoDimension": 384,
            "jpegQuality": 0.75,
            "audioSampleRate": 16000,
            "imuUpdateHz": 100.0,
            "enableCamera": bool(camera),
            "enableAudio": bool(audio),
            "enableIMU": bool(imu),
            "cameraPosition": "back",
        },
        "streams": stream_paths,
        "audit": {
            "minTimestampSeconds": min_t,
            "maxTimestampSeconds": max_t,
            "durationSeconds": (max_t - min_t) if (min_t is not None and max_t is not None) else 0.0,
            "imuCount": len(imu),
            "cameraCount": len(camera),
            "audioCount": len(audio),
            "markerCount": len(markers),
            "crossModalityStartSpreadSeconds": spread,
        },
    }
    (session_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def load_session(session_dir: pathlib.Path) -> SensorSession:
    manifest = json.loads((session_dir / "manifest.json").read_text())
    streams = manifest.get("streams", {})
    imu = decode_imu_stream((session_dir / streams["imu"]).read_bytes()) if "imu" in streams else []
    camera = decode_camera_stream((session_dir / streams["camera"]).read_bytes()) if "camera" in streams else []
    audio = decode_audio_stream((session_dir / streams["audio"]).read_bytes()) if "audio" in streams else []
    markers: list[SessionEventMarker] = []
    if "events" in streams:
        for line in (session_dir / streams["events"]).read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            markers.append(SessionEventMarker(t=float(obj["t"]), label=str(obj["label"]), note=obj.get("note")))
    return SensorSession(
        session_id=manifest["sessionId"],
        manifest=manifest,
        imu=imu,
        camera=camera,
        audio=audio,
        markers=markers,
    )
