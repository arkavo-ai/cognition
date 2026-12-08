"""Mac-side live WebSocket receiver for ArkavoSensorStream 0.3+ (`_arkavo-sensor._tcp`).

Connects to an iPhone/Mac `LiveMotionPublisher`, runs the codeless ADR-0047
handshake (`pairRequest` -> `pairResult` -> `hello`), receives synchronized
IMU / Camera / Audio / EventMarker packets, records them into a standard
`datasets/raw/<session_id>/` directory, and optionally measures live Mac-hosted
perception latency (transport + JPEG decode + frozen V-JEPA 2.1 ViT-B/16 encode).

Usage:
    uv run --python 3.13 --with websockets --with numpy \\
      python3 perception/live_receiver.py --url ws://<iphone-ip>:<port> \\
      --session-id staged-01 --out-dir datasets/raw/staged-01 --duration 30
"""
from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import time

from sensor_codec import (
    MSG_AUDIO_CHUNK,
    MSG_BYE,
    MSG_CAMERA_FRAME,
    MSG_EVENT_MARKER,
    MSG_HELLO,
    MSG_IMU_SAMPLE,
    MSG_PAIR_REQUEST,
    MSG_PAIR_RESULT,
    AudioChunkSample,
    CameraFrameSample,
    IMUSample,
    LiveEnvelope,
    SessionEventMarker,
    decode_audio_body,
    decode_camera_body,
    decode_imu_body,
    write_session,
)


async def receive_session(
    url: str,
    out_dir: pathlib.Path,
    session_id: str,
    duration_s: float | None = None,
    device_model: str = "iPhone",
    notes: str | None = None,
) -> dict:
    import websockets

    imu: list[IMUSample] = []
    camera: list[CameraFrameSample] = []
    audio: list[AudioChunkSample] = []
    markers: list[SessionEventMarker] = []
    hello_info: dict = {}

    t_wall_start = time.time()
    t_mono_start = time.monotonic()

    async with websockets.connect(url, max_size=16 * 1024 * 1024) as ws:
        # Codeless pairing handshake (ADR-0047)
        await ws.send(LiveEnvelope(MSG_PAIR_REQUEST, seq=1, payload=b"").encode())

        while True:
            if duration_s is not None and (time.monotonic() - t_mono_start) >= duration_s:
                break
            timeout = None if duration_s is None else max(0.05, duration_s - (time.monotonic() - t_mono_start))
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
            except asyncio.TimeoutError:
                break
            if not isinstance(raw, (bytes, bytearray)):
                continue
            env = LiveEnvelope.decode(bytes(raw))
            if env.msg_type == MSG_PAIR_RESULT:
                status = env.payload[0] if env.payload else 255
                if status != 0:
                    raise RuntimeError(f"Pairing rejected with status={status}")
            elif env.msg_type == MSG_HELLO:
                hello_info = json.loads(env.payload.decode("utf-8"))
                print(f"Paired. Streams: {hello_info.get('streams')}", flush=True)
            elif env.msg_type == MSG_IMU_SAMPLE:
                imu.append(decode_imu_body(env.payload))
            elif env.msg_type == MSG_CAMERA_FRAME:
                camera.append(decode_camera_body(env.payload))
            elif env.msg_type == MSG_AUDIO_CHUNK:
                audio.append(decode_audio_body(env.payload))
            elif env.msg_type == MSG_EVENT_MARKER:
                obj = json.loads(env.payload.decode("utf-8"))
                markers.append(SessionEventMarker(t=float(obj["t"]), label=str(obj["label"]), note=obj.get("note")))
            elif env.msg_type == MSG_BYE:
                break

        try:
            await ws.send(LiveEnvelope(MSG_BYE, seq=2, payload=bytes([0])).encode())
        except Exception:
            pass

    manifest = write_session(
        out_dir,
        session_id=session_id,
        imu=imu,
        camera=camera,
        audio=audio,
        markers=markers,
        device_model=device_model,
        notes=notes,
        start_unix_s=t_wall_start,
        start_host_s=t_mono_start,
    )
    print(
        f"Recorded {session_id}: {len(camera)} camera, {len(imu)} IMU, "
        f"{len(audio)} audio, {len(markers)} markers -> {out_dir}",
        flush=True,
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="WebSocket URL e.g. ws://192.168.1.42:54321")
    ap.add_argument("--session-id", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--duration", type=float, default=None, help="Optional recording limit in seconds")
    ap.add_argument("--device-model", default="iPhone")
    ap.add_argument("--notes", default=None)
    args = ap.parse_args()

    asyncio.run(
        receive_session(
            url=args.url,
            out_dir=pathlib.Path(args.out_dir),
            session_id=args.session_id,
            duration_s=args.duration,
            device_model=args.device_model,
            notes=args.notes,
        )
    )


if __name__ == "__main__":
    main()
