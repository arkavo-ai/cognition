"""Synthetic handheld camera + 6-DoF Core Motion IMU + audio session generator.

Generates realistic multi-session recordings in the EXACT `ArkavoSensorStream`
binary format (`manifest.json`, `streams/{imu.imu1,camera.cam1,audio.aud1,events.jsonl}`)
for end-to-end validation of the V-JEPA 2.1 + future-state predictor pipeline
prior to (and alongside) team-staged physical iPhone sessions.

CRITICAL HONESTY NOTE:
  Sessions generated here carry `deviceModel: "synthetic-handheld-sim"` and
  `consentPolicy: "synthetic_pipeline_validation"` so they are NEVER confused
  with physical iPhone recordings.
"""
from __future__ import annotations

import argparse
import math
import pathlib
import sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "perception"))
from sensor_codec import (  # noqa: E402
    AUD_FMT_PCM_INT16_LE,
    CAM_ENC_JPEG,
    AudioChunkSample,
    CameraFrameSample,
    IMUSample,
    SessionEventMarker,
    write_session,
)


def euler_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return (x, y, z, w)


def make_scene_canvas(seed: int, w: int = 960, h: int = 720) -> np.ndarray:
    """Create a rich, distinct textured tabletop/room background for one session."""
    rng = np.random.default_rng(seed)
    base_col = rng.integers(35, 190, size=3, dtype=np.int32)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    # Subtle gradient wall + desk horizon
    horizon = int(h * rng.uniform(0.42, 0.58))
    for y in range(h):
        if y < horizon:
            f = 0.75 + 0.25 * (y / max(1, horizon))
            c = np.clip(base_col * f, 0, 255).astype(np.uint8)
        else:
            f = 0.55 + 0.35 * ((y - horizon) / max(1, h - horizon))
            desk_col = np.array([base_col[2], base_col[0], base_col[1]])
            c = np.clip(desk_col * f, 0, 255).astype(np.uint8)
        canvas[y, :, :] = c

    # Distinct architectural stripes / tiles / posters so V-JEPA has strong spatial landmarks
    step = int(rng.integers(56, 96))
    line_col = tuple(int(v) for v in rng.integers(80, 235, size=3))
    for x in range(0, w, step):
        cv2.line(canvas, (x, 0), (x, h), line_col, 1)
    for y in range(0, h, step):
        cv2.line(canvas, (0, y), (w, y), line_col, 1)

    for _ in range(18):
        x1 = int(rng.integers(20, w - 120))
        y1 = int(rng.integers(20, h - 120))
        rw = int(rng.integers(35, 130))
        rh = int(rng.integers(35, 110))
        col = tuple(int(v) for v in rng.integers(25, 245, size=3))
        if rng.random() < 0.5:
            cv2.rectangle(canvas, (x1, y1), (x1 + rw, y1 + rh), col, -1)
            cv2.rectangle(canvas, (x1, y1), (x1 + rw, y1 + rh), (20, 20, 20), 2)
        else:
            cv2.circle(canvas, (x1 + rw // 2, y1 + rh // 2), min(rw, rh) // 2, col, -1)

    return canvas


def generate_session(
    out_dir: pathlib.Path,
    session_id: str,
    seed: int,
    *,
    duration_s: float = 40.0,
    video_fps: float = 8.0,
    imu_hz: float = 100.0,
    img_size: int = 384,
) -> dict:
    rng = np.random.default_rng(seed)
    canvas_w, canvas_h = 960, 720
    canvas = make_scene_canvas(seed, w=canvas_w, h=canvas_h)

    # Smooth piecewise-random handheld camera ego-motion (yaw, pitch, roll + drift)
    n_imu = int(duration_s * imu_hz)
    dt_imu = 1.0 / imu_hz
    t_imu = np.arange(n_imu, dtype=np.float64) * dt_imu

    # Generate smooth angular velocity profile (pan/tilt bursts + steady periods)
    n_knots = max(8, int(duration_s / 1.8))
    knot_t = np.linspace(0.0, duration_s, n_knots)
    yaw_vel_knots = rng.uniform(-0.45, 0.45, size=n_knots)
    pitch_vel_knots = rng.uniform(-0.28, 0.28, size=n_knots)
    roll_vel_knots = rng.uniform(-0.08, 0.08, size=n_knots)
    # Zero some knots so there are calm pauses mixed with camera sweeps
    calm_mask = rng.random(n_knots) < 0.30
    yaw_vel_knots[calm_mask] *= 0.1
    pitch_vel_knots[calm_mask] *= 0.1

    gyro_y = np.interp(t_imu, knot_t, yaw_vel_knots)
    gyro_x = np.interp(t_imu, knot_t, pitch_vel_knots)
    gyro_z = np.interp(t_imu, knot_t, roll_vel_knots)

    # Integrate angles with gentle spring restoring toward center so crop stays in-bounds
    yaw = np.zeros(n_imu, dtype=np.float64)
    pitch = np.zeros(n_imu, dtype=np.float64)
    roll = np.zeros(n_imu, dtype=np.float64)
    for k in range(1, n_imu):
        # Restoring damping keeps camera within canvas bounds while keeping IMU consistent
        gyro_y[k] -= 0.35 * yaw[k - 1]
        gyro_x[k] -= 0.45 * pitch[k - 1]
        gyro_z[k] -= 0.80 * roll[k - 1]
        yaw[k] = yaw[k - 1] + gyro_y[k] * dt_imu
        pitch[k] = pitch[k - 1] + gyro_x[k] * dt_imu
        roll[k] = roll[k - 1] + gyro_z[k] * dt_imu

    # Linear acceleration proportional to angular acceleration (handheld lever arm)
    acc_x = np.gradient(gyro_y, dt_imu) * 0.15 + rng.normal(0, 0.008, size=n_imu)
    acc_y = np.gradient(gyro_x, dt_imu) * 0.15 + rng.normal(0, 0.008, size=n_imu)
    acc_z = rng.normal(0, 0.008, size=n_imu)

    imu_samples: list[IMUSample] = []
    for k in range(n_imu):
        r, p, yw = float(roll[k]), float(pitch[k]), float(yaw[k])
        # Gravity vector rotated by roll/pitch (device frame)
        gx = math.sin(r) * math.cos(p)
        gy = -math.cos(r) * math.cos(p)
        gz = math.sin(p)
        quat = euler_to_quat(r, p, yw)
        imu_samples.append(
            IMUSample(
                t=float(t_imu[k]),
                user_accel=(float(acc_x[k]), float(acc_y[k]), float(acc_z[k])),
                gravity=(float(gx), float(gy), float(gz)),
                rotation_rate=(float(gyro_x[k]), float(gyro_y[k]), float(gyro_z[k])),
                attitude_quat=quat,
            )
        )

    # Scripted unexpected external object movement windows (2-3 per session, ~1.5s each)
    anomaly_windows: list[tuple[float, float]] = []
    markers: list[SessionEventMarker] = []
    candidate_starts = [duration_s * 0.28, duration_s * 0.56, duration_s * 0.80]
    for wi, st in enumerate(candidate_starts):
        st_j = float(st + rng.uniform(-1.5, 1.5))
        en_j = st_j + 1.5
        if en_j < duration_s - 2.5:
            anomaly_windows.append((st_j, en_j))
            markers.append(SessionEventMarker(t=st_j, label="unexpected_movement_start", note=f"burst-{wi+1}"))
            markers.append(SessionEventMarker(t=en_j, label="unexpected_movement_end", note=f"burst-{wi+1}"))

    # Two foreground objects on the desk (e.g., mug + block)
    obj1_base = np.array([canvas_w * 0.45, canvas_h * 0.55], dtype=np.float64)
    obj1_col = tuple(int(v) for v in rng.integers(160, 255, size=3))
    obj2_base = np.array([canvas_w * 0.58, canvas_h * 0.50], dtype=np.float64)
    obj2_col = (30, 50, 235)  # high-contrast red/orange object in BGR

    # Render camera frames at video_fps on the exact shared clock
    n_cam = int(duration_s * video_fps)
    camera_frames: list[CameraFrameSample] = []
    obj_offset = np.zeros(2, dtype=np.float64)

    for fi in range(n_cam):
        t = fi / video_fps
        ik = min(n_imu - 1, int(round(t * imu_hz)))
        cx = canvas_w * 0.5 + float(yaw[ik]) * 260.0
        cy = canvas_h * 0.5 + float(pitch[ik]) * 210.0

        # Check whether an unexpected external movement is happening right now
        in_anom = False
        for lo, hi in anomaly_windows:
            if lo <= t <= hi:
                in_anom = True
                phase = (t - lo) / max(1e-3, hi - lo)
                # Fast sudden darting/tumbling across the field of view
                obj_offset = np.array(
                    [math.sin(phase * 3.0 * math.pi) * 145.0, -math.sin(phase * 2.0 * math.pi) * 105.0],
                    dtype=np.float64,
                )
                break
        if not in_anom:
            obj_offset *= 0.85

        frame_scene = canvas.copy()
        # Predictable slow-drifting background landmark object
        p1 = (
            int(obj1_base[0] + 18.0 * math.sin(t * 0.4)),
            int(obj1_base[1] + 8.0 * math.cos(t * 0.4)),
        )
        cv2.rectangle(frame_scene, (p1[0] - 28, p1[1] - 36), (p1[0] + 28, p1[1] + 36), obj1_col, -1)
        cv2.rectangle(frame_scene, (p1[0] - 28, p1[1] - 36), (p1[0] + 28, p1[1] + 36), (15, 15, 15), 3)

        # Target object that stays mostly still until scripted unexpected movement
        p2 = (
            int(np.clip(obj2_base[0] + obj_offset[0], 45, canvas_w - 45)),
            int(np.clip(obj2_base[1] + obj_offset[1], 45, canvas_h - 45)),
        )
        cv2.circle(frame_scene, p2, 34, obj2_col, -1)
        cv2.circle(frame_scene, p2, 34, (245, 245, 245), 3)
        if in_anom:
            # Draw high-contrast motion flash / secondary tossed object entering frame
            p3 = (
                int(np.clip(cx + obj_offset[0] * 0.75, 40, canvas_w - 40)),
                int(np.clip(cy + obj_offset[1] * 0.75, 40, canvas_h - 40)),
            )
            cv2.rectangle(frame_scene, (p3[0] - 32, p3[1] - 32), (p3[0] + 32, p3[1] + 32), (20, 240, 240), -1)

        # Crop 384x384 window centered at camera look point (cx, cy) with slight roll
        half = img_size // 2
        x0 = int(np.clip(round(cx - half), 0, canvas_w - img_size))
        y0 = int(np.clip(round(cy - half), 0, canvas_h - img_size))
        crop = frame_scene[y0 : y0 + img_size, x0 : x0 + img_size]

        if abs(float(roll[ik])) > 1e-3:
            m = cv2.getRotationMatrix2D((half, half), math.degrees(float(roll[ik])), 1.0)
            crop = cv2.warpAffine(crop, m, (img_size, img_size), borderMode=cv2.BORDER_REFLECT101)

        ok, jpg = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        camera_frames.append(
            CameraFrameSample(
                t=float(t),
                width=img_size,
                height=img_size,
                encoding=CAM_ENC_JPEG,
                exposure_duration=0.016,
                payload=jpg.tobytes(),
            )
        )

    # Compact synchronized 16 kHz mono audio (quiet ambient + transient click during anomalies)
    audio_chunks: list[AudioChunkSample] = []
    sr = 16_000
    chunk_s = 0.25
    n_aud = int(duration_s / chunk_s)
    samples_per_chunk = int(sr * chunk_s)
    for ai in range(n_aud):
        t = ai * chunk_s
        pcm = rng.normal(0, 120.0, size=samples_per_chunk)
        for lo, hi in anomaly_windows:
            if lo <= t <= hi:
                tt = np.arange(samples_per_chunk) / sr
                pcm += 4000.0 * np.sin(2.0 * math.pi * 660.0 * tt)
                break
        pcm_i16 = np.clip(pcm, -32767, 32767).astype("<i2")
        audio_chunks.append(
            AudioChunkSample(
                t=float(t),
                sample_rate=sr,
                channels=1,
                fmt=AUD_FMT_PCM_INT16_LE,
                payload=pcm_i16.tobytes(),
            )
        )

    return write_session(
        out_dir / session_id,
        session_id=session_id,
        imu=imu_samples,
        camera=camera_frames,
        audio=audio_chunks,
        markers=markers,
        device_model="synthetic-handheld-sim",
        consent_policy="synthetic_pipeline_validation",
        notes=f"Synthetic physics-coupled camera+IMU session (seed={seed})",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="datasets/raw/synth-validation")
    ap.add_argument("--n-sessions", type=int, default=8)
    ap.add_argument("--duration-s", type=float, default=40.0)
    ap.add_argument("--base-seed", type=int, default=100)
    args = ap.parse_args()

    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(args.n_sessions):
        sid = f"synth-{i+1:02d}"
        m = generate_session(out, sid, seed=args.base_seed + i, duration_s=args.duration_s)
        a = m["audit"]
        print(
            f"Generated {sid}: {a['cameraCount']} cam, {a['imuCount']} imu, "
            f"{a['audioCount']} aud, {a['markerCount']} markers ({a['durationSeconds']:.1f}s)"
        )


if __name__ == "__main__":
    main()
