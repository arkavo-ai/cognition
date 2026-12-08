"""Multi-Camera Environment Perception Hub + Real-Time Dataset Curation (iPhone + iPad + Mac).

Continuously discovers EVERY iPhone / iPad advertising `_arkavo-sensor._tcp` over
Bonjour (plus optional `--local-camera 0` for Apple Studio Display / Mac camera),
runs frozen real-weight V-JEPA 2.1 ViT-B/16 MLX (`~25-35 ms`/cam) with 4x4 spatial
attention heatmaps, fuses all cameras into one unified environment state with
cross-camera corroboration & blind-spot alerts, runs clean-MIT `h256-base-int8`
System One MLX + Deterministic Policy Gate (`runtime/policy_gate.py`), curates
high-value ML dataset clips in real time (`interesting_clips.jsonl`), serves the
multi-camera companion dashboard on http://127.0.0.1:8765, and records raw
multimodal sessions into `datasets/raw/<env_session>/`.

Usage:
    uv run --python 3.13 --with mlx --with numpy --with torch --with einops \\
      --with timm --with tokenizers --with opencv-python-headless --with websockets \\
      --with /tmp/vjepa-ref/vjepa2-mlx/packages/vjepa2-core-mlx \\
      python3 perception/live_vjepa_demo.py --discover --local-camera 0 --out-root datasets/raw
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import concurrent.futures
import dataclasses
import json
import math
import pathlib
import re
import socket
import subprocess
import sys
import time
import uuid
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "runtime"))
sys.path.insert(0, str(ROOT / "system-one"))

from env_fusion import (  # noqa: E402
    CameraSnapshot,
    EnvironmentStateFuser,
    FusedEnvironmentState,
    RealTimeDatasetAnalyzer,
)
from live_dashboard import LiveDashboardServer  # noqa: E402
from policy_gate import (  # noqa: E402
    DeterministicPolicyGate,
    PolicyContext,
    ProposedDecision,
    canonical_digest,
)
from sensor_codec import (  # noqa: E402
    CAM_ENC_JPEG,
    MSG_AUDIO_CHUNK,
    MSG_BYE,
    MSG_CAMERA_FRAME,
    MSG_EVENT_MARKER,
    MSG_HELLO,
    MSG_IMU_SAMPLE,
    MSG_PAIR_REQUEST,
    MSG_PAIR_RESULT,
    MSG_PERCEPTION_FEEDBACK,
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

QUADRANT_NAMES = (
    "top-left", "top-center-left", "top-center-right", "top-right",
    "upper-left", "upper-center-left", "upper-center-right", "upper-right",
    "lower-left", "lower-center-left", "lower-center-right", "lower-right",
    "bottom-left", "bottom-center-left", "bottom-center-right", "bottom-right",
)


@dataclasses.dataclass
class PerceptionFeedback:
    t: float
    state: str
    surprise_score: float
    visual_delta: float
    imu_explained: float
    residual: float
    gyro_rad_s: float
    accel_g: float
    audio_rms: float
    encode_ms: float
    e2e_ms: float
    fps: float
    policy_verdict: str
    heatmap: list[float] = dataclasses.field(default_factory=lambda: [0.0] * 16)
    peak_cell: list[int] = dataclasses.field(default_factory=lambda: [1, 1])
    s1_action: str = "ignore"
    s1_probs: dict[str, float] = dataclasses.field(default_factory=dict)
    s1_escalate_p: float = 0.0
    s1_ms: float = 0.0
    executed_action: str = "ignore"
    quiet_hours: bool = False
    audit_digest: str = ""
    ane_people: int = 0
    ane_faces: int = 0
    ane_ms: float = 0.0
    env_state: str = "CALM"
    env_cameras: int = 1
    env_corroborated: bool = False
    env_peer_alert: str = ""
    interesting_clips: int = 0
    backend: str = "V-JEPA 2.1 + h256 (Mac MLX)"
    frames_encoded: int = 0
    markers_recorded: int = 0

    def to_json_bytes(self) -> bytes:
        d = {
            "t": round(self.t, 3),
            "state": self.state,
            "surprise_score": round(self.surprise_score, 4),
            "visual_delta": round(self.visual_delta, 4),
            "imu_explained": round(self.imu_explained, 4),
            "residual": round(self.residual, 4),
            "gyro_rad_s": round(self.gyro_rad_s, 3),
            "accel_g": round(self.accel_g, 3),
            "audio_rms": round(self.audio_rms, 4),
            "encode_ms": round(self.encode_ms, 1),
            "e2e_ms": round(self.e2e_ms, 1),
            "fps": round(self.fps, 1),
            "policy_verdict": self.policy_verdict,
            "heatmap": [round(float(x), 3) for x in self.heatmap],
            "peak_cell": self.peak_cell,
            "s1_action": self.s1_action,
            "s1_probs": {k: round(float(v), 3) for k, v in self.s1_probs.items()},
            "s1_escalate_p": round(float(self.s1_escalate_p), 3),
            "s1_ms": round(float(self.s1_ms), 1),
            "executed_action": self.executed_action,
            "quiet_hours": self.quiet_hours,
            "audit_digest": self.audit_digest,
            "ane_people": self.ane_people,
            "ane_faces": self.ane_faces,
            "ane_ms": round(float(self.ane_ms), 1),
            "env_state": self.env_state,
            "env_cameras": self.env_cameras,
            "env_corroborated": self.env_corroborated,
            "env_peer_alert": self.env_peer_alert,
            "interesting_clips": self.interesting_clips,
            "backend": self.backend,
            "frames_encoded": self.frames_encoded,
            "markers_recorded": self.markers_recorded,
        }
        return json.dumps(d, separators=(",", ":")).encode("utf-8")


class OnlineIMUSurpriseDetector:
    """Separates IMU-explained ego-motion from localized unexpected scene change."""

    def __init__(
        self,
        *,
        surprise_scale: float = 0.030,
        surprise_threshold: float = 0.45,
        ego_imu_threshold: float = 0.22,
        init_beta: float = 0.045,
        init_floor: float = 0.008,
    ) -> None:
        self.surprise_scale = float(surprise_scale)
        self.surprise_threshold = float(surprise_threshold)
        self.ego_imu_threshold = float(ego_imu_threshold)
        self.beta = float(init_beta)
        self.v_floor = float(init_floor)
        self.prev_z: np.ndarray | None = None
        self.prev_blocks: np.ndarray | None = None
        self.smoothed_surprise = 0.0
        self.smoothed_heatmap = np.zeros(16, dtype=np.float32)
        self.last_heatmap: list[float] = [0.0] * 16
        self.last_peak_cell: list[int] = [1, 1]
        self.steps = 0
        self._calib_still: list[float] = []

    @staticmethod
    def _pool_spatial_blocks(patches: np.ndarray | None, grid: int = 4) -> np.ndarray | None:
        if patches is None:
            return None
        p = np.asarray(patches, dtype=np.float32)
        if p.ndim != 2:
            return None
        n, d = p.shape
        side = int(round(math.sqrt(n)))
        if side * side != n or side % grid != 0:
            return None
        b = side // grid
        blocks = p.reshape(grid, b, grid, b, d).mean(axis=(1, 3)).reshape(grid * grid, d)
        norms = np.linalg.norm(blocks, axis=-1, keepdims=True)
        return blocks / np.maximum(norms, 1e-8)

    def update(
        self,
        z: np.ndarray,
        gyro_rms: float,
        accel_rms: float,
        patches: np.ndarray | None = None,
    ) -> tuple[str, float, float, float, float, str]:
        z_vec = np.asarray(z, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(z_vec))
        if norm > 1e-8:
            z_vec = z_vec / norm

        blocks = self._pool_spatial_blocks(patches, grid=4)
        imu_mag = float(gyro_rms) + 2.0 * float(accel_rms)

        if self.prev_z is None:
            self.prev_z = z_vec
            self.prev_blocks = blocks
            self.steps = 1
            return "CALM", 0.0, 0.0, 0.0, 0.0, "IDLE"

        global_delta = max(0.0, 1.0 - float(np.dot(z_vec, self.prev_z)))
        b_deltas: np.ndarray | None = None
        if blocks is not None and self.prev_blocks is not None and blocks.shape == self.prev_blocks.shape:
            b_deltas = np.maximum(0.0, 1.0 - np.sum(blocks * self.prev_blocks, axis=-1))
            top2 = float(np.mean(np.partition(b_deltas, -2)[-2:]))
            visual_delta = 0.5 * global_delta + 0.5 * top2
        else:
            visual_delta = global_delta
        self.prev_z = z_vec
        self.prev_blocks = blocks
        self.steps += 1

        if imu_mag < 0.08 and len(self._calib_still) < 5:
            self._calib_still.append(visual_delta)
            med = float(np.median(self._calib_still))
            self.v_floor = float(np.clip(med * 1.4 + 0.004, 0.004, 0.12))
            self.last_heatmap = [0.0] * 16
            return "CALM", 0.0, visual_delta, 0.0, 0.0, "IDLE"

        if imu_mag < 0.08 and visual_delta < self.v_floor * 1.35:
            self.v_floor = float(np.clip(0.95 * self.v_floor + 0.05 * (visual_delta * 1.3 + 0.003), 0.004, 0.12))

        expected_ego = self.beta * imu_mag
        imu_explained = min(visual_delta, expected_ego)
        residual = max(0.0, visual_delta - self.v_floor - expected_ego)

        if 0.25 <= imu_mag <= 3.5 and visual_delta > self.v_floor:
            inst_beta = (visual_delta - self.v_floor) / imu_mag
            if 0.01 <= inst_beta <= 0.35:
                self.beta = float(np.clip(0.94 * self.beta + 0.06 * inst_beta, 0.02, 0.30))

        if b_deltas is not None:
            raw_hm = np.clip((b_deltas - self.v_floor - expected_ego) / max(self.surprise_scale * 1.4, 1e-6), 0.0, 1.0)
            self.smoothed_heatmap = 0.65 * raw_hm + 0.35 * self.smoothed_heatmap
            peak_idx = int(np.argmax(self.smoothed_heatmap))
            self.last_peak_cell = [peak_idx // 4, peak_idx % 4]
            self.last_heatmap = self.smoothed_heatmap.tolist()

        raw_surprise = min(1.0, residual / max(self.surprise_scale, 1e-6))
        alpha = 0.70 if raw_surprise > self.smoothed_surprise else 0.35
        self.smoothed_surprise = alpha * raw_surprise + (1.0 - alpha) * self.smoothed_surprise

        if self.smoothed_surprise >= self.surprise_threshold:
            state = "SURPRISE"
            verdict = "ATTEND_AND_LOG"
        elif imu_mag >= self.ego_imu_threshold:
            state = "EGO_MOTION"
            verdict = "SUPPRESS_EGO_MOTION"
        else:
            state = "CALM"
            verdict = "IDLE"

        return state, float(self.smoothed_surprise), visual_delta, imu_explained, residual, verdict


class LiveSystemOneAndPolicyGate:
    """Runs clean-MIT `h256-base-int8` System One MLX + DeterministicPolicyGate on fused env state."""

    def __init__(self, pack_dir: pathlib.Path | None) -> None:
        self.rt = None
        self.gate = DeterministicPolicyGate()
        self.seq = 0
        if pack_dir is not None and (pack_dir / "manifest.json").exists():
            try:
                import runtime_nli_mlx as RN

                t0 = time.perf_counter()
                self.rt = RN.NLIRuntime(pack_dir)
                print(
                    f"System One ready: {pack_dir.name} ({self.rt.manifest['model_size_mib']} MiB INT8, "
                    f"load={time.perf_counter() - t0:.2f}s)",
                    flush=True,
                )
            except Exception as exc:
                print(f"System One pack load skipped ({exc}); using deterministic fallback.", flush=True)

    def decide_and_gate(
        self,
        *,
        session_id: str,
        fused: FusedEnvironmentState,
        quiet_hours: bool,
    ) -> dict[str, Any]:
        self.seq += 1
        obs_text = (
            f"{fused.summary_text}. "
            f"Quiet hours policy is {'ACTIVE (do not interrupt user with alerts)' if quiet_hours else 'INACTIVE'}."
        )
        req = {
            "schema": "arkavo.cognition.decision-request/0.1",
            "request_id": str(uuid.uuid4()),
            "consumer": {"app": "arkavo-perception-hub", "version": "0.2.0", "device_class": "mac"},
            "subject": {"kind": "event", "id": f"evt:{session_id}:{self.seq:04d}"},
            "clock": {"wall_unix_s": int(time.time()), "session_id": session_id, "sequence": self.seq},
            "deadline": {"ms": 200, "on_no_answer": "ignore"},
            "observation": {
                "slots": [
                    {
                        "slot": "persona",
                        "text": "Multi-camera guardian perception assistant. Suppress camera pan ego-motion; escalate corroborated multi-camera surprises; respect quiet hours.",
                    },
                    {"slot": "observation", "text": obs_text},
                ],
                "features": {
                    "prediction_error_bp": int(round(fused.env_surprise_score * 10000)),
                    "active_cameras": len(fused.active_cameras),
                    "corroborated": 1 if fused.corroborated else 0,
                    "ane_people": int(fused.total_ane_people),
                    "quiet_hours_active": 1 if quiet_hours else 0,
                },
            },
            "questions": [
                {
                    "key": "attention_action",
                    "primitive": "choice",
                    "text": "How should the multi-camera guardian respond to this fused environment state?",
                    "options": [
                        {"id": "ignore", "text": "Ignore calm or IMU-explained camera pan motion."},
                        {"id": "log_event", "text": "Silently log the visual event without interrupting the user."},
                        {"id": "notify_user", "text": "Alert the user immediately about unexpected scene motion."},
                        {"id": "escalate_s2", "text": "Escalate ambiguous or corroborated multi-camera event to System Two."},
                    ],
                    "decision_type": {"effect": "advisory_to_deterministic_code", "consumer": "sensor-lab.attention"},
                }
            ],
        }

        t0 = time.perf_counter()
        if self.rt is not None:
            res = self.rt.decide(req)[0]
            s1_ms = (time.perf_counter() - t0) * 1000.0
            opts = res["options"]
            probs = res["probs"]
            prob_map = dict(zip(opts, probs))
            s1_action = opts[int(np.argmax(probs))]
            escalate_p = float(res["escalate_p"])
        else:
            s1_ms = 0.2
            if fused.corroborated:
                prob_map = {"ignore": 0.02, "log_event": 0.13, "notify_user": 0.72, "escalate_s2": 0.13}
                s1_action, escalate_p = "notify_user", 0.35
            elif fused.env_state == "SURPRISE":
                prob_map = {"ignore": 0.08, "log_event": 0.32, "notify_user": 0.52, "escalate_s2": 0.08}
                s1_action, escalate_p = "notify_user", 0.28
            else:
                prob_map = {"ignore": 0.88, "log_event": 0.10, "notify_user": 0.01, "escalate_s2": 0.01}
                s1_action, escalate_p = "ignore", 0.04

        is_surprise = fused.env_state in ("SURPRISE", "CORROBORATED_SURPRISE")
        # Resolve exact candidate action BEFORE Policy Gate evaluation so the
        # audited decision-record/0.1 `choice` always matches `executed_action`.
        if quiet_hours and (is_surprise or s1_action == "notify_user"):
            audited_choice = "log_event"
        elif fused.corroborated:
            audited_choice = "notify_user"
        elif is_surprise and s1_action in ("notify_user", "escalate_s2"):
            audited_choice = "notify_user"
        elif is_surprise:
            audited_choice = s1_action
        else:
            audited_choice = "ignore"

        is_real_model = self.rt is not None
        model_id = "system-one:h256-base-int8" if is_real_model else "fallback:rule-table"
        model_version = "2026-12-12" if is_real_model else "n/a"
        weights_digest = (
            self.rt.manifest.get("model_sha256", "sha256:" + "0" * 64)
            if is_real_model
            else "sha256:" + "0" * 64
        )
        if not str(weights_digest).startswith("sha256:"):
            weights_digest = "sha256:" + str(weights_digest)

        prop = ProposedDecision(
            key="attention_action",
            model_id=model_id,
            model_version=model_version,
            weights_digest=weights_digest,
            option_probs=prob_map,
            outcome_kind="answer",
            choice=audited_choice,
            latency_us=int(round(s1_ms * 1000.0)),
        )
        verdict = self.gate.evaluate(req, prop, PolicyContext())
        audit_digest = canonical_digest(verdict.record)

        if not verdict.allowed:
            policy_verdict = f"DENIED:{verdict.blocked_reasons[0] if verdict.blocked_reasons else 'gate'}"
            executed_action = "ignore"
        elif quiet_hours and (is_surprise or s1_action == "notify_user"):
            policy_verdict = "DENIED_QUIET_HOURS"
            executed_action = audited_choice
        elif fused.corroborated:
            policy_verdict = "CORROBORATED_ALERT"
            executed_action = audited_choice
        elif is_surprise:
            policy_verdict = "ALLOW_ALERT" if audited_choice == "notify_user" else "ATTEND_AND_LOG"
            executed_action = audited_choice
        elif fused.env_state == "EGO_MOTION":
            policy_verdict = "SUPPRESS_EGO_MOTION"
            executed_action = audited_choice
        else:
            policy_verdict = "IDLE"
            executed_action = audited_choice

        return {
            "s1_source": model_id,
            "s1_action": s1_action,
            "s1_probs": prob_map,
            "s1_escalate_p": escalate_p,
            "s1_ms": s1_ms,
            "policy_verdict": policy_verdict,
            "executed_action": executed_action,
            "audit_digest": audit_digest,
        }


def summarize_recent_imu(imu_buf: collections.deque[IMUSample], t_start: float, t_end: float) -> tuple[float, float]:
    gyros = []
    accels = []
    for s in imu_buf:
        if t_start <= s.t <= t_end:
            gx, gy, gz = s.rotation_rate
            ax, ay, az = s.user_accel
            gyros.append(gx * gx + gy * gy + gz * gz)
            accels.append(ax * ax + ay * ay + az * az)
    if not gyros:
        return 0.0, 0.0
    return math.sqrt(sum(gyros) / len(gyros)), math.sqrt(sum(accels) / len(accels))


def resolve_bonjour_service(service_name: str, timeout_s: float = 8.0) -> tuple[str, str] | None:
    """Resolve one `_arkavo-sensor._tcp` service to `(ws_url, host_label)`."""
    lookup = subprocess.Popen(
        ["dns-sd", "-L", service_name, "_arkavo-sensor._tcp", "local."],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    host_port: tuple[str, int] | None = None
    deadline = time.monotonic() + timeout_s
    pat = re.compile(r"can be reached at\s+(\S+):(\d+)")
    try:
        assert lookup.stdout is not None
        while time.monotonic() < deadline:
            line = lookup.stdout.readline()
            if not line:
                break
            m = pat.search(line)
            if m:
                host_port = (m.group(1).rstrip("."), int(m.group(2)))
                break
    finally:
        lookup.terminate()
        try:
            lookup.wait(timeout=2)
        except subprocess.TimeoutExpired:
            lookup.kill()

    if host_port is None:
        return None
    host, port = host_port
    try:
        infos = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM)
        if infos:
            ip = infos[0][4][0]
            return f"ws://{ip}:{port}", host
    except socket.gaierror:
        pass
    return f"ws://{host}:{port}", host


class LiveVJEPAEncoder:
    def __init__(self, ckpt_path: pathlib.Path, variant: str = "vitb", img_size: int = 384) -> None:
        import mlx.core as mx
        import vjepa2_1_encoder as VE

        self.mx = mx
        self.VE = VE
        self.img_size = img_size
        t0 = time.perf_counter()
        print(f"Loading V-JEPA 2.1 {variant.upper()} from {ckpt_path}...", flush=True)
        self.encoder, self.embed_dim = VE.load_vjepa2_1_mlx_encoder(
            ckpt_path=ckpt_path,
            variant=variant,
            img_size=img_size,
            num_frames=2,
            dtype_name="fp32",
        )
        dummy = mx.zeros((1, 3, 2, img_size, img_size), dtype=mx.float32)
        for _ in range(2):
            out = self.encoder(dummy)
            mx.eval(out)
        print(
            f"V-JEPA 2.1 {variant.upper()} ready (embed_dim={self.embed_dim}, "
            f"load+warmup={time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    def encode_pair(self, f0: CameraFrameSample, f1: CameraFrameSample) -> tuple[np.ndarray, np.ndarray, float]:
        t0 = time.perf_counter()
        c0 = self.VE.decode_camera_frame_rgb(f0, size=self.img_size)
        c1 = self.VE.decode_camera_frame_rgb(f1, size=self.img_size)
        clip = np.stack([c0, c1], axis=1)[None, ...]
        x = self.mx.array(clip, dtype=self.mx.float32)
        feats = self.encoder(x)
        pooled = self.mx.mean(feats, axis=1)
        self.mx.eval(feats, pooled)
        z = np.array(pooled[0], dtype=np.float32)
        patches = np.array(feats[0], dtype=np.float32)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return z, patches, dt_ms


class MultiCameraEnvironmentHub:
    """Coordinates N cameras (iPhone, iPad, Mac Studio Display) on one shared MLX GPU + Environment Fuser."""

    def __init__(
        self,
        *,
        encoder: LiveVJEPAEncoder,
        s1_gate: LiveSystemOneAndPolicyGate,
        dashboard: LiveDashboardServer | None,
        out_dir: pathlib.Path | None,
        env_session_id: str,
        surprise_scale: float,
        surprise_threshold: float,
    ) -> None:
        self.encoder = encoder
        self.s1_gate = s1_gate
        self.dashboard = dashboard
        self.out_dir = out_dir
        self.env_session_id = env_session_id
        self.surprise_scale = surprise_scale
        self.surprise_threshold = surprise_threshold

        # Single-threaded MLX executor safely serializes V-JEPA 2.1 + System One GPU ops across all cameras
        self.gpu_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.fuser = EnvironmentStateFuser(stale_after_s=4.5, corroborate_window_s=1.5)
        self.analyzer = RealTimeDatasetAnalyzer(
            merge_gap_s=2.5,
            out_jsonl=(out_dir / "interesting_clips.jsonl") if out_dir else None,
        )
        self.quiet_hours = False
        self.last_s1: dict[str, Any] = {
            "s1_action": "ignore",
            "s1_probs": {"ignore": 0.9, "log_event": 0.08, "notify_user": 0.01, "escalate_s2": 0.01},
            "s1_escalate_p": 0.03,
            "s1_ms": 0.0,
            "policy_verdict": "IDLE",
            "executed_action": "ignore",
            "audit_digest": "",
        }
        self._last_s1_wall_t = -999.0
        self._prev_env_state = "CALM"
        self._active_services: dict[str, asyncio.Task[Any]] = {}

    async def on_camera_snapshot(self, snap: CameraSnapshot) -> tuple[FusedEnvironmentState, dict[str, Any]]:
        fused = self.fuser.update(snap)
        now = snap.wall_t
        should_run_s1 = (
            fused.env_state in ("SURPRISE", "CORROBORATED_SURPRISE")
            or fused.env_state != self._prev_env_state
            or (now - self._last_s1_wall_t) >= 1.0
        )
        if should_run_s1:
            loop = asyncio.get_running_loop()
            try:
                self.last_s1 = await loop.run_in_executor(
                    self.gpu_pool,
                    lambda: self.s1_gate.decide_and_gate(
                        session_id=self.env_session_id,
                        fused=fused,
                        quiet_hours=self.quiet_hours,
                    ),
                )
                self._last_s1_wall_t = now
            except Exception as exc:
                print(f"  [SystemOne/Gate error] {exc}", flush=True)
        self._prev_env_state = fused.env_state

        opened = self.analyzer.analyze(
            fused=fused,
            s1_probs=self.last_s1["s1_probs"],
            s1_escalate_p=self.last_s1["s1_escalate_p"],
            policy_verdict=self.last_s1["policy_verdict"],
            audit_digest=self.last_s1["audit_digest"],
        )
        for clip in opened:
            print(
                f"  ★ DATASET CLIP [{clip.clip_id}] -> {clip.recommended_dataset} "
                f"(curiosity={clip.curiosity_score:.2f}): {clip.reason}",
                flush=True,
            )
            if self.out_dir is not None:
                self.analyzer.flush(self.out_dir)

        if self.dashboard is not None:
            dash_payload = {
                "environment": fused.to_dict(),
                "system_one": self.last_s1,
                "quiet_hours": self.quiet_hours,
                "curation": self.analyzer.summary(),
            }
            self.dashboard.publish_feedback(json.dumps(dash_payload, separators=(",", ":")).encode("utf-8"))

        return fused, self.last_s1

    async def run_websocket_camera(self, cam_id: str, label: str, url: str) -> None:
        import websockets

        imu_all: list[IMUSample] = []
        cam_all: list[CameraFrameSample] = []
        aud_all: list[AudioChunkSample] = []
        markers_all: list[SessionEventMarker] = []

        imu_ring: collections.deque[IMUSample] = collections.deque(maxlen=600)
        last_audio_rms = 0.0
        ane_people = 0
        ane_faces = 0
        ane_ms = 0.0

        detector = OnlineIMUSurpriseDetector(
            surprise_scale=self.surprise_scale,
            surprise_threshold=self.surprise_threshold,
        )
        loop = asyncio.get_running_loop()
        pending_frames: list[CameraFrameSample] = []
        frame_ready = asyncio.Event()
        stop_event = asyncio.Event()
        t_wall_start = time.time()
        t_mono_start = time.monotonic()
        last_frame_wall_t = 0.0
        fb_seq = 0
        step_times: collections.deque[float] = collections.deque(maxlen=12)

        print(f"[{label}] Connecting to {url}...", flush=True)
        try:
            async with websockets.connect(url, max_size=16 * 1024 * 1024, open_timeout=8, ping_interval=None) as ws:
                await ws.send(LiveEnvelope(MSG_PAIR_REQUEST, seq=1, payload=b"").encode())

                async def infer_loop() -> None:
                    nonlocal fb_seq
                    prev_t = 0.0
                    encoded_count = 0
                    while not stop_event.is_set():
                        await frame_ready.wait()
                        if stop_event.is_set():
                            break
                        if len(pending_frames) < 2:
                            frame_ready.clear()
                            continue
                        f0, f1 = pending_frames[-2], pending_frames[-1]
                        pending_frames.clear()
                        frame_ready.clear()
                        arrived_mono = last_frame_wall_t

                        try:
                            z, patches, encode_ms = await loop.run_in_executor(
                                self.gpu_pool, self.encoder.encode_pair, f0, f1
                            )
                        except Exception as exc:
                            print(f"[{label}] encode failed, skipping pair: {exc}", flush=True)
                            continue
                        encoded_count += 1
                        now_mono = time.monotonic()
                        step_times.append(now_mono)
                        fps = (
                            (len(step_times) - 1) / max(step_times[-1] - step_times[0], 1e-3)
                            if len(step_times) >= 2
                            else 0.0
                        )
                        t_win_start = prev_t if prev_t > 0 else max(0.0, f0.t - 0.25)
                        gyro_rms, accel_rms = summarize_recent_imu(imu_ring, t_win_start, f1.t)
                        prev_t = f1.t

                        state, score, v_delta, imu_exp, residual, _ = detector.update(
                            z, gyro_rms, accel_rms, patches=patches
                        )
                        e2e_ms = max(encode_ms, (time.monotonic() - arrived_mono) * 1000.0)

                        snap = CameraSnapshot(
                            cam_id=cam_id,
                            label=label,
                            t=f1.t,
                            wall_t=now_mono,
                            state=state,
                            surprise_score=score,
                            visual_delta=v_delta,
                            imu_explained=imu_exp,
                            residual=residual,
                            gyro_rad_s=gyro_rms,
                            accel_g=accel_rms,
                            audio_rms=last_audio_rms,
                            encode_ms=encode_ms,
                            e2e_ms=e2e_ms,
                            fps=fps,
                            heatmap=detector.last_heatmap,
                            peak_cell=detector.last_peak_cell,
                            ane_people=ane_people,
                            ane_faces=ane_faces,
                            ane_ms=ane_ms,
                            has_imu=True,
                        )
                        fused, s1 = await self.on_camera_snapshot(snap)
                        other_surprise = [c for c in fused.surprise_cameras if c != label]
                        peer_alert = (
                            f"CORROBORATED ({len(fused.surprise_cameras)} cams)"
                            if fused.corroborated
                            else (f"ENV ALERT via {', '.join(other_surprise)}" if other_surprise else "")
                        )

                        fb = PerceptionFeedback(
                            t=f1.t,
                            state=state,
                            surprise_score=score,
                            visual_delta=v_delta,
                            imu_explained=imu_exp,
                            residual=residual,
                            gyro_rad_s=gyro_rms,
                            accel_g=accel_rms,
                            audio_rms=last_audio_rms,
                            encode_ms=encode_ms,
                            e2e_ms=e2e_ms,
                            fps=fps,
                            policy_verdict=s1["policy_verdict"],
                            heatmap=detector.last_heatmap,
                            peak_cell=detector.last_peak_cell,
                            s1_action=s1["s1_action"],
                            s1_probs=s1["s1_probs"],
                            s1_escalate_p=s1["s1_escalate_p"],
                            s1_ms=s1["s1_ms"],
                            executed_action=s1["executed_action"],
                            quiet_hours=self.quiet_hours,
                            audit_digest=s1["audit_digest"],
                            ane_people=ane_people,
                            ane_faces=ane_faces,
                            ane_ms=ane_ms,
                            env_state=fused.env_state,
                            env_cameras=len(fused.active_cameras),
                            env_corroborated=fused.corroborated,
                            env_peer_alert=peer_alert,
                            interesting_clips=len(self.analyzer.clips),
                            frames_encoded=encoded_count,
                            markers_recorded=len(markers_all),
                        )
                        fb_seq += 1
                        try:
                            await ws.send(LiveEnvelope(MSG_PERCEPTION_FEEDBACK, seq=fb_seq, payload=fb.to_json_bytes()).encode())
                        except Exception:
                            break

                        print(
                            f"[{label:12s}][{state:10s}] ENV={fused.env_state:21s} ({len(fused.active_cameras)}c) | "
                            f"sur {score:.2f} vis {v_delta:.3f} gyro {gyro_rms:.2f} | "
                            f"enc {encode_ms:4.1f}ms s1 {s1['s1_ms']:3.1f}ms | {s1['policy_verdict']}",
                            flush=True,
                        )

                infer_task = asyncio.create_task(infer_loop())
                try:
                    async for raw in ws:
                        if not isinstance(raw, (bytes, bytearray)):
                            continue
                        env = LiveEnvelope.decode(bytes(raw))
                        if env.msg_type == MSG_PAIR_RESULT:
                            if (env.payload[0] if env.payload else 255) != 0:
                                raise RuntimeError("Pairing rejected")
                        elif env.msg_type == MSG_HELLO:
                            info = json.loads(env.payload.decode("utf-8"))
                            print(f"[{label}] Paired! Streams: {info.get('streams')}", flush=True)
                        elif env.msg_type == MSG_IMU_SAMPLE:
                            s = decode_imu_body(env.payload)
                            imu_all.append(s)
                            imu_ring.append(s)
                        elif env.msg_type == MSG_CAMERA_FRAME:
                            f = decode_camera_body(env.payload)
                            cam_all.append(f)
                            if self.dashboard is not None and f.encoding == CAM_ENC_JPEG:
                                self.dashboard.update_frame(f.payload, cam_id=cam_id)
                            last_frame_wall_t = time.monotonic()
                            pending_frames.append(f)
                            if len(pending_frames) >= 2:
                                frame_ready.set()
                        elif env.msg_type == MSG_AUDIO_CHUNK:
                            a = decode_audio_body(env.payload)
                            aud_all.append(a)
                            if a.fmt == 1 and len(a.payload) >= 2:
                                pcm = np.frombuffer(a.payload, dtype="<i2").astype(np.float32) / 32768.0
                                last_audio_rms = float(np.sqrt(np.mean(pcm * pcm))) if pcm.size else 0.0
                            elif a.fmt == 2 and len(a.payload) >= 4:
                                pcm = np.frombuffer(a.payload, dtype="<f4")
                                last_audio_rms = float(np.sqrt(np.mean(pcm * pcm))) if pcm.size else 0.0
                        elif env.msg_type == MSG_EVENT_MARKER:
                            obj = json.loads(env.payload.decode("utf-8"))
                            mlabel = str(obj["label"])
                            note = obj.get("note")
                            if mlabel == "policy_quiet_hours_on":
                                self.quiet_hours = True
                                print(f"  >>> [{label}] POLICY: Quiet Hours ON (global)", flush=True)
                            elif mlabel == "policy_quiet_hours_off":
                                self.quiet_hours = False
                                print(f"  >>> [{label}] POLICY: Quiet Hours OFF (global)", flush=True)
                            elif mlabel == "ane_vision" and note:
                                try:
                                    v = json.loads(note)
                                    ane_people = int(v.get("people", 0))
                                    ane_faces = int(v.get("faces", 0))
                                    ane_ms = float(v.get("ms", 0.0))
                                except Exception:
                                    pass
                            else:
                                m = SessionEventMarker(t=float(obj["t"]), label=mlabel, note=note)
                                markers_all.append(m)
                                print(f"  >>> [{label}] MARKER t={m.t:.2f}s label={m.label!r}", flush=True)
                        elif env.msg_type == MSG_BYE:
                            print(f"[{label}] Ended live session (BYE).", flush=True)
                            break
                finally:
                    try:
                        await ws.send(LiveEnvelope(MSG_BYE, seq=fb_seq + 1, payload=bytes([0])).encode())
                    except Exception:
                        pass
                    stop_event.set()
                    frame_ready.set()
                    await infer_task
        except Exception as exc:
            print(f"[{label}] Disconnected ({exc})", flush=True)
        finally:
            self.fuser.remove_camera(cam_id)
            if self.dashboard is not None:
                self.dashboard.remove_camera(cam_id)
            if self.out_dir is not None and (cam_all or imu_all):
                safe = re.sub(r"[^a-zA-Z0-9_-]+", "-", cam_id).strip("-") or "cam"
                cam_dir = self.out_dir / safe
                write_session(
                    cam_dir,
                    session_id=f"{self.env_session_id}-{safe}",
                    imu=imu_all,
                    camera=cam_all,
                    audio=aud_all,
                    markers=markers_all,
                    device_model=label,
                    notes=f"Multi-camera environment session ({self.env_session_id})",
                    start_unix_s=t_wall_start,
                    start_host_s=t_mono_start,
                )
                self.analyzer.flush(self.out_dir)
                print(
                    f"[{label}] Saved {len(cam_all)} cam, {len(imu_all)} IMU, {len(markers_all)} markers -> {cam_dir}",
                    flush=True,
                )

    async def run_local_camera(self, index: int, label: str = "Studio Display") -> None:
        """Capture a fixed Mac camera (e.g. Studio Display) into the exact same V-JEPA 2.1 fusion loop."""
        import cv2

        cam_id = f"local-cam-{index}"
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            print(f"[{label}] Could not open local camera index {index} — skipping.", flush=True)
            return
        print(f"[{label}] Opened Mac local camera index {index} (fixed mount, zero IMU).", flush=True)
        detector = OnlineIMUSurpriseDetector(
            surprise_scale=self.surprise_scale,
            surprise_threshold=self.surprise_threshold,
        )
        loop = asyncio.get_running_loop()
        t0 = time.monotonic()
        step_times: collections.deque[float] = collections.deque(maxlen=12)
        pair: list[CameraFrameSample] = []

        def _grab_jpeg() -> CameraFrameSample | None:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                return None
            h, w = bgr.shape[:2]
            side = min(h, w)
            y0, x0 = (h - side) // 2, (w - side) // 2
            crop = cv2.resize(bgr[y0 : y0 + side, x0 : x0 + side], (384, 384), interpolation=cv2.INTER_AREA)
            ok2, enc = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if not ok2:
                return None
            return CameraFrameSample(
                t=time.monotonic() - t0,
                width=384,
                height=384,
                encoding=CAM_ENC_JPEG,
                exposure_duration=0.0,
                payload=enc.tobytes(),
            )

        try:
            while True:
                frame = await asyncio.to_thread(_grab_jpeg)
                if frame is None:
                    await asyncio.sleep(0.15)
                    continue
                if self.dashboard is not None:
                    self.dashboard.update_frame(frame.payload, cam_id=cam_id)
                pair.append(frame)
                if len(pair) >= 2:
                    f0, f1 = pair[-2], pair[-1]
                    pair.clear()
                    arrived = time.monotonic()
                    z, patches, encode_ms = await loop.run_in_executor(
                        self.gpu_pool, self.encoder.encode_pair, f0, f1
                    )
                    now_m = time.monotonic()
                    step_times.append(now_m)
                    fps = (
                        (len(step_times) - 1) / max(step_times[-1] - step_times[0], 1e-3)
                        if len(step_times) >= 2
                        else 0.0
                    )
                    state, score, v_delta, imu_exp, residual, _ = detector.update(z, 0.0, 0.0, patches=patches)
                    snap = CameraSnapshot(
                        cam_id=cam_id,
                        label=label,
                        t=f1.t,
                        wall_t=now_m,
                        state=state,
                        surprise_score=score,
                        visual_delta=v_delta,
                        imu_explained=imu_exp,
                        residual=residual,
                        gyro_rad_s=0.0,
                        accel_g=0.0,
                        audio_rms=0.0,
                        encode_ms=encode_ms,
                        e2e_ms=max(encode_ms, (time.monotonic() - arrived) * 1000.0),
                        fps=fps,
                        heatmap=detector.last_heatmap,
                        peak_cell=detector.last_peak_cell,
                        has_imu=False,
                    )
                    await self.on_camera_snapshot(snap)
                await asyncio.sleep(0.12)
        except asyncio.CancelledError:
            pass
        finally:
            cap.release()
            self.fuser.remove_camera(cam_id)
            if self.dashboard is not None:
                self.dashboard.remove_camera(cam_id)

    async def _camera_supervisor(self, svc: str, cam_id: str, label: str, url: str) -> None:
        """Keep a discovered Bonjour camera connected until it disappears from Bonjour."""
        while svc in self._known_services:
            await self.run_websocket_camera(cam_id, label, url)
            if svc not in self._known_services:
                break
            await asyncio.sleep(2.0)
            resolved = await asyncio.to_thread(resolve_bonjour_service, svc, 5.0)
            if resolved is None:
                break
            url, _ = resolved

    async def bonjour_discovery_loop(self, name_filter: str | None = None) -> None:
        """Continuously discovers ALL `_arkavo-sensor._tcp` devices and attaches each as a live camera."""
        self._known_services: set[str] = set()
        print("Multi-camera Bonjour discovery active (_arkavo-sensor._tcp)...", flush=True)
        proc = await asyncio.create_subprocess_exec(
            "dns-sd", "-B", "_arkavo-sensor._tcp", "local.",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            assert proc.stdout is not None
            while True:
                raw = await proc.stdout.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="ignore").strip()
                if "_arkavo-sensor._tcp." not in line:
                    continue
                svc = line.split("_arkavo-sensor._tcp.", 1)[1].strip()
                if " Rmv " in line:
                    self._known_services.discard(svc)
                    continue
                if " Add " not in line:
                    continue
                if name_filter and name_filter.lower() not in svc.lower():
                    continue
                self._known_services.add(svc)
                existing = self._active_services.get(svc)
                if existing is not None and not existing.done():
                    continue
                resolved = await asyncio.to_thread(resolve_bonjour_service, svc, 8.0)
                if resolved is None:
                    continue
                url, host = resolved
                label = host.replace(".local", "").replace("-", " ") if svc.lower() in ("iphone", "ipad") else svc
                cam_id = re.sub(r"[^a-zA-Z0-9_-]+", "-", svc.lower()).strip("-") or "ios"
                if host and cam_id in ("iphone", "ipad"):
                    cam_id = re.sub(r"[^a-zA-Z0-9_-]+", "-", host.replace(".local", "").lower()).strip("-")
                print(f"Discovered camera {label!r} ({svc!r}) -> {url}", flush=True)
                task = asyncio.create_task(self._camera_supervisor(svc, cam_id, label, url))
                self._active_services[svc] = task
        finally:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                proc.kill()
            for t in list(self._active_services.values()):
                t.cancel()


async def async_main(args: argparse.Namespace) -> None:
    encoder = LiveVJEPAEncoder(pathlib.Path(args.ckpt), variant=args.variant)
    pack_path = pathlib.Path(args.s1_pack) if args.s1_pack else None
    s1_gate = LiveSystemOneAndPolicyGate(pack_path)

    dashboard: LiveDashboardServer | None = None
    if args.dashboard_port > 0:
        dashboard = LiveDashboardServer(host=args.dashboard_host, port=args.dashboard_port)
        await dashboard.start()

    stamp = time.strftime("%Y%m%d-%H%M%S")
    env_sid = f"{args.session_prefix}-{stamp}"
    out_dir = (pathlib.Path(args.out_root) / env_sid) if args.out_root else None

    hub = MultiCameraEnvironmentHub(
        encoder=encoder,
        s1_gate=s1_gate,
        dashboard=dashboard,
        out_dir=out_dir,
        env_session_id=env_sid,
        surprise_scale=args.surprise_scale,
        surprise_threshold=args.surprise_threshold,
    )

    tasks: list[asyncio.Task[Any]] = []
    if args.urls:
        for i, u in enumerate(args.urls):
            tasks.append(asyncio.create_task(hub.run_websocket_camera(f"cam-{i+1}", f"Camera {i+1}", u)))
    if args.discover or not args.urls:
        tasks.append(asyncio.create_task(hub.bonjour_discovery_loop(name_filter=args.name_filter)))
    if args.local_camera is not None:
        tasks.append(asyncio.create_task(hub.run_local_camera(args.local_camera, label="Studio Display")))

    try:
        await asyncio.gather(*tasks)
    except asyncio.CancelledError:
        pass
    finally:
        for t in tasks:
            t.cancel()
        if out_dir is not None:
            summary = hub.analyzer.flush(out_dir)
            print(f"Dataset curation summary ({out_dir}): {summary['counts_by_dataset']}", flush=True)
        if dashboard is not None:
            await dashboard.stop()
        hub.gpu_pool.shutdown(wait=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-Camera Environment Hub + Real-Time Dataset Curation")
    ap.add_argument("--url", dest="urls", action="append", default=[], help="Explicit WebSocket URL(s)")
    ap.add_argument("--discover", action="store_true", help="Continuously discover all iOS devices via Bonjour")
    ap.add_argument("--local-camera", type=int, default=None, help="Optional Mac camera index (e.g. 0 for Studio Display)")
    ap.add_argument("--name-filter", default=None, help="Optional Bonjour service name substring")
    ap.add_argument("--ckpt", default="checkpoints/vjepa2_1/vjepa2_1_vitb_dist_vitG_384.pt")
    ap.add_argument("--variant", default="vitb", choices=["vitb", "vitl"])
    ap.add_argument("--s1-pack", default="experiments/week2-h256-2026-12-12/packs/h256-base-int8")
    ap.add_argument("--dashboard-host", default="127.0.0.1", help="Bind host for companion dashboard (default loopback)")
    ap.add_argument("--dashboard-port", type=int, default=8765)
    ap.add_argument("--out-root", default="datasets/raw", help="Directory for recorded multi-camera sessions & curation JSONL")
    ap.add_argument("--session-prefix", default="env-multicam")
    ap.add_argument("--surprise-scale", type=float, default=0.030)
    ap.add_argument("--surprise-threshold", type=float, default=0.45)
    args = ap.parse_args()

    try:
        asyncio.run(async_main(args))
    except KeyboardInterrupt:
        print("\nStopped by user.", flush=True)


if __name__ == "__main__":
    main()
