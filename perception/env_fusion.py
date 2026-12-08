"""Multi-camera environment world-state fusion and real-time dataset curation analyzer.

Combines N live camera streams (e.g. iPhone 16 Pro Max + iPad Pro + Mac Studio Display)
into one unified environment state, detects cross-view corroboration and blind-spot
alerts, and continuously scores temporal windows for ML dataset value across 5
curation signals:
  1. `corroborated_anomaly`       -> `world-model-positives`
  2. `ego_vs_scene_disagreement`  -> `world-model-hard-negatives`
  3. `ane_jepa_divergence`        -> `jepa-beyond-person-detector`
  4. `high_s1_uncertainty`        -> `system-one-active-learning`
  5. `policy_gate_conflict`       -> `policy-gate-edge-cases`
"""
from __future__ import annotations

import collections
import dataclasses
import json
import math
import pathlib
import time
from typing import Any


@dataclasses.dataclass
class CameraSnapshot:
    cam_id: str
    label: str
    t: float
    wall_t: float
    state: str  # "CALM" | "EGO_MOTION" | "SURPRISE"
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
    heatmap: list[float]
    peak_cell: list[int]
    ane_people: int = 0
    ane_faces: int = 0
    ane_ms: float = 0.0
    has_imu: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "cam_id": self.cam_id,
            "label": self.label,
            "t": round(self.t, 3),
            "state": self.state,
            "surprise_score": round(self.surprise_score, 4),
            "visual_delta": round(self.visual_delta, 4),
            "imu_explained": round(self.imu_explained, 4),
            "gyro_rad_s": round(self.gyro_rad_s, 3),
            "encode_ms": round(self.encode_ms, 1),
            "e2e_ms": round(self.e2e_ms, 1),
            "fps": round(self.fps, 1),
            "heatmap": [round(float(x), 3) for x in self.heatmap],
            "peak_cell": self.peak_cell,
            "ane_people": self.ane_people,
            "ane_faces": self.ane_faces,
            "ane_ms": round(self.ane_ms, 1),
            "has_imu": self.has_imu,
        }


@dataclasses.dataclass
class FusedEnvironmentState:
    wall_t: float
    env_state: str  # "CALM" | "EGO_MOTION" | "SURPRISE" | "CORROBORATED_SURPRISE"
    env_surprise_score: float
    corroborated: bool
    active_cameras: list[str]
    surprise_cameras: list[str]
    ego_cameras: list[str]
    total_ane_people: int
    total_ane_faces: int
    summary_text: str
    cameras: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "wall_t": round(self.wall_t, 3),
            "env_state": self.env_state,
            "env_surprise_score": round(self.env_surprise_score, 4),
            "corroborated": self.corroborated,
            "active_cameras": self.active_cameras,
            "surprise_cameras": self.surprise_cameras,
            "ego_cameras": self.ego_cameras,
            "total_ane_people": self.total_ane_people,
            "total_ane_faces": self.total_ane_faces,
            "summary_text": self.summary_text,
            "cameras": self.cameras,
        }


class EnvironmentStateFuser:
    """Fuses N camera feeds in one physical environment with cross-camera corroboration."""

    def __init__(self, *, stale_after_s: float = 4.0, corroborate_window_s: float = 1.5) -> None:
        self.stale_after_s = float(stale_after_s)
        self.corroborate_window_s = float(corroborate_window_s)
        self._cameras: dict[str, CameraSnapshot] = {}
        self._last_surprise_wall_t: dict[str, float] = {}

    def remove_camera(self, cam_id: str) -> None:
        self._cameras.pop(cam_id, None)
        self._last_surprise_wall_t.pop(cam_id, None)

    def update(self, snap: CameraSnapshot) -> FusedEnvironmentState:
        self._cameras[snap.cam_id] = snap
        if snap.state == "SURPRISE":
            self._last_surprise_wall_t[snap.cam_id] = snap.wall_t
        return self.fuse(now_wall_t=snap.wall_t)

    def fuse(self, now_wall_t: float | None = None) -> FusedEnvironmentState:
        now = time.monotonic() if now_wall_t is None else float(now_wall_t)
        # Drop stale cameras
        stale = [cid for cid, s in self._cameras.items() if (now - s.wall_t) > self.stale_after_s]
        for cid in stale:
            self.remove_camera(cid)

        snaps = list(self._cameras.values())
        active_labels = [s.label for s in snaps]
        surprise_labels = [
            s.label
            for s in snaps
            if s.state == "SURPRISE"
            or (now - self._last_surprise_wall_t.get(s.cam_id, -999.0)) <= self.corroborate_window_s
        ]
        ego_labels = [s.label for s in snaps if s.state == "EGO_MOTION"]

        max_score = max((s.surprise_score for s in snaps), default=0.0)
        corroborated = len(surprise_labels) >= 2
        if corroborated:
            env_state = "CORROBORATED_SURPRISE"
            env_score = min(1.0, max_score * 1.15 + 0.12)
        elif surprise_labels:
            env_state = "SURPRISE"
            env_score = max_score
        elif ego_labels:
            env_state = "EGO_MOTION"
            env_score = max_score
        else:
            env_state = "CALM"
            env_score = max_score

        total_people = sum(s.ane_people for s in snaps)
        total_faces = sum(s.ane_faces for s in snaps)

        per_cam_desc = []
        for s in snaps:
            per_cam_desc.append(
                f"{s.label}: {s.state} (sur={s.surprise_score:.2f}, gyro={s.gyro_rad_s:.2f}r/s, "
                f"ANE={s.ane_people}P/{s.ane_faces}F)"
            )
        summary = (
            f"Multi-camera environment ({len(snaps)} active: {', '.join(active_labels) or 'none'}) -> "
            f"{env_state} (corroborated={corroborated}). " + "; ".join(per_cam_desc)
        )

        return FusedEnvironmentState(
            wall_t=now,
            env_state=env_state,
            env_surprise_score=float(env_score),
            corroborated=corroborated,
            active_cameras=active_labels,
            surprise_cameras=surprise_labels,
            ego_cameras=ego_labels,
            total_ane_people=total_people,
            total_ane_faces=total_faces,
            summary_text=summary,
            cameras={s.cam_id: s.to_dict() for s in snaps},
        )


@dataclasses.dataclass
class InterestingClip:
    clip_id: str
    t_start: float
    t_end: float
    category: str
    recommended_dataset: str
    curiosity_score: float
    cameras: list[str]
    reason: str
    metrics: dict[str, Any]
    audit_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "t_start": round(self.t_start, 2),
            "t_end": round(self.t_end, 2),
            "duration_s": round(max(0.25, self.t_end - self.t_start), 2),
            "category": self.category,
            "recommended_dataset": self.recommended_dataset,
            "curiosity_score": round(self.curiosity_score, 3),
            "cameras": self.cameras,
            "reason": self.reason,
            "metrics": self.metrics,
            "audit_digest": self.audit_digest,
        }


def shannon_entropy_norm(probs: dict[str, float]) -> float:
    """Normalized Shannon entropy in [0, 1] over a discrete action distribution."""
    vals = [max(0.0, float(v)) for v in probs.values()]
    total = sum(vals)
    if total <= 0 or len(vals) <= 1:
        return 0.0
    h = 0.0
    for v in vals:
        p = v / total
        if p > 1e-12:
            h -= p * math.log(p)
    return float(min(1.0, h / math.log(len(vals))))


class RealTimeDatasetAnalyzer:
    """Identifies high-value ML dataset segments live from multi-camera + System One + Policy Gate telemetry."""

    CATEGORY_DATASET = {
        "corroborated_anomaly": "world-model-positives",
        "ego_vs_scene_disagreement": "world-model-hard-negatives",
        "ane_jepa_divergence": "jepa-beyond-person-detector",
        "high_s1_uncertainty": "system-one-active-learning",
        "policy_gate_conflict": "policy-gate-edge-cases",
    }

    def __init__(self, *, merge_gap_s: float = 2.5, out_jsonl: pathlib.Path | None = None) -> None:
        self.merge_gap_s = float(merge_gap_s)
        self.out_jsonl = out_jsonl
        self._start_wall_t: float | None = None
        self._clip_seq = 0
        self._active_by_cat: dict[str, InterestingClip] = {}
        self.clips: list[InterestingClip] = []
        self.counts_by_dataset: collections.Counter[str] = collections.Counter()
        self.counts_by_category: collections.Counter[str] = collections.Counter()

    def _rel_t(self, wall_t: float) -> float:
        if self._start_wall_t is None:
            self._start_wall_t = wall_t
        return max(0.0, wall_t - self._start_wall_t)

    def _record_signal(
        self,
        *,
        rel_t: float,
        category: str,
        curiosity: float,
        cameras: list[str],
        reason: str,
        metrics: dict[str, Any],
        audit_digest: str,
    ) -> InterestingClip | None:
        dataset = self.CATEGORY_DATASET[category]
        prev = self._active_by_cat.get(category)
        if prev is not None and (rel_t - prev.t_end) <= self.merge_gap_s:
            prev.t_end = rel_t
            prev.curiosity_score = max(prev.curiosity_score, curiosity)
            prev.cameras = sorted(set(prev.cameras) | set(cameras))
            prev.reason = reason
            prev.metrics = metrics
            if audit_digest:
                prev.audit_digest = audit_digest
            return None

        self._clip_seq += 1
        clip = InterestingClip(
            clip_id=f"clip-{self._clip_seq:03d}",
            t_start=rel_t,
            t_end=rel_t,
            category=category,
            recommended_dataset=dataset,
            curiosity_score=curiosity,
            cameras=list(cameras),
            reason=reason,
            metrics=metrics,
            audit_digest=audit_digest,
        )
        self._active_by_cat[category] = clip
        self.clips.append(clip)
        self.counts_by_dataset[dataset] += 1
        self.counts_by_category[category] += 1
        return clip

    def analyze(
        self,
        *,
        fused: FusedEnvironmentState,
        s1_probs: dict[str, float],
        s1_escalate_p: float,
        policy_verdict: str,
        audit_digest: str = "",
    ) -> list[InterestingClip]:
        """Score current fused environment tick and return any newly opened InterestingClips."""
        rel_t = self._rel_t(fused.wall_t)
        opened: list[InterestingClip] = []
        cams = fused.cameras

        # 1. Cross-camera corroborated anomaly (high-precision world-model positive)
        if fused.corroborated:
            c = self._record_signal(
                rel_t=rel_t,
                category="corroborated_anomaly",
                curiosity=min(1.0, 0.70 + 0.30 * fused.env_surprise_score),
                cameras=fused.surprise_cameras,
                reason=f"{len(fused.surprise_cameras)} cameras corroborated unexpected motion ({', '.join(fused.surprise_cameras)})",
                metrics={"env_surprise": round(fused.env_surprise_score, 3), "n_cams": len(fused.surprise_cameras)},
                audit_digest=audit_digest,
            )
            if c:
                opened.append(c)

        # 2. Ego-motion vs stationary-scene disagreement (gold-standard IMU disentanglement hard negative)
        if fused.ego_cameras and len(fused.active_cameras) >= 2:
            stationary_surprise = [c for c in fused.surprise_cameras if c not in fused.ego_cameras]
            stationary_calm = [
                d["label"] for d in cams.values() if d["state"] == "CALM" and d["label"] not in fused.ego_cameras
            ]
            if stationary_surprise:
                c = self._record_signal(
                    rel_t=rel_t,
                    category="ego_vs_scene_disagreement",
                    curiosity=0.92,
                    cameras=sorted(set(fused.ego_cameras + stationary_surprise)),
                    reason=f"Blind-spot save: {', '.join(fused.ego_cameras)} panning while {', '.join(stationary_surprise)} caught surprise",
                    metrics={"ego": fused.ego_cameras, "surprise": stationary_surprise},
                    audit_digest=audit_digest,
                )
                if c:
                    opened.append(c)
            elif stationary_calm and any(d["gyro_rad_s"] >= 0.65 for d in cams.values()):
                c = self._record_signal(
                    rel_t=rel_t,
                    category="ego_vs_scene_disagreement",
                    curiosity=0.72,
                    cameras=sorted(set(fused.ego_cameras + stationary_calm)),
                    reason=f"Hard-negative pan pair: {', '.join(fused.ego_cameras)} high-gyro pan while {', '.join(stationary_calm)} confirms static room",
                    metrics={"ego": fused.ego_cameras, "calm_ref": stationary_calm},
                    audit_digest=audit_digest,
                )
                if c:
                    opened.append(c)

        # 3. ANE vs V-JEPA divergence (where V-JEPA catches non-human motion ANE misses!)
        if fused.surprise_cameras and fused.total_ane_people == 0 and fused.total_ane_faces == 0:
            c = self._record_signal(
                rel_t=rel_t,
                category="ane_jepa_divergence",
                curiosity=min(1.0, 0.55 + 0.45 * fused.env_surprise_score),
                cameras=fused.surprise_cameras,
                reason=f"V-JEPA surprise ({fused.env_surprise_score:.2f}) with 0 Vision ANE people/faces — non-human object/scene event",
                metrics={"env_surprise": round(fused.env_surprise_score, 3), "ane_people": 0, "ane_faces": 0},
                audit_digest=audit_digest,
            )
            if c:
                opened.append(c)

        # 4. System One active-learning candidate (high entropy or escalation uncertainty)
        ent = shannon_entropy_norm(s1_probs)
        if s1_escalate_p >= 0.45 or (ent >= 0.72 and fused.env_state != "CALM"):
            c = self._record_signal(
                rel_t=rel_t,
                category="high_s1_uncertainty",
                curiosity=min(1.0, max(s1_escalate_p, ent)),
                cameras=fused.active_cameras,
                reason=f"System One uncertain (entropy={ent:.2f}, escalate_p={s1_escalate_p:.2f}) — label for next fine-tune",
                metrics={"entropy": round(ent, 3), "escalate_p": round(s1_escalate_p, 3)},
                audit_digest=audit_digest,
            )
            if c:
                opened.append(c)

        # 5. Policy Gate conflict (model proposed action blocked by deterministic rule)
        if policy_verdict.startswith("DENIED"):
            c = self._record_signal(
                rel_t=rel_t,
                category="policy_gate_conflict",
                curiosity=0.88,
                cameras=fused.surprise_cameras or fused.active_cameras,
                reason=f"Deterministic Policy Gate blocked alert ({policy_verdict}) — policy-alignment edge case",
                metrics={"policy_verdict": policy_verdict},
                audit_digest=audit_digest,
            )
            if c:
                opened.append(c)

        return opened

    def flush(self, out_dir: pathlib.Path | None = None) -> dict[str, Any]:
        target_dir = out_dir or (self.out_jsonl.parent if self.out_jsonl else None)
        summary = self.summary()
        if target_dir is not None and self.clips:
            target_dir.mkdir(parents=True, exist_ok=True)
            jsonl_path = target_dir / "interesting_clips.jsonl"
            with jsonl_path.open("w") as f:
                for clip in self.clips:
                    f.write(json.dumps(clip.to_dict()) + "\n")
            (target_dir / "curation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary

    def summary(self) -> dict[str, Any]:
        ranked = sorted(self.clips, key=lambda c: (-c.curiosity_score, c.t_start))
        return {
            "total_interesting_clips": len(self.clips),
            "counts_by_dataset": dict(self.counts_by_dataset),
            "counts_by_category": dict(self.counts_by_category),
            "recent_clips": [c.to_dict() for c in self.clips[-12:][::-1]],
            "top_clips": [c.to_dict() for c in ranked[:5]],
        }
