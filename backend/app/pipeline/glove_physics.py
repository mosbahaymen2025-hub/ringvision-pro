"""Glove-specific ROI tracking & Impact Physics Filter (deceleration recoil, head-snap, audio pop)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


def glove_bbox_from_wrist(
    wrist_xy: Tuple[float, float],
    elbow_xy: Optional[Tuple[float, float]],
    torso_len: float,
) -> List[float]:
    """
    Anchor a padded glove ROI crop extending slightly past the wrist along the
    elbow→wrist vector so tracking locks onto the padded glove area, not just the wrist bone.
    """
    wx, wy = wrist_xy
    if elbow_xy is not None:
        vx = wx - elbow_xy[0]
        vy = wy - elbow_xy[1]
        norm = float(np.hypot(vx, vy)) + 1e-6
        gx = wx + (vx / norm) * torso_len * 0.14
        gy = wy + (vy / norm) * torso_len * 0.14
    else:
        gx, gy = wx, wy

    r = max(0.018, torso_len * 0.16)
    return [round(gx - r, 4), round(gy - r, 4), round(gx + r, 4), round(gy + r, 4)]


def box_point_min_distance(box: List[float], pt: Tuple[float, float]) -> float:
    """Minimum Euclidean distance from a point to an axis-aligned rectangle [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = box
    cx = min(max(pt[0], x1), x2)
    cy = min(max(pt[1], y1), y2)
    return float(np.hypot(pt[0] - cx, pt[1] - cy))


def boxes_intersect(a: List[float], b: List[float], margin: float = 0.0) -> bool:
    return not (
        a[2] + margin < b[0]
        or a[0] - margin > b[2]
        or a[3] + margin < b[1]
        or a[1] - margin > b[3]
    )


def evaluate_impact_physics(
    velocity_series: List[float],
    peak_idx: int,
    fps: float,
    defender_head_series: List[Optional[Tuple[float, float]]],
    timestamp_s: float,
    audio_transients: Optional[List[Tuple[float, float]]] = None,
    target_zone: str = "head",
    decel_threshold: float = 18.0,
    head_snap_threshold: float = 8.5,
    audio_z_threshold: float = 2.8,
) -> Dict[str, object]:
    """
    Combine 3 physics-based impact confirmation signals to eliminate false-positive near-misses:
      1. Sudden Deceleration (glove snap-back / recoil upon solid contact)
      2. Defender Head Displacement (nose/ear micro head-snap within 1–3 frames post-contact)
      3. Audio Transient Fusion ('thud/pop' sharp peak aligned within ±45ms)
    """
    dt = 1.0 / max(1.0, fps)

    # 1. Sudden deceleration right after peak velocity
    decel = 0.0
    if 0 <= peak_idx < len(velocity_series) - 1:
        v_peak = velocity_series[peak_idx]
        v_after = min(velocity_series[peak_idx + 1: min(len(velocity_series), peak_idx + 4)])
        span_dt = max(dt, min(3, len(velocity_series) - 1 - peak_idx) * dt)
        decel = max(0.0, (v_peak - v_after) / span_dt)
    decel_hit = decel >= decel_threshold

    # 2. Defender head acceleration spike within 1–3 frames after contact
    head_snap = 0.0
    start_h = max(1, peak_idx)
    end_h = min(len(defender_head_series) - 1, peak_idx + 4)
    vels = []
    for i in range(max(0, start_h - 1), end_h + 1):
        p0 = defender_head_series[i - 1] if i > 0 else None
        p1 = defender_head_series[i]
        if p0 and p1:
            vels.append(float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])) / dt)
        else:
            vels.append(0.0)
    if len(vels) >= 2:
        accels = [abs(vels[k] - vels[k - 1]) / dt for k in range(1, len(vels))]
        head_snap = max(accels) if accels else 0.0
    head_snap_hit = (target_zone == "head" and head_snap >= head_snap_threshold) or (
        target_zone == "body" and head_snap >= head_snap_threshold * 0.55
    )

    # 3. Audio spike fusion within ±45ms window
    audio_z = 0.0
    audio_hit = False
    if audio_transients:
        for t_pk, z in audio_transients:
            if abs(t_pk - timestamp_s) <= 0.045 and z > audio_z:
                audio_z = z
        audio_hit = audio_z >= audio_z_threshold

    score = 0.0
    if decel_hit:
        score += 0.42
    else:
        score += min(0.25, decel / max(1e-3, decel_threshold) * 0.25)

    if head_snap_hit:
        score += 0.36
    else:
        score += min(0.20, head_snap / max(1e-3, head_snap_threshold) * 0.20)

    if audio_transients is not None:
        if audio_hit:
            score += 0.22
        else:
            score += min(0.10, audio_z / max(1e-3, audio_z_threshold) * 0.10)
    else:
        score = min(1.0, score * 1.25)

    return {
        "deceleration": round(float(decel), 2),
        "decel_confirmed": decel_hit,
        "head_snap_accel": round(float(head_snap), 2),
        "head_snap_confirmed": head_snap_hit,
        "audio_peak_z": round(float(audio_z), 2),
        "audio_confirmed": audio_hit,
        "physics_score": round(float(np.clip(score, 0.0, 0.99)), 3),
    }
