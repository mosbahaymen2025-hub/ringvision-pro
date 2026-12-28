"""Geometry-first 3D / multi-view contact features (pure OpenCV/NumPy, non-breaking)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .glove_physics import box_point_min_distance, glove_bbox_from_wrist
from .pose_fusion import PoseDict, compute_guard_boxes, compute_hitboxes, torso_scale


def _center_of_box(box: List[float]) -> Tuple[float, float]:
    return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)


def _single_view_distances(
    att: Optional[PoseDict],
    dfd: Optional[PoseDict],
    hand: str,
    head_r_min: float = 0.020,
) -> Dict[str, Optional[float]]:
    """
    Compute continuous torso-normalized distances from attacker's padded glove center
    to defender's head, guard (closest wrist/elbow/shield box), and body hitboxes.
    """
    empty: Dict[str, Optional[float]] = {
        "glove_to_head": None,
        "glove_to_guard": None,
        "glove_to_body": None,
        "att_wrist_conf": None,
        "dfd_head_conf": None,
    }
    if not att or not dfd:
        return empty
    w_kp = att.get(f"{hand}_wrist")
    e_kp = att.get(f"{hand}_elbow")
    if not w_kp:
        return empty

    att_tlen = max(0.05, torso_scale(att))
    dfd_tlen = max(0.05, torso_scale(dfd))
    norm = 0.5 * (att_tlen + dfd_tlen)

    gbox = glove_bbox_from_wrist((w_kp[0], w_kp[1]), (e_kp[0], e_kp[1]) if e_kp else None, att_tlen)
    g_center = _center_of_box(gbox)

    hboxes = compute_hitboxes(dfd, head_r=head_r_min)
    gboxes = compute_guard_boxes(dfd)

    d_head = box_point_min_distance(hboxes["head"], g_center) / norm
    d_body = box_point_min_distance(hboxes["body"], g_center) / norm
    if gboxes:
        d_guard: Optional[float] = min(box_point_min_distance(gb, g_center) / norm for gb in gboxes)
    else:
        d_guard = None

    nose_kp = dfd.get("nose")
    return {
        "glove_to_head": round(float(d_head), 4),
        "glove_to_guard": round(float(d_guard), 4) if d_guard is not None else None,
        "glove_to_body": round(float(d_body), 4),
        "att_wrist_conf": round(float(w_kp[2]), 3),
        "dfd_head_conf": round(float(nose_kp[2]), 3) if nose_kp else None,
    }


def _post_displacement(
    series: List[Optional[Tuple[float, float]]],
    rel_idx: int,
    norm_scale: float,
    lookahead: int = 3,
) -> float:
    """Measure peak defender displacement (head or guard) within 1..lookahead frames after contact."""
    if not series or rel_idx < 0 or rel_idx >= len(series):
        return 0.0
    p0 = series[rel_idx]
    if p0 is None:
        return 0.0
    max_d = 0.0
    for j in range(rel_idx + 1, min(len(series), rel_idx + 1 + lookahead)):
        pj = series[j]
        if pj is not None:
            d = float(np.hypot(pj[0] - p0[0], pj[1] - p0[1])) / max(0.05, norm_scale)
            if d > max_d:
                max_d = d
    return round(max_d, 4)


def compute_geometry_features(
    att_front: Optional[PoseDict],
    att_back: Optional[PoseDict],
    dfd_front: Optional[PoseDict],
    dfd_back: Optional[PoseDict],
    hand: str,
    vel_list: List[float],
    rel_idx: int,
    eff_fps: float,
    dfd_head_series: List[Optional[Tuple[float, float]]],
    dfd_guard_series: List[Optional[Tuple[float, float]]],
    timestamp_s: float,
    audio_transients: Optional[List[Tuple[float, float]]],
    front_hit: bool,
    back_hit: bool,
    front_conf: float,
    back_conf: float,
    cam_b_fallback: Optional[str],
    distance_m: float,
    head_r_min: float = 0.020,
    audio_match_window_s: float = 0.065,
) -> Dict[str, object]:
    """
    Compute rich, continuous multi-view geometry & occlusion features for a candidate punch.
    Stored separately under `event["geometry_features"]` so the active 12-feature
    `punch_classifier.pkl` and `feedback_labels.jsonl` stay 100% compatible and untouched.
    """
    df = _single_view_distances(att_front, dfd_front, hand, head_r_min=head_r_min)
    db = _single_view_distances(att_back, dfd_back, hand, head_r_min=head_r_min)

    def _fuse_min(vf: Optional[float], vb: Optional[float]) -> Optional[float]:
        vals = [v for v in (vf, vb) if v is not None]
        return round(min(vals), 4) if vals else None

    glove_to_head = _fuse_min(df["glove_to_head"], db["glove_to_head"])
    glove_to_guard = _fuse_min(df["glove_to_guard"], db["glove_to_guard"])
    glove_to_body = _fuse_min(df["glove_to_body"], db["glove_to_body"])

    # Guard-vs-head margin: positive means glove is closer to head than defender's guard
    if glove_to_head is not None and glove_to_guard is not None:
        head_guard_margin: Optional[float] = round(glove_to_guard - glove_to_head, 4)
    else:
        head_guard_margin = None

    # Approach speed (1..3 frames before peak) & pre-impact deceleration
    dt = 1.0 / max(1.0, eff_fps)
    approach_speed = 0.0
    pre_impact_decel = 0.0
    if vel_list and 0 <= rel_idx < len(vel_list):
        pre_slice = vel_list[max(0, rel_idx - 3):rel_idx + 1]
        approach_speed = round(float(np.mean(pre_slice)), 3) if pre_slice else 0.0
        post_slice = vel_list[rel_idx + 1:min(len(vel_list), rel_idx + 4)]
        if post_slice:
            v_drop = max(pre_slice) - min(post_slice)
            pre_impact_decel = round(max(0.0, v_drop) / max(dt, len(post_slice) * dt), 2)

    # Defender head vs guard displacement post-contact (separates clean snap from guard absorption)
    norm_dfd = 0.16
    if dfd_front:
        norm_dfd = torso_scale(dfd_front)
    elif dfd_back:
        norm_dfd = torso_scale(dfd_back)
    head_disp_post = _post_displacement(dfd_head_series, rel_idx, norm_dfd, lookahead=3)
    guard_disp_post = _post_displacement(dfd_guard_series, rel_idx, norm_dfd, lookahead=3)

    # Nearest audio transient alignment (ms offset + z-score)
    audio_align_ms: Optional[float] = None
    audio_peak_z = 0.0
    if audio_transients:
        best_dt = 999.0
        for t_pk, z in audio_transients:
            diff = t_pk - timestamp_s
            if abs(diff) <= audio_match_window_s and z >= audio_peak_z:
                audio_peak_z = float(z)
                best_dt = diff
        if best_dt < 999.0:
            audio_align_ms = round(best_dt * 1000.0, 1)

    # Cross-view agreement & ray/depth consistency
    if cam_b_fallback is not None:
        agreement = f"front_only_{cam_b_fallback}"
    elif front_hit and back_hit:
        agreement = "both_hit"
    elif front_hit or back_hit:
        agreement = "single_hit"
    else:
        agreement = "both_miss"

    # Depth consistency score in [0..1] when both views report distance to head
    depth_consistency: Optional[float] = None
    if df["glove_to_head"] is not None and db["glove_to_head"] is not None:
        diff_d = abs(df["glove_to_head"] - db["glove_to_head"])
        depth_consistency = round(float(np.clip(1.0 - diff_d / 1.5, 0.0, 1.0)), 3)

    return {
        "glove_to_head_dist": glove_to_head,
        "glove_to_guard_dist": glove_to_guard,
        "glove_to_body_dist": glove_to_body,
        "head_guard_margin": head_guard_margin,
        "glove_to_head_front": df["glove_to_head"],
        "glove_to_head_back": db["glove_to_head"],
        "glove_to_guard_front": df["glove_to_guard"],
        "glove_to_guard_back": db["glove_to_guard"],
        "approach_speed": approach_speed,
        "pre_impact_decel": pre_impact_decel,
        "head_disp_post": head_disp_post,
        "guard_disp_post": guard_disp_post,
        "audio_align_ms": audio_align_ms,
        "audio_peak_z": round(audio_peak_z, 2),
        "front_vis_conf": round(float(front_conf), 3),
        "back_vis_conf": round(float(back_conf), 3),
        "cam_b_fallback": cam_b_fallback,
        "cross_view_agreement": agreement,
        "depth_consistency": depth_consistency,
        "distance_m": round(float(distance_m), 2),
    }
