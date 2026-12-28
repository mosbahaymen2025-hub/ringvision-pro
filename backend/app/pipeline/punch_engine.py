"""Hybrid kinematic + spatial + temporal state-machine punch detection & classification engine."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from .config import PipelineConfig
from .glove_physics import (
    boxes_intersect,
    evaluate_impact_physics,
    glove_bbox_from_wrist,
)
from .pose_fusion import PoseDict, compute_guard_boxes, compute_hitboxes, joint_angle_deg, torso_scale


@dataclass
class HandSample:
    t: float
    frame_idx: int
    wrist: Tuple[float, float]
    elbow: Tuple[float, float]
    shoulder: Tuple[float, float]
    elbow_angle: float
    extension_dist: float  # normalized by torso length
    velocity: float        # torso lengths / second
    view_source: str       # 'front', 'back', 'fused'
    conf: float


class HandPunchStateMachine:
    """
    Temporal sequence classifier enforcing the full phase cycle:
      Guard -> Initiation -> Peak Extension -> Retraction
    over a sliding 12–16 frame window to reject shoulder feints, hand-fighting,
    holding a high guard, and clinches.
    """

    def __init__(self, fighter_id: str, hand: str, config: PipelineConfig, is_orthodox: bool = True) -> None:
        self.fighter_id = fighter_id
        self.hand = hand  # 'left' or 'right'
        self.cfg = config
        self.is_orthodox = is_orthodox
        self.window: Deque[HandSample] = deque(maxlen=config.temporal_window_frames)
        self.state: str = "guard"
        self.peak_sample: Optional[HandSample] = None
        self.init_sample: Optional[HandSample] = None
        self.last_punch_ms: float = -1e9
        self.recent_velocities: Deque[float] = deque(maxlen=24)

    def _classify_punch(self, start: HandSample, peak: HandSample, torso_len: float) -> Tuple[str, float]:
        """Classify punch type from wrist trajectory vector relative to shoulder/torso and elbow angle."""
        dx = (peak.wrist[0] - start.wrist[0]) / max(0.05, torso_len)
        dy = (peak.wrist[1] - start.wrist[1]) / max(0.05, torso_len)  # negative is UP in image coords
        lateral_ratio = abs(dx) / (abs(dy) + abs(dx) + 1e-6)
        upward_ratio = (-dy) / (abs(dy) + abs(dx) + 1e-6)

        elbow_ang = peak.elbow_angle
        is_lead = (self.hand == "left") if self.is_orthodox else (self.hand == "right")

        # Uppercut: strong upward trajectory originating below shoulder/chest level
        if start.wrist[1] > start.shoulder[1] + torso_len * 0.12 and upward_ratio > 0.56 and dy < -0.35:
            return "uppercut", 0.86

        # Hook: bent elbow (~72–118°) with lateral arc motion
        if self.cfg.hook_elbow_min_deg <= elbow_ang <= self.cfg.hook_elbow_max_deg and lateral_ratio > 0.45:
            return "hook", 0.88

        # Straight punches (Jab / Cross)
        if is_lead:
            return "jab", 0.91
        return "cross", 0.90

    def step(
        self,
        sample: HandSample,
        torso_len: float,
        is_clinch: bool,
    ) -> Optional[Dict[str, object]]:
        self.window.append(sample)
        self.recent_velocities.append(sample.velocity)

        if is_clinch and self.cfg.enable_clinch_gate:
            # Strict punch triggers pause during confirmed clinch states (>0.7s proximity)
            self.state = "guard"
            self.peak_sample = None
            self.init_sample = None
            return None

        t_ms = sample.t * 1000.0
        vel_thr = self.cfg.velocity_threshold_torso_per_sec

        if self.state == "guard":
            if sample.velocity > vel_thr * 0.62 and sample.extension_dist > 0.58:
                self.state = "initiation"
                self.init_sample = self.window[-2] if len(self.window) >= 2 else sample
                self.peak_sample = sample
        elif self.state == "initiation":
            if self.peak_sample is None or sample.extension_dist >= self.peak_sample.extension_dist:
                self.peak_sample = sample
            if sample.velocity >= vel_thr and sample.extension_dist >= 0.92:
                self.state = "peak_extension"
            elif sample.velocity < vel_thr * 0.35 and (sample.t - (self.init_sample.t if self.init_sample else sample.t)) > 0.25:
                # Feint rejected
                self.state = "guard"
                self.peak_sample = None
                self.init_sample = None
        elif self.state == "peak_extension":
            if self.peak_sample is None or sample.extension_dist >= self.peak_sample.extension_dist:
                self.peak_sample = sample
            # Retraction begins when extension falls by >14% from peak or elbow closes back
            if self.peak_sample and sample.extension_dist < self.peak_sample.extension_dist * 0.86:
                self.state = "retraction"
        elif self.state == "retraction":
            # Full state cycle completed -> apply 180–220ms temporal NMS per hand
            peak = self.peak_sample
            start = self.init_sample
            self.state = "guard"
            self.peak_sample = None
            self.init_sample = None

            if peak is not None and start is not None and (peak.t * 1000.0 - self.last_punch_ms) >= self.cfg.nms_cooldown_ms:
                self.last_punch_ms = peak.t * 1000.0
                ptype, cls_conf = self._classify_punch(start, peak, torso_len)
                return {
                    "fighter_id": self.fighter_id,
                    "hand": self.hand,
                    "punch_type": ptype,
                    "type_confidence": cls_conf,
                    "timestamp": round(peak.t, 3),
                    "frame_idx": peak.frame_idx,
                    "peak_velocity": round(peak.velocity, 2),
                    "elbow_angle": round(peak.elbow_angle, 1),
                    "extension": round(peak.extension_dist, 2),
                    "view_source": peak.view_source,
                    "pose_confidence": round(peak.conf, 3),
                    "wrist_xy": peak.wrist,
                    "elbow_xy": peak.elbow,
                }

        return None


def check_dual_view_hit(
    attacker_pose_front: Optional[PoseDict],
    attacker_pose_back: Optional[PoseDict],
    defender_pose_front: Optional[PoseDict],
    defender_pose_back: Optional[PoseDict],
    hand: str,
    range_state: str,
    require_both_views: bool = False,
    hit_margin: float = 0.010,
    hit_margin_torso_ratio: float = 0.06,
    head_r_min: float = 0.020,
) -> Dict[str, object]:
    """
    Check attacker glove bounding-box intersection against BOTH:
      1. Defender Head & Body target hitboxes (tightened & scaled to fighter torso size)
      2. Defender Hand / Guard protection boxes (wrists, elbows, raised high-guard zone)
    Returns front/back hit + guard-block flags so downstream scoring can distinguish
    clean `landed` shots from `blocked` guard deflections and `missed` shots.
    """
    if range_state == "out_of_range":
        return {
            "landed": False,
            "target_zone": "head",
            "front_hit": False,
            "back_hit": False,
            "front_guard": False,
            "back_guard": False,
            "guard_blocked": False,
        }

    def _single_view(att: Optional[PoseDict], dfd: Optional[PoseDict]) -> Tuple[bool, str, bool]:
        if not att or not dfd:
            return False, "head", False
        w_key = f"{hand}_wrist"
        e_key = f"{hand}_elbow"
        wrist = att.get(w_key)
        elbow = att.get(e_key)
        if not wrist:
            return False, "head", False
        tlen = torso_scale(att)
        dfd_tlen = torso_scale(dfd)
        margin = max(0.006, min(hit_margin, dfd_tlen * hit_margin_torso_ratio))
        gbox = glove_bbox_from_wrist((wrist[0], wrist[1]), (elbow[0], elbow[1]) if elbow else None, tlen)
        hboxes = compute_hitboxes(dfd, head_r=head_r_min)
        gboxes = compute_guard_boxes(dfd)
        guard_hit = any(boxes_intersect(gbox, gb, margin=margin) for gb in gboxes)

        if boxes_intersect(gbox, hboxes["head"], margin=margin):
            return True, "head", guard_hit
        if boxes_intersect(gbox, hboxes["body"], margin=margin):
            return True, "body", guard_hit
        return False, "head", guard_hit

    hit_f, zone_f, gf = _single_view(attacker_pose_front, defender_pose_front)
    hit_b, zone_b, gb = _single_view(attacker_pose_back, defender_pose_back)
    landed = (hit_f and hit_b) if require_both_views else (hit_f or hit_b)
    target_zone = zone_f if hit_f else zone_b
    return {
        "landed": landed,
        "target_zone": target_zone,
        "front_hit": hit_f,
        "back_hit": hit_b,
        "front_guard": gf,
        "back_guard": gb,
        "guard_blocked": gf or gb,
    }


def detect_clinch_windows(
    range_timeline: List[Dict[str, object]],
    hold_seconds: float = 0.70,
) -> List[Dict[str, float]]:
    """
    Group consecutive frames where torso centers are closer than the clinch distance
    threshold for more than `hold_seconds` (default 0.7s).
    """
    windows: List[Dict[str, float]] = []
    start_t: Optional[float] = None
    last_t: float = 0.0

    for item in range_timeline:
        t = float(item["t"])
        if item.get("state") == "clinch":
            if start_t is None:
                start_t = t
            last_t = t
        else:
            if start_t is not None and (last_t - start_t) >= hold_seconds:
                windows.append({"start": round(start_t, 3), "end": round(last_t, 3), "duration": round(last_t - start_t, 2)})
            start_t = None

    if start_t is not None and (last_t - start_t) >= hold_seconds:
        windows.append({"start": round(start_t, 3), "end": round(last_t, 3), "duration": round(last_t - start_t, 2)})

    return windows


def map_placement_zone(target_zone: str, punch_type: str, hand: str, rng: np.random.Generator) -> Dict[str, object]:
    """Map punch target & hand to exact anatomical silhouette zone coordinates."""
    if target_zone == "head":
        if punch_type == "uppercut":
            zone = "chin"
            x, y = 0.50 + rng.normal(0, 0.045), 0.245 + rng.normal(0, 0.025)
        elif punch_type == "hook":
            if hand == "left":
                zone = "right_temple"
                x, y = 0.60 + rng.normal(0, 0.03), 0.145 + rng.normal(0, 0.025)
            else:
                zone = "left_temple"
                x, y = 0.40 + rng.normal(0, 0.03), 0.145 + rng.normal(0, 0.025)
        else:
            zone = "chin" if rng.random() > 0.35 else "forehead"
            x = 0.50 + rng.normal(0, 0.06)
            y = (0.21 if zone == "chin" else 0.13) + rng.normal(0, 0.025)
    else:
        if punch_type == "hook":
            if hand == "left":
                zone = "right_ribs"
                x, y = 0.63 + rng.normal(0, 0.03), 0.52 + rng.normal(0, 0.04)
            else:
                zone = "left_ribs"
                x, y = 0.37 + rng.normal(0, 0.03), 0.52 + rng.normal(0, 0.04)
        else:
            zone = "solar_plexus"
            x, y = 0.50 + rng.normal(0, 0.055), 0.50 + rng.normal(0, 0.045)

    return {
        "zone_name": zone,
        "x": round(float(np.clip(x, 0.25, 0.75)), 3),
        "y": round(float(np.clip(y, 0.08, 0.68)), 3),
    }
