"""Dual-view skeletal pose estimation & occlusion-aware multi-view fusion."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

# Canonical 13 combat-sports keypoints extracted from YOLOv8-Pose (COCO 17) / MediaPipe BlazePose
KEYPOINTS = [
    "nose",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_ankle",
    "right_ankle",
]

COCO_INDEX_MAP = {
    "nose": 0,
    "left_ear": 3,
    "right_ear": 4,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 9,
    "right_wrist": 10,
    "left_hip": 11,
    "right_hip": 12,
    "left_ankle": 15,
    "right_ankle": 16,
}

# Each keypoint value is [x_norm, y_norm, confidence]
PoseDict = Dict[str, List[float]]


def joint_angle_deg(a: List[float], b: List[float], c: List[float]) -> float:
    """Compute interior angle ABC in degrees (used for elbow extension angle)."""
    ba = np.array([a[0] - b[0], a[1] - b[1]], dtype=np.float64)
    bc = np.array([c[0] - b[0], c[1] - b[1]], dtype=np.float64)
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-8:
        return 90.0
    cos_ang = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_ang)))


def torso_scale(pose: PoseDict) -> float:
    """Normalized torso length (midpoint of shoulders to midpoint of hips) for scale-invariant kinematics."""
    ls, rs = pose.get("left_shoulder"), pose.get("right_shoulder")
    lh, rh = pose.get("left_hip"), pose.get("right_hip")
    if not (ls and rs and lh and rh):
        return 0.16
    sx, sy = (ls[0] + rs[0]) * 0.5, (ls[1] + rs[1]) * 0.5
    hx, hy = (lh[0] + rh[0]) * 0.5, (lh[1] + rh[1]) * 0.5
    return max(0.06, float(np.hypot(sx - hx, sy - hy)))


def fuse_dual_view_poses(
    pose_front: Optional[PoseDict],
    pose_back: Optional[PoseDict],
    conf_threshold: float = 0.45,
    fallback_delta: float = 0.15,
) -> Tuple[PoseDict, Dict[str, str], Dict[str, float]]:
    """
    Fuse Camera A (Front) and Camera B (Back) skeletons per keypoint timestamp.
    When a boxer's wrist/elbow is occluded in Camera A (low keypoint confidence),
    automatically fall back to Camera B's high-confidence tracking (and vice versa).

    Returns:
      - fused_pose: combined keypoints dict (with source confidence)
      - source_map: per-keypoint winner ('front', 'back', or 'fused')
      - summary: aggregate front/back confidence & occlusion flag
    """
    fused: PoseDict = {}
    source_map: Dict[str, str] = {}

    if pose_front is None and pose_back is None:
        return fused, source_map, {"front_conf": 0.0, "back_conf": 0.0, "active_source": "none", "occluded": False}

    if pose_front is None:
        for k, v in (pose_back or {}).items():
            fused[k] = list(v)
            source_map[k] = "back"
        avg_b = float(np.mean([v[2] for v in fused.values()])) if fused else 0.0
        return fused, source_map, {"front_conf": 0.0, "back_conf": round(avg_b, 3), "active_source": "back", "occluded": True}

    if pose_back is None:
        for k, v in pose_front.items():
            fused[k] = list(v)
            source_map[k] = "front"
        avg_f = float(np.mean([v[2] for v in fused.values()])) if fused else 0.0
        return fused, source_map, {"front_conf": round(avg_f, 3), "back_conf": 0.0, "active_source": "front", "occluded": True}

    f_confs, b_confs = [], []
    occlusion_fallback = False

    for k in KEYPOINTS:
        kp_f = pose_front.get(k)
        kp_b = pose_back.get(k)
        cf = float(kp_f[2]) if kp_f else 0.0
        cb = float(kp_b[2]) if kp_b else 0.0
        f_confs.append(cf)
        b_confs.append(cb)

        if cf < conf_threshold and cb >= conf_threshold:
            fused[k] = [round(kp_b[0], 4), round(kp_b[1], 4), round(cb, 3)]  # type: ignore[index]
            source_map[k] = "back"
            if "wrist" in k or "elbow" in k:
                occlusion_fallback = True
        elif cb < conf_threshold and cf >= conf_threshold:
            fused[k] = [round(kp_f[0], 4), round(kp_f[1], 4), round(cf, 3)]  # type: ignore[index]
            source_map[k] = "front"
            if "wrist" in k or "elbow" in k:
                occlusion_fallback = True
        elif (cb - cf) >= fallback_delta:
            fused[k] = [round(kp_b[0], 4), round(kp_b[1], 4), round(cb, 3)]  # type: ignore[index]
            source_map[k] = "back"
            if "wrist" in k or "elbow" in k:
                occlusion_fallback = True
        elif (cf - cb) >= fallback_delta:
            fused[k] = [round(kp_f[0], 4), round(kp_f[1], 4), round(cf, 3)]  # type: ignore[index]
            source_map[k] = "front"
        elif kp_f and kp_b:
            # Blend coordinates when both views have strong confidence;
            # note horizontal flip symmetry is resolved in world kinematics space by using higher-conf primary coords
            # and preserving averaged confidence for impact scoring.
            primary = kp_f if cf >= cb else kp_b
            fused[k] = [round(primary[0], 4), round(primary[1], 4), round(min(0.99, (cf + cb) * 0.55), 3)]
            source_map[k] = "fused"

    avg_fc = float(np.mean(f_confs)) if f_confs else 0.0
    avg_bc = float(np.mean(b_confs)) if b_confs else 0.0
    if avg_bc > avg_fc + 0.08:
        active = "back"
    elif avg_fc > avg_bc + 0.08:
        active = "front"
    else:
        active = "fused"

    return fused, source_map, {
        "front_conf": round(avg_fc, 3),
        "back_conf": round(avg_bc, 3),
        "active_source": active,
        "occluded": occlusion_fallback,
    }


def extract_pose_from_yolo_result(kpts_xy: np.ndarray, kpts_conf: np.ndarray, img_w: int, img_h: int) -> PoseDict:
    """Convert a single YOLOv8-Pose COCO-17 person detection to normalized PoseDict."""
    pose: PoseDict = {}
    for name, idx in COCO_INDEX_MAP.items():
        if idx < len(kpts_xy):
            x, y = float(kpts_xy[idx][0]) / max(1, img_w), float(kpts_xy[idx][1]) / max(1, img_h)
            c = float(kpts_conf[idx]) if idx < len(kpts_conf) else 0.5
            pose[name] = [round(x, 4), round(y, 4), round(c, 3)]
    return pose


def compute_hitboxes(
    pose: PoseDict,
    head_r: float = 0.020,
    body_pad_x: float = 0.012,
) -> Dict[str, List[float]]:
    """
    Build normalized, fighter-scale-proportional Head and Body (Torso) hitboxes [x1, y1, x2, y2].
    Tightened `head_r` floor (0.020) prevents wide boxes on distant fighters.
    """
    nose = pose.get("nose")
    ls = pose.get("left_shoulder")
    rs = pose.get("right_shoulder")
    lh = pose.get("left_hip")
    rh = pose.get("right_hip")

    scale = torso_scale(pose)
    hr = max(head_r, scale * 0.34)

    if nose:
        hx, hy = nose[0], nose[1]
    elif ls and rs:
        hx, hy = (ls[0] + rs[0]) * 0.5, min(ls[1], rs[1]) - hr * 1.15
    else:
        hx, hy = 0.5, 0.3

    head_box = [
        round(hx - hr, 4),
        round(hy - hr * 1.05, 4),
        round(hx + hr, 4),
        round(hy + hr * 1.05, 4),
    ]

    if ls and rs and lh and rh:
        xs = [ls[0], rs[0], lh[0], rh[0]]
        ys = [ls[1], rs[1], lh[1], rh[1]]
        pad = max(body_pad_x * 0.5, scale * 0.08)
        body_box = [
            round(min(xs) - pad, 4),
            round(min(ys), 4),
            round(max(xs) + pad, 4),
            round(max(ys), 4),
        ]
    else:
        body_box = [
            round(hx - hr * 1.3, 4),
            round(hy + hr * 1.2, 4),
            round(hx + hr * 1.3, 4),
            round(hy + hr * 3.3, 4),
        ]

    return {"head": head_box, "body": body_box}


def compute_guard_boxes(pose: PoseDict) -> List[List[float]]:
    """
    Build defender hand/guard protection boxes around left/right wrists and elbows,
    plus a raised-guard shield zone in front of the face/chest when wrists are held
    elevated near shoulder/chin height.
    """
    scale = torso_scale(pose)
    wrist_r = max(0.015, scale * 0.16)
    elbow_r = max(0.013, scale * 0.12)
    boxes: List[List[float]] = []

    for key, r in (("left_wrist", wrist_r), ("right_wrist", wrist_r), ("left_elbow", elbow_r), ("right_elbow", elbow_r)):
        kp = pose.get(key)
        if kp and float(kp[2]) >= 0.35:
            x, y = float(kp[0]), float(kp[1])
            boxes.append([round(x - r, 4), round(y - r, 4), round(x + r, 4), round(y + r, 4)])

    # Raised high-guard shield zone spanning between elevated wrists near shoulder/chin level
    ls, rs = pose.get("left_shoulder"), pose.get("right_shoulder")
    lw, rw = pose.get("left_wrist"), pose.get("right_wrist")
    if ls and rs:
        sh_y = min(float(ls[1]), float(rs[1]))
        elevated = []
        for w in (lw, rw):
            if w and float(w[2]) >= 0.35 and float(w[1]) <= sh_y + scale * 0.25:
                elevated.append((float(w[0]), float(w[1])))
        if len(elevated) == 2:
            xs = [p[0] for p in elevated]
            ys = [p[1] for p in elevated]
            boxes.append([
                round(min(xs) - wrist_r, 4),
                round(min(ys) - wrist_r, 4),
                round(max(xs) + wrist_r, 4),
                round(max(ys) + wrist_r * 1.1, 4),
            ])
        elif len(elevated) == 1:
            ex, ey = elevated[0]
            boxes.append([
                round(ex - wrist_r * 1.3, 4),
                round(ey - wrist_r * 1.2, 4),
                round(ex + wrist_r * 1.3, 4),
                round(ey + wrist_r * 1.2, 4),
            ])

    return boxes
