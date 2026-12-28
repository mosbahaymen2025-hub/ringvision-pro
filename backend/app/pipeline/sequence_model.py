"""Pose-sequence features for punch outcome (landed / blocked / missed).

Single-frame numbers cannot separate a landed punch from a blocked punch well: both
are "glove near head". The difference is in the motion over ~0.6 s around contact.
This module turns the pose track around the contact time into a small fixed-size
sequence vector:

  - attacker-centric and scale-free (all positions in attacker torso lengths,
    origin at the attacker shoulder centre)
  - 10 channels, 13 time steps from contact -0.32 s to contact +0.32 s
  - missing keypoints are skipped and filled by linear interpolation

The result is stored in an event's feature dict as `pose_seq` so that training
scripts and the live pipeline use exactly the same encoding.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SEQ_VERSION = 1
SEQ_LEN = 13
SEQ_HALF_SPAN_S = 0.32
SEQ_CHANNELS: Tuple[str, ...] = (
    "wrist_x",        # punching wrist x, attacker shoulder centre origin, torso units
    "wrist_y",        # punching wrist y (down positive)
    "elbow_angle",    # punching elbow angle / 180
    "wrist_speed",    # wrist speed, torso lengths / s
    "glove_head",     # wrist to defender nose distance, defender torso units
    "glove_guard",    # wrist to defender guard centre (mean of wrists + elbows)
    "head_x",         # defender nose x relative to attacker shoulder centre
    "head_y",         # defender nose y
    "head_speed",     # defender head speed, attacker torso lengths / s
    "body_dist",      # attacker to defender shoulder-centre distance, attacker torso units
)
SEQ_DIM = SEQ_LEN * len(SEQ_CHANNELS)

_CLIP = {
    "wrist_x": 3.0, "wrist_y": 3.0, "elbow_angle": 1.0, "wrist_speed": 25.0,
    "glove_head": 4.0, "glove_guard": 4.0, "head_x": 3.0, "head_y": 3.0,
    "head_speed": 25.0, "body_dist": 4.0,
}


def _pt(pose: Optional[Dict[str, Sequence[float]]], key: str) -> Optional[Tuple[float, float]]:
    if not pose:
        return None
    kp = pose.get(key)
    if not kp or len(kp) < 2:
        return None
    try:
        return float(kp[0]), float(kp[1])
    except Exception:
        return None


def _mean_pt(pose: Optional[Dict[str, Sequence[float]]], keys: Sequence[str]) -> Optional[Tuple[float, float]]:
    pts = [_pt(pose, k) for k in keys]
    pts = [p for p in pts if p is not None]
    if not pts:
        return None
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def _shoulder_center(pose: Optional[Dict[str, Sequence[float]]]) -> Optional[Tuple[float, float]]:
    c = _mean_pt(pose, ("left_shoulder", "right_shoulder"))
    return c if c is not None else _mean_pt(pose, ("left_shoulder", "right_shoulder", "nose"))


def _torso(pose: Optional[Dict[str, Sequence[float]]]) -> float:
    c = _shoulder_center(pose)
    hips = _mean_pt(pose, ("left_hip", "right_hip"))
    if c is None or hips is None:
        return 0.16
    return max(0.06, float(np.hypot(c[0] - hips[0], c[1] - hips[1])))


def _elbow_angle(shoulder, elbow, wrist) -> float:
    if not (shoulder and elbow and wrist):
        return float("nan")
    ba = np.asarray(shoulder, dtype=float) - np.asarray(elbow, dtype=float)
    bc = np.asarray(wrist, dtype=float) - np.asarray(elbow, dtype=float)
    den = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if den < 1e-8:
        return 0.5
    cosv = float(np.clip(np.dot(ba, bc) / den, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosv)) / 180.0)


def build_pose_sequence(
    steps: Sequence[Dict[str, object]],
    hand: str,
    contact_time_s: float,
    eff_fps: float,
    half_span_s: float = SEQ_HALF_SPAN_S,
    n_steps: int = SEQ_LEN,
) -> Optional[Dict[str, object]]:
    """Build the fixed-size pose sequence around `contact_time_s`.

    `steps` is a time-ordered list of dicts: {"t": float, "att": pose|None, "dfd": pose|None}.
    Poses are in image-normalised coordinates (0..1) from ONE camera.
    Returns None when no usable pose is found in the window.
    """
    if hand not in ("left", "right") or not steps:
        return None
    eff_fps = float(eff_fps) if eff_fps and eff_fps > 1.0 else 30.0
    t0 = float(contact_time_s) - float(half_span_s)
    t1 = float(contact_time_s) + float(half_span_s)
    grid = np.linspace(t0, t1, int(n_steps))
    n_ch = len(SEQ_CHANNELS)
    ch_names = list(SEQ_CHANNELS)

    times: List[float] = []
    rows: List[List[float]] = []
    prev_wrist: Optional[Tuple[float, float]] = None
    prev_head: Optional[Tuple[float, float]] = None
    prev_att_sc: Optional[Tuple[float, float]] = None
    prev_t: Optional[float] = None
    prev_torso = 0.16
    any_pose = False

    for st in steps:
        try:
            t = float(st.get("t"))
        except Exception:
            continue
        att = st.get("att") or None  # type: ignore[assignment]
        dfd = st.get("dfd") or None  # type: ignore[assignment]
        if t < t0 - 0.25 or t > t1 + 0.25:
            continue
        sc = _shoulder_center(att)
        tlen = _torso(att) if att else prev_torso
        if att and sc is not None:
            any_pose = True
            prev_torso = tlen
        dt = (t - prev_t) if (prev_t is not None and t > prev_t and (t - prev_t) < 0.5) else (1.0 / eff_fps)
        wrist = _pt(att, f"{hand}_wrist")
        shoulder = _pt(att, f"{hand}_shoulder")
        elbow = _pt(att, f"{hand}_elbow")
        nose = _pt(dfd, "nose")
        dfd_tlen = _torso(dfd) if dfd else tlen
        guard = _mean_pt(dfd, ("left_wrist", "right_wrist", "left_elbow", "right_elbow"))
        dfd_sc = _shoulder_center(dfd)

        row = [float("nan")] * n_ch
        if sc is not None:
            if wrist is not None:
                row[0] = (wrist[0] - sc[0]) / tlen
                row[1] = (wrist[1] - sc[1]) / tlen
            row[2] = _elbow_angle(shoulder, elbow, wrist)
            if wrist is not None and prev_wrist is not None:
                row[3] = float(np.hypot(wrist[0] - prev_wrist[0], wrist[1] - prev_wrist[1])) * eff_fps / max(0.05, tlen)
            if wrist is not None and nose is not None:
                row[4] = float(np.hypot(wrist[0] - nose[0], wrist[1] - nose[1])) / max(0.06, dfd_tlen)
            if wrist is not None and guard is not None:
                row[5] = float(np.hypot(wrist[0] - guard[0], wrist[1] - guard[1])) / max(0.06, dfd_tlen)
            if nose is not None:
                row[6] = (nose[0] - sc[0]) / tlen
                row[7] = (nose[1] - sc[1]) / tlen
                if prev_head is not None:
                    row[8] = float(np.hypot(nose[0] - prev_head[0], nose[1] - prev_head[1])) * eff_fps / max(0.05, tlen)
            if dfd_sc is not None:
                row[9] = float(np.hypot(dfd_sc[0] - sc[0], dfd_sc[1] - sc[1])) / tlen
        times.append(t)
        rows.append(row)
        prev_wrist = wrist if wrist is not None else prev_wrist
        prev_head = nose if nose is not None else prev_head
        prev_att_sc = sc if sc is not None else prev_att_sc
        prev_t = t

    if not any_pose or len(times) < 2:
        return None
    arr = np.asarray(rows, dtype=float)
    tarr = np.asarray(times, dtype=float)
    order = np.argsort(tarr)
    tarr = tarr[order]
    arr = arr[order]

    out = np.zeros((int(n_steps), n_ch), dtype=float)
    for c in range(n_ch):
        col = arr[:, c]
        ok = np.isfinite(col)
        if int(ok.sum()) == 0:
            continue
        if int(ok.sum()) == 1:
            out[:, c] = float(col[ok][0])
        else:
            out[:, c] = np.interp(grid, tarr[ok], col[ok])
        lim = _CLIP.get(ch_names[c])
        if lim is not None:
            out[:, c] = np.clip(out[:, c], -lim if ch_names[c] in ("wrist_x", "wrist_y", "head_x", "head_y") else 0.0, lim)

    return {
        "version": SEQ_VERSION,
        "channels": ch_names,
        "n": int(n_steps),
        "dt": round(float(2.0 * half_span_s / max(1, int(n_steps) - 1)), 4),
        "contact_time_s": round(float(contact_time_s), 3),
        "frames": [[round(float(v), 4) for v in r] for r in out],
    }


FULL_KP_KEYS: Tuple[str, ...] = (
    "nose", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_ankle", "right_ankle",
)
FULL_N_CH = len(FULL_KP_KEYS) * 2 * 2  # attacker + defender, x and y per keypoint
FULL_SEQ_LEN = 16
FULL_SEQ_VERSION = 1


def build_full_pose_sequence(
    steps: Sequence[Dict[str, object]],
    hand: str,
    contact_time_s: float,
    eff_fps: float,
    half_span_s: float = 0.30,
    n_steps: int = FULL_SEQ_LEN,
) -> Optional[Dict[str, object]]:
    """Two-person 2D pose sequence around contact, for sequence networks (TCN / GRU).

    Each frame has 52 numbers: attacker 13 keypoints (x, y) then defender 13 keypoints (x, y),
    all relative to the attacker shoulder centre and divided by the attacker torso length.
    Missing keypoints are interpolated over time; a keypoint missing everywhere is 0.
    """
    if hand not in ("left", "right") or not steps:
        return None
    eff_fps = float(eff_fps) if eff_fps and eff_fps > 1.0 else 30.0
    t0 = float(contact_time_s) - float(half_span_s)
    t1 = float(contact_time_s) + float(half_span_s)
    grid = np.linspace(t0, t1, int(n_steps))
    n_kp = len(FULL_KP_KEYS)
    per = n_kp * 2
    n_ch = per * 2

    times: List[float] = []
    rows: List[np.ndarray] = []
    any_pose = False
    for st in steps:
        try:
            t = float(st.get("t"))
        except Exception:
            continue
        if t < t0 - 0.25 or t > t1 + 0.25:
            continue
        att = st.get("att") or None  # type: ignore[assignment]
        dfd = st.get("dfd") or None  # type: ignore[assignment]
        sc = _shoulder_center(att)
        tlen = _torso(att) if att else 0.16
        row = np.full(n_ch, np.nan, dtype=float)
        if sc is not None:
            any_pose = True
            for base, pose in ((0, att), (per, dfd)):
                for ki, key in enumerate(FULL_KP_KEYS):
                    p = _pt(pose, key)
                    if p is None:
                        continue
                    row[base + 2 * ki] = float(np.clip((p[0] - sc[0]) / tlen, -3.0, 3.0))
                    row[base + 2 * ki + 1] = float(np.clip((p[1] - sc[1]) / tlen, -3.0, 3.0))
        times.append(t)
        rows.append(row)
    if not any_pose or len(times) < 2:
        return None
    arr = np.vstack(rows)
    tarr = np.asarray(times, dtype=float)
    order = np.argsort(tarr)
    tarr = tarr[order]
    arr = arr[order]
    out = np.zeros((int(n_steps), n_ch), dtype=float)
    for c in range(n_ch):
        col = arr[:, c]
        ok = np.isfinite(col)
        if int(ok.sum()) == 0:
            continue
        if int(ok.sum()) == 1:
            out[:, c] = float(col[ok][0])
        else:
            out[:, c] = np.interp(grid, tarr[ok], col[ok])
    return {
        "v": FULL_SEQ_VERSION,
        "n": int(n_steps),
        "dt": round(float(2.0 * half_span_s / max(1, int(n_steps) - 1)), 4),
        "contact_time_s": round(float(contact_time_s), 3),
        "frames": [[round(float(v), 3) for v in r] for r in out],
    }


def full_pose_array(features: Dict[str, object]) -> Optional[np.ndarray]:
    """Return shape (FULL_SEQ_LEN, FULL_N_CH) float array or None."""
    pf = features.get("pose_full") if isinstance(features, dict) else None
    if not isinstance(pf, dict) or int(pf.get("v", -1)) != FULL_SEQ_VERSION:
        return None
    frames = pf.get("frames")
    if not isinstance(frames, list) or len(frames) != FULL_SEQ_LEN:
        return None
    try:
        arr = np.asarray(frames, dtype=float)
    except Exception:
        return None
    if arr.shape != (FULL_SEQ_LEN, FULL_N_CH):
        return None
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=3.0, neginf=-3.0)
    return arr


def sequence_vector(features: Dict[str, object]) -> Optional[np.ndarray]:
    """Flatten `features["pose_seq"]` into a 1-D vector, or None when absent/incompatible."""
    seq = features.get("pose_seq") if isinstance(features, dict) else None
    if not isinstance(seq, dict):
        return None
    if int(seq.get("version", -1)) != SEQ_VERSION:
        return None
    if list(seq.get("channels") or []) != list(SEQ_CHANNELS):
        return None
    frames = seq.get("frames")
    if not isinstance(frames, list) or len(frames) != SEQ_LEN:
        return None
    try:
        arr = np.asarray(frames, dtype=float)
    except Exception:
        return None
    if arr.shape != (SEQ_LEN, len(SEQ_CHANNELS)):
        return None
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr.reshape(-1)
