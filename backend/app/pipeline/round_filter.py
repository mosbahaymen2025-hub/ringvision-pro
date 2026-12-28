"""Round & 1-minute rest-break filter for long multi-round boxing videos (15-min+)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple


def normalize_round_windows(round_windows: Optional[List[List[float]]]) -> List[List[float]]:
    """Sort and validate user-provided [[start_s, end_s], ...] active round windows."""
    if not round_windows:
        return []
    cleaned: List[List[float]] = []
    for w in round_windows:
        if len(w) != 2:
            continue
        s, e = float(w[0]), float(w[1])
        if e > s + 2.0 and s >= 0.0:
            cleaned.append([round(s, 2), round(e, 2)])
    cleaned.sort(key=lambda x: x[0])
    return cleaned


def is_in_round_windows(t: float, round_windows: List[List[float]]) -> Tuple[bool, int]:
    """
    If explicit round windows exist, check whether timestamp `t` falls inside an active round.
    Returns (is_active, round_number_1_based).
    """
    if not round_windows:
        return True, 1
    for idx, (s, e) in enumerate(round_windows):
        if s <= t <= e:
            return True, idx + 1
    return False, 0


def assign_round_for_timestamp(t: float, round_windows: List[List[float]], default_round_dur: float = 180.0) -> int:
    """Assign 1-based round number to a punch timestamp."""
    if not round_windows:
        return max(1, int(t // max(1.0, default_round_dur)) + 1)
    for idx, (s, e) in enumerate(round_windows):
        if s <= t <= e:
            return idx + 1
    # Nearest active round fallback
    best_idx = 0
    best_dist = float("inf")
    for idx, (s, e) in enumerate(round_windows):
        d = min(abs(t - s), abs(t - e))
        if d < best_dist:
            best_dist = d
            best_idx = idx
    return best_idx + 1


def detect_rest_windows(
    activity_samples: List[Dict[str, object]],
    min_rest_seconds: float = 12.0,
    crowd_count: int = 3,
    low_vel_threshold: float = 0.7,
    corner_sep_m: float = 2.6,
    close_to_cam_bbox_h: float = 0.88,
) -> List[Dict[str, float]]:
    """
    Auto-detect rest breaks between rounds from lightweight per-sample telemetry:
      - `trainers_in_ring`: `person_count >= crowd_count` (trainers / cutmen entered the ring)
      - `corner_separation`: fighters separated (`distance_m >= corner_sep_m`) AND low motion
      - `camera_blocked_or_left`: a fighter walked close to the camera/phone (`max_bbox_h >= 0.88`)
        OR fewer than 2 fighters visible (`min_person_count < 2`, checking phone / grabbing water)
    Groups continuous rest spans lasting at least `min_rest_seconds`.
    """
    rest_windows: List[Dict[str, float]] = []
    start_t: Optional[float] = None
    last_t: float = 0.0
    crowd_hits = 0
    cam_hits = 0
    total_hits = 0

    for item in activity_samples:
        t = float(item["t"])
        pc = int(item.get("person_count", 2))
        min_pc = int(item.get("min_person_count", pc))
        max_bh = float(item.get("max_bbox_h", 0.5))
        vel = float(item.get("motion_vel", 1.0))
        dist_m = float(item.get("distance_m", 1.2))

        is_crowd = pc >= crowd_count
        is_corner_rest = (dist_m >= corner_sep_m) and (vel <= low_vel_threshold)
        is_cam_or_left = (max_bh >= close_to_cam_bbox_h) or (min_pc < 2)
        is_rest = is_crowd or is_corner_rest or is_cam_or_left

        if is_rest:
            if start_t is None:
                start_t = t
                crowd_hits = 0
                cam_hits = 0
                total_hits = 0
            last_t = t
            total_hits += 1
            if is_crowd:
                crowd_hits += 1
            if is_cam_or_left:
                cam_hits += 1
        else:
            if start_t is not None and (last_t - start_t) >= min_rest_seconds:
                if (crowd_hits / max(1, total_hits)) >= 0.35:
                    reason = "trainers_in_ring"
                elif (cam_hits / max(1, total_hits)) >= 0.35:
                    reason = "camera_blocked_or_left"
                else:
                    reason = "corner_separation"
                rest_windows.append({
                    "start": round(start_t, 2),
                    "end": round(last_t, 2),
                    "duration": round(last_t - start_t, 2),
                    "reason": reason,  # type: ignore[dict-item]
                })
            start_t = None

    if start_t is not None and (last_t - start_t) >= min_rest_seconds:
        if (crowd_hits / max(1, total_hits)) >= 0.35:
            reason = "trainers_in_ring"
        elif (cam_hits / max(1, total_hits)) >= 0.35:
            reason = "camera_blocked_or_left"
        else:
            reason = "corner_separation"
        rest_windows.append({
            "start": round(start_t, 2),
            "end": round(last_t, 2),
            "duration": round(last_t - start_t, 2),
            "reason": reason,  # type: ignore[dict-item]
        })

    return rest_windows


def build_round_windows_from_rest(
    rest_windows: List[Dict[str, float]],
    duration_s: float,
    min_round_seconds: float = 20.0,
) -> List[List[float]]:
    """Invert detected rest breaks into active Round 1, Round 2, Round 3... [start, end] windows."""
    if not rest_windows:
        return [[0.0, round(duration_s, 2)]]

    rounds: List[List[float]] = []
    cursor = 0.0
    for rw in sorted(rest_windows, key=lambda r: float(r["start"])):
        rs = float(rw["start"])
        re = float(rw["end"])
        if rs - cursor >= min_round_seconds:
            rounds.append([round(cursor, 2), round(rs, 2)])
        cursor = max(cursor, re)

    if duration_s - cursor >= min_round_seconds:
        rounds.append([round(cursor, 2), round(duration_s, 2)])

    return rounds if rounds else [[0.0, round(duration_s, 2)]]


def in_any_rest_window(t: float, rest_windows: List[Dict[str, float]]) -> bool:
    return any(float(rw["start"]) <= t <= float(rw["end"]) for rw in rest_windows)
