"""Camera calibration & 3D-to-2D floor homography (eliminating perspective errors)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None


def _compute_homography_dlt(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """
    Pure-NumPy Direct Linear Transform (DLT) homography solver using SVD.
    Normalizes coordinates for numerical stability (Hartley normalization).
    """
    def _normalize(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mean = pts.mean(axis=0)
        shifted = pts - mean
        dist = np.sqrt((shifted ** 2).sum(axis=1)).mean()
        scale = np.sqrt(2.0) / (dist + 1e-12)
        T = np.array([
            [scale, 0.0, -scale * mean[0]],
            [0.0, scale, -scale * mean[1]],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        hom = np.column_stack([pts, np.ones(len(pts))])
        normed = (T @ hom.T).T[:, :2]
        return normed, T

    src_n, T_src = _normalize(src_pts)
    dst_n, T_dst = _normalize(dst_pts)

    rows = []
    for (x, y), (u, v) in zip(src_n, dst_n):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    A = np.asarray(rows, dtype=np.float64)
    _, _, Vt = np.linalg.svd(A)
    H_n = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(T_dst) @ H_n @ T_src
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def compute_ring_homography(
    corners_norm: List[List[float]],
    target_square: Optional[List[List[float]]] = None,
) -> np.ndarray:
    """
    Compute 3x3 homography matrix mapping 4 clicked ring floor corners
    [TL, TR, BR, BL] in normalized image coords [0..1] to top-down 2D ring coords [0..1].
    """
    if len(corners_norm) != 4:
        raise ValueError("Exactly 4 ring floor corners [TL, TR, BR, BL] are required.")

    src = np.asarray(corners_norm, dtype=np.float64)
    if target_square is None:
        dst = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    else:
        dst = np.asarray(target_square, dtype=np.float64)

    if cv2 is not None:
        H, _ = cv2.findHomography(src.astype(np.float32), dst.astype(np.float32), method=0)
        if H is not None:
            return H.astype(np.float64)

    return _compute_homography_dlt(src, dst)


def project_point(H: np.ndarray, pt: Tuple[float, float]) -> Tuple[float, float]:
    """Project a single 2D image point (x, y) onto the calibrated top-down ring plane."""
    vec = np.array([pt[0], pt[1], 1.0], dtype=np.float64)
    out = H @ vec
    denom = out[2] if abs(out[2]) > 1e-9 else 1e-9
    return (float(np.clip(out[0] / denom, -0.15, 1.15)), float(np.clip(out[1] / denom, -0.15, 1.15)))


def fuse_ring_positions(
    pos_front: Optional[Tuple[float, float]],
    conf_front: float,
    pos_back: Optional[Tuple[float, float]],
    conf_back: float,
) -> Tuple[float, float]:
    """Weighted average of Front and Back camera top-down homography projections."""
    if pos_front is None and pos_back is None:
        return (0.5, 0.5)
    if pos_front is None:
        return pos_back  # type: ignore[return-value]
    if pos_back is None:
        return pos_front

    wf = max(0.05, conf_front)
    wb = max(0.05, conf_back)
    total = wf + wb
    return (
        round((pos_front[0] * wf + pos_back[0] * wb) / total, 4),
        round((pos_front[1] * wf + pos_back[1] * wb) / total, 4),
    )


def classify_range_state(
    pos_a: Tuple[float, float],
    pos_b: Tuple[float, float],
    ring_size_m: float = 6.1,
    in_range_m: float = 1.65,
    clinch_m: float = 0.68,
) -> Dict[str, object]:
    """
    Calculate real-world meter separation between fighters from 2D homography coordinates
    and classify spatial engagement state.
    """
    dx = pos_a[0] - pos_b[0]
    dy = pos_a[1] - pos_b[1]
    dist_norm = float(np.hypot(dx, dy))
    dist_m = dist_norm * ring_size_m

    if dist_m <= clinch_m:
        state = "clinch"
    elif dist_m <= in_range_m:
        state = "in_range"
    else:
        state = "out_of_range"

    return {
        "distance_m": round(dist_m, 2),
        "distance_norm": round(dist_norm, 4),
        "state": state,
    }


def default_corners_for_camera(cam: str) -> List[List[float]]:
    """Sensible default perspective trapezoid for a ringside smartphone camera."""
    if cam == "front":
        return [[0.20, 0.52], [0.80, 0.52], [0.95, 0.90], [0.05, 0.90]]
    return [[0.18, 0.50], [0.82, 0.50], [0.96, 0.88], [0.04, 0.88]]
