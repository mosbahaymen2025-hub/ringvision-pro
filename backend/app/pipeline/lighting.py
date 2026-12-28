"""Lighting normalization (LAB CLAHE) and optical flow glove tracking."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None


def apply_clahe_lab(frame_bgr: np.ndarray, clip_limit: float = 2.4, tile_grid: int = 8) -> np.ndarray:
    """
    Normalize gym lighting, shadows, spotlights, and sweat glare in LAB color space
    before HSV ReID histogram matching so Red/Blue corner IDs do not flicker.
    Uses OpenCV CLAHE when installed, with a fast pure-NumPy adaptive luminance fallback.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr

    if cv2 is not None:
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
        l_eq = clahe.apply(l_ch)
        merged = cv2.merge((l_eq, a_ch, b_ch))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    # Pure-NumPy luminance contrast stretch fallback (BGR -> luma -> percentile clip)
    f = frame_bgr.astype(np.float32)
    luma = 0.114 * f[..., 0] + 0.587 * f[..., 1] + 0.299 * f[..., 2]
    p2, p98 = np.percentile(luma, (2, 98))
    if p98 - p2 < 1.0:
        return frame_bgr
    gain = np.clip((luma - p2) * (255.0 / (p98 - p2)), 0.0, 255.0)
    scale = (gain + 1.0) / (luma + 1.0)
    scale = np.clip(scale, 0.55, 1.85)[..., None]
    return np.clip(f * scale, 0, 255).astype(np.uint8)


class GloveOpticalFlowTracker:
    """
    Maintains glove lock across fast-jab motion blur at 60fps using local
    Farneback dense flow or Lucas-Kanade sparse flow around the glove ROI.
    """

    def __init__(self, method: str = "farneback") -> None:
        self.method = method
        self._prev_gray: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_gray = None

    def track_roi_shift(
        self,
        frame_bgr: np.ndarray,
        bbox_xyxy: Tuple[int, int, int, int],
    ) -> Tuple[float, float, float]:
        """
        Estimate sub-pixel displacement (dx, dy, blur_confidence) inside a glove bounding box.
        Returns (0.0, 0.0, 0.0) on the first frame or if OpenCV is unavailable.
        """
        if cv2 is None or frame_bgr is None or frame_bgr.size == 0:
            return (0.0, 0.0, 0.0)

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return (0.0, 0.0, 0.0)

        h, w = gray.shape[:2]
        x1, y1, x2, y2 = bbox_xyxy
        pad = 16
        rx1 = max(0, x1 - pad)
        ry1 = max(0, y1 - pad)
        rx2 = min(w, x2 + pad)
        ry2 = min(h, y2 + pad)

        if rx2 - rx1 < 8 or ry2 - ry1 < 8:
            self._prev_gray = gray
            return (0.0, 0.0, 0.0)

        prev_roi = self._prev_gray[ry1:ry2, rx1:rx2]
        curr_roi = gray[ry1:ry2, rx1:rx2]

        dx, dy, conf = 0.0, 0.0, 0.0
        if self.method == "lucas_kanade":
            pts = cv2.goodFeaturesToTrack(prev_roi, maxCorners=16, qualityLevel=0.05, minDistance=3)
            if pts is not None and len(pts) > 0:
                next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_roi, curr_roi, pts, None)
                good_prev = pts[status == 1]
                good_next = next_pts[status == 1]
                if len(good_next) > 0:
                    deltas = good_next - good_prev
                    dx = float(np.median(deltas[:, 0]))
                    dy = float(np.median(deltas[:, 1]))
                    conf = float(min(1.0, len(good_next) / 8.0))
        else:
            flow = cv2.calcOpticalFlowFarneback(
                prev_roi,
                curr_roi,
                None,
                pyr_scale=0.5,
                levels=2,
                winsize=11,
                iterations=2,
                poly_n=5,
                poly_sigma=1.1,
                flags=0,
            )
            mag = np.hypot(flow[..., 0], flow[..., 1])
            mask = mag > np.percentile(mag, 65)
            if np.any(mask):
                dx = float(np.median(flow[..., 0][mask]))
                dy = float(np.median(flow[..., 1][mask]))
                conf = float(min(1.0, np.mean(mag[mask]) / 12.0))

        self._prev_gray = gray
        return (dx, dy, conf)
