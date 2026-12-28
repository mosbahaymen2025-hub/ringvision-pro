"""Anti-swap boxer identification & ReID tracker (HSV histograms + YOLOv8/ByteTrack hook)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .lighting import apply_clahe_lab

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None


def _rgb_to_hsv_numpy(bgr_crop: np.ndarray) -> np.ndarray:
    """Fast vectorized BGR uint8 -> HSV (H in [0,180), S/V in [0,255])."""
    rgb = bgr_crop[..., ::-1].astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    mask = delta > 1e-6
    rm = mask & (cmax == r)
    gm = mask & (cmax == g)
    bm = mask & (cmax == b)
    h[rm] = ((g[rm] - b[rm]) / delta[rm]) % 6.0
    h[gm] = ((b[gm] - r[gm]) / delta[gm]) + 2.0
    h[bm] = ((r[bm] - g[bm]) / delta[bm]) + 4.0
    h = (h * 30.0).clip(0, 179.9)

    s = np.where(cmax > 1e-6, (delta / (cmax + 1e-6)) * 255.0, 0.0)
    v = cmax * 255.0
    return np.stack([h, s, v], axis=-1).astype(np.uint8)


def hex_to_hsv_signature(hex_color: str) -> Dict[str, object]:
    """Convert an optional user glove-color override hex string (e.g. '#ef4444') to an HSV peak histogram."""
    hc = hex_color.lstrip("#")
    if len(hc) != 6:
        hc = "ef4444"
    r = int(hc[0:2], 16)
    g = int(hc[2:4], 16)
    b = int(hc[4:6], 16)
    patch = np.full((8, 8, 3), [b, g, r], dtype=np.uint8)
    hist = extract_hsv_histogram(patch, bins=(18, 8), use_clahe=False)
    return {"hex": f"#{hc.lower()}", "hist": hist.tolist(), "source": "manual_override"}


def extract_hsv_histogram(
    bgr_crop: np.ndarray,
    bins: Tuple[int, int] = (18, 8),
    use_clahe: bool = True,
) -> np.ndarray:
    """
    Extract L1-normalized color signature combining:
      - 2D Hue-Saturation histogram (captures red/blue jerseys & shorts)
      - 1D Value/Brightness emphasis via full-range S/V fallback so white-vs-black
        sparring outfits (low saturation / low value) never lose discrimination.
    """
    hs_size = bins[0] * bins[1]
    if bgr_crop is None or bgr_crop.size == 0:
        out = np.ones(hs_size, dtype=np.float32)
        return out / out.sum()

    proc = apply_clahe_lab(bgr_crop) if use_clahe else bgr_crop
    if cv2 is not None:
        hsv = cv2.cvtColor(proc, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([0, 35, 30]), np.array([180, 255, 255]))
        hist_hs = cv2.calcHist([hsv], [0, 1], mask, list(bins), [0, 180, 0, 256]).flatten().astype(np.float32)
        # Compact brightness (Value) histogram (16 bins) scaled into same vector length via tile/blend
        # so white T-shirt vs black hoodie remain strongly separable even with identical black gloves!
        hist_v = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten().astype(np.float32)
    else:
        hsv = _rgb_to_hsv_numpy(proc)
        sat = hsv[..., 1]
        val = hsv[..., 2]
        valid = (sat >= 35) & (val >= 30)
        if not np.any(valid):
            valid = np.ones_like(sat, dtype=bool)
        hist_hs, _, _ = np.histogram2d(
            hsv[..., 0][valid],
            sat[valid],
            bins=list(bins),
            range=[[0, 180], [0, 256]],
        )
        hist_hs = hist_hs.flatten().astype(np.float32)
        hist_v, _ = np.histogram(val, bins=16, range=[0, 256])
        hist_v = hist_v.astype(np.float32)

    hs_sum = float(hist_hs.sum())
    v_sum = float(hist_v.sum())
    hs_norm = (hist_hs / hs_sum) if hs_sum > 1e-6 else np.full(hs_size, 1.0 / hs_size, dtype=np.float32)
    v_norm = (hist_v / v_sum) if v_sum > 1e-6 else np.full(16, 1.0 / 16.0, dtype=np.float32)

    # Blend HS (60%) + luminance/value repeated across 9 bands (40%) -> preserves fixed 144-bin shape
    v_tiled = np.repeat(v_norm, 9)[:hs_size]
    v_tiled = v_tiled / (v_tiled.sum() + 1e-8)
    # Use 60% HS when colorful pixels exist; lean more on Value when monochrome (black/white kits)
    color_ratio = min(1.0, hs_sum / max(1.0, float(bgr_crop.shape[0] * bgr_crop.shape[1]) * 0.45))
    w_hs = 0.25 + 0.45 * color_ratio
    combined = w_hs * hs_norm + (1.0 - w_hs) * v_tiled
    return (combined / (combined.sum() + 1e-8)).astype(np.float32)


def dominant_hex_from_crop(bgr_crop: np.ndarray, use_clahe: bool = True) -> str:
    """Return dominant RGB hex color from a jersey/glove crop for UI swatch display."""
    if bgr_crop is None or bgr_crop.size == 0:
        return "#888888"
    proc = apply_clahe_lab(bgr_crop) if use_clahe else bgr_crop
    pixels = proc.reshape(-1, 3).astype(np.float32)
    # Bias toward saturated pixels so dark background doesn't wash out jersey color
    hsv = _rgb_to_hsv_numpy(proc).reshape(-1, 3)
    sat_mask = hsv[:, 1] > 45
    chosen = pixels[sat_mask] if np.count_nonzero(sat_mask) > 10 else pixels
    b, g, r = np.median(chosen, axis=0)
    return f"#{int(r):02x}{int(g):02x}{int(b):02x}"


def bhattacharyya_similarity(h1: np.ndarray, h2: np.ndarray) -> float:
    """Return similarity in [0, 1], where 1.0 is an exact color distribution match."""
    a = np.asarray(h1, dtype=np.float32)
    b = np.asarray(h2, dtype=np.float32)
    a = a / (a.sum() + 1e-8)
    b = b / (b.sum() + 1e-8)
    bc = float(np.sum(np.sqrt(np.clip(a * b, 0.0, 1.0))))
    return float(np.clip(bc, 0.0, 1.0))


@dataclass
class FighterSignature:
    fighter_id: str  # "A" or "B"
    label: str
    shirt_hist: np.ndarray
    glove_hist: np.ndarray
    shirt_hex: str
    glove_hex: str
    glove_override: bool = False


class AntiSwapReIDTracker:
    """
    Pairs detector track IDs (e.g. YOLOv8/YOLO11 + ByteTrack) with frame-by-frame
    HSV shirt+glove histogram matching so Boxer A (Red) and Boxer B (Blue) NEVER
    swap IDs during heavy clinches or crossover footwork.
    """

    def __init__(
        self,
        sig_a: FighterSignature,
        sig_b: FighterSignature,
        shirt_weight: float = 0.65,
        glove_weight: float = 0.35,
        swap_guard_margin: float = 0.08,
    ) -> None:
        self.sig_a = sig_a
        self.sig_b = sig_b
        self.shirt_weight = shirt_weight
        self.glove_weight = glove_weight
        self.swap_guard_margin = swap_guard_margin
        self._last_boxes: Dict[str, List[float]] = {}
        self.swap_prevented_count: int = 0

    def _score_candidate(
        self,
        shirt_hist: np.ndarray,
        glove_hist: Optional[np.ndarray],
        sig: FighterSignature,
    ) -> float:
        s_shirt = bhattacharyya_similarity(shirt_hist, sig.shirt_hist)
        if glove_hist is None:
            return s_shirt
        s_glove = bhattacharyya_similarity(glove_hist, sig.glove_hist)
        return self.shirt_weight * s_shirt + self.glove_weight * s_glove

    def assign(
        self,
        detections: List[Dict[str, object]],
    ) -> Dict[str, Optional[Dict[str, object]]]:
        """
        Assign exactly at most one detection to Fighter 'A' and one to Fighter 'B'.
        Evaluates both pairings (i->A, j->B) vs (j->A, i->B) globally to eliminate greedy swaps.
        """
        if not detections:
            return {"A": None, "B": None}

        if len(detections) == 1:
            d = detections[0]
            sa = self._score_candidate(d["shirt_hist"], d.get("glove_hist"), self.sig_a)  # type: ignore[arg-type]
            sb = self._score_candidate(d["shirt_hist"], d.get("glove_hist"), self.sig_b)  # type: ignore[arg-type]
            return {"A": d, "B": None} if sa >= sb else {"A": None, "B": d}

        # Pick top 2 detections by joint score
        scored = []
        for idx, d in enumerate(detections):
            sa = self._score_candidate(d["shirt_hist"], d.get("glove_hist"), self.sig_a)  # type: ignore[arg-type]
            sb = self._score_candidate(d["shirt_hist"], d.get("glove_hist"), self.sig_b)  # type: ignore[arg-type]
            scored.append((idx, sa, sb))

        best_pair = None
        best_total = -1.0
        for i in range(len(scored)):
            for j in range(len(scored)):
                if i == j:
                    continue
                total = scored[i][1] + scored[j][2]
                if total > best_total:
                    best_total = total
                    best_pair = (scored[i][0], scored[j][0], scored[i][1], scored[j][2])

        assert best_pair is not None
        idx_a, idx_b, score_a, score_b = best_pair
        det_a = dict(detections[idx_a])
        det_b = dict(detections[idx_b])

        # Temporal continuity check against ID swap when histograms are near-tied
        if "A" in self._last_boxes and "B" in self._last_boxes:
            prev_ax = (self._last_boxes["A"][0] + self._last_boxes["A"][2]) * 0.5
            prev_bx = (self._last_boxes["B"][0] + self._last_boxes["B"][2]) * 0.5
            curr_ax = (det_a["bbox"][0] + det_a["bbox"][2]) * 0.5  # type: ignore[index]
            curr_bx = (det_b["bbox"][0] + det_b["bbox"][2]) * 0.5  # type: ignore[index]
            alt_total = scored[idx_b][1] + scored[idx_a][2]
            if abs(best_total - alt_total) < self.swap_guard_margin:
                jump_same = abs(curr_ax - prev_ax) + abs(curr_bx - prev_bx)
                jump_swap = abs(curr_bx - prev_ax) + abs(curr_ax - prev_bx)
                if jump_swap < jump_same * 0.72:
                    det_a, det_b = det_b, det_a
                    score_a, score_b = scored[idx_b][1], scored[idx_a][2]
                    self.swap_prevented_count += 1

        det_a["reid_confidence"] = round(float(score_a), 3)
        det_b["reid_confidence"] = round(float(score_b), 3)
        self._last_boxes["A"] = list(det_a["bbox"])  # type: ignore[arg-type]
        self._last_boxes["B"] = list(det_b["bbox"])  # type: ignore[arg-type]
        return {"A": det_a, "B": det_b}


def build_signature_from_frame(
    frame_bgr: np.ndarray,
    bbox_norm: List[float],
    fighter_id: str,
    label: str,
    glove_override_hex: Optional[str] = None,
    use_clahe: bool = True,
) -> Dict[str, object]:
    """
    Extract shirt/singlet HSV histogram from the upper-torso band of the user-drawn
    box, plus glove ROI histogram (or manual hex override).
    """
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_norm]
    px1 = max(0, min(w - 2, int(x1 * w)))
    py1 = max(0, min(h - 2, int(y1 * h)))
    px2 = max(px1 + 2, min(w, int(x2 * w)))
    py2 = max(py1 + 2, min(h, int(y2 * h)))

    bw = px2 - px1
    bh = py2 - py1
    # Full torso + shorts crop (20%–76% vertically, centered 60% horizontally)
    tx1 = px1 + int(0.20 * bw)
    tx2 = px1 + int(0.80 * bw)
    ty1 = py1 + int(0.20 * bh)
    ty2 = py1 + int(0.76 * bh)
    torso_crop = frame_bgr[ty1:max(ty1 + 2, ty2), tx1:max(tx1 + 2, tx2)]

    shirt_hist = extract_hsv_histogram(torso_crop, use_clahe=use_clahe)
    shirt_hex = dominant_hex_from_crop(torso_crop, use_clahe=use_clahe)

    if glove_override_hex:
        gsig = hex_to_hsv_signature(glove_override_hex)
        glove_hist = gsig["hist"]
        glove_hex = gsig["hex"]
        glove_override = True
    else:
        # Forearm/glove band estimate (lower-outer area near waist/guard)
        gx1 = max(0, px1 + int(0.05 * bw))
        gx2 = min(w, px1 + int(0.95 * bw))
        gy1 = max(0, py1 + int(0.28 * bh))
        gy2 = min(h, py1 + int(0.46 * bh))
        glove_crop = frame_bgr[gy1:max(gy1 + 2, gy2), gx1:max(gx1 + 2, gx2)]
        glove_hist = extract_hsv_histogram(glove_crop, use_clahe=use_clahe).tolist()
        glove_hex = dominant_hex_from_crop(glove_crop, use_clahe=use_clahe)
        glove_override = False

    return {
        "fighter_id": fighter_id,
        "label": label,
        "bbox": [round(v, 4) for v in bbox_norm],
        "shirt_hex": shirt_hex,
        "glove_hex": glove_hex,
        "glove_override": glove_override,
        "shirt_hist": [round(float(v), 5) for v in shirt_hist],
        "glove_hist": [round(float(v), 5) for v in glove_hist],
    }
