"""Camera B frame-freeze & windowed local drift (±2.0s) detector relative to Camera A."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None


def _energy_envelope(sig: np.ndarray, sample_rate: int = 8000, hop_ms: int = 20) -> Tuple[np.ndarray, float]:
    """Convert raw audio waveform to normalized transient energy envelope."""
    hop = max(1, int(sample_rate * hop_ms / 1000.0))
    if sig.size < hop * 4:
        return np.abs(sig).astype(np.float32), float(sample_rate)
    hp = np.abs(np.diff(sig, prepend=sig[0]))
    trim = (hp.size // hop) * hop
    env = hp[:trim].reshape(-1, hop).mean(axis=1).astype(np.float32)
    env = env - env.mean()
    std = float(env.std())
    return (env / (std + 1e-8)), float(sample_rate) / float(hop)


def compute_windowed_audio_drift(
    sig_front: np.ndarray,
    sig_back: np.ndarray,
    master_offset_ms: float,
    sample_rate: int = 8000,
    max_drift_s: float = 2.0,
    window_s: float = 25.0,
    step_s: float = 15.0,
    min_flag_ms: float = 120.0,
    min_z_score: float = 4.5,
) -> List[Dict[str, object]]:
    """
    Scan the overlapping synced timeline in sliding windows to detect brief Camera B
    pauses, dropped-frame lags, or clock drift within ±max_drift_s relative to Camera A.

    Preserves the master anchor (`master_offset_ms`, e.g. -6280.0 ms) and returns a list
    of local drift telemetry windows:
      [{"start": s, "end": e, "residual_ms": ms, "peak_corr": r, "z_score": z, "flagged": bool}, ...]
    """
    base_f_s = max(0.0, -master_offset_ms / 1000.0)
    base_b_s = max(0.0, master_offset_ms / 1000.0)
    sf = sig_front[int(base_f_s * sample_rate):]
    sb = sig_back[int(base_b_s * sample_rate):]
    min_len = min(sf.size, sb.size)
    if min_len < int((window_s + max_drift_s) * sample_rate):
        return []

    env_a, env_sr = _energy_envelope(sf[:min_len], sample_rate=sample_rate, hop_ms=20)
    env_b, _ = _energy_envelope(sb[:min_len], sample_rate=sample_rate, hop_ms=20)

    win_n = int(window_s * env_sr)
    step_n = max(1, int(step_s * env_sr))
    max_lag = int(max_drift_s * env_sr)
    total_n = min(len(env_a), len(env_b))

    drift_windows: List[Dict[str, object]] = []
    pos = 0
    while pos + win_n <= total_n:
        seg_a = env_a[pos:pos + win_n]
        b_lo = max(0, pos - max_lag)
        b_hi = min(total_n, pos + win_n + max_lag)
        seg_b = env_b[b_lo:b_hi]

        if len(seg_a) < 100 or len(seg_b) < 100:
            pos += step_n
            continue

        a0 = seg_a - seg_a.mean()
        b0 = seg_b - seg_b.mean()
        nfft = int(2 ** np.ceil(np.log2(len(a0) + len(b0))))
        corr = np.fft.irfft(np.fft.rfft(a0, nfft) * np.conj(np.fft.rfft(b0, nfft)), nfft)

        lags = np.arange(-(len(b0) - 1), len(a0))
        corr_c = np.concatenate([corr[-(len(b0) - 1):], corr[:len(a0)]])
        # Expected alignment offset when lag == 0 relative to master anchor
        rel_shift = lags + (pos - b_lo)
        mask = np.abs(rel_shift) <= max_lag
        if not np.any(mask):
            pos += step_n
            continue

        rs_w = rel_shift[mask]
        c_w = corr_c[mask]
        denom = float(np.sqrt((a0 ** 2).sum() * (b0 ** 2).sum())) + 1e-8
        c_norm = c_w / denom

        best_i = int(np.argmax(c_norm))
        best_lag = int(rs_w[best_i])
        peak_r = float(c_norm[best_i])

        med = float(np.median(c_norm))
        mad = float(np.median(np.abs(c_norm - med))) + 1e-6
        z_val = (peak_r - med) / (1.4826 * mad)
        # Positive residual_ms => Camera B is lagging behind Camera A by residual_ms
        residual_ms = round((-best_lag / env_sr) * 1000.0, 1)

        if abs(residual_ms) >= min_flag_ms and z_val >= min_z_score:
            drift_windows.append({
                "start": round(pos / env_sr, 1),
                "end": round((pos + win_n) / env_sr, 1),
                "residual_ms": residual_ms,
                "peak_corr": round(peak_r, 3),
                "z_score": round(z_val, 2),
                "flagged": abs(residual_ms) >= 200.0,
            })

        pos += step_n

    return drift_windows


def get_drift_at_timestamp(
    t: float,
    drift_windows: List[Dict[str, object]],
) -> Optional[Dict[str, object]]:
    """Return the strongest active drift window covering master timestamp `t`, if any."""
    best: Optional[Dict[str, object]] = None
    for w in drift_windows:
        if float(w["start"]) <= t <= float(w["end"]):
            if best is None or abs(float(w["residual_ms"])) > abs(float(best["residual_ms"])):
                best = w
    return best


class CameraBFreezeDetector:
    """
    Detects Camera B frame stalls/freezes in real time during paired video reading
    by comparing tiny grayscale thumbnails of Camera B vs active Camera A motion.
    """

    def __init__(self, freeze_mad_thr: float = 1.2, active_mad_thr: float = 2.5) -> None:
        self.freeze_mad_thr = freeze_mad_thr
        self.active_mad_thr = active_mad_thr
        self._prev_a: Optional[np.ndarray] = None
        self._prev_b: Optional[np.ndarray] = None
        self._freeze_start: Optional[float] = None
        self._last_t: float = 0.0
        self.freeze_windows: List[Dict[str, float]] = []
        self.frozen_frame_count: int = 0

    def _thumb(self, frame_bgr: np.ndarray) -> np.ndarray:
        if cv2 is not None:
            g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            return cv2.resize(g, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        # Pure-NumPy fallback
        small = frame_bgr[::max(1, frame_bgr.shape[0] // 36), ::max(1, frame_bgr.shape[1] // 64)]
        return small.mean(axis=2).astype(np.float32)

    def reset(self) -> None:
        self._prev_a = None
        self._prev_b = None
        self._close_open(self._last_t)

    def _close_open(self, end_t: float) -> None:
        if self._freeze_start is not None:
            dur = max(0.0, end_t - self._freeze_start)
            if dur >= 0.15:
                self.freeze_windows.append({
                    "start": round(self._freeze_start, 2),
                    "end": round(end_t, 2),
                    "duration": round(dur, 2),
                })
            self._freeze_start = None

    def update(self, t: float, frame_a: np.ndarray, frame_b: np.ndarray) -> Tuple[bool, float, float]:
        """Returns (cam_b_frozen, mad_a, mad_b)."""
        ta = self._thumb(frame_a)
        tb = self._thumb(frame_b)
        self._last_t = t
        if self._prev_a is None or self._prev_b is None or ta.shape != self._prev_a.shape or tb.shape != self._prev_b.shape:
            self._prev_a, self._prev_b = ta, tb
            return False, 0.0, 0.0

        mad_a = float(np.mean(np.abs(ta - self._prev_a)))
        mad_b = float(np.mean(np.abs(tb - self._prev_b)))
        self._prev_a, self._prev_b = ta, tb

        is_frozen = (mad_b <= self.freeze_mad_thr) and (mad_a >= self.active_mad_thr)
        if is_frozen:
            self.frozen_frame_count += 1
            if self._freeze_start is None:
                self._freeze_start = t
        else:
            self._close_open(t)
        return is_frozen, mad_a, mad_b

    def finalize(self) -> List[Dict[str, float]]:
        self._close_open(self._last_t)
        return list(self.freeze_windows)


def merge_cut_ranges(cuts: Optional[List[List[float]]]) -> List[List[float]]:
    """Normalize, sort, and merge overlapping per-camera cut/trim ranges [[start_s, end_s], ...]."""
    if not cuts:
        return []
    cleaned: List[List[float]] = []
    for rng in cuts:
        if len(rng) != 2:
            continue
        s, e = float(rng[0]), float(rng[1])
        if e > s and e > 0.0:
            cleaned.append([round(max(0.0, s), 2), round(e, 2)])
    if not cleaned:
        return []
    cleaned.sort(key=lambda r: r[0])
    merged = [cleaned[0]]
    for s, e in cleaned[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return merged


def find_active_cut_end(t_cam: float, cuts: List[List[float]]) -> Optional[float]:
    """If raw camera timestamp `t_cam` falls inside a cut range, return that range's end_s."""
    for s, e in cuts:
        if s <= t_cam < e:
            return e
    return None


def find_active_cut_range(
    t_cam: float,
    cuts: List[List[float]],
    skip_indices: Optional[set] = None,
) -> Optional[Tuple[int, float, float]]:
    """
    Return `(idx, start_s, end_s)` if raw camera timestamp `t_cam` falls inside an unapplied
    cut range, so callers can safely mark `idx` as applied and never re-enter it.
    """
    for idx, (s, e) in enumerate(cuts):
        if skip_indices is not None and idx in skip_indices:
            continue
        if s <= t_cam < e:
            return (idx, s, e)
    return None
