"""Audio waveform cross-correlation auto-sync & high-frequency impact transient detection."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def _extract_wav_mono(video_path: Path, sample_rate: int = 8000, max_seconds: int = 240) -> Optional[np.ndarray]:
    """Extract mono float32 waveform from a video file using ffmpeg if available."""
    if not video_path.exists():
        return None
    if video_path.suffix.lower() == ".wav":
        return _read_wav(video_path)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return None

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-t",
            str(max_seconds),
            "-loglevel",
            "error",
            str(tmp_path),
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=45)
        if res.returncode != 0 or not tmp_path.exists():
            return None
        return _read_wav(tmp_path)
    except Exception:
        return None
    finally:
        tmp_path.unlink(missing_ok=True)


def _read_wav(path: Path) -> Optional[np.ndarray]:
    try:
        with wave.open(str(path), "rb") as wf:
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
            sampwidth = wf.getsampwidth()
            channels = wf.getnchannels()
            if sampwidth == 2:
                data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif sampwidth == 1:
                data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            else:
                return None
            if channels > 1:
                data = data.reshape(-1, channels).mean(axis=1)
            return data
    except Exception:
        return None


def compute_audio_sync(
    front_signal: np.ndarray,
    back_signal: np.ndarray,
    sample_rate: int = 8000,
    max_offset_seconds: float = 20.0,
) -> Dict[str, object]:
    """
    Compute optimal temporal offset between Camera A (front) and Camera B (back)
    using FFT-accelerated normalized cross-correlation over audio amplitude envelopes.
    Positive offset_ms means Camera B starts LATER than Camera A (advance B by offset_ms).
    """
    # Use high-pass/energy envelope so bell rings, claps, and glove pops dominate
    def _envelope(sig: np.ndarray, hop: int = 80) -> np.ndarray:
        if sig.size < hop * 4:
            return np.abs(sig)
        diff = np.abs(np.diff(sig, prepend=sig[0]))
        trim = (diff.size // hop) * hop
        env = diff[:trim].reshape(-1, hop).mean(axis=1)
        env = env - env.mean()
        std = env.std()
        return env / (std + 1e-8)

    hop = max(1, sample_rate // 100)  # 10ms envelope resolution
    env_a = _envelope(front_signal, hop)
    env_b = _envelope(back_signal, hop)
    env_sr = sample_rate / hop

    n = int(2 ** np.ceil(np.log2(len(env_a) + len(env_b))))
    fa = np.fft.rfft(env_a, n=n)
    fb = np.fft.rfft(env_b, n=n)
    corr_full = np.fft.irfft(fa * np.conj(fb), n=n)

    # Shift so zero lag is centered
    lags = np.arange(-(len(env_b) - 1), len(env_a))
    corr_centered = np.concatenate([corr_full[-(len(env_b) - 1):], corr_full[:len(env_a)]])

    max_lag = int(max_offset_seconds * env_sr)
    mask = np.abs(lags) <= max_lag
    lags_w = lags[mask]
    corr_w = corr_centered[mask]

    norm_denom = np.sqrt((env_a ** 2).sum() * (env_b ** 2).sum()) + 1e-8
    corr_norm = corr_w / norm_denom

    best_idx = int(np.argmax(corr_norm))
    best_lag_env = int(lags_w[best_idx])
    peak_corr = float(corr_norm[best_idx])

    # Confidence based on peak-to-median z-score
    med = float(np.median(corr_norm))
    mad = float(np.median(np.abs(corr_norm - med))) + 1e-6
    z_score = (peak_corr - med) / (1.4826 * mad)
    confidence = float(np.clip(z_score / 12.0, 0.0, 0.99))

    # Positive offset_ms means Camera B starts later than Camera A (so advance B by +offset_ms)
    offset_ms = round((-best_lag_env / env_sr) * 1000.0, 1)

    # Downsample correlation curve & waveforms for UI visualization
    def _downsample(arr: np.ndarray, bins: int = 240) -> List[float]:
        if len(arr) <= bins:
            return [round(float(x), 4) for x in arr]
        chunks = np.array_split(arr, bins)
        return [round(float(np.max(np.abs(c))), 4) for c in chunks]

    wave_a_raw = np.abs(front_signal)
    wave_b_raw = np.abs(back_signal)
    wave_a_norm = wave_a_raw / (wave_a_raw.max() + 1e-8)
    wave_b_norm = wave_b_raw / (wave_b_raw.max() + 1e-8)

    corr_bins = 120
    corr_idx = np.linspace(0, len(corr_norm) - 1, min(corr_bins, len(corr_norm))).astype(int)
    corr_curve = [
        {"lag_ms": round(float(lags_w[i] / env_sr * 1000.0), 1), "score": round(float(corr_norm[i]), 4)}
        for i in corr_idx
    ]

    return {
        "offset_ms": offset_ms,
        "confidence": round(confidence, 3),
        "peak_correlation": round(peak_corr, 3),
        "z_score": round(z_score, 2),
        "waveform_front": _downsample(wave_a_norm, 220),
        "waveform_back": _downsample(wave_b_norm, 220),
        "correlation_curve": corr_curve,
    }


def detect_audio_transients(
    signal: np.ndarray,
    sample_rate: int = 8000,
    z_threshold: float = 2.8,
) -> List[Tuple[float, float]]:
    """
    Detect sharp high-frequency 'thud/pop' transients associated with leather glove impact
    on skin/headgear. Returns list of (timestamp_s, z_score).
    """
    if signal.size < 160:
        return []
    # Emphasize transient edges via first-order difference
    hp = np.abs(np.diff(signal, prepend=signal[0]))
    hop = max(1, sample_rate // 100)  # 10ms bins
    trim = (hp.size // hop) * hop
    energy = hp[:trim].reshape(-1, hop).mean(axis=1)
    med = np.median(energy)
    mad = np.median(np.abs(energy - med)) + 1e-6
    z = (energy - med) / (1.4826 * mad)

    peaks: List[Tuple[float, float]] = []
    min_gap = 10  # 100ms
    last_i = -min_gap
    for i in range(1, len(z) - 1):
        if z[i] >= z_threshold and z[i] >= z[i - 1] and z[i] >= z[i + 1] and (i - last_i) >= min_gap:
            peaks.append((round(i * hop / sample_rate, 3), round(float(z[i]), 2)))
            last_i = i
    return peaks


def sync_video_files(front_path: Path, back_path: Path, sample_rate: int = 8000) -> Dict[str, object]:
    """Extract audio from both video files and run FFT cross-correlation sync."""
    sig_a = _extract_wav_mono(front_path, sample_rate=sample_rate)
    sig_b = _extract_wav_mono(back_path, sample_rate=sample_rate)

    if sig_a is not None and sig_b is not None and sig_a.size > 200 and sig_b.size > 200:
        res = compute_audio_sync(sig_a, sig_b, sample_rate=sample_rate)
        res["method"] = "fft_audio_cross_correlation"
        res["transients_front"] = detect_audio_transients(sig_a, sample_rate=sample_rate)[:60]
        return res

    # Fallback synthesized preview if ffmpeg is missing or video has no audio track
    rng = np.random.default_rng(42)
    t = np.linspace(0, 12.0, int(12.0 * sample_rate), endpoint=False)
    base = 0.04 * rng.standard_normal(t.size)
    for bell_t in (1.2, 4.5, 6.2, 8.8, 10.4):
        idx = int(bell_t * sample_rate)
        span = min(int(0.18 * sample_rate), t.size - idx)
        base[idx:idx + span] += 0.9 * np.exp(-np.linspace(0, 6, span)) * np.sin(2 * np.pi * 620 * np.linspace(0, 0.18, span))

    offset_samples = int(0.183 * sample_rate)  # 183ms realistic phone start delta
    sig_b_sim = np.roll(base, offset_samples) + 0.03 * rng.standard_normal(t.size)
    res = compute_audio_sync(base, sig_b_sim, sample_rate=sample_rate)
    res["method"] = "simulated_waveform_fallback"
    res["note"] = "ffmpeg or audio stream unavailable — displaying simulated bell/impact waveform alignment. Use manual slider to fine-tune."
    return res
