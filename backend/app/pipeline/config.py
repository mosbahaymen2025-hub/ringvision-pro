"""Pipeline configuration, hardware acceleration detection, and tunable CV thresholds."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
CACHE_DIR = DATA_DIR / "cache"
LEARNED_THRESHOLDS_PATH = DATA_DIR / "learned_thresholds.json"

for _d in (DATA_DIR, UPLOAD_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def load_learned_thresholds() -> Dict[str, float]:
    """Load optional calibrated thresholds from backend/data/learned_thresholds.json."""
    if not LEARNED_THRESHOLDS_PATH.exists():
        return {}
    try:
        raw = json.loads(LEARNED_THRESHOLDS_PATH.read_text(encoding="utf-8"))
        nt = raw.get("new_thresholds") or {}
        if isinstance(nt, dict):
            return {k: float(v) for k, v in nt.items() if isinstance(v, (int, float))}
    except Exception:
        pass
    return {}


def detect_capabilities() -> Dict[str, object]:
    """Probe installed CV/ML libraries and hardware acceleration."""
    has_cv2 = False
    has_scipy = False
    has_torch = False
    has_ultralytics = False
    has_mediapipe = False
    device = "cpu"

    try:
        import cv2  # noqa: F401
        has_cv2 = True
    except Exception:
        pass

    try:
        import scipy  # noqa: F401
        has_scipy = True
    except Exception:
        pass

    try:
        import torch  # type: ignore
        has_torch = True
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
    except Exception:
        pass

    try:
        import ultralytics  # noqa: F401
        has_ultralytics = True
    except Exception:
        pass

    try:
        import mediapipe  # noqa: F401
        has_mediapipe = True
    except Exception:
        pass

    has_ffmpeg = shutil.which("ffmpeg") is not None
    gpu_name = None
    vram_total_mb = None
    vram_used_mb = None
    if device == "cuda":
        try:
            import torch  # type: ignore
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_total_mb = round(props.total_memory / (1024 * 1024))
            vram_used_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024))
        except Exception:
            pass

    live_cv_ready = has_cv2 and (has_ultralytics or has_mediapipe)
    return {
        "device": device,
        "gpu_name": gpu_name,
        "vram_total_mb": vram_total_mb,
        "vram_used_mb": vram_used_mb,
        "has_cv2": has_cv2,
        "has_scipy": has_scipy,
        "has_torch": has_torch,
        "has_ultralytics": has_ultralytics,
        "has_mediapipe": has_mediapipe,
        "has_ffmpeg": has_ffmpeg,
        "live_cv_ready": live_cv_ready,
        "mode": "live_cv" if live_cv_ready else "hybrid_fallback",
    }


def get_vram_usage_mb() -> float:
    """Return current CUDA allocated VRAM in MB (0.0 on CPU/MPS)."""
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            return round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
    except Exception:
        pass
    return 0.0


@dataclass
class PipelineConfig:
    # Pose & view fusion
    keypoint_conf_threshold: float = 0.45
    occlusion_fallback_delta: float = 0.15

    # Punch kinematics & temporal NMS
    velocity_threshold_torso_per_sec: float = 3.1
    # Punch vs no-punch ML gate: drop AI candidates with P(punch) below this
    enable_not_punch_gate: bool = True
    not_punch_gate_threshold: float = 0.50
    max_realistic_velocity_torso_per_sec: float = 28.0  # reject pose-teleport jitter spikes
    max_realistic_extension: float = 2.4
    elbow_open_min_deg: float = 115.0
    hook_elbow_min_deg: float = 72.0
    hook_elbow_max_deg: float = 118.0
    nms_cooldown_ms: float = 450.0  # 0.45s per-arm cooldown
    per_fighter_cooldown_ms: float = 250.0  # 0.25s per-fighter minimum
    cross_view_merge_window_ms: float = 350.0  # ±0.35s cross-view duplicate merge
    temporal_window_frames: int = 14  # 12–16 frame sliding window

    # Spatial hitbox & range thresholds (tightened & fighter-scale relative)
    ring_size_meters: float = 6.1
    in_range_distance_m: float = 2.20
    clinch_distance_m: float = 0.68
    clinch_hold_seconds: float = 0.70
    head_hitbox_norm: float = 0.135
    body_hitbox_norm: float = 0.175
    head_r_min: float = 0.020              # lowered from 0.0408 for distant fighters
    hit_margin: float = 0.010              # lowered from 0.032 (capped to 0.06 * torso_len)
    hit_margin_torso_ratio: float = 0.06
    require_dual_view_hit: bool = False    # either_view OR physics-confirmed in-range

    # Impact physics filter (corroborates clean hits vs glove/guard blocks)
    deceleration_spike_threshold: float = 18.0  # normalized units / s^2
    head_snap_accel_threshold: float = 3.5
    head_snap_window_frames: int = 3
    audio_transient_z_threshold: float = 2.5

    # Lighting normalization & optical flow
    enable_clahe: bool = True
    clahe_clip_limit: float = 2.4
    clahe_tile_grid: int = 8
    enable_optical_flow: bool = True
    enable_audio_fusion: bool = True
    enable_clinch_gate: bool = True

    # Anti-swap ReID weights
    shirt_hist_weight: float = 0.65
    glove_hist_weight: float = 0.35
    reid_swap_guard_margin: float = 0.08

    # Optional model weights & GPU memory management (tuned for RTX 2060 6GB VRAM)
    yolo_det_model: str = "yolo11s.pt"
    yolo_pose_model: str = "yolo11s-pose.pt"
    tracker_config: str = "bytetrack.yaml"
    yolo_imgsz: int = 1280                # sharp wrist/elbow/head keypoints on 1080p far shots
    half_precision: bool = True
    batch_size: int = 4                   # 4 pairs (8 imgs) FP16 keeps VRAM safely < 4 GB
    use_tensorrt_if_available: bool = True

    # Long multi-round video controls (15-min+ multi-round sparring sessions)
    max_duration_seconds: float = 1800.0  # 30 minutes max
    inference_stride: int = 2             # run YOLO every N frames
    chunk_frames: int = 600               # clear CUDA cache & GC every N processed frames
    ignore_initial_seconds: float = 8.0   # skip initial t=0 camera-setup glove block
    enable_rest_filter: bool = True       # skip 1-minute rest breaks between rounds
    auto_detect_rest: bool = True         # auto-detect rest when trainers enter, sit, or leave/block cam
    rest_min_seconds: float = 12.0        # minimum continuous rest duration to skip
    rest_crowd_count: int = 3             # >=3 persons detected inside ring => likely rest/corner
    rest_velocity_threshold: float = 0.7  # torso-lengths/s below which activity is considered rest
    camera_block_bbox_height: float = 0.88  # fighter close to lens / checking phone
    round_windows: List[List[float]] = field(default_factory=list)  # optional [[start_s, end_s], ...]
    front_cuts: List[List[float]] = field(default_factory=list)     # per-camera raw trim [[start_s, end_s], ...]
    back_cuts: List[List[float]] = field(default_factory=list)      # per-camera raw trim [[start_s, end_s], ...]

    # Selective AI pose / 3D recovery (enabled by default; runs only on occluded windows and is capped)
    enable_selective_recovery: bool = True
    recovery_backend: str = "crop_yolo_temporal"  # crop_yolo_temporal | videopose3d | motionbert_lite
    recovery_max_windows_per_round: int = 120
    recovery_window_frames: int = 27

    extra: Dict[str, object] = field(default_factory=dict)
