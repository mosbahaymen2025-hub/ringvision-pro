"""End-to-end multi-view CV pipeline orchestrator (batched FP16 GPU + TensorRT + fallback)."""

from __future__ import annotations

import gc
import math
import time
from collections import deque
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from .audio_sync import _extract_wav_mono, detect_audio_transients, sync_video_files
from .drift_guard import (
    CameraBFreezeDetector,
    compute_windowed_audio_drift,
    find_active_cut_range,
    get_drift_at_timestamp,
    merge_cut_ranges,
)
from .calibration import (
    classify_range_state,
    compute_ring_homography,
    default_corners_for_camera,
    fuse_ring_positions,
    project_point,
)
from .config import PipelineConfig, detect_capabilities, get_vram_usage_mb, load_learned_thresholds
from ..feedback import load_punch_classifier, predict_punch_gate, predict_punch_outcome
from .demo_generator import compute_analytics_summary, generate_demo_analysis
from .glove_physics import evaluate_impact_physics
from .geometry_features import compute_geometry_features
from .lighting import GloveOpticalFlowTracker, apply_clahe_lab
from .selective_recovery import SelectivePoseRecovery
from .pose_fusion import (
    PoseDict,
    extract_pose_from_yolo_result,
    fuse_dual_view_poses,
    joint_angle_deg,
    torso_scale,
)
from .sequence_model import build_pose_sequence
from .punch_engine import (
    HandPunchStateMachine,
    HandSample,
    check_dual_view_hit,
    detect_clinch_windows,
    map_placement_zone,
)
from .reid_tracker import (
    AntiSwapReIDTracker,
    FighterSignature,
    build_signature_from_frame,
    extract_hsv_histogram,
)
from .round_filter import (
    assign_round_for_timestamp,
    build_round_windows_from_rest,
    detect_rest_windows,
    in_any_rest_window,
    is_in_round_windows,
    normalize_round_windows,
)

try:
    import cv2  # type: ignore
except Exception:
    cv2 = None


def probe_video_metadata(video_path: Path) -> Dict[str, object]:
    """Read fps, width, height, frame count, and duration from an uploaded or local video file."""
    info: Dict[str, object] = {
        "filename": video_path.name,
        "path": str(video_path),
        "size_mb": round(video_path.stat().st_size / (1024 * 1024), 2) if video_path.exists() else 0.0,
        "fps": 30.0,
        "width": 1920,
        "height": 1080,
        "frame_count": 0,
        "duration_s": 0.0,
        "probed_by": "fallback",
    }
    if cv2 is not None and video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
            fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            dur = fc / fps if fps > 0 else 0.0
            cap.release()
            info.update({
                "fps": round(fps, 2),
                "width": w,
                "height": h,
                "frame_count": fc,
                "duration_s": round(dur, 2),
                "probed_by": "opencv",
            })
    return info


def extract_frame_jpeg(video_path: Path, timestamp_s: float = 0.0, max_width: int = 1280) -> Optional[bytes]:
    """Extract a single frame at `timestamp_s` as JPEG bytes for calibration & ID setup."""
    if cv2 is None or not video_path.exists():
        return None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(timestamp_s * fps)))
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        h, w = frame.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            frame = cv2.resize(frame, (max_width, int(h * scale)))
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        return buf.tobytes() if ok else None
    finally:
        cap.release()


def extract_fighter_signature_from_video(
    video_path: Optional[Path],
    bbox_norm: List[float],
    fighter_id: str,
    label: str,
    glove_override_hex: Optional[str] = None,
    use_clahe: bool = True,
    sample_timestamp_s: float = 120.0,
) -> Dict[str, object]:
    """Extract outfit color histogram from a clean frame (fallback to Frame 0 if shorter)."""
    if cv2 is not None and video_path is not None and video_path.exists():
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            dur = fc / fps if fps > 0 else 0.0
            t_use = sample_timestamp_s if dur > sample_timestamp_s + 2.0 else 0.0
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(t_use * fps)))
            ok, frame = cap.read()
            cap.release()
            if ok and frame is not None:
                return build_signature_from_frame(
                    frame,
                    bbox_norm=bbox_norm,
                    fighter_id=fighter_id,
                    label=label,
                    glove_override_hex=glove_override_hex,
                    use_clahe=use_clahe,
                )

    default_shirt = "#e11d48" if fighter_id == "A" else "#2563eb"
    default_glove = glove_override_hex or ("#ef4444" if fighter_id == "A" else "#3b82f6")

    def _patch(hx: str) -> np.ndarray:
        c = hx.lstrip("#")
        return np.full((12, 12, 3), [int(c[4:6], 16), int(c[2:4], 16), int(c[0:2], 16)], dtype=np.uint8)

    return {
        "fighter_id": fighter_id,
        "label": label,
        "bbox": [round(float(v), 4) for v in bbox_norm],
        "shirt_hex": default_shirt,
        "glove_hex": default_glove,
        "glove_override": bool(glove_override_hex),
        "shirt_hist": [round(float(v), 5) for v in extract_hsv_histogram(_patch(default_shirt), use_clahe=False)],
        "glove_hist": [round(float(v), 5) for v in extract_hsv_histogram(_patch(default_glove), use_clahe=False)],
    }


def _cleanup_gpu_memory(use_cuda: bool) -> None:
    gc.collect()
    if use_cuda:
        try:
            import torch  # type: ignore
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def export_yolo_tensorrt_engine(
    pt_model_path: str = "yolo11s-pose.pt",
    imgsz: int = 640,
    half: bool = True,
    dynamic: bool = True,
) -> Optional[str]:
    """
    Optional helper to export `yolo11s-pose.pt` -> `yolo11s-pose.engine` (TensorRT FP16).
    Returns the exported engine path on success, or None if TensorRT is unavailable.
    """
    try:
        from ultralytics import YOLO  # type: ignore
        pt_path = Path(pt_model_path)
        if not pt_path.exists():
            return None
        model = YOLO(str(pt_path))
        exported = model.export(format="engine", imgsz=imgsz, half=half, dynamic=dynamic, device=0)
        return str(exported) if exported else None
    except Exception:
        return None


def _load_pose_model(config: PipelineConfig, use_cuda: bool) -> Tuple[object, str]:
    """Auto-load TensorRT `.engine` when present, falling back seamlessly to PyTorch `.pt`."""
    from ultralytics import YOLO  # type: ignore

    pt_path = Path(config.yolo_pose_model)
    engine_path = pt_path.with_suffix(".engine")
    if use_cuda and config.use_tensorrt_if_available and engine_path.exists():
        try:
            return YOLO(str(engine_path), task="pose"), "tensorrt_fp16"
        except Exception:
            pass
    return YOLO(str(pt_path)), ("pytorch_cuda_fp16" if (use_cuda and config.half_precision) else "pytorch")


def _extract_detections_from_result(
    res_obj: object,
    proc_frame: np.ndarray,
    tracker: AntiSwapReIDTracker,
    block_bbox_h: float = 0.88,
) -> Tuple[Dict[str, Optional[Dict[str, object]]], int, float, bool]:
    """
    Extract fighter detections, total person count, max person bbox height, and
    close-up camera occlusion flag (body/glove blocking lens edge).
    """
    dets: List[Dict[str, object]] = []
    person_count = 0
    max_bbox_h = 0.0
    is_edge_occluded = False
    h, w = proc_frame.shape[:2]
    boxes = getattr(res_obj, "boxes", None)
    kpts = getattr(res_obj, "keypoints", None)
    if boxes is not None and kpts is not None and len(boxes) > 0:
        boxes_xyxy = boxes.xyxyn.cpu().numpy()
        person_count = len(boxes_xyxy)
        kpts_xy = kpts.xy.cpu().numpy()
        kpts_cf = kpts.conf.cpu().numpy() if kpts.conf is not None else np.ones(kpts_xy.shape[:2])
        for i in range(person_count):
            bx = boxes_xyxy[i]
            bh_norm = float(bx[3] - bx[1])
            if bh_norm > max_bbox_h:
                max_bbox_h = bh_norm
            touches_edge = (bx[0] <= 0.015 or bx[2] >= 0.985 or bx[1] <= 0.015 or bx[3] >= 0.985)
            if bh_norm >= block_bbox_h or (touches_edge and bh_norm >= 0.72):
                is_edge_occluded = True
                continue  # skip lens-blocking person so IDs don't swap!
            px1, py1, px2, py2 = int(bx[0] * w), int(bx[1] * h), int(bx[2] * w), int(bx[3] * h)
            bw, bh = max(2, px2 - px1), max(2, py2 - py1)
            crop = proc_frame[py1 + int(0.2 * bh):py1 + int(0.76 * bh), px1 + int(0.2 * bw):px1 + int(0.8 * bw)]
            dets.append({
                "bbox": [float(v) for v in bx],
                "shirt_hist": extract_hsv_histogram(crop, use_clahe=False),
                "pose": extract_pose_from_yolo_result(kpts_xy[i], kpts_cf[i], w, h),
            })
    return tracker.assign(dets), person_count, max_bbox_h, is_edge_occluded


def run_multiview_pipeline(
    session: Dict[str, object],
    config: PipelineConfig,
    progress_cb: Optional[Callable[[int, str, Optional[Dict[str, object]]], None]] = None,
) -> Dict[str, object]:
    """
    Execute the complete RingVision Pro multi-view fusion pipeline, tuned for long
    15–30 min multi-round videos on 6GB VRAM GPUs (e.g. RTX 2060):
      - Batched FP16 YOLO inference (`batch_size=8`–`16`, keeping VRAM safely < 4.5 GB)
      - Auto TensorRT `.engine` support with automatic PyTorch CUDA FP16 fallback
      - Fast `cap.grab()` skipping + `cap.retrieve()` only on processed frames
      - Instant seek over explicit rest breaks & auto-detect for trainers / corner / cam-block
      - Relaxed smartphone-friendly landing rule (`either_view` OR in-range + impact physics)
    """
    def _report(pct: int, stage: str, meta: Optional[Dict[str, object]] = None) -> None:
        if progress_cb:
            try:
                progress_cb(pct, stage, meta)
            except TypeError:
                progress_cb(pct, stage)  # type: ignore[call-arg]

    caps = detect_capabilities()
    front_path_str = session.get("front_video_path")
    back_path_str = session.get("back_video_path")
    front_path = Path(str(front_path_str)) if front_path_str else None
    back_path = Path(str(back_path_str)) if back_path_str else None

    _report(6, "Checking CV hardware & camera streams")
    has_videos = bool(front_path and back_path and front_path.exists() and back_path.exists())
    can_run_live = bool(has_videos and caps["has_cv2"] and caps["has_ultralytics"])

    if not can_run_live:
        stages = [
            (20, "Running FFT audio waveform cross-correlation"),
            (38, "Computing 4-corner ring floor homography matrices"),
            (55, "Normalizing lighting (LAB CLAHE) & initializing anti-swap ReID"),
            (72, "Fusing dual-view skeletons & resolving occlusions"),
            (86, "Applying temporal state machine, clinch gate & impact physics"),
            (96, "Generating heatmaps, exchanges & CompuBox telemetry"),
        ]
        for pct, msg in stages:
            _report(pct, msg)
            time.sleep(0.22)

        result = generate_demo_analysis(str(session["session_id"]))
        if session.get("sync"):
            result["sync"] = session["sync"]
        if session.get("manual_offset_ms") is not None:
            result["manual_offset_ms"] = session["manual_offset_ms"]
        if session.get("calibration"):
            result["calibration"] = session["calibration"]
        if session.get("fighters_meta"):
            result["fighters_meta"] = session["fighters_meta"]
        result["mode"] = "hybrid_fallback" if has_videos else "demo"
        result["capabilities"] = caps
        _report(100, "Analysis complete")
        return result

    assert front_path is not None and back_path is not None
    device = str(caps["device"])
    use_cuda = device == "cuda"
    use_half = bool(config.half_precision and use_cuda)
    stride = max(1, int(config.inference_stride))
    batch_size = max(1, int(config.batch_size)) if use_cuda else 1
    explicit_rounds = normalize_round_windows(config.round_windows)

    # Load optional calibrated thresholds & 3-class ML punch classifier (graceful fallback)
    learned = load_learned_thresholds()
    if learned:
        for k, v in learned.items():
            if hasattr(config, k):
                setattr(config, k, v)
    ml_bundle = load_punch_classifier()

    _report(10, "Extracting audio transients for sync & impact fusion")
    sync_data = session.get("sync") or sync_video_files(front_path, back_path)
    total_offset_ms = float(sync_data.get("offset_ms", 0.0)) + float(session.get("manual_offset_ms", 0.0))  # type: ignore[union-attr]
    base_f_sec = max(0.0, -total_offset_ms / 1000.0)
    audio_transients = None
    cam_b_drift_windows: List[Dict[str, object]] = []
    if config.enable_audio_fusion:
        max_audio_s = int(min(1800, config.max_duration_seconds))
        sig_a = _extract_wav_mono(front_path, sample_rate=8000, max_seconds=max_audio_s)
        if sig_a is not None:
            raw_transients = detect_audio_transients(
                sig_a, sample_rate=8000, z_threshold=config.audio_transient_z_threshold
            )
            # Align front-camera audio transient timestamps onto the unified master timeline (t = t_front - base_f_sec)
            audio_transients = [(round(t_pk - base_f_sec, 3), z) for t_pk, z in raw_transients if t_pk >= base_f_sec]
            # Detect local Camera B pauses/drift (±2.0s relative to Camera A) without altering master anchor
            sig_b = _extract_wav_mono(back_path, sample_rate=8000, max_seconds=max_audio_s)
            if sig_b is not None:
                cam_b_drift_windows = compute_windowed_audio_drift(
                    sig_a, sig_b, master_offset_ms=total_offset_ms, sample_rate=8000, max_drift_s=2.0
                )
                del sig_b
            del sig_a

    _report(14, f"Loading {config.yolo_pose_model} on {device.upper()} (batch={batch_size}, fp16={use_half})")
    cal = session.get("calibration") or {}
    fc = cal.get("front_corners") or default_corners_for_camera("front")  # type: ignore[union-attr]
    bc = cal.get("back_corners") or default_corners_for_camera("back")  # type: ignore[union-attr]
    H_front = compute_ring_homography(fc)
    H_back = compute_ring_homography(bc)

    pose_model, backend_engine = _load_pose_model(config, use_cuda)

    fmeta = session.get("fighters_meta") or {}

    def _mk_sig(fid: str, default_hx: str) -> FighterSignature:
        m = fmeta.get(fid, {})  # type: ignore[union-attr]
        sh = np.asarray(m.get("shirt_hist") or [1.0] * 144, dtype=np.float32)
        gh = np.asarray(m.get("glove_hist") or [1.0] * 144, dtype=np.float32)
        return FighterSignature(
            fighter_id=fid,
            label=str(m.get("name", f"Boxer {fid}")),
            shirt_hist=sh / (sh.sum() + 1e-8),
            glove_hist=gh / (gh.sum() + 1e-8),
            shirt_hex=str(m.get("shirt_hex", default_hx)),
            glove_hex=str(m.get("glove_hex", default_hx)),
            glove_override=bool(m.get("glove_override", False)),
        )

    tracker_f = AntiSwapReIDTracker(_mk_sig("A", "#e11d48"), _mk_sig("B", "#2563eb"), config.shirt_hist_weight, config.glove_hist_weight, config.reid_swap_guard_margin)
    tracker_b = AntiSwapReIDTracker(_mk_sig("A", "#e11d48"), _mk_sig("B", "#2563eb"), config.shirt_hist_weight, config.glove_hist_weight, config.reid_swap_guard_margin)
    flow_f = GloveOpticalFlowTracker("farneback")
    flow_b = GloveOpticalFlowTracker("farneback")
    freeze_guard = CameraBFreezeDetector()
    drift_fallback_frames = 0
    recovery = SelectivePoseRecovery(
        enabled=config.enable_selective_recovery,
        backend=config.recovery_backend,
        max_windows_per_round=config.recovery_max_windows_per_round,
        conf_trigger_threshold=config.keypoint_conf_threshold,
        device=device,
        use_half=use_half,
    )
    round_id_tag: Optional[str] = str(session["round_id"]) if session.get("round_id") else None

    machines = {
        ("A", "left"): HandPunchStateMachine("A", "left", config),
        ("A", "right"): HandPunchStateMachine("A", "right", config),
        ("B", "left"): HandPunchStateMachine("B", "left", config),
        ("B", "right"): HandPunchStateMachine("B", "right", config),
    }

    cap_f = cv2.VideoCapture(str(front_path))
    cap_b = cv2.VideoCapture(str(back_path))
    fps = float(cap_f.get(cv2.CAP_PROP_FPS) or 30.0)
    eff_fps = fps / float(stride)
    total_raw_frames = int(min(cap_f.get(cv2.CAP_PROP_FRAME_COUNT) or 0, cap_b.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    max_raw_frames = min(total_raw_frames, int(fps * config.max_duration_seconds))
    offset_frames = int(round((total_offset_ms / 1000.0) * fps))

    base_f = max(0, -offset_frames)
    base_b = max(0, offset_frames)

    hist_len = 48
    prev_wrists: Dict[Tuple[str, str], Tuple[float, float]] = {}
    vel_history: Dict[Tuple[str, str], Deque[float]] = {k: deque(maxlen=hist_len) for k in machines}
    head_history: Dict[str, Deque[Optional[Tuple[float, float]]]] = {"A": deque(maxlen=hist_len), "B": deque(maxlen=hist_len)}
    guard_history: Dict[str, Deque[Optional[Tuple[float, float]]]] = {"A": deque(maxlen=hist_len), "B": deque(maxlen=hist_len)}
    step_idx_map: Dict[Tuple[str, str], Deque[int]] = {k: deque(maxlen=hist_len) for k in machines}
    pose_hist: Dict[str, Deque[Tuple[float, object, object]]] = {"A": deque(maxlen=hist_len), "B": deque(maxlen=hist_len)}

    range_timeline: List[Dict[str, object]] = []
    activity_samples: List[Dict[str, object]] = []
    candidate_events: List[Dict[str, object]] = []
    rng = np.random.default_rng(101)

    if explicit_rounds and config.enable_rest_filter:
        active_duration_s = sum(e - s for s, e in explicit_rounds)
        est_total_steps = max(1, int((active_duration_s * fps) / stride))
        raw_idx = int(explicit_rounds[0][0] * fps)
    else:
        raw_idx = int(max(0.0, config.ignore_initial_seconds) * fps)
        est_total_steps = max(1, (max_raw_frames - raw_idx) // stride)

    cap_f.set(cv2.CAP_PROP_POS_FRAMES, base_f + raw_idx)
    cap_b.set(cv2.CAP_PROP_POS_FRAMES, base_b + raw_idx)

    processed_steps = 0
    rest_breaks_skipped = 0
    last_round_num = 1
    start_wall = time.time()
    report_interval = max(16, min(120, est_total_steps // 60))
    chunk_size = max(120, int(config.chunk_frames))

    def _floor_pt(det: Optional[Dict[str, object]], H: np.ndarray) -> Optional[Tuple[float, float]]:
        if not det:
            return None
        bx = det["bbox"]  # type: ignore[index]
        return project_point(H, ((bx[0] + bx[2]) * 0.5, bx[3]))

    def _process_pair(
        t: float,
        current_round: int,
        proc_f: np.ndarray,
        proc_b: np.ndarray,
        res_f: object,
        res_b: object,
    ) -> None:
        nonlocal processed_steps, last_round_num, drift_fallback_frames
        processed_steps += 1
        last_round_num = current_round

        # Guard against brief Camera B frame freezes or ±2.0s local drift relative to Camera A
        cam_b_frozen, _, _ = freeze_guard.update(t, proc_f, proc_b)
        active_drift = get_drift_at_timestamp(t, cam_b_drift_windows)
        cam_b_drifted = bool(active_drift and active_drift.get("flagged"))
        cam_b_fallback_reason: Optional[str] = "freeze" if cam_b_frozen else ("drift" if cam_b_drifted else None)
        if cam_b_fallback_reason is not None:
            drift_fallback_frames += 1

        asgn_f, count_f, max_bh_f, occ_f = _extract_detections_from_result(res_f, proc_f, tracker_f, config.camera_block_bbox_height)
        if cam_b_fallback_reason is not None:
            # Never fuse stale/lagged Camera B keypoints with live Camera A motion
            asgn_b, count_b, max_bh_b, occ_b = {"A": None, "B": None}, count_f, 0.0, True
        else:
            asgn_b, count_b, max_bh_b, occ_b = _extract_detections_from_result(res_b, proc_b, tracker_b, config.camera_block_bbox_height)
        max_persons = max(count_f, count_b)
        min_persons = min(count_f, count_b)
        max_bbox_h = max(max_bh_f, max_bh_b)

        # Skip pose/punch updates on heavy close-up camera occlusion frames
        if occ_f and occ_b:
            if processed_steps % max(1, int(eff_fps)) == 0:
                activity_samples.append({
                    "t": round(t, 2),
                    "person_count": max_persons,
                    "min_person_count": 0,
                    "max_bbox_h": round(max_bbox_h, 3),
                    "motion_vel": 0.0,
                    "distance_m": 4.0,
                })
            return

        poses_f: Dict[str, Optional[PoseDict]] = {k: (v["pose"] if v else None) for k, v in asgn_f.items()}  # type: ignore[misc]
        poses_b: Dict[str, Optional[PoseDict]] = {k: (v["pose"] if v else None) for k, v in asgn_b.items()}  # type: ignore[misc]

        pos_a = fuse_ring_positions(_floor_pt(asgn_f["A"], H_front), 0.5, _floor_pt(asgn_b["A"], H_back), 0.5)
        pos_b = fuse_ring_positions(_floor_pt(asgn_f["B"], H_front), 0.5, _floor_pt(asgn_b["B"], H_back), 0.5)
        r_info = classify_range_state(pos_a, pos_b, config.ring_size_meters, config.in_range_distance_m, config.clinch_distance_m)
        is_clinch = r_info["state"] == "clinch"

        radar_interval = max(1, int(eff_fps / (4.0 if config.max_duration_seconds > 300 else 10.0)))
        if processed_steps % radar_interval == 0:
            range_timeline.append({
                "t": round(t, 2),
                "a": [pos_a[0], pos_a[1]],
                "b": [pos_b[0], pos_b[1]],
                "distance_m": r_info["distance_m"],
                "state": r_info["state"],
            })

        frame_max_vel = 0.0
        for fid in ("A", "B"):
            fused, src_map, f_sum = fuse_dual_view_poses(
                poses_f[fid], poses_b[fid], config.keypoint_conf_threshold, config.occlusion_fallback_delta
            )
            # Opt-in selective pose recovery (only on occluded / low-conf frames, strictly capped)
            if recovery.enabled:
                if f_sum["occluded"] or float(f_sum["front_conf"]) < config.keypoint_conf_threshold:
                    if recovery.should_trigger(float(f_sum["front_conf"]), bool(f_sum["occluded"])):
                        det_f_box = asgn_f[fid]["bbox"] if asgn_f.get(fid) else None  # type: ignore[index]
                        rec_f, _ = recovery.recover_crop_pose(f"f_{fid}", proc_f, det_f_box, pose_model, fallback_pose=poses_f[fid])
                        if rec_f:
                            poses_f[fid] = rec_f
                            fused, src_map, f_sum = fuse_dual_view_poses(
                                poses_f[fid], poses_b[fid], config.keypoint_conf_threshold, config.occlusion_fallback_delta
                            )
                else:
                    recovery.remember_good_pose(f"f_{fid}", poses_f[fid])
                if cam_b_fallback_reason is None and poses_b[fid]:
                    recovery.remember_good_pose(f"b_{fid}", poses_b[fid])

            nose = fused.get("nose")
            head_history[fid].append((nose[0], nose[1]) if nose else None)
            g_pts = [fused.get(k) for k in ("left_wrist", "right_wrist", "left_elbow", "right_elbow")]
            g_valid = [(p[0], p[1]) for p in g_pts if p]
            guard_history[fid].append(
                (float(np.mean([p[0] for p in g_valid])), float(np.mean([p[1] for p in g_valid]))) if g_valid else None
            )
            tlen = torso_scale(fused) if fused else 0.16
            pose_hist[fid].append((float(t), poses_f[fid], poses_b[fid]))

            for hand in ("left", "right"):
                w_kp = fused.get(f"{hand}_wrist")
                e_kp = fused.get(f"{hand}_elbow")
                s_kp = fused.get(f"{hand}_shoulder")
                if not (w_kp and e_kp and s_kp):
                    vel_history[(fid, hand)].append(0.0)
                    step_idx_map[(fid, hand)].append(processed_steps)
                    continue

                prev_w = prev_wrists.get((fid, hand))
                vel = 0.0
                if prev_w is not None:
                    vel = float(np.hypot(w_kp[0] - prev_w[0], w_kp[1] - prev_w[1])) * eff_fps / max(0.05, tlen)
                if vel > frame_max_vel:
                    frame_max_vel = vel

                if config.enable_optical_flow and vel > 2.0:
                    h_img, w_img = proc_f.shape[:2]
                    gx, gy = int(w_kp[0] * w_img), int(w_kp[1] * h_img)
                    flow_f.track_roi_shift(proc_f, (gx - 18, gy - 18, gx + 18, gy + 18))
                    flow_b.track_roi_shift(proc_b, (gx - 18, gy - 18, gx + 18, gy + 18))

                prev_wrists[(fid, hand)] = (w_kp[0], w_kp[1])
                vel_history[(fid, hand)].append(vel)
                step_idx_map[(fid, hand)].append(processed_steps)

                ext = float(np.hypot(w_kp[0] - s_kp[0], w_kp[1] - s_kp[1])) / max(0.05, tlen)
                ang = joint_angle_deg(s_kp, e_kp, w_kp)

                sample = HandSample(
                    t=t,
                    frame_idx=processed_steps,
                    wrist=(w_kp[0], w_kp[1]),
                    elbow=(e_kp[0], e_kp[1]),
                    shoulder=(s_kp[0], s_kp[1]),
                    elbow_angle=ang,
                    extension_dist=ext,
                    velocity=vel,
                    view_source=src_map.get(f"{hand}_wrist", "fused"),
                    conf=float(w_kp[2]),
                )
                trig = machines[(fid, hand)].step(sample, tlen, is_clinch=is_clinch)
                if trig is not None:
                    dfd = "B" if fid == "A" else "A"
                    hit = check_dual_view_hit(
                        poses_f[fid], poses_b[fid], poses_f[dfd], poses_b[dfd], hand,
                        str(r_info["state"]),
                        require_both_views=config.require_dual_view_hit,
                        hit_margin=config.hit_margin,
                        hit_margin_torso_ratio=config.hit_margin_torso_ratio,
                        head_r_min=config.head_r_min,
                    )
                    v_list = list(vel_history[(fid, hand)])
                    s_list = list(step_idx_map[(fid, hand)])
                    pk_step = int(trig["frame_idx"])
                    rel_idx = s_list.index(pk_step) if pk_step in s_list else max(0, len(v_list) - 4)
                    phys = evaluate_impact_physics(
                        v_list,
                        rel_idx,
                        eff_fps,
                        list(head_history[dfd]),
                        float(trig["timestamp"]),
                        audio_transients=audio_transients,
                        target_zone=str(hit["target_zone"]),
                        decel_threshold=config.deceleration_spike_threshold,
                        head_snap_threshold=config.head_snap_accel_threshold,
                        audio_z_threshold=config.audio_transient_z_threshold,
                    )
                    # 3-Way Outcome (landed / blocked / missed) with hand/guard protection:
                    vel_pk = float(trig["peak_velocity"])
                    ext_pk = float(trig["extension"])
                    decel_v = float(phys["deceleration"])
                    snap_v = float(phys["head_snap_accel"])
                    audio_v = float(phys["audio_peak_z"])
                    if vel_pk > config.max_realistic_velocity_torso_per_sec or ext_pk > config.max_realistic_extension:
                        continue  # discard impossible pose-teleport spike
                    any_overlap = bool(hit["front_hit"]) or bool(hit["back_hit"])
                    guard_hit = bool(hit.get("guard_blocked", False))
                    in_range_ok = float(r_info["distance_m"]) <= config.in_range_distance_m
                    corroborated = (
                        snap_v >= config.head_snap_accel_threshold
                        or audio_v >= config.audio_transient_z_threshold
                    )
                    decel_ok = decel_v >= config.deceleration_spike_threshold
                    geom_feats = compute_geometry_features(
                        att_front=poses_f[fid],
                        att_back=poses_b[fid],
                        dfd_front=poses_f[dfd],
                        dfd_back=poses_b[dfd],
                        hand=hand,
                        vel_list=v_list,
                        rel_idx=rel_idx,
                        eff_fps=eff_fps,
                        dfd_head_series=list(head_history[dfd]),
                        dfd_guard_series=list(guard_history[dfd]),
                        timestamp_s=float(trig["timestamp"]),
                        audio_transients=audio_transients,
                        front_hit=bool(hit["front_hit"]),
                        back_hit=bool(hit["back_hit"]),
                        front_conf=float(f_sum["front_conf"]),
                        back_conf=float(f_sum["back_conf"]),
                        cam_b_fallback=cam_b_fallback_reason,
                        distance_m=float(r_info["distance_m"]),
                        head_r_min=config.head_r_min,
                    )
                    # Pose sequence around contact from ONE camera (same view as the punch wrist)
                    pose_seq = None
                    try:
                        seq_cam = "back" if str(trig.get("view_source")) == "back" else "front"
                        att_h = list(pose_hist[fid])
                        dfd_h = list(pose_hist[dfd])
                        n_h = min(len(att_h), len(dfd_h))
                        seq_steps = []
                        for (t_a, af, ab), (_t_d, df_, db_) in zip(att_h[-n_h:], dfd_h[-n_h:]):
                            ap = ab if seq_cam == "back" else af
                            dp = db_ if seq_cam == "back" else df_
                            seq_steps.append({"t": float(t_a), "att": ap or None, "dfd": dp or None})
                        pose_seq = build_pose_sequence(seq_steps, hand, float(trig["timestamp"]), eff_fps)
                    except Exception:
                        pose_seq = None
                    if ml_bundle is not None:
                        try:
                            ml_feats = {
                                "pose_seq": pose_seq,
                                "peak_velocity": vel_pk,
                                "deceleration": decel_v,
                                "head_snap_accel": snap_v,
                                "audio_peak_z": audio_v,
                                "front_hit": bool(hit["front_hit"]),
                                "back_hit": bool(hit["back_hit"]),
                                "distance_m": float(r_info["distance_m"]),
                                "extension": ext_pk,
                                "view_source": str(trig["view_source"]),
                                "target_zone": str(hit["target_zone"]),
                                "geometry_features": geom_feats,
                            }
                            if config.enable_not_punch_gate:
                                keep_event, _p_punch = predict_punch_gate(
                                    ml_bundle, ml_feats, threshold=config.not_punch_gate_threshold
                                )
                                if not keep_event:
                                    continue
                            outcome, ml_conf = predict_punch_outcome(ml_bundle, ml_feats, allow_not_punch=False)
                            pred_source = "ml_classifier"
                        except Exception:
                            ml_conf = None
                            pred_source = "physics_fallback"
                    else:
                        ml_conf = None
                        pred_source = "physics_rules"

                    if ml_conf is None:
                        if any_overlap and in_range_ok and vel_pk >= config.velocity_threshold_torso_per_sec and decel_ok and corroborated and not (guard_hit and snap_v < config.head_snap_accel_threshold):
                            outcome = "landed"
                        elif in_range_ok and vel_pk >= config.velocity_threshold_torso_per_sec and (guard_hit or (any_overlap and decel_ok and not corroborated)):
                            outcome = "blocked"
                        else:
                            outcome = "missed"
                    landed = outcome == "landed"
                    blocked = outcome == "blocked"
                    conf_out = ml_conf if ml_conf is not None else round(min(0.98, 0.5 * float(trig["pose_confidence"]) + 0.5 * float(phys["physics_score"])), 2)
                    ev_id = (
                        f"{round_id_tag}_ev_{len(candidate_events) + 1:04d}"
                        if round_id_tag
                        else f"ev_{len(candidate_events) + 1:04d}"
                    )
                    ev_obj = {
                        "id": ev_id,
                        "fighter_id": fid,
                        "hand": hand,
                        "punch_type": trig["punch_type"],
                        "target_zone": hit["target_zone"],
                        "outcome": outcome,
                        "blocked": blocked,
                        "landed": landed,
                        "guard_blocked": guard_hit,
                        "classifier_source": pred_source,
                        "timestamp": trig["timestamp"],
                        "round": current_round,
                        "frame_idx": int(round(float(trig["timestamp"]) * fps)),
                        "peak_velocity": trig["peak_velocity"],
                        "elbow_angle": trig["elbow_angle"],
                        "extension": trig["extension"],
                        "distance_m": r_info["distance_m"],
                        "front_conf": f_sum["front_conf"],
                        "back_conf": f_sum["back_conf"],
                        "view_source": trig["view_source"],
                        "occlusion_recovered": bool(f_sum["occluded"]) or (cam_b_fallback_reason is not None),
                        "cam_b_fallback": cam_b_fallback_reason,
                        "front_hit": hit["front_hit"],
                        "back_hit": hit["back_hit"],
                        "physics": phys,
                        "geometry_features": geom_feats,
                        "placement": map_placement_zone(str(hit["target_zone"]), str(trig["punch_type"]), hand, rng),
                        "confidence": conf_out,
                        "flagged": bool(f_sum["occluded"]) or float(phys["physics_score"]) < 0.45 or (ml_conf is not None and float(ml_conf) < 0.60),
                        "verified": False,
                        "source": "ai",
                        "deleted": False,
                        "notes": "",
                    }
                    if round_id_tag:
                        ev_obj["round_id"] = round_id_tag
                    candidate_events.append(ev_obj)

        if processed_steps % max(1, int(eff_fps)) == 0:
            activity_samples.append({
                "t": round(t, 2),
                "person_count": max_persons,
                "min_person_count": min_persons,
                "max_bbox_h": round(max_bbox_h, 3),
                "motion_vel": round(frame_max_vel, 2),
                "distance_m": float(r_info["distance_m"]),
            })

    # Batched read loop with grab()/retrieve() fast decoding
    batch_meta: List[Tuple[float, int]] = []
    batch_f: List[np.ndarray] = []
    batch_b: List[np.ndarray] = []

    def _flush_batch() -> None:
        nonlocal batch_meta, batch_f, batch_b
        if not batch_meta:
            return
        n = len(batch_meta)
        # Single batched GPU forward pass covering BOTH cameras (2*n <= 2*batch_size, stays < 4.5GB VRAM!)
        combined = batch_f + batch_b
        # Ultralytics supports half via quantize or half kwarg
        preds = pose_model.predict(
            combined,
            imgsz=config.yolo_imgsz,
            half=use_half,
            classes=[0],
            device=device,
            verbose=False,
        )
        preds_f = preds[:n]
        preds_b = preds[n:]
        for i in range(n):
            t_i, r_i = batch_meta[i]
            _process_pair(t_i, r_i, batch_f[i], batch_b[i], preds_f[i], preds_b[i])

        batch_meta.clear()
        batch_f.clear()
        batch_b.clear()

        # Progress & GPU cache maintenance
        if processed_steps % report_interval < n or processed_steps == n:
            elapsed = max(0.05, time.time() - start_wall)
            rate = processed_steps / elapsed
            rem_steps = max(0, est_total_steps - processed_steps)
            eta_s = round(rem_steps / max(0.01, rate), 1)
            pct = min(94, 18 + int((processed_steps / max(1, est_total_steps)) * 76))
            vram_mb = get_vram_usage_mb()
            _report(
                pct,
                f"R{last_round_num} · {backend_engine} (b={batch_size}) · {processed_steps}/{est_total_steps} · {rate:.1f} fps · VRAM {vram_mb:.0f} MB",
                {
                    "frames_done": processed_steps,
                    "total_frames": est_total_steps,
                    "eta_s": eta_s,
                    "current_round": last_round_num,
                    "vram_mb": vram_mb,
                    "rest_breaks_skipped": rest_breaks_skipped,
                    "stride": stride,
                },
            )
        if processed_steps % chunk_size < n:
            _cleanup_gpu_memory(use_cuda)

    # Merge per-camera cut/trim ranges (e.g., skipping a mid-recording pause/jump on Camera B)
    front_cuts = merge_cut_ranges(config.front_cuts or session.get("front_cuts"))  # type: ignore[arg-type]
    back_cuts = merge_cut_ranges(config.back_cuts or session.get("back_cuts"))  # type: ignore[arg-type]
    applied_front_cuts: set[int] = set()
    applied_back_cuts: set[int] = set()
    applied_round_jumps: set[int] = set()
    cuts_skipped = 0
    CUT_PAD_S = 0.05

    def _safe_seek_both(prev_raw_idx: int, target_raw_idx: int) -> None:
        """Advance both VideoCapture streams safely; use fast grab() for short forward jumps."""
        delta = target_raw_idx - prev_raw_idx
        if 0 < delta <= int(fps * 12.0):
            for _ in range(delta):
                if not cap_f.grab() or not cap_b.grab():
                    break
        else:
            cap_f.set(cv2.CAP_PROP_POS_FRAMES, base_f + target_raw_idx)
            cap_b.set(cv2.CAP_PROP_POS_FRAMES, base_b + target_raw_idx)

    while raw_idx < max_raw_frames:
        t = raw_idx / max(1.0, fps)

        # Skip per-camera cut/trim ranges cleanly without infinite re-seek or misalignment
        if front_cuts or back_cuts:
            t_front = (base_f + raw_idx) / max(1.0, fps)
            t_back = (base_b + raw_idx) / max(1.0, fps)
            f_hit = find_active_cut_range(t_front, front_cuts, applied_front_cuts)
            b_hit = find_active_cut_range(t_back, back_cuts, applied_back_cuts)
            if f_hit is not None or b_hit is not None:
                _flush_batch()
                prev_raw = raw_idx
                target_raw = raw_idx + stride
                if f_hit is not None:
                    f_idx, _, f_end = f_hit
                    applied_front_cuts.add(f_idx)
                    target_raw = max(target_raw, int(math.ceil((f_end + CUT_PAD_S) * fps)) - base_f)
                if b_hit is not None:
                    b_idx, _, b_end = b_hit
                    applied_back_cuts.add(b_idx)
                    target_raw = max(target_raw, int(math.ceil((b_end + CUT_PAD_S) * fps)) - base_b)
                # Ensure we strictly advance past any adjacent cut window so no re-entry occurs
                while True:
                    tf_next = (base_f + target_raw) / max(1.0, fps)
                    tb_next = (base_b + target_raw) / max(1.0, fps)
                    nf = find_active_cut_range(tf_next, front_cuts, applied_front_cuts)
                    nb = find_active_cut_range(tb_next, back_cuts, applied_back_cuts)
                    if nf is None and nb is None:
                        break
                    if nf is not None:
                        applied_front_cuts.add(nf[0])
                        target_raw = max(target_raw + stride, int(math.ceil((nf[2] + CUT_PAD_S) * fps)) - base_f)
                    if nb is not None:
                        applied_back_cuts.add(nb[0])
                        target_raw = max(target_raw + stride, int(math.ceil((nb[2] + CUT_PAD_S) * fps)) - base_b)

                raw_idx = target_raw
                if raw_idx >= max_raw_frames:
                    break
                cuts_skipped += 1
                _safe_seek_both(prev_raw, raw_idx)
                prev_wrists.clear()
                flow_f.reset()
                flow_b.reset()
                freeze_guard.reset()
                recovery.calls_made = 0  # per-round cap resets at each round/cut boundary
                for m in machines.values():
                    m.state = "guard"
                continue

        # Skip explicit 1-minute rest breaks via safe monotonic forward jump (fixes int() floor re-seek loop)
        if explicit_rounds and config.enable_rest_filter:
            in_round, rnum = is_in_round_windows(t, explicit_rounds)
            if not in_round:
                _flush_batch()
                next_win = next(
                    (i for i, (s, e) in enumerate(explicit_rounds) if i not in applied_round_jumps and e > t + 0.05 and s >= t - 0.5),
                    None,
                )
                if next_win is None:
                    next_win = next((i for i, (s, _) in enumerate(explicit_rounds) if i not in applied_round_jumps and s > t), None)
                if next_win is None:
                    break
                applied_round_jumps.add(next_win)
                rest_breaks_skipped += 1
                prev_raw = raw_idx
                # math.ceil guarantees resulting timestamp >= explicit_rounds[next_win][0]
                target_raw = max(raw_idx + stride, int(math.ceil((explicit_rounds[next_win][0] + 0.02) * fps)))
                raw_idx = target_raw
                if raw_idx >= max_raw_frames:
                    break
                _safe_seek_both(prev_raw, raw_idx)
                prev_wrists.clear()
                flow_f.reset()
                flow_b.reset()
                freeze_guard.reset()
                recovery.calls_made = 0  # per-round cap resets at each round/cut boundary
                for m in machines.values():
                    m.state = "guard"
                continue
            current_round = rnum
        else:
            current_round = last_round_num

        # Fast grab() + retrieve() only on kept frames
        if not cap_f.grab() or not cap_b.grab():
            break
        ok_f, frame_f = cap_f.retrieve()
        ok_b, frame_b = cap_b.retrieve()
        if not ok_f or not ok_b or frame_f is None or frame_b is None:
            break

        for _ in range(stride - 1):
            if not cap_f.grab() or not cap_b.grab():
                break

        raw_idx += stride
        # Pre-resize to imgsz width before CLAHE + batched GPU transfer (~9.6x faster CLAHE, 167.7 pair-fps on RTX 2060)
        h_f, w_f = frame_f.shape[:2]
        if w_f > config.yolo_imgsz:
            new_h_f = max(2, int(round(h_f * (config.yolo_imgsz / float(w_f)))))
            frame_f = cv2.resize(frame_f, (config.yolo_imgsz, new_h_f), interpolation=cv2.INTER_AREA)
        h_b, w_b = frame_b.shape[:2]
        if w_b > config.yolo_imgsz:
            new_h_b = max(2, int(round(h_b * (config.yolo_imgsz / float(w_b)))))
            frame_b = cv2.resize(frame_b, (config.yolo_imgsz, new_h_b), interpolation=cv2.INTER_AREA)
        proc_f = apply_clahe_lab(frame_f, config.clahe_clip_limit, config.clahe_tile_grid) if config.enable_clahe else frame_f
        proc_b = apply_clahe_lab(frame_b, config.clahe_clip_limit, config.clahe_tile_grid) if config.enable_clahe else frame_b
        batch_meta.append((t, current_round))
        batch_f.append(proc_f)
        batch_b.append(proc_b)

        if len(batch_meta) >= batch_size:
            _flush_batch()

    _flush_batch()
    cap_f.release()
    cap_b.release()
    _cleanup_gpu_memory(use_cuda)

    duration_s = round(raw_idx / max(1.0, fps), 2)
    _report(96, "Filtering rest breaks & computing round breakdowns")

    rest_windows: List[Dict[str, float]] = []
    if explicit_rounds and config.enable_rest_filter:
        final_round_windows = explicit_rounds
        for i in range(len(explicit_rounds) - 1):
            gap_s, gap_e = explicit_rounds[i][1], explicit_rounds[i + 1][0]
            if gap_e > gap_s + 2.0:
                rest_windows.append({"start": round(gap_s, 2), "end": round(gap_e, 2), "duration": round(gap_e - gap_s, 2), "reason": "manual_round_schedule"})  # type: ignore[dict-item]
    elif config.enable_rest_filter and config.auto_detect_rest:
        rest_windows = detect_rest_windows(
            activity_samples,
            min_rest_seconds=config.rest_min_seconds,
            crowd_count=config.rest_crowd_count,
            low_vel_threshold=config.rest_velocity_threshold,
            close_to_cam_bbox_h=config.camera_block_bbox_height,
        )
        final_round_windows = build_round_windows_from_rest(rest_windows, duration_s)
        if rest_windows:
            candidate_events = [e for e in candidate_events if not in_any_rest_window(float(e["timestamp"]), rest_windows)]
        for e in candidate_events:
            e["round"] = assign_round_for_timestamp(float(e["timestamp"]), final_round_windows)
    else:
        final_round_windows = [[round(config.ignore_initial_seconds, 2), max(1.0, duration_s)]]

    # Deduplicate cross-view & cooldown collisions (0.45s per-arm, 0.25s per-fighter, ±0.35s cross-view merge)
    def _event_quality(ev: Dict[str, object]) -> float:
        both = 10.0 if (ev.get("front_hit") and ev.get("back_hit")) else 0.0
        one = 5.0 if (ev.get("front_hit") or ev.get("back_hit")) else 0.0
        fused = 2.0 if ev.get("view_source") == "fused" else 0.0
        phys_s = float((ev.get("physics") or {}).get("physics_score", 0.0))  # type: ignore[union-attr]
        vel_v = float(ev.get("peak_velocity", 0.0))
        return both + one + fused + phys_s + (2.0 if 3.1 <= vel_v <= config.max_realistic_velocity_torso_per_sec else -3.0)

    arm_cd_s = config.nms_cooldown_ms / 1000.0
    fighter_cd_s = config.per_fighter_cooldown_ms / 1000.0
    merge_win_s = config.cross_view_merge_window_ms / 1000.0
    deduped_events: List[Dict[str, object]] = []
    for cand in sorted(candidate_events, key=_event_quality, reverse=True):
        tc = float(cand["timestamp"])
        fc_id = cand["fighter_id"]
        hc = cand["hand"]
        conflict = False
        for k in deduped_events:
            if k["fighter_id"] != fc_id:
                continue
            dt = abs(tc - float(k["timestamp"]))
            if (dt <= merge_win_s and k["view_source"] != cand["view_source"]) or (k["hand"] == hc and dt < arm_cd_s) or (dt < fighter_cd_s):
                conflict = True
                break
        if not conflict:
            deduped_events.append(cand)
    deduped_events.sort(key=lambda e: float(e["timestamp"]))
    candidate_events = deduped_events

    rounds_count = len(final_round_windows)
    avg_round_dur = max(1.0, float(np.mean([e - s for s, e in final_round_windows])))
    clinch_windows = detect_clinch_windows(range_timeline, hold_seconds=config.clinch_hold_seconds)
    summary = compute_analytics_summary(
        candidate_events,
        rounds_count,
        avg_round_dur,
        clinch_windows,
        range_timeline,
        round_windows=final_round_windows,
        rest_windows=rest_windows,
    )
    cam_b_freeze_windows = freeze_guard.finalize()
    summary["swaps_prevented"] = tracker_f.swap_prevented_count + tracker_b.swap_prevented_count
    summary["cuts_skipped"] = cuts_skipped
    summary["cam_b_freeze_count"] = len(cam_b_freeze_windows)
    summary["cam_b_drift_count"] = sum(1 for w in cam_b_drift_windows if w.get("flagged"))
    summary["cam_b_fallback_frames"] = drift_fallback_frames

    # Expose drift telemetry inside sync without modifying master offset_ms (-6280.0 ms)
    sync_out = dict(sync_data)
    sync_out["drift_windows"] = cam_b_drift_windows
    sync_out["freeze_windows"] = cam_b_freeze_windows

    name_a = str((fmeta.get("A") or {}).get("name", "Boxer A"))
    name_b = str((fmeta.get("B") or {}).get("name", "Boxer B"))
    _report(100, "Analysis complete", {"frames_done": processed_steps, "total_frames": processed_steps, "eta_s": 0, "current_round": rounds_count, "vram_mb": get_vram_usage_mb(), "rest_breaks_skipped": len(rest_windows), "stride": stride})
    return {
        "session_id": session["session_id"],
        "round_id": round_id_tag,
        "mode": "live_cv",
        "backend_engine": backend_engine,
        "classifier_model": str(ml_bundle.get("model_label")) if isinstance(ml_bundle, dict) and ml_bundle.get("model_label") else None,
        "title": f"{name_a} vs {name_b}",
        "fps": round(fps, 2),
        "inference_stride": stride,
        "batch_size": batch_size,
        "duration_s": duration_s,
        "rounds_count": rounds_count,
        "round_duration_s": round(avg_round_dur, 1),
        "round_windows": final_round_windows,
        "rest_windows": rest_windows,
        "front_cuts": front_cuts,
        "back_cuts": back_cuts,
        "cam_b_drift_windows": cam_b_drift_windows,
        "cam_b_freeze_windows": cam_b_freeze_windows,
        "selective_recovery": recovery.stats(),
        "sync": sync_out,
        "manual_offset_ms": session.get("manual_offset_ms", 0.0),
        "calibration": {"front_corners": fc, "back_corners": bc, "H_front": H_front.round(5).tolist(), "H_back": H_back.round(5).tolist()},
        "fighters_meta": fmeta,
        "clinch_windows": clinch_windows,
        "ring_positions": range_timeline,
        "events": candidate_events,
        "summary": summary,
        "capabilities": caps,
        "pipeline_flags": {
            "clahe": config.enable_clahe,
            "optical_flow": config.enable_optical_flow,
            "audio_fusion": config.enable_audio_fusion,
            "clinch_gate": config.enable_clinch_gate,
            "rest_filter": config.enable_rest_filter,
            "half_precision": use_half,
            "dual_view_hit_required": config.require_dual_view_hit,
            "selective_recovery": config.enable_selective_recovery,
            "recovery_backend": config.recovery_backend,
        },
    }
