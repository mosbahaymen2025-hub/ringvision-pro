"""Measure real video features for a manually logged punch.

Manual punches used to be stored with hard-coded placeholder constants
(speed 4.9, decel 26, ...). This module runs the same pose + geometry code as the
pipeline on a short window around the logged timestamp and returns a feature dict
that `append_feedback_label(..., measured_features=...)` stores with
`feature_provenance = "measured"`.

If anything is missing (no video, model, or pose), it returns None so callers can
fall back to an explicitly unmeasured row (never trained on).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .pipeline.config import BASE_DIR, PipelineConfig, detect_capabilities
from .pipeline.geometry_features import _single_view_distances, compute_geometry_features
from .pipeline.glove_physics import evaluate_impact_physics
from .pipeline.pipeline_runner import _extract_detections_from_result, _load_pose_model
from .pipeline.pose_fusion import COCO_INDEX_MAP, fuse_dual_view_poses, joint_angle_deg, torso_scale
from .pipeline.punch_engine import check_dual_view_hit
from .pipeline.reid_tracker import AntiSwapReIDTracker, FighterSignature
from .pipeline.sequence_model import SEQ_VERSION, build_pose_sequence


def _resolve_round_paths(
    session: Dict[str, object], round_id: Optional[str]
) -> Tuple[Optional[Path], Optional[Path], float, float]:
    """Return (front_path, back_path, sync_offset_ms, fps) for the round that holds the log."""
    round_pairs = session.get("round_pairs") or []
    rp = None
    for cand in round_pairs:  # type: ignore[union-attr]
        if round_id and str(cand.get("round_id")) == round_id:
            rp = cand
            break
    if rp is None and round_pairs:
        rp = round_pairs[0]  # type: ignore[index]
    if rp is not None:
        fp = Path(str(rp.get("front_video_path"))) if rp.get("front_video_path") else None
        bp = Path(str(rp.get("back_video_path"))) if rp.get("back_video_path") else None
        sync = rp.get("sync") or {}
        offset_ms = float(sync.get("offset_ms", 0.0) or 0.0) + float(rp.get("manual_offset_ms", 0.0) or 0.0)
        fps = float((rp.get("front_meta") or {}).get("fps") or (rp.get("back_meta") or {}).get("fps") or 30.0)
    else:
        fp = Path(str(session.get("front_video_path"))) if session.get("front_video_path") else None
        bp = Path(str(session.get("back_video_path"))) if session.get("back_video_path") else None
        sync = session.get("sync") or {}
        offset_ms = float(sync.get("offset_ms", 0.0) or 0.0) + float(session.get("manual_offset_ms", 0.0) or 0.0)
        fps = float((session.get("front_meta") or {}).get("fps") or 30.0)
    fp = fp if (fp and fp.exists()) else None
    bp = bp if (bp and bp.exists()) else None
    return fp, bp, offset_ms, fps


def _make_tracker(session: Dict[str, object], config: PipelineConfig) -> AntiSwapReIDTracker:
    fmeta = session.get("fighters_meta") or {}

    def _sig(fid: str, default_hx: str) -> FighterSignature:
        m = fmeta.get(fid, {}) if isinstance(fmeta, dict) else {}  # type: ignore[union-attr]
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

    return AntiSwapReIDTracker(
        _sig("A", "#e11d48"),
        _sig("B", "#2563eb"),
        config.shirt_hist_weight,
        config.glove_hist_weight,
        config.reid_swap_guard_margin,
    )


def _grab_frames(path: Path, base_frame: int, raw_start: int, raw_end: int) -> Dict[int, np.ndarray]:
    import cv2  # local import: module must import safely without OpenCV

    cap = cv2.VideoCapture(str(path))
    frames: Dict[int, np.ndarray] = {}
    if not cap.isOpened():
        return frames
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, base_frame + raw_start))
    for raw in range(raw_start, raw_end + 1):
        ok, frame = cap.read()
        if not ok:
            break
        frames[raw] = frame
    cap.release()
    return frames


def extract_event_features_from_session(
    session: Dict[str, object],
    round_id: Optional[str],
    fighter_id: str,
    hand: str,
    timestamp_s: float,
    target_zone: str = "head",
    distance_m: float = 1.6,
    window_s: float = 0.40,
    stride: int = 1,
    pose_model: Optional[object] = None,
    crop_refine: bool = True,
) -> Optional[Dict[str, object]]:
    """Measure pose/geometry features for one manual punch at `timestamp_s` (local round time).

    Pass a loaded ultralytics YOLO pose model as `pose_model` to avoid reloading it per call.
    """
    if hand not in ("left", "right") or fighter_id not in ("A", "B"):
        return None
    fp, bp, offset_ms, fps = _resolve_round_paths(session, round_id)
    if fp is None and bp is None:
        return None

    config = PipelineConfig()
    caps = detect_capabilities()
    if not caps.get("has_cv2") or not caps.get("has_ultralytics"):
        return None
    device = str(caps["device"])
    use_cuda = device == "cuda"
    use_half = bool(config.half_precision and use_cuda)
    pose_path = Path(config.yolo_pose_model)
    if not pose_path.is_absolute():
        candidate = BASE_DIR / pose_path
        pose_path = candidate if candidate.exists() else pose_path.resolve()
    config.yolo_pose_model = str(pose_path)
    if pose_model is None:
        if not pose_path.exists():
            return None
        try:
            pose_model, _ = _load_pose_model(config, use_cuda)
        except Exception:
            return None

    t0 = max(0.0, float(timestamp_s) - window_s)
    t1 = float(timestamp_s) + window_s
    raw_start = int(round(t0 * fps))
    raw_end = int(round(t1 * fps))
    offset_frames = int(round((offset_ms / 1000.0) * fps))
    base_f = max(0, -offset_frames)
    base_b = max(0, offset_frames)

    frames_f = _grab_frames(fp, base_f, raw_start, raw_end) if fp is not None else {}
    frames_b = _grab_frames(bp, base_b, raw_start, raw_end) if bp is not None else {}
    raws = sorted((set(frames_f) & set(frames_b)) if frames_b else set(frames_f))
    if not raws:
        return None
    raws = raws[::max(1, int(stride))]

    # Batched pose inference over both views in the window
    batch_imgs: List[np.ndarray] = []
    batch_meta: List[Tuple[int, str]] = []
    for raw in raws:
        if raw in frames_f:
            batch_imgs.append(frames_f[raw])
            batch_meta.append((raw, "f"))
        if raw in frames_b:
            batch_imgs.append(frames_b[raw])
            batch_meta.append((raw, "b"))
    preds: List[object] = []
    try:
        for i in range(0, len(batch_imgs), 4):
            out = pose_model.predict(
                batch_imgs[i:i + 4], imgsz=config.yolo_imgsz, half=use_half, classes=[0], device=device, verbose=False
            )
            preds.extend(list(out))
    except Exception:
        return None

    pred_map: Dict[Tuple[int, str], object] = {meta: pred for meta, pred in zip(batch_meta, preds)}

    # Second pass: crop the fighters and run pose again on the zoomed crop. Small fighters
    # (100-150 px tall) give noisy wrist/head keypoints; a crop gives 2-4x more pixels.
    crop_preds: Dict[Tuple[int, str], List[Dict[str, object]]] = {}
    if crop_refine:
        crop_imgs: List[np.ndarray] = []
        crop_meta: List[Tuple[int, str, int, int, int, int, int]] = []
        for raw in raws:
            for cam, frames in (("f", frames_f), ("b", frames_b)):
                pr = pred_map.get((raw, cam))
                if pr is None or raw not in frames:
                    continue
                frame = frames[raw]
                h, w = frame.shape[:2]
                boxes = getattr(pr, "boxes", None)
                if boxes is None or len(boxes) == 0:
                    continue
                good = []
                for b in boxes.xyxy.cpu().numpy():
                    bw, bh = float(b[2] - b[0]), float(b[3] - b[1])
                    if bh >= 0.6 * h or bw >= 0.9 * w:
                        continue
                    good.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
                if not good:
                    continue
                good.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
                good = good[:2]
                ux1 = min(b[0] for b in good); uy1 = min(b[1] for b in good)
                ux2 = max(b[2] for b in good); uy2 = max(b[3] for b in good)
                pad = 0.30 * max(ux2 - ux1, uy2 - uy1)
                x0 = int(max(0, ux1 - pad)); y0 = int(max(0, uy1 - pad))
                x1 = int(min(w, ux2 + pad)); y1 = int(min(h, uy2 + pad))
                if (x1 - x0) <= 8 or (y1 - y0) <= 8 or (x1 - x0) * (y1 - y0) > 0.5 * w * h:
                    continue
                crop = frame[y0:y1, x0:x1]
                crop_imgs.append(crop)
                crop_meta.append((raw, cam, x0, y0, w, h, len(crop_imgs) - 1))
        if crop_imgs:
            try:
                cp: List[object] = []
                for i in range(0, len(crop_imgs), 4):
                    out = pose_model.predict(
                        crop_imgs[i:i + 4], imgsz=config.yolo_imgsz, half=use_half, classes=[0], device=device, verbose=False
                    )
                    cp.extend(list(out))
                for raw, cam, x0, y0, w, h, idx in crop_meta:
                    res = cp[idx]
                    boxes = getattr(res, "boxes", None)
                    kpts = getattr(res, "keypoints", None)
                    if boxes is None or kpts is None or len(boxes) == 0:
                        continue
                    bxy = boxes.xyxy.cpu().numpy()
                    kxy = kpts.xy.cpu().numpy()
                    kcf = kpts.conf.cpu().numpy() if kpts.conf is not None else np.ones(kxy.shape[:2])
                    refined: List[Dict[str, object]] = []
                    for j in range(len(bxy)):
                        pose: Dict[str, List[float]] = {}
                        for name, kp_i in COCO_INDEX_MAP.items():
                            if kp_i >= len(kxy[j]):
                                continue
                            gx = (float(kxy[j][kp_i][0]) + x0) / float(w)
                            gy = (float(kxy[j][kp_i][1]) + y0) / float(h)
                            pose[name] = [round(gx, 4), round(gy, 4), round(float(kcf[j][kp_i]), 3)]
                        refined.append({
                            "pose": pose,
                            "bbox": [
                                (float(bxy[j][0]) + x0) / float(w), (float(bxy[j][1]) + y0) / float(h),
                                (float(bxy[j][2]) + x0) / float(w), (float(bxy[j][3]) + y0) / float(h),
                            ],
                        })
                    crop_preds[(raw, cam)] = refined
            except Exception:
                crop_preds = {}

    tracker_f = _make_tracker(session, config)
    tracker_b = _make_tracker(session, config)
    dfd = "B" if fighter_id == "A" else "A"

    def _apply_refine(asgn: Dict[str, Optional[Dict[str, object]]], refined: Optional[List[Dict[str, object]]]) -> None:
        if not refined:
            return
        used: set[int] = set()
        for fid in ("A", "B"):
            det = asgn.get(fid)
            if not det:
                continue
            bx = det["bbox"]
            cx, cy = (bx[0] + bx[2]) * 0.5, (bx[1] + bx[3]) * 0.5
            cands = [k for k in range(len(refined)) if k not in used]
            if not cands:
                break
            best_k = min(
                cands,
                key=lambda k: ((refined[k]["bbox"][0] + refined[k]["bbox"][2]) * 0.5 - cx) ** 2  # type: ignore[index]
                + ((refined[k]["bbox"][1] + refined[k]["bbox"][3]) * 0.5 - cy) ** 2,  # type: ignore[index]
            )
            used.add(best_k)
            det["pose"] = refined[best_k]["pose"]

    steps: List[Dict[str, object]] = []
    for raw in raws:
        pf = pred_map.get((raw, "f"))
        pb = pred_map.get((raw, "b"))
        asgn_f = _extract_detections_from_result(pf, frames_f[raw], tracker_f, config.camera_block_bbox_height)[0] if pf is not None else {"A": None, "B": None}
        asgn_b = _extract_detections_from_result(pb, frames_b[raw], tracker_b, config.camera_block_bbox_height)[0] if pb is not None else {"A": None, "B": None}
        _apply_refine(asgn_f, crop_preds.get((raw, "f")))
        _apply_refine(asgn_b, crop_preds.get((raw, "b")))
        poses_f = {k: (v["pose"] if v else None) for k, v in asgn_f.items()}
        poses_b = {k: (v["pose"] if v else None) for k, v in asgn_b.items()}
        fused: Dict[str, Optional[Dict[str, List[float]]]] = {}
        src_maps: Dict[str, Dict[str, str]] = {}
        confs: Dict[str, Dict[str, float]] = {}
        for fid in ("A", "B"):
            f_pose, smap, summ = fuse_dual_view_poses(
                poses_f.get(fid), poses_b.get(fid), config.keypoint_conf_threshold, config.occlusion_fallback_delta
            )
            fused[fid] = f_pose if f_pose else None
            src_maps[fid] = smap
            confs[fid] = summ
        att_pose = fused.get(fighter_id)
        dfd_pose = fused.get(dfd)
        wrist = att_pose.get(f"{hand}_wrist") if att_pose else None
        steps.append({
            "t": raw / fps,
            "att_f": poses_f.get(fighter_id),
            "att_b": poses_b.get(fighter_id),
            "dfd_f": poses_f.get(dfd),
            "dfd_b": poses_b.get(dfd),
            "att": att_pose,
            "dfd": dfd_pose,
            "src": src_maps[fighter_id],
            "front_conf": float(confs[fighter_id].get("front_conf", 0.0)),
            "back_conf": float(confs[fighter_id].get("back_conf", 0.0)),
        })

    # Kinematics must come from ONE camera for the whole window. Mixing keypoints from two
    # different camera images (opposite views) creates fake wrist jumps and fake head motion.
    mean_f = float(np.mean([st["front_conf"] for st in steps])) if steps else 0.0
    mean_b = float(np.mean([st["back_conf"] for st in steps])) if steps else 0.0
    primary = "front" if mean_f >= mean_b else "back"
    pk_att, other_att = ("att_f", "att_b") if primary == "front" else ("att_b", "att_f")
    pk_dfd, other_dfd = ("dfd_f", "dfd_b") if primary == "front" else ("dfd_b", "dfd_f")
    for st in steps:
        st["att_pk"] = st.get(pk_att) or st.get(other_att)
        st["dfd_pk"] = st.get(pk_dfd) or st.get(other_dfd)

    eff_fps = fps / float(max(1, int(stride)))
    vel_list: List[float] = []
    head_series: List[Optional[Tuple[float, float]]] = []
    guard_series: List[Optional[Tuple[float, float]]] = []
    prev_wrist: Optional[Tuple[float, float]] = None
    for st in steps:
        att_pose = st["att_pk"]
        wrist_kp = att_pose.get(f"{hand}_wrist") if att_pose else None
        wrist = (wrist_kp[0], wrist_kp[1]) if wrist_kp else None
        tlen = torso_scale(att_pose) if att_pose else 0.16
        st["wrist"] = wrist
        st["tlen"] = tlen
        if wrist and prev_wrist:
            vel = float(np.hypot(wrist[0] - prev_wrist[0], wrist[1] - prev_wrist[1])) * eff_fps / max(0.05, tlen)
        else:
            vel = 0.0
        vel_list.append(vel)
        prev_wrist = wrist
        dfd_pose = st["dfd_pk"]
        nose = dfd_pose.get("nose") if dfd_pose else None
        head_series.append((nose[0], nose[1]) if nose else None)
        if dfd_pose:
            pts = [dfd_pose.get(k) for k in ("left_wrist", "right_wrist", "left_elbow", "right_elbow")]
            pts = [(p[0], p[1]) for p in pts if p]
            guard_series.append((float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts]))) if pts else None)
        else:
            guard_series.append(None)

    # Contact frame: smallest glove-to-head/body distance within +-0.12 s of the logged time
    cand_idx = [i for i, st in enumerate(steps) if abs(float(st["t"]) - float(timestamp_s)) <= 0.12]
    if not cand_idx:
        cand_idx = list(range(len(steps)))
    best_i = cand_idx[0]
    best_score = 1e9
    for i in cand_idx:
        st = steps[i]
        if not (st["att_pk"] and st["dfd_pk"]):
            continue
        dist = _single_view_distances(st["att_pk"], st["dfd_pk"], hand, head_r_min=config.head_r_min)
        vals = [v for v in (dist.get("glove_to_head"), dist.get("glove_to_body")) if v is not None]
        if vals and min(vals) < best_score:
            best_score = min(vals)
            best_i = i
    st = steps[best_i]
    if not (st["att_pk"] and st["dfd_pk"]):
        return None
    # Pose sequence around contact (one camera, same view as the kinematics above)
    pose_seq = build_pose_sequence(
        [{"t": float(s["t"]), "att": s.get("att_pk"), "dfd": s.get("dfd_pk")} for s in steps],
        hand, float(st["t"]), eff_fps,
    )

    hit = check_dual_view_hit(
        st["att_f"], st["att_b"], st["dfd_f"], st["dfd_b"], hand, "in_range",
        require_both_views=config.require_dual_view_hit,
        hit_margin=config.hit_margin,
        hit_margin_torso_ratio=config.hit_margin_torso_ratio,
        head_r_min=config.head_r_min,
    )
    # Keep the full velocity series (before and after contact) so deceleration is measurable.
    v_list = vel_list
    rel_idx = best_i
    phys = evaluate_impact_physics(
        v_list, rel_idx, eff_fps, head_series, float(st["t"]),
        audio_transients=None,
        target_zone=str(hit["target_zone"]),
        decel_threshold=config.deceleration_spike_threshold,
        head_snap_threshold=config.head_snap_accel_threshold,
        audio_z_threshold=config.audio_transient_z_threshold,
    )
    vel_pk = max(v_list[max(0, rel_idx - 3): rel_idx + 1]) if v_list else 0.0
    att_pose = st["att_pk"]
    w_kp = att_pose.get(f"{hand}_wrist")
    s_kp = att_pose.get(f"{hand}_shoulder")
    e_kp = att_pose.get(f"{hand}_elbow")
    ext = 1.0
    elbow_deg = 160.0
    if w_kp and s_kp:
        ext = float(np.hypot(w_kp[0] - s_kp[0], w_kp[1] - s_kp[1])) / max(0.05, float(st["tlen"]))
    if w_kp and s_kp and e_kp:
        elbow_deg = joint_angle_deg(s_kp, e_kp, w_kp)

    geom = compute_geometry_features(
        att_front=st["att_f"],
        att_back=st["att_b"],
        dfd_front=st["dfd_f"],
        dfd_back=st["dfd_b"],
        hand=hand,
        vel_list=v_list,
        rel_idx=rel_idx,
        eff_fps=eff_fps,
        dfd_head_series=head_series,
        dfd_guard_series=guard_series,
        timestamp_s=float(st["t"]),
        audio_transients=None,
        front_hit=bool(hit["front_hit"]),
        back_hit=bool(hit["back_hit"]),
        front_conf=float(st["front_conf"]),
        back_conf=float(st["back_conf"]),
        cam_b_fallback=None if bp is not None else "missing",
        distance_m=float(distance_m),
        head_r_min=config.head_r_min,
    )
    if vel_pk > config.max_realistic_velocity_torso_per_sec or ext > config.max_realistic_extension:
        return None
    vsrc = str(st["src"].get(f"{hand}_wrist", "fused"))
    return {
        "peak_velocity": round(float(vel_pk), 2),
        "deceleration": float(phys["deceleration"]),
        "head_snap_accel": float(phys["head_snap_accel"]),
        "audio_peak_z": 0.0,
        "front_hit": bool(hit["front_hit"]),
        "back_hit": bool(hit["back_hit"]),
        "distance_m": float(distance_m),
        "extension": round(float(ext), 3),
        "elbow_angle": round(float(elbow_deg), 1),
        "view_source": vsrc,
        "target_zone": str(target_zone),
        "geometry_features": geom,
        "pose_seq": pose_seq,
        "sequence_version": SEQ_VERSION if pose_seq else None,
        "measurement": {
            "contact_time_s": round(float(st["t"]), 3),
            "time_error_s": round(float(st["t"]) - float(timestamp_s), 3),
            "samples": len(steps),
            "both_views": bp is not None,
            "primary_view": primary,
            "crop_refine": bool(crop_refine),
            "audio_measured": False,
        },
    }
