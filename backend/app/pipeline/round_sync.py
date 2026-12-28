"""Per-round video metadata (VFR check), independent sync, and multi-round match aggregation."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .audio_sync import _extract_wav_mono, sync_video_files
from .demo_generator import compute_analytics_summary
from .drift_guard import compute_windowed_audio_drift


def _parse_ratio(val: Optional[str]) -> float:
    if not val or val in ("0/0", "N/A"):
        return 0.0
    if "/" in val:
        a, b = val.split("/", 1)
        try:
            bf = float(b)
            return float(a) / bf if bf > 0 else 0.0
        except Exception:
            return 0.0
    try:
        return float(val)
    except Exception:
        return 0.0


def probe_vfr_status(video_path: Path) -> Dict[str, object]:
    """
    Use `ffprobe` (if available) to compare `r_frame_rate` vs `avg_frame_rate` and flag
    variable frame-rate (VFR) smartphone recordings that can drift during long rounds.
    """
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None or not video_path.exists():
        return {"probed": False, "is_vfr": False, "r_fps": None, "avg_fps": None, "delta_fps": 0.0}
    try:
        cmd = [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=r_frame_rate,avg_frame_rate",
            "-of",
            "json",
            str(video_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if res.returncode != 0 or not res.stdout.strip():
            return {"probed": False, "is_vfr": False, "r_fps": None, "avg_fps": None, "delta_fps": 0.0}
        data = json.loads(res.stdout)
        streams = data.get("streams") or []
        if not streams:
            return {"probed": False, "is_vfr": False, "r_fps": None, "avg_fps": None, "delta_fps": 0.0}
        r_fps = _parse_ratio(streams[0].get("r_frame_rate"))
        avg_fps = _parse_ratio(streams[0].get("avg_frame_rate"))
        delta = abs(r_fps - avg_fps) if (r_fps > 0 and avg_fps > 0) else 0.0
        return {
            "probed": True,
            "is_vfr": bool(delta >= 0.35),
            "r_fps": round(r_fps, 3) if r_fps else None,
            "avg_fps": round(avg_fps, 3) if avg_fps else None,
            "delta_fps": round(delta, 3),
        }
    except Exception:
        return {"probed": False, "is_vfr": False, "r_fps": None, "avg_fps": None, "delta_fps": 0.0}


def sync_round_pair(
    round_id: str,
    front_path: Path,
    back_path: Path,
    front_meta: Optional[Dict[str, object]] = None,
    back_meta: Optional[Dict[str, object]] = None,
    manual_offset_ms: float = 0.0,
) -> Dict[str, object]:
    """
    Compute an independent audio sync offset for one round pair (Cam A + Cam B),
    plus VFR/FPS-mismatch warnings and mid-round drift scan so bad trims or dropped
    frames are surfaced clearly before running inference.
    """
    sync_data = sync_video_files(front_path, back_path)
    total_offset_ms = float(sync_data.get("offset_ms", 0.0)) + float(manual_offset_ms)

    vfr_f = probe_vfr_status(front_path)
    vfr_b = probe_vfr_status(back_path)
    fps_f = float((front_meta or {}).get("fps") or vfr_f.get("avg_fps") or 0.0)
    fps_b = float((back_meta or {}).get("fps") or vfr_b.get("avg_fps") or 0.0)
    fps_delta = round(abs(fps_f - fps_b), 3) if (fps_f > 0 and fps_b > 0) else 0.0

    # Quick mid-round drift scan on up to 8 min audio per round
    drift_windows: List[Dict[str, object]] = []
    sig_a = _extract_wav_mono(front_path, sample_rate=8000, max_seconds=480)
    sig_b = _extract_wav_mono(back_path, sample_rate=8000, max_seconds=480)
    if sig_a is not None and sig_b is not None:
        drift_windows = compute_windowed_audio_drift(
            sig_a, sig_b, master_offset_ms=total_offset_ms, sample_rate=8000, max_drift_s=2.0
        )

    warnings: List[str] = []
    conf = float(sync_data.get("confidence", 0.0))
    if conf < 0.60:
        warnings.append(f"Low audio sync confidence ({round(conf * 100)}%) — verify manually")
    if vfr_f.get("is_vfr") or vfr_b.get("is_vfr"):
        warnings.append("Variable FPS (VFR) detected — watch for mid-round drift")
    if fps_delta >= 0.25:
        warnings.append(f"Cam A/B FPS mismatch ({fps_f:.2f} vs {fps_b:.2f} fps)")
    flagged_drifts = [w for w in drift_windows if w.get("flagged")]
    if flagged_drifts:
        warnings.append(f"{len(flagged_drifts)} mid-round drift window(s) detected (±2s guard active)")

    dur_f = float((front_meta or {}).get("duration_s") or 0.0)
    dur_b = float((back_meta or {}).get("duration_s") or 0.0)
    if dur_f > 0 and dur_b > 0 and abs(dur_f - dur_b) > 15.0:
        warnings.append(f"Trim length mismatch (A:{dur_f:.0f}s vs B:{dur_b:.0f}s)")

    sync_data["round_id"] = round_id
    sync_data["vfr_front"] = vfr_f
    sync_data["vfr_back"] = vfr_b
    sync_data["fps_delta"] = fps_delta
    sync_data["drift_windows"] = drift_windows
    sync_data["warnings"] = warnings
    sync_data["quality_ok"] = len(warnings) == 0
    return sync_data


def aggregate_round_results(
    session_id: str,
    title: str,
    round_outputs: List[Dict[str, object]],
    fighters_meta: Dict[str, object],
    shared_calibration: Dict[str, object],
) -> Dict[str, object]:
    """
    Merge independently analyzed R1/R2/R3 outputs onto one unified match timeline while
    guaranteeing unique non-colliding event IDs (`R1_ev_0001`, `R2_ev_0001`, ...) and
    preserving each round's independent sync, drift, and video metadata.
    """
    merged_events: List[Dict[str, object]] = []
    merged_positions: List[Dict[str, object]] = []
    merged_clinch: List[Dict[str, object]] = []
    merged_rest: List[Dict[str, object]] = []
    round_windows: List[List[float]] = []
    round_meta_list: List[Dict[str, object]] = []

    cursor_t = 0.0
    total_swaps = 0
    total_cuts = 0
    total_freezes = 0
    total_drifts = 0
    total_fallback_frames = 0
    primary_fps = float(round_outputs[0].get("fps", 30.0)) if round_outputs else 30.0

    for idx, ro in enumerate(round_outputs):
        rnum = idx + 1
        rid = str(ro.get("round_id") or f"R{rnum}")
        rdur = max(1.0, float(ro.get("duration_s", 1.0)))
        r_start = round(cursor_t, 2)
        r_end = round(cursor_t + rdur, 2)
        round_windows.append([r_start, r_end])

        # Remap events with round_id, match-timeline timestamp, and unique ID
        for e_idx, ev in enumerate(ro.get("events", []), start=1):  # type: ignore[arg-type]
            ev_copy = dict(ev)
            local_t = float(ev_copy.get("timestamp", 0.0))
            ev_copy["round_id"] = rid
            ev_copy["round"] = rnum
            ev_copy["local_timestamp"] = round(local_t, 3)
            ev_copy["timestamp"] = round(r_start + local_t, 3)
            ev_copy["id"] = f"{rid}_ev_{e_idx:04d}"
            merged_events.append(ev_copy)

        # Remap ring radar positions & clinch windows onto unified timeline
        for rp in ro.get("ring_positions", []):  # type: ignore[arg-type]
            rp_c = dict(rp)
            rp_c["round_id"] = rid
            rp_c["t"] = round(r_start + float(rp_c.get("t", 0.0)), 2)
            merged_positions.append(rp_c)

        for cw in ro.get("clinch_windows", []):  # type: ignore[arg-type]
            merged_clinch.append({
                "round_id": rid,
                "start": round(r_start + float(cw.get("start", 0.0)), 2),
                "end": round(r_start + float(cw.get("end", 0.0)), 2),
                "duration": float(cw.get("duration", 0.0)),
            })

        s_info = ro.get("summary") or {}
        if isinstance(s_info, dict):
            total_swaps += int(s_info.get("swaps_prevented", 0))
            total_cuts += int(s_info.get("cuts_skipped", 0))
            total_freezes += int(s_info.get("cam_b_freeze_count", 0))
            total_drifts += int(s_info.get("cam_b_drift_count", 0))
            total_fallback_frames += int(s_info.get("cam_b_fallback_frames", 0))

        round_meta_list.append({
            "round_id": rid,
            "round": rnum,
            "start_s": r_start,
            "end_s": r_end,
            "duration_s": round(rdur, 2),
            "fps": ro.get("fps", primary_fps),
            "sync": ro.get("sync"),
            "manual_offset_ms": ro.get("manual_offset_ms", 0.0),
            "calibration": ro.get("calibration") or shared_calibration,
            "front_cuts": ro.get("front_cuts", []),
            "back_cuts": ro.get("back_cuts", []),
            "front_video_path": ro.get("front_video_path"),
            "back_video_path": ro.get("back_video_path"),
            "front_meta": ro.get("front_meta"),
            "back_meta": ro.get("back_meta"),
            "cam_b_drift_windows": ro.get("cam_b_drift_windows", []),
            "cam_b_freeze_windows": ro.get("cam_b_freeze_windows", []),
            "selective_recovery": ro.get("selective_recovery"),
        })
        cursor_t = r_end

    merged_events.sort(key=lambda e: float(e["timestamp"]))
    rounds_count = len(round_outputs)
    avg_round_dur = max(1.0, float(np.mean([e - s for s, e in round_windows]))) if round_windows else 1.0

    summary = compute_analytics_summary(
        merged_events,
        rounds_count,
        avg_round_dur,
        merged_clinch,
        merged_positions,
        round_windows=round_windows,
        rest_windows=merged_rest,
    )
    name_a = str((fighters_meta.get("A") or {}).get("name", "Boxer A"))
    name_b = str((fighters_meta.get("B") or {}).get("name", "Boxer B"))
    summary["fighters"]["A"]["name"] = name_a  # type: ignore[index]
    summary["fighters"]["B"]["name"] = name_b  # type: ignore[index]
    summary["swaps_prevented"] = total_swaps
    summary["cuts_skipped"] = total_cuts
    summary["cam_b_freeze_count"] = total_freezes
    summary["cam_b_drift_count"] = total_drifts
    summary["cam_b_fallback_frames"] = total_fallback_frames

    first_ro = round_outputs[0] if round_outputs else {}
    return {
        "session_id": session_id,
        "mode": "live_cv" if any(r.get("mode") == "live_cv" for r in round_outputs) else str(first_ro.get("mode", "demo")),
        "multi_round_mode": True,
        "backend_engine": first_ro.get("backend_engine", "pytorch_cuda_fp16"),
        "classifier_model": first_ro.get("classifier_model"),
        "title": title or f"{name_a} vs {name_b}",
        "fps": primary_fps,
        "duration_s": round(cursor_t, 2),
        "rounds_count": rounds_count,
        "round_duration_s": round(avg_round_dur, 1),
        "round_windows": round_windows,
        "rest_windows": merged_rest,
        "round_pairs": round_meta_list,
        "sync": first_ro.get("sync") or {"offset_ms": 0.0, "confidence": 0.99, "peak_correlation": 0.0, "z_score": 0.0, "waveform_front": [], "waveform_back": [], "correlation_curve": []},
        "manual_offset_ms": first_ro.get("manual_offset_ms", 0.0),
        "calibration": shared_calibration,
        "fighters_meta": fighters_meta,
        "clinch_windows": merged_clinch,
        "ring_positions": merged_positions,
        "events": merged_events,
        "summary": summary,
        "capabilities": first_ro.get("capabilities"),
        "pipeline_flags": first_ro.get("pipeline_flags", {}),
    }
