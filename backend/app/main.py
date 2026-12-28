"""RingVision Pro — FastAPI Backend Server & Multi-View Fusion API."""

from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .exporter import export_csv, export_html_report, export_json
from .feedback import FEATURE_VERSION, append_feedback_label, get_feedback_status, tune_thresholds_from_feedback
from .measured_features import extract_event_features_from_session
from .pipeline.audio_sync import sync_video_files
from .pipeline.calibration import compute_ring_homography, default_corners_for_camera
from .pipeline.config import UPLOAD_DIR, PipelineConfig, detect_capabilities
from .pipeline.pipeline_runner import (
    extract_fighter_signature_from_video,
    extract_frame_jpeg,
    probe_video_metadata,
    run_multiview_pipeline,
)
from .pipeline.round_sync import aggregate_round_results, sync_round_pair
from .schemas import (
    AddEventRequest,
    AnalyzeRequest,
    AnalyzeRoundsRequest,
    CalibrationRequest,
    CreateSessionRequest,
    CutRangesRequest,
    IdentifyRequest,
    IngestLocalRequest,
    IngestRoundsRequest,
    SyncOffsetRequest,
    UpdateEventRequest,
)
from .pipeline.drift_guard import merge_cut_ranges
from .store import DEMO_SESSION_ID, store

app = FastAPI(
    title="RingVision Pro API",
    description="Multi-View Combat Sports Analytics & Computer Vision Pipeline",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

APP_DIR = Path(__file__).resolve().parent
FRONTEND_DIST = APP_DIR.parents[1] / "frontend" / "dist"


def _require_session(session_id: str) -> Dict[str, object]:
    s = store.get(session_id)
    if not s:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return s


def _range_file_stream(path: Path, start: int, end: int, chunk_size: int = 1024 * 512) -> Iterator[bytes]:
    with open(path, "rb") as f:
        f.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            chunk = f.read(min(chunk_size, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


@app.get("/api/health")
def health() -> Dict[str, object]:
    return {
        "status": "ok",
        "service": "RingVision Pro",
        "capabilities": detect_capabilities(),
        "demo_session_id": DEMO_SESSION_ID,
    }


@app.get("/api/sessions")
def list_sessions() -> Dict[str, object]:
    return {"sessions": store.list_sessions()}


@app.post("/api/sessions")
def create_session(payload: CreateSessionRequest) -> Dict[str, object]:
    s = store.create(title=payload.title, use_demo=payload.use_demo)
    return {
        "session_id": s["session_id"],
        "title": s["title"],
        "status": s["status"],
        "mode": s["mode"],
    }


@app.post("/api/sessions/{session_id}/upload")
async def upload_videos(
    session_id: str,
    front_cam: UploadFile | None = File(default=None),
    back_cam: UploadFile | None = File(default=None),
) -> Dict[str, object]:
    s = _require_session(session_id)
    if not front_cam and not back_cam:
        raise HTTPException(status_code=400, detail="Provide at least one video file (front_cam or back_cam).")

    sess_dir = UPLOAD_DIR / session_id
    sess_dir.mkdir(parents=True, exist_ok=True)
    updates: Dict[str, object] = {}

    if front_cam is not None:
        ext = Path(front_cam.filename or "front_cam.mp4").suffix or ".mp4"
        dest = sess_dir / f"front_cam{ext}"
        with open(dest, "wb") as out:
            while chunk := await front_cam.read(1024 * 1024):
                out.write(chunk)
        updates["front_video_path"] = str(dest)
        updates["front_meta"] = probe_video_metadata(dest)

    if back_cam is not None:
        ext = Path(back_cam.filename or "back_cam.mp4").suffix or ".mp4"
        dest = sess_dir / f"back_cam{ext}"
        with open(dest, "wb") as out:
            while chunk := await back_cam.read(1024 * 1024):
                out.write(chunk)
        updates["back_video_path"] = str(dest)
        updates["back_meta"] = probe_video_metadata(dest)

    updates["stage"] = "Videos uploaded — ready for audio sync"
    store.update(session_id, **updates)
    refreshed = _require_session(session_id)
    return {
        "session_id": session_id,
        "front_meta": refreshed.get("front_meta"),
        "back_meta": refreshed.get("back_meta"),
    }


@app.post("/api/sessions/{session_id}/ingest-local")
def ingest_local_videos(session_id: str, payload: IngestLocalRequest) -> Dict[str, object]:
    """Attach local video file paths directly without duplicating multi-GB 15-minute MP4 files."""
    _require_session(session_id)
    fp = Path(payload.front_path.strip().strip('"'))
    bp = Path(payload.back_path.strip().strip('"'))
    if not fp.exists():
        raise HTTPException(status_code=400, detail=f"Front video not found: {fp}")
    if not bp.exists():
        raise HTTPException(status_code=400, detail=f"Back video not found: {bp}")

    front_meta = probe_video_metadata(fp)
    back_meta = probe_video_metadata(bp)
    updates: Dict[str, object] = {
        "front_video_path": str(fp),
        "back_video_path": str(bp),
        "front_meta": front_meta,
        "back_meta": back_meta,
        "stage": "Local videos linked — ready for audio sync",
    }
    if payload.title:
        updates["title"] = payload.title
    store.update(session_id, **updates)
    return {
        "session_id": session_id,
        "front_meta": front_meta,
        "back_meta": back_meta,
    }


@app.post("/api/sessions/{session_id}/ingest-rounds")
def ingest_round_pairs(session_id: str, payload: IngestRoundsRequest) -> Dict[str, object]:
    """
    Attach per-round dual-camera clips (e.g., R1, R2, R3 — 6 clips total) via zero-copy
    local paths. Also points the session's primary front/back preview paths to R1 so
    shared 4-corner calibration and boxer tagging work immediately.
    """
    _require_session(session_id)
    round_pairs: List[Dict[str, object]] = []
    seen_ids = set()
    for rp in payload.rounds:
        if rp.round_id in seen_ids:
            raise HTTPException(status_code=400, detail=f"Duplicate round_id: {rp.round_id}")
        seen_ids.add(rp.round_id)
        fp = Path(rp.front_path.strip().strip('"'))
        bp = Path(rp.back_path.strip().strip('"'))
        if not fp.exists():
            raise HTTPException(status_code=400, detail=f"{rp.round_id} front video not found: {fp}")
        if not bp.exists():
            raise HTTPException(status_code=400, detail=f"{rp.round_id} back video not found: {bp}")
        round_pairs.append({
            "round_id": rp.round_id,
            "front_video_path": str(fp),
            "back_video_path": str(bp),
            "front_meta": probe_video_metadata(fp),
            "back_meta": probe_video_metadata(bp),
            "front_cuts": merge_cut_ranges(rp.front_cuts),
            "back_cuts": merge_cut_ranges(rp.back_cuts),
            "manual_offset_ms": float(rp.manual_offset_ms),
            "calibration": rp.calibration,
            "sync": None,
        })

    first = round_pairs[0]
    updates: Dict[str, object] = {
        "round_pairs": round_pairs,
        "front_video_path": first["front_video_path"],
        "back_video_path": first["back_video_path"],
        "front_meta": first["front_meta"],
        "back_meta": first["back_meta"],
        "stage": f"{len(round_pairs)} round pair(s) linked — ready for independent per-round sync",
    }
    if payload.title:
        updates["title"] = payload.title
    store.update(session_id, **updates)
    return {"session_id": session_id, "round_pairs": round_pairs}


@app.post("/api/sessions/{session_id}/sync-rounds")
def sync_round_pairs(session_id: str) -> Dict[str, object]:
    """Run independent FFmpeg FFT audio sync + VFR/drift checks for every linked round pair."""
    s = _require_session(session_id)
    round_pairs: List[Dict[str, object]] = list(s.get("round_pairs") or [])  # type: ignore[arg-type]
    if not round_pairs:
        raise HTTPException(status_code=400, detail="No round pairs linked yet. Call /ingest-rounds first.")

    updated: List[Dict[str, object]] = []
    for rp in round_pairs:
        sync_res = sync_round_pair(
            round_id=str(rp["round_id"]),
            front_path=Path(str(rp["front_video_path"])),
            back_path=Path(str(rp["back_video_path"])),
            front_meta=rp.get("front_meta"),  # type: ignore[arg-type]
            back_meta=rp.get("back_meta"),  # type: ignore[arg-type]
            manual_offset_ms=float(rp.get("manual_offset_ms", 0.0)),  # type: ignore[arg-type]
        )
        rp_copy = dict(rp)
        rp_copy["sync"] = sync_res
        updated.append(rp_copy)

    first_sync = updated[0].get("sync")
    store.update(
        session_id,
        round_pairs=updated,
        sync=first_sync,
        stage=f"Per-round audio sync complete ({len(updated)} rounds)",
    )
    return {"session_id": session_id, "round_pairs": updated}


def _resolve_cam_path(s: Dict[str, object], cam: str, round_id: Optional[str]) -> Optional[str]:
    key = "front_video_path" if cam == "front" else "back_video_path"
    if round_id:
        for rp in (s.get("round_pairs") or []):  # type: ignore[attr-defined]
            if str(rp.get("round_id")) == round_id:
                return rp.get(key)
        res = s.get("results") or {}
        for rp in (res.get("round_pairs") or []):  # type: ignore[union-attr]
            if str(rp.get("round_id")) == round_id:
                return rp.get(key)
    return s.get(key)  # type: ignore[return-value]


@app.get("/api/sessions/{session_id}/frame/{cam}")
def get_frame(
    session_id: str,
    cam: str,
    t: float = Query(default=0.0, ge=0.0),
    round_id: Optional[str] = Query(default=None),
) -> Response:
    if cam not in ("front", "back"):
        raise HTTPException(status_code=400, detail="cam must be 'front' or 'back'.")
    s = _require_session(session_id)
    path_str = _resolve_cam_path(s, cam, round_id)
    if not path_str:
        raise HTTPException(status_code=404, detail="No video uploaded for this camera.")
    jpg = extract_frame_jpeg(Path(str(path_str)), timestamp_s=t)
    if jpg is None:
        raise HTTPException(status_code=503, detail="OpenCV unavailable or frame could not be decoded.")
    return Response(content=jpg, media_type="image/jpeg")


@app.get("/api/sessions/{session_id}/video/{cam}")
def stream_video(
    session_id: str,
    cam: str,
    request: Request,
    round_id: Optional[str] = Query(default=None),
) -> Response:
    if cam not in ("front", "back"):
        raise HTTPException(status_code=400, detail="cam must be 'front' or 'back'.")
    s = _require_session(session_id)
    path_str = _resolve_cam_path(s, cam, round_id)
    if not path_str:
        raise HTTPException(status_code=404, detail="No video uploaded for this camera.")
    path = Path(str(path_str))
    if not path.exists():
        raise HTTPException(status_code=404, detail="Video file missing on disk.")

    file_size = path.stat().st_size
    range_header = request.headers.get("range")
    mime = "video/mp4" if path.suffix.lower() in (".mp4", ".m4v") else "video/quicktime"
    if range_header:
        parts = range_header.replace("bytes=", "").split("-")
        start = int(parts[0]) if parts[0] else 0
        end = int(parts[1]) if len(parts) > 1 and parts[1] else file_size - 1
        end = min(end, file_size - 1)
        headers = {
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(end - start + 1),
        }
        return StreamingResponse(_range_file_stream(path, start, end), status_code=206, headers=headers, media_type=mime)

    return FileResponse(path, media_type=mime, headers={"Accept-Ranges": "bytes"})


@app.post("/api/sessions/{session_id}/sync")
def run_audio_sync(session_id: str) -> Dict[str, object]:
    s = _require_session(session_id)
    fp = s.get("front_video_path")
    bp = s.get("back_video_path")
    if fp and bp and Path(str(fp)).exists() and Path(str(bp)).exists():
        sync_res = sync_video_files(Path(str(fp)), Path(str(bp)))
    elif s.get("sync"):
        sync_res = s["sync"]  # type: ignore[assignment]
    else:
        sync_res = sync_video_files(Path("__missing_a__.mp4"), Path("__missing_b__.mp4"))
    store.update(session_id, sync=sync_res, stage="Audio synchronized")
    return {"session_id": session_id, "sync": sync_res, "manual_offset_ms": s.get("manual_offset_ms", 0.0)}


@app.patch("/api/sessions/{session_id}/sync")
def update_manual_sync(session_id: str, payload: SyncOffsetRequest) -> Dict[str, object]:
    _require_session(session_id)
    store.update(session_id, manual_offset_ms=payload.manual_offset_ms)
    return {"session_id": session_id, "manual_offset_ms": payload.manual_offset_ms}


@app.patch("/api/sessions/{session_id}/cuts")
def update_camera_cuts(session_id: str, payload: CutRangesRequest) -> Dict[str, object]:
    """Save independent per-camera raw trim/cut ranges [[start_s, end_s], ...] without altering sync baseline."""
    s = _require_session(session_id)
    front_cuts = merge_cut_ranges(payload.front_cuts)
    back_cuts = merge_cut_ranges(payload.back_cuts)
    store.update(session_id, front_cuts=front_cuts, back_cuts=back_cuts)
    if s.get("results"):
        s["results"]["front_cuts"] = front_cuts  # type: ignore[index]
        s["results"]["back_cuts"] = back_cuts  # type: ignore[index]
    return {"session_id": session_id, "front_cuts": front_cuts, "back_cuts": back_cuts}


@app.post("/api/sessions/{session_id}/calibrate")
def save_calibration(session_id: str, payload: CalibrationRequest) -> Dict[str, object]:
    s = _require_session(session_id)
    H_front = compute_ring_homography(payload.front_corners)
    H_back = compute_ring_homography(payload.back_corners)
    cal = {
        "front_corners": payload.front_corners,
        "back_corners": payload.back_corners,
        "H_front": H_front.round(5).tolist(),
        "H_back": H_back.round(5).tolist(),
    }
    store.update(session_id, calibration=cal, stage="4-corner homography calibrated")
    if s.get("results"):
        s["results"]["calibration"] = cal  # type: ignore[index]
    return {"session_id": session_id, "calibration": cal}


@app.post("/api/sessions/{session_id}/identify")
def identify_boxers(session_id: str, payload: IdentifyRequest) -> Dict[str, object]:
    s = _require_session(session_id)
    fp = Path(str(s["front_video_path"])) if s.get("front_video_path") else None

    sig_a = extract_fighter_signature_from_video(
        fp,
        bbox_norm=payload.fighter_a.bbox_front,
        fighter_id="A",
        label=payload.fighter_a.name,
        glove_override_hex=payload.fighter_a.glove_override_hex,
    )
    sig_a["name"] = payload.fighter_a.name
    sig_a["corner"] = "red"
    sig_a["stance"] = payload.fighter_a.stance
    sig_a["bbox_front"] = payload.fighter_a.bbox_front
    sig_a["bbox_back"] = payload.fighter_a.bbox_back

    sig_b = extract_fighter_signature_from_video(
        fp,
        bbox_norm=payload.fighter_b.bbox_front,
        fighter_id="B",
        label=payload.fighter_b.name,
        glove_override_hex=payload.fighter_b.glove_override_hex,
    )
    sig_b["name"] = payload.fighter_b.name
    sig_b["corner"] = "blue"
    sig_b["stance"] = payload.fighter_b.stance
    sig_b["bbox_front"] = payload.fighter_b.bbox_front
    sig_b["bbox_back"] = payload.fighter_b.bbox_back

    fmeta = {"A": sig_a, "B": sig_b}
    store.update(session_id, fighters_meta=fmeta, stage="Boxers tagged for anti-swap ReID")
    return {"session_id": session_id, "fighters_meta": fmeta}


def _run_analysis_bg(session_id: str, cfg: PipelineConfig) -> None:
    s = store.get(session_id)
    if not s:
        return
    try:
        def _prog(pct: int, stage: str, meta: Dict[str, object] | None = None) -> None:
            updates: Dict[str, object] = {"status": "processing", "progress": pct, "stage": stage}
            if meta:
                updates["progress_meta"] = meta
            store.update(session_id, **updates)

        results = run_multiview_pipeline(s, cfg, progress_cb=_prog)
        results["front_video_path"] = s.get("front_video_path")
        results["back_video_path"] = s.get("back_video_path")
        results["front_meta"] = s.get("front_meta")
        results["back_meta"] = s.get("back_meta")
        store.update(
            session_id,
            status="completed",
            progress=100,
            stage="Analysis complete",
            mode=results.get("mode", "hybrid_fallback"),
            title=results.get("title", s.get("title")),
            results=results,
            error=None,
        )
    except Exception as exc:
        store.update(session_id, status="failed", stage="Pipeline error", error=str(exc))


@app.post("/api/sessions/{session_id}/analyze")
def start_analysis(session_id: str, payload: AnalyzeRequest, background_tasks: BackgroundTasks) -> Dict[str, object]:
    _require_session(session_id)
    cfg = PipelineConfig(
        enable_clahe=payload.enable_clahe,
        enable_optical_flow=payload.enable_optical_flow,
        enable_audio_fusion=payload.enable_audio_fusion,
        enable_clinch_gate=payload.enable_clinch_gate,
        velocity_threshold_torso_per_sec=payload.velocity_threshold,
        nms_cooldown_ms=payload.nms_cooldown_ms,
        inference_stride=payload.inference_stride,
        batch_size=payload.batch_size,
        chunk_frames=payload.chunk_frames,
        half_precision=payload.half_precision,
        yolo_imgsz=payload.yolo_imgsz,
        max_duration_seconds=payload.max_duration_seconds,
        ignore_initial_seconds=payload.ignore_initial_seconds,
        enable_rest_filter=payload.enable_rest_filter,
        auto_detect_rest=payload.auto_detect_rest,
        round_windows=payload.round_windows,
        front_cuts=merge_cut_ranges(payload.front_cuts),
        back_cuts=merge_cut_ranges(payload.back_cuts),
        enable_selective_recovery=payload.enable_selective_recovery,
        recovery_backend=payload.recovery_backend,
    )
    store.update(session_id, status="processing", progress=4, stage="Queued multi-view CV pipeline")
    background_tasks.add_task(_run_analysis_bg, session_id, cfg)
    return {"session_id": session_id, "status": "processing"}


def _run_rounds_analysis_bg(session_id: str, payload: AnalyzeRoundsRequest) -> None:
    s = store.get(session_id)
    if not s:
        return
    round_pairs: List[Dict[str, object]] = list(s.get("round_pairs") or [])  # type: ignore[arg-type]
    if not round_pairs:
        store.update(session_id, status="failed", stage="No round pairs linked", error="No round pairs linked.")
        return

    try:
        n = len(round_pairs)
        shared_cal = s.get("calibration") or {}
        shared_fmeta = s.get("fighters_meta") or {}
        round_outputs: List[Dict[str, object]] = []

        for idx, rp in enumerate(round_pairs):
            rid = str(rp["round_id"])
            base_pct = int((idx / n) * 95)
            span_pct = max(1, int(95 / n))

            def _prog(pct: int, stage: str, meta: Dict[str, object] | None = None, _b: int = base_pct, _s: int = span_pct, _rid: str = rid, _rnum: int = idx + 1) -> None:
                scaled = min(98, _b + int((pct / 100.0) * _s))
                m_out = dict(meta or {})
                m_out["current_round"] = _rnum
                m_out["round_id"] = _rid
                store.update(session_id, status="processing", progress=scaled, stage=f"[{_rid}] {stage}", progress_meta=m_out)

            rcfg = PipelineConfig(
                enable_clahe=payload.enable_clahe,
                enable_optical_flow=payload.enable_optical_flow,
                enable_audio_fusion=payload.enable_audio_fusion,
                enable_clinch_gate=payload.enable_clinch_gate,
                velocity_threshold_torso_per_sec=payload.velocity_threshold,
                nms_cooldown_ms=payload.nms_cooldown_ms,
                inference_stride=payload.inference_stride,
                batch_size=payload.batch_size,
                chunk_frames=payload.chunk_frames,
                half_precision=payload.half_precision,
                yolo_imgsz=payload.yolo_imgsz,
                ignore_initial_seconds=payload.ignore_initial_seconds,
                enable_rest_filter=False,  # rest breaks already manually trimmed out in 6-clip workflow
                auto_detect_rest=False,
                round_windows=[],
                front_cuts=merge_cut_ranges(rp.get("front_cuts") or []),  # type: ignore[arg-type]
                back_cuts=merge_cut_ranges(rp.get("back_cuts") or []),  # type: ignore[arg-type]
                enable_selective_recovery=payload.enable_selective_recovery,
                recovery_backend=payload.recovery_backend,
            )

            # Use shared match calibration unless this round specifies an optional override
            round_session = {
                "session_id": session_id,
                "round_id": rid,
                "front_video_path": rp["front_video_path"],
                "back_video_path": rp["back_video_path"],
                "sync": rp.get("sync"),
                "manual_offset_ms": float(rp.get("manual_offset_ms", 0.0)),  # type: ignore[arg-type]
                "calibration": rp.get("calibration") or shared_cal,
                "fighters_meta": shared_fmeta,
            }
            ro = run_multiview_pipeline(round_session, rcfg, progress_cb=_prog)
            ro["round_id"] = rid
            ro["front_video_path"] = rp["front_video_path"]
            ro["back_video_path"] = rp["back_video_path"]
            ro["front_meta"] = rp.get("front_meta")
            ro["back_meta"] = rp.get("back_meta")
            round_outputs.append(ro)

        agg = aggregate_round_results(
            session_id=session_id,
            title=str(s.get("title") or "Multi-Round Sparring Match"),
            round_outputs=round_outputs,
            fighters_meta=shared_fmeta,  # type: ignore[arg-type]
            shared_calibration=shared_cal,  # type: ignore[arg-type]
        )
        agg["front_video_path"] = round_pairs[0]["front_video_path"]
        agg["back_video_path"] = round_pairs[0]["back_video_path"]
        agg["front_meta"] = round_pairs[0].get("front_meta")
        agg["back_meta"] = round_pairs[0].get("back_meta")
        store.update(
            session_id,
            status="completed",
            progress=100,
            stage=f"All {n} rounds complete",
            mode=agg.get("mode", "live_cv"),
            title=agg.get("title", s.get("title")),
            results=agg,
            round_pairs=agg.get("round_pairs", round_pairs),
            error=None,
        )
    except Exception as exc:
        store.update(session_id, status="failed", stage="Multi-round pipeline error", error=str(exc))


@app.post("/api/sessions/{session_id}/analyze-rounds")
def start_rounds_analysis(
    session_id: str, payload: AnalyzeRoundsRequest, background_tasks: BackgroundTasks
) -> Dict[str, object]:
    s = _require_session(session_id)
    if not (s.get("round_pairs") or []):
        raise HTTPException(status_code=400, detail="No round pairs linked. Call /ingest-rounds first.")
    store.update(session_id, status="processing", progress=2, stage="Queued 6-clip multi-round CV pipeline")
    background_tasks.add_task(_run_rounds_analysis_bg, session_id, payload)
    return {"session_id": session_id, "status": "processing"}


@app.get("/api/sessions/{session_id}/status")
def get_status(session_id: str) -> Dict[str, object]:
    s = _require_session(session_id)
    return {
        "session_id": session_id,
        "status": s["status"],
        "progress": s["progress"],
        "stage": s["stage"],
        "mode": s["mode"],
        "progress_meta": s.get("progress_meta"),
        "error": s.get("error"),
    }


@app.get("/api/sessions/{session_id}/results")
def get_results(session_id: str) -> Dict[str, object]:
    s = _require_session(session_id)
    res = s.get("results")
    if not res:
        raise HTTPException(status_code=404, detail="Analysis results not ready yet.")
    return res  # type: ignore[return-value]


@app.post("/api/sessions/{session_id}/events")
def add_event(session_id: str, payload: AddEventRequest) -> Dict[str, object]:
    s = _require_session(session_id)
    res = s.get("results")
    if not res:
        raise HTTPException(status_code=404, detail="Run analysis before adding events.")

    events = res["events"]  # type: ignore[index]
    rdur = float(res.get("round_duration_s", 30.0))  # type: ignore[union-attr]
    fps = float(res.get("fps", 60.0))  # type: ignore[union-attr]
    rnd = max(1, min(int(res.get("rounds_count", 1)), int(payload.timestamp // max(1.0, rdur)) + 1))  # type: ignore[union-attr]

    outcome = payload.outcome or ("blocked" if payload.blocked else ("landed" if payload.landed else "missed"))
    # Measure real video features for this logged punch (no placeholder constants).
    nearest_ring = min(
        (rp for rp in (res.get("ring_positions") or []) if isinstance(rp, dict)),  # type: ignore[union-attr]
        key=lambda rp: abs(float(rp.get("t", 0.0)) - float(payload.timestamp)),
        default=None,
    )
    ring_dist = float(nearest_ring.get("distance_m", 1.6)) if nearest_ring and abs(float(nearest_ring.get("t", 0.0)) - float(payload.timestamp)) <= 1.0 else 1.6
    round_id_for_log = None
    local_ts_for_log = float(payload.timestamp)
    round_num_for_log = rnd
    for idx_r, win in enumerate(res.get("round_windows") or []):  # type: ignore[union-attr]
        s0, e0 = float(win[0]), float(win[1])
        if s0 <= float(payload.timestamp) <= e0:
            round_id_for_log = f"R{idx_r + 1}"
            round_num_for_log = idx_r + 1
            local_ts_for_log = max(0.0, float(payload.timestamp) - s0)
            break
    measured = None
    if res.get("multi_round_mode"):
        try:
            measured = extract_event_features_from_session(
                {
                    "round_pairs": res.get("round_pairs"),
                    "front_video_path": res.get("front_video_path"),
                    "back_video_path": res.get("back_video_path"),
                    "sync": res.get("sync"),
                    "manual_offset_ms": res.get("manual_offset_ms", 0.0),
                    "fighters_meta": res.get("fighters_meta"),
                },
                round_id=round_id_for_log,
                fighter_id=payload.fighter_id,
                hand=payload.hand,
                timestamp_s=local_ts_for_log,
                target_zone=payload.target_zone,
                distance_m=ring_dist,
            )
        except Exception:
            measured = None

    new_ev = {
        "id": f"ev_m_{uuid.uuid4().hex[:6]}",
        "fighter_id": payload.fighter_id,
        "hand": payload.hand,
        "punch_type": payload.punch_type,
        "target_zone": payload.target_zone,
        "outcome": outcome,
        "blocked": outcome == "blocked",
        "landed": outcome == "landed",
        "timestamp": round(payload.timestamp, 3),
        "local_timestamp": round(local_ts_for_log, 3),
        "round_id": round_id_for_log,
        "round": round_num_for_log,
        "frame_idx": int(round(local_ts_for_log * fps)),
        "peak_velocity": 4.9,
        "elbow_angle": 96.0 if payload.punch_type == "hook" else 158.0,
        "extension": 1.18,
        "distance_m": 1.05,
        "front_conf": 1.0,
        "back_conf": 1.0,
        "view_source": "manual",
        "feature_provenance": "manual_unmeasured",
        "feature_version": FEATURE_VERSION,
        "occlusion_recovered": False,
        "front_hit": payload.landed,
        "back_hit": payload.landed,
        "physics": {
            "deceleration": 26.0 if payload.landed else 9.0,
            "decel_confirmed": payload.landed,
            "head_snap_accel": 12.0 if payload.landed else 2.5,
            "head_snap_confirmed": payload.landed,
            "audio_peak_z": 4.0 if payload.landed else 1.2,
            "audio_confirmed": payload.landed,
            "physics_score": 0.99 if payload.landed else 0.35,
        },
        "placement": {
            "zone_name": "chin" if payload.target_zone == "head" else "solar_plexus",
            "x": 0.50,
            "y": 0.21 if payload.target_zone == "head" else 0.50,
        },
        "confidence": 1.0,
        "flagged": False,
        "verified": True,
        "source": "human",
        "deleted": False,
        "notes": payload.notes or "Logged manually during QA review",
    }
    if measured is not None:
        # Overwrite placeholder values with the real measured features from the video
        new_ev.update({
            "peak_velocity": measured["peak_velocity"],
            "extension": measured["extension"],
            "elbow_angle": measured.get("elbow_angle", new_ev["elbow_angle"]),
            "distance_m": measured["distance_m"],
            "view_source": measured["view_source"],
            "front_hit": measured["front_hit"],
            "back_hit": measured["back_hit"],
            "feature_provenance": "measured",
            "feature_version": FEATURE_VERSION,
            "geometry_features": measured["geometry_features"],
            "measurement": measured.get("measurement"),
            "physics": {
                **new_ev["physics"],
                "deceleration": measured["deceleration"],
                "head_snap_accel": measured["head_snap_accel"],
                "audio_peak_z": 0.0,
                "audio_confirmed": False,
            },
        })
    events.append(new_ev)
    events.sort(key=lambda e: float(e["timestamp"]))
    append_feedback_label(session_id, new_ev, outcome, action="manual_add", measured_features=measured)
    updated = store.recompute_summary(session_id)
    return {"event": new_ev, "summary": updated["summary"]}  # type: ignore[index]


@app.patch("/api/sessions/{session_id}/events/{event_id}")
def update_event(session_id: str, event_id: str, payload: UpdateEventRequest) -> Dict[str, object]:
    s = _require_session(session_id)
    res = s.get("results")
    if not res:
        raise HTTPException(status_code=404, detail="Results not available.")

    target = next((e for e in res["events"] if e["id"] == event_id), None)  # type: ignore[index]
    if not target:
        raise HTTPException(status_code=404, detail=f"Event '{event_id}' not found.")

    data = payload.model_dump(exclude_none=True)
    # Keep outcome / landed / blocked strictly consistent
    if "outcome" in data:
        out_val = str(data["outcome"])
        data["landed"] = out_val == "landed"
        data["blocked"] = out_val == "blocked"
    elif "blocked" in data:
        if data["blocked"]:
            data["outcome"] = "blocked"
            data["landed"] = False
        elif not data.get("landed", target.get("landed")):
            data["outcome"] = "missed"
    elif "landed" in data:
        if data["landed"]:
            data["outcome"] = "landed"
            data["blocked"] = False
        elif target.get("blocked"):
            data["outcome"] = "blocked"
        else:
            data["outcome"] = "missed"

    target.update(data)
    if "verified" not in data and "deleted" not in data:
        target["verified"] = True

    # Persist human QA label for threshold tuning / future ML training
    if target.get("deleted"):
        append_feedback_label(session_id, target, "false_positive", action="delete")
    else:
        lbl = str(target.get("outcome") or ("blocked" if target.get("blocked") else ("landed" if target.get("landed") else "missed")))
        act = "edit" if any(k in data for k in ("outcome", "landed", "blocked", "punch_type", "target_zone", "fighter_id")) else "verify"
        append_feedback_label(session_id, target, lbl, action=act)

    updated = store.recompute_summary(session_id)
    return {"event": target, "summary": updated["summary"]}  # type: ignore[index]


@app.delete("/api/sessions/{session_id}/events/{event_id}")
def delete_event(session_id: str, event_id: str) -> Dict[str, object]:
    s = _require_session(session_id)
    res = s.get("results")
    if not res:
        raise HTTPException(status_code=404, detail="Results not available.")

    target = next((e for e in res["events"] if e["id"] == event_id), None)  # type: ignore[index]
    if not target:
        raise HTTPException(status_code=404, detail=f"Event '{event_id}' not found.")

    target["deleted"] = True
    append_feedback_label(session_id, target, "false_positive", action="delete")
    updated = store.recompute_summary(session_id)
    return {"deleted_id": event_id, "summary": updated["summary"]}  # type: ignore[index]


@app.get("/api/feedback/status")
def feedback_status() -> Dict[str, object]:
    return get_feedback_status()


@app.post("/api/feedback/calibrate")
def feedback_calibrate() -> Dict[str, object]:
    cfg = PipelineConfig()
    defaults = {
        "velocity_threshold_torso_per_sec": cfg.velocity_threshold_torso_per_sec,
        "deceleration_spike_threshold": cfg.deceleration_spike_threshold,
        "head_snap_accel_threshold": cfg.head_snap_accel_threshold,
        "audio_transient_z_threshold": cfg.audio_transient_z_threshold,
    }
    result = tune_thresholds_from_feedback(defaults)
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=str(result.get("error", "Not enough labels.")))
    return result


@app.get("/api/sessions/{session_id}/export/{fmt}")
def export_session(session_id: str, fmt: str) -> Response:
    s = _require_session(session_id)
    res = s.get("results")
    if not res:
        raise HTTPException(status_code=404, detail="No results to export.")

    if fmt == "json":
        return Response(
            content=export_json(res),  # type: ignore[arg-type]
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="ringvision-{session_id}.json"'},
        )
    if fmt == "csv":
        return PlainTextResponse(
            content=export_csv(res),  # type: ignore[arg-type]
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="ringvision-{session_id}.csv"'},
        )
    if fmt in ("report", "html"):
        return HTMLResponse(
            content=export_html_report(res),  # type: ignore[arg-type]
            headers={"Content-Disposition": f'attachment; filename="ringvision-{session_id}-report.html"'},
        )
    raise HTTPException(status_code=400, detail="Unsupported format. Use json, csv, or report.")


# Serve built React/Vite frontend if present; otherwise serve instant preview UI
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> Response:
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
else:
    @app.get("/", response_class=HTMLResponse)
    def serve_preview() -> HTMLResponse:
        preview = APP_DIR / "preview.html"
        if preview.exists():
            return HTMLResponse(preview.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>RingVision Pro API Running</h1><p>Visit <a href='/docs'>/docs</a> for API docs.</p>")
