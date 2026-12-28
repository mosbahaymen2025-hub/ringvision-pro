"""In-memory + JSON-persisted session store for RingVision Pro (survives restarts)."""

from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from .pipeline.config import CACHE_DIR
from .pipeline.demo_generator import compute_analytics_summary, generate_demo_analysis

DEMO_SESSION_ID = "demo-sparring-01"


class SessionStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sessions: Dict[str, Dict[str, object]] = {}
        self._seed_demo()
        self._load_persisted_sessions()

    def _seed_demo(self) -> None:
        demo_results = generate_demo_analysis(DEMO_SESSION_ID)
        self._sessions[DEMO_SESSION_ID] = {
            "session_id": DEMO_SESSION_ID,
            "title": demo_results["title"],
            "status": "completed",
            "progress": 100,
            "stage": "Analysis complete",
            "mode": "demo",
            "front_video_path": None,
            "back_video_path": None,
            "front_meta": {"filename": "front_cam_60fps.mp4 (demo)", "fps": 60.0, "width": 1920, "height": 1080, "duration_s": 90.0},
            "back_meta": {"filename": "back_cam_60fps.mp4 (demo)", "fps": 60.0, "width": 1920, "height": 1080, "duration_s": 90.0},
            "sync": demo_results["sync"],
            "manual_offset_ms": 0.0,
            "calibration": demo_results["calibration"],
            "fighters_meta": demo_results["fighters_meta"],
            "results": demo_results,
            "error": None,
        }

    def _load_persisted_sessions(self) -> None:
        """Auto-restore completed analysis JSONs from `backend/data/cache/` across restarts."""
        if not CACHE_DIR.exists():
            return
        for p in sorted(CACHE_DIR.glob("*.json")):
            if p.name.endswith("_raw_backup.json"):
                continue
            sid = p.stem
            if sid == DEMO_SESSION_ID:
                continue
            try:
                res = json.loads(p.read_text(encoding="utf-8"))
                if not isinstance(res, dict) or "events" not in res or "summary" not in res:
                    continue
                fp = res.get("front_video_path")
                bp = res.get("back_video_path")
                self._sessions[sid] = {
                    "session_id": sid,
                    "title": res.get("title", f"Session {sid}"),
                    "status": "completed",
                    "progress": 100,
                    "stage": "Analysis complete (restored)",
                    "mode": res.get("mode", "live_cv"),
                    "front_video_path": fp,
                    "back_video_path": bp,
                    "front_meta": res.get("front_meta"),
                    "back_meta": res.get("back_meta"),
                    "sync": res.get("sync"),
                    "manual_offset_ms": res.get("manual_offset_ms", 0.0),
                    "calibration": res.get("calibration"),
                    "fighters_meta": res.get("fighters_meta"),
                    "round_pairs": res.get("round_pairs", []),
                    "results": res,
                    "error": None,
                }
            except Exception:
                continue

    def list_sessions(self) -> List[Dict[str, object]]:
        with self._lock:
            out = []
            for s in self._sessions.values():
                out.append({
                    "session_id": s["session_id"],
                    "title": s["title"],
                    "status": s["status"],
                    "progress": s["progress"],
                    "stage": s["stage"],
                    "mode": s["mode"],
                    "has_front_video": bool(s.get("front_video_path")),
                    "has_back_video": bool(s.get("back_video_path")),
                })
            return out

    def create(self, title: str, use_demo: bool = False) -> Dict[str, object]:
        if use_demo:
            return self.get(DEMO_SESSION_ID)  # type: ignore[return-value]
        sid = f"rv-{uuid.uuid4().hex[:8]}"
        with self._lock:
            self._sessions[sid] = {
                "session_id": sid,
                "title": title,
                "status": "setup",
                "progress": 0,
                "stage": "Awaiting video upload",
                "mode": "hybrid_fallback",
                "front_video_path": None,
                "back_video_path": None,
                "front_meta": None,
                "back_meta": None,
                "sync": None,
                "manual_offset_ms": 0.0,
                "calibration": None,
                "fighters_meta": None,
                "round_pairs": [],
                "results": None,
                "error": None,
                "progress_meta": {
                    "frames_done": 0,
                    "total_frames": 0,
                    "eta_s": None,
                    "current_round": 1,
                    "vram_mb": 0.0,
                    "rest_breaks_skipped": 0,
                    "stride": 2,
                },
            }
            return self._sessions[sid]

    def get(self, session_id: str) -> Optional[Dict[str, object]]:
        with self._lock:
            return self._sessions.get(session_id)

    def update(self, session_id: str, **kwargs: object) -> Optional[Dict[str, object]]:
        with self._lock:
            s = self._sessions.get(session_id)
            if not s:
                return None
            s.update(kwargs)
            if kwargs.get("results") is not None and session_id != DEMO_SESSION_ID:
                self._persist_snapshot(session_id, kwargs["results"])  # type: ignore[arg-type]
            return s

    def recompute_summary(self, session_id: str) -> Optional[Dict[str, object]]:
        with self._lock:
            s = self._sessions.get(session_id)
            if not s or not s.get("results"):
                return None
            res = s["results"]  # type: ignore[assignment]
            res["summary"] = compute_analytics_summary(  # type: ignore[index]
                res["events"],  # type: ignore[index]
                int(res.get("rounds_count", 1)),  # type: ignore[arg-type]
                float(res.get("round_duration_s", 30.0)),  # type: ignore[arg-type]
                res.get("clinch_windows", []),  # type: ignore[arg-type]
                res.get("ring_positions", []),  # type: ignore[arg-type]
                round_windows=res.get("round_windows"),  # type: ignore[arg-type]
                rest_windows=res.get("rest_windows"),  # type: ignore[arg-type]
            )
            self._persist_snapshot(session_id, res)  # type: ignore[arg-type]
            return res  # type: ignore[return-value]

    def _persist_snapshot(self, session_id: str, results: Dict[str, object]) -> None:
        try:
            path: Path = CACHE_DIR / f"{session_id}.json"
            path.write_text(json.dumps(results), encoding="utf-8")
        except Exception:
            pass


store = SessionStore()
