"""Backfill measured video features for manual/placeholder feedback rows.

Human-review labels on manually logged punches were stored with hard-coded
placeholder constants, so they could not train the model. This script runs the
pose + geometry measurement on a short window around each manual event's
timestamp and appends a new feedback row with the same human label and
`feature_provenance = "measured"`.

The source video is only used to measure pose/geometry. The human label is
copied unchanged and never enters the measurement.

Usage (from backend/):
  python scripts/backfill_manual_measured_features.py --session rv-9faea0a7 --limit 3
  python scripts/backfill_manual_measured_features.py --session rv-9faea0a7
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import feedback as fb  # noqa: E402
from app.measured_features import extract_event_features_from_session  # noqa: E402

CACHE = ROOT / "data" / "cache"
BACKUP = ROOT / "data" / "feedback_labels.before_measured_backfill.jsonl"
OUT_LOG = ROOT / "data" / "measured_backfill_log.json"


def _nearest_ring_distance(cache: dict, ts: float) -> float:
    best_d = 1.6
    best_gap = 1e9
    for rp in cache.get("ring_positions") or []:
        try:
            gap = abs(float(rp.get("t", 0.0)) - ts)
        except Exception:
            continue
        if gap < best_gap:
            best_gap = gap
            best_d = float(rp.get("distance_m", 1.6))
    return best_d if best_gap <= 1.0 else 1.6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", action="append", default=None, help="session id (repeatable); default rv-9faea0a7")
    ap.add_argument("--limit", type=int, default=0, help="only process the first N rows (0 = all)")
    ap.add_argument("--window", type=float, default=0.30, help="half window in seconds")
    ap.add_argument("--stride", type=int, default=2, help="frame stride inside the window")
    ap.add_argument("--remeasure", action="store_true", help="also re-measure rows that already have measured features")
    ap.add_argument("--sequence", action="store_true", help="only add the pose sequence to rows that already have measured features")
    ap.add_argument("--full", action="store_true", help="with --sequence: add the two-person 16-frame pose sequence (pose_full)")
    args = ap.parse_args()
    if args.full:
        args.sequence = True
    seq_key = "pose_full" if args.full else "pose_seq"
    sessions = args.session or ["rv-9faea0a7"]

    if not BACKUP.exists():
        BACKUP.write_text(fb.FEEDBACK_JSONL_PATH.read_text(encoding="utf-8"), encoding="utf-8")
        print("backup written:", BACKUP)

    rows = fb.load_feedback_labels()
    latest: dict[tuple[str, str], dict] = {}
    for r in rows:
        latest[(str(r.get("session_id")), str(r.get("event_id")))] = r

    log: dict = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "sessions": {}}
    for sid in sessions:
        cache = json.loads((CACHE / f"{sid}.json").read_text(encoding="utf-8"))
        events = {str(e.get("id")): e for e in cache.get("events", [])}
        todo = []
        for (s, eid), r in latest.items():
            if s != sid:
                continue
            feat = r.get("features") or {}
            ev = events.get(eid)
            if ev is None:
                continue
            # Manual (human-logged) events only; AI events are not measured here.
            is_manual_event = str(ev.get("source", "")).lower() == "human" or str(feat.get("view_source", "")).lower() == "manual"
            if not is_manual_event:
                continue
            if args.sequence:
                if str(r.get("feature_provenance", "")) != "measured":
                    continue
                if isinstance(feat.get(seq_key), dict):
                    continue
                todo.append((eid, r, ev))
                continue
            if str(r.get("feature_provenance", "")) == "measured" and not args.remeasure:
                continue
            todo.append((eid, r, ev))
        todo.sort(key=lambda x: float(x[1].get("timestamp") or 0.0))
        if args.limit:
            todo = todo[: args.limit]

        pose_model = None
        if args.sequence:
            from app.pipeline.config import BASE_DIR, PipelineConfig, detect_capabilities
            from app.pipeline.pipeline_runner import _load_pose_model
            cfgp = PipelineConfig()
            pp = Path(cfgp.yolo_pose_model)
            if not pp.is_absolute():
                pp = BASE_DIR / pp
            cfgp.yolo_pose_model = str(pp)
            caps = detect_capabilities()
            pose_model, _ = _load_pose_model(cfgp, caps.get("device") == "cuda")
        ok = 0
        failed = 0
        t0 = time.time()
        per_class: Counter = Counter()
        session_dict = {
            "round_pairs": cache.get("round_pairs") or [],
            "front_video_path": cache.get("front_video_path"),
            "back_video_path": cache.get("back_video_path"),
            "sync": cache.get("sync"),
            "manual_offset_ms": cache.get("manual_offset_ms", 0.0),
            "fighters_meta": cache.get("fighters_meta"),
        }
        for i, (eid, r, ev) in enumerate(todo, 1):
            ts = float(ev.get("timestamp", r.get("timestamp") or 0.0))
            ring_d = _nearest_ring_distance(cache, ts)
            measured = extract_event_features_from_session(
                session_dict,
                round_id=ev.get("round_id"),
                fighter_id=str(ev.get("fighter_id", "A")),
                hand=str(ev.get("hand", "left")),
                timestamp_s=ts,
                target_zone=str(ev.get("target_zone", "head")),
                distance_m=ring_d,
                window_s=args.window,
                stride=args.stride,
                pose_model=pose_model,
            )
            if measured is None:
                failed += 1
                print(f"[{sid}] {i}/{len(todo)} {eid} @ {ts:.2f}s -> FAILED (no pose/features)")
                continue
            rec = fb.append_feedback_label(
                sid, ev, str(r.get("human_label", "missed")), str(r.get("action", "verify")), measured_features=measured
            )
            ok += 1
            per_class[rec["label_class"]] += 1
            m = measured.get("measurement") or {}
            print(
                f"[{sid}] {i}/{len(todo)} {eid} @ {ts:.2f}s -> {rec['label_class']:<9} "
                f"vel={measured['peak_velocity']:.1f} ext={measured['extension']:.2f} "
                f"snap={measured['head_snap_accel']:.1f} t_err={m.get('time_error_s', 0.0):+.2f}s"
            )
            if i % 10 == 0:
                log["sessions"][sid] = {"todo": len(todo), "ok": ok, "failed": failed, "per_class": dict(per_class), "elapsed_s": round(time.time() - t0, 1)}
                OUT_LOG.write_text(json.dumps(log, indent=2), encoding="utf-8")
        log["sessions"][sid] = {"todo": len(todo), "ok": ok, "failed": failed, "per_class": dict(per_class), "elapsed_s": round(time.time() - t0, 1)}
        OUT_LOG.write_text(json.dumps(log, indent=2), encoding="utf-8")
        print(f"DONE {sid}: ok={ok} failed={failed} classes={dict(per_class)} elapsed={time.time() - t0:.1f}s")

    print("log:", OUT_LOG)


if __name__ == "__main__":
    main()
