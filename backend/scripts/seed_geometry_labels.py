"""Seed 3-class labels on cached rv-bfe18007 events from measured geometry/physics signals.

The cached 6-clip run (rv-bfe18007) has 517 events with geometry_features, but the old
12-feature classifier called almost all of them "missed". These labels are derived from
the measured glove-to-head/guard/body contact and post-contact displacement signals.
They are pseudo-labels (no human video review), marked with action="auto_geometry_label"
and feature_provenance="geometry_rule_v1". Existing placeholder rows stay in the JSONL
file but are excluded from training by app.feedback.is_training_eligible().
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.feedback import FEEDBACK_JSONL_PATH  # noqa: E402

CACHE_PATH = BACKEND_DIR / "data" / "cache" / "rv-bfe18007.json"
SESSION_ID = "rv-bfe18007"
LABEL_ACTION = "auto_geometry_label"


def classify_geometry_event(event: Dict[str, object]) -> str:
    """Assign landed / blocked / missed from geometry contact and reaction signals."""
    g = event.get("geometry_features") or {}
    p = event.get("physics") or {}
    if not isinstance(g, dict):
        g = {}
    if not isinstance(p, dict):
        p = {}

    gh = g.get("glove_to_head_dist")
    gb = g.get("glove_to_body_dist")
    gg = g.get("glove_to_guard_dist")
    margin = g.get("head_guard_margin")
    hdisp = float(g.get("head_disp_post") or 0.0)
    gdisp = float(g.get("guard_disp_post") or 0.0)
    snap = float(p.get("head_snap_accel") or 0.0)
    dist = float(event.get("distance_m", 9.9))
    hit = bool(event.get("front_hit") or event.get("back_hit"))
    guard_blocked = bool(event.get("guard_blocked"))
    in_range = dist <= 2.2

    # LANDED: glove reaches the head/body, is not behind the guard, and the target reacts.
    clean_head = gh is not None and float(gh) <= 0.10 and (margin is None or float(margin) >= -0.02)
    body_contact = (
        gb is not None
        and float(gb) <= 0.06
        and (gh is None or float(gh) <= 0.25)
        and (margin is None or float(margin) >= -0.02)
    )
    reaction = hdisp >= 0.04 and (hdisp >= 0.4 * gdisp or snap >= 15.0)
    if in_range and hit and (clean_head or body_contact) and reaction and not (guard_blocked and hdisp < 0.04):
        return "landed"

    # BLOCKED: glove is absorbed by the guard (guard closer than head, guard moves more).
    guard_close = (gg is not None and float(gg) <= 0.14) or guard_blocked
    if (
        in_range
        and hit
        and guard_close
        and ((margin is not None and float(margin) <= 0.03) or guard_blocked)
        and (gdisp >= hdisp or margin is None or float(margin) <= 0)
    ):
        return "blocked"

    return "missed"


def build_label_record(event: Dict[str, object], label: str, ts_utc: str) -> Dict[str, object]:
    phys = event.get("physics") or {}
    if not isinstance(phys, dict):
        phys = {}
    geom = event.get("geometry_features") or {}
    if not isinstance(geom, dict):
        geom = {}
    return {
        "ts_utc": ts_utc,
        "session_id": SESSION_ID,
        "event_id": event.get("id"),
        "timestamp": event.get("timestamp"),
        "action": LABEL_ACTION,
        "human_label": label,
        "ai_landed": bool(event.get("landed", False)),
        "ai_blocked": bool(event.get("blocked", False)),
        "feature_provenance": "geometry_rule_v1",
        "label_rule": "geometry_v1",
        "features": {
            "peak_velocity": float(event.get("peak_velocity", 0.0)),
            "deceleration": float(phys.get("deceleration", 0.0)),
            "head_snap_accel": float(phys.get("head_snap_accel", 0.0)),
            "audio_peak_z": float(phys.get("audio_peak_z", 0.0)),
            "front_hit": int(bool(event.get("front_hit", False))),
            "back_hit": int(bool(event.get("back_hit", False))),
            "distance_m": float(event.get("distance_m", 0.0)),
            "extension": float(event.get("extension", 0.0)),
            "view_source": str(event.get("view_source", "fused")),
            "target_zone": str(event.get("target_zone", "head")),
            "geometry_features": dict(geom),
        },
    }


def main() -> int:
    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    events: List[Dict[str, object]] = list(cache.get("events") or [])
    ts_utc = datetime.now(timezone.utc).isoformat()

    # Idempotent: drop any earlier runtime copies of auto geometry labels for this session.
    existing: List[Dict[str, object]] = []
    if FEEDBACK_JSONL_PATH.exists():
        for line in FEEDBACK_JSONL_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if row.get("session_id") == SESSION_ID and row.get("action") == LABEL_ACTION:
                continue
            existing.append(row)

    new_rows = [build_label_record(ev, classify_geometry_event(ev), ts_utc) for ev in events]
    merged = existing + new_rows
    with open(FEEDBACK_JSONL_PATH, "w", encoding="utf-8") as fh:
        for row in merged:
            fh.write(json.dumps(row) + "\n")

    counts: Dict[str, int] = {}
    for row in new_rows:
        lbl = str(row["human_label"])
        counts[lbl] = counts.get(lbl, 0) + 1
    print(f"Seeded {len(new_rows)} geometry-rule labels for {SESSION_ID}: {counts}")
    print(f"Total JSONL rows now: {len(merged)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
