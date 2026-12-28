"""Export utilities: JSON, CSV, and downloadable HTML broadcast summary report."""

from __future__ import annotations

import csv
import html
import io
import json
from typing import Dict, List


def export_json(results: Dict[str, object]) -> str:
    return json.dumps(results, indent=2)


def export_csv(results: Dict[str, object]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "event_id",
        "timestamp_s",
        "round",
        "fighter_id",
        "hand",
        "punch_type",
        "target_zone",
        "landed",
        "distance_m",
        "peak_velocity",
        "elbow_angle_deg",
        "view_source",
        "occlusion_recovered",
        "deceleration",
        "head_snap_accel",
        "audio_peak_z",
        "physics_score",
        "confidence",
        "verified",
        "source",
        "notes",
    ])
    for e in results.get("events", []):  # type: ignore[union-attr]
        if e.get("deleted"):
            continue
        phys = e.get("physics", {}) or {}
        writer.writerow([
            e.get("id"),
            e.get("timestamp"),
            e.get("round"),
            e.get("fighter_id"),
            e.get("hand"),
            e.get("punch_type"),
            e.get("target_zone"),
            e.get("landed"),
            e.get("distance_m"),
            e.get("peak_velocity"),
            e.get("elbow_angle"),
            e.get("view_source"),
            e.get("occlusion_recovered"),
            phys.get("deceleration"),
            phys.get("head_snap_accel"),
            phys.get("audio_peak_z"),
            phys.get("physics_score"),
            e.get("confidence"),
            e.get("verified"),
            e.get("source"),
            e.get("notes", ""),
        ])
    return buf.getvalue()


def export_html_report(results: Dict[str, object]) -> str:
    title = html.escape(str(results.get("title", "RingVision Pro Match Report")))
    summary = results.get("summary", {}) or {}
    fighters = summary.get("fighters", {}) or {}
    fa = fighters.get("A", {}) or {}
    fb = fighters.get("B", {}) or {}
    fmeta = results.get("fighters_meta", {}) or {}
    name_a = html.escape(str((fmeta.get("A") or {}).get("name", "Boxer A (Red)")))
    name_b = html.escape(str((fmeta.get("B") or {}).get("name", "Boxer B (Blue)")))

    round_rows = ""
    for r in summary.get("rounds", []):
        round_rows += (
            f"<tr><td>Round {r['round']}</td>"
            f"<td class='red'>{r['a_landed']}/{r['a_thrown']} ({r['a_accuracy']}%)</td>"
            f"<td class='blue'>{r['b_landed']}/{r['b_thrown']} ({r['b_accuracy']}%)</td>"
            f"<td>{'RED' if r['winner'] == 'A' else ('BLUE' if r['winner'] == 'B' else 'EVEN')}</td></tr>"
        )

    event_rows = ""
    active_events: List[Dict[str, object]] = [e for e in results.get("events", []) if not e.get("deleted")]  # type: ignore[union-attr]
    for e in active_events[:150]:
        cls = "red" if e.get("fighter_id") == "A" else "blue"
        out = "<span class='hit'>LANDED</span>" if e.get("landed") else "<span class='miss'>MISSED</span>"
        ver = "YES" if e.get("verified") else "NO"
        event_rows += (
            f"<tr><td>{float(e.get('timestamp', 0)):.2f}s</td>"
            f"<td>R{e.get('round')}</td>"
            f"<td class='{cls}'>{name_a if e.get('fighter_id') == 'A' else name_b}</td>"
            f"<td>{str(e.get('punch_type','')).upper()}</td>"
            f"<td>{str(e.get('target_zone','')).upper()}</td>"
            f"<td>{out}</td>"
            f"<td>{e.get('view_source')}</td>"
            f"<td>{ver}</td></tr>"
        )

    def _type_row(label: str, key: str) -> str:
        ta = (fa.get("types", {}) or {}).get(key, {"landed": 0, "thrown": 0})
        tb = (fb.get("types", {}) or {}).get(key, {"landed": 0, "thrown": 0})
        return (
            f"<tr><td>{label}</td>"
            f"<td class='red'>{ta['landed']} / {ta['thrown']}</td>"
            f"<td class='blue'>{tb['landed']} / {tb['thrown']}</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>{title} — RingVision Pro Report</title>
<style>
  body {{ background: #070b14; color: #e2e8f0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 0; padding: 32px; }}
  .wrap {{ max-width: 980px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 28px; letter-spacing: 0.04em; text-transform: uppercase; }}
  .sub {{ color: #94a3b8; font-size: 13px; margin-bottom: 24px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 24px; }}
  .card {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 10px; padding: 18px; }}
  .red {{ color: #ff4d5e; font-weight: 600; }}
  .blue {{ color: #60a5fa; font-weight: 600; }}
  .hit {{ color: #00e676; font-weight: 700; }}
  .miss {{ color: #64748b; }}
  .kpi {{ font-size: 34px; font-weight: 800; font-variant-numeric: tabular-nums; margin: 6px 0; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid #1e293b; text-align: left; font-variant-numeric: tabular-nums; }}
  th {{ color: #94a3b8; font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; }}
  .badges {{ display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 20px; }}
  .badge {{ background: #111c33; border: 1px solid #263554; padding: 6px 12px; border-radius: 999px; font-size: 12px; color: #cbd5e1; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>RingVision Pro — Match Telemetry Report</h1>
  <div class="sub">{title} · Duration {results.get('duration_s', 0)}s · Mode: {html.escape(str(results.get('mode','demo')))}</div>
  <div class="badges">
    <span class="badge">Human Verified: {summary.get('human_qa_pct', 0)}% ({summary.get('verified_count', 0)}/{summary.get('total_events', 0)})</span>
    <span class="badge">Est. Accuracy: {summary.get('estimated_accuracy', 0)}%</span>
    <span class="badge">Clinch Time: {summary.get('total_clinch_s', 0)}s ({summary.get('clinch_pct', 0)}%)</span>
    <span class="badge">ID Swaps Prevented: {summary.get('swaps_prevented', 0)}</span>
    <span class="badge">Occlusion Recoveries: {summary.get('occlusion_recoveries', 0)}</span>
  </div>
  <div class="grid">
    <div class="card">
      <div class="red">{name_a} (RED CORNER)</div>
      <div class="kpi">{fa.get('landed', 0)} <span style="font-size:16px;color:#94a3b8">/ {fa.get('thrown', 0)} thrown</span></div>
      <div>Accuracy: <strong>{fa.get('accuracy', 0)}%</strong> · Head: {fa.get('head_landed', 0)}/{fa.get('head_thrown', 0)} · Body: {fa.get('body_landed', 0)}/{fa.get('body_thrown', 0)}</div>
      <div style="color:#94a3b8;font-size:12px;margin-top:6px">Ring Center Control: {fa.get('center_control_pct', 50)}% · Avg Velocity: {fa.get('avg_velocity', 0)} torso/s</div>
    </div>
    <div class="card">
      <div class="blue">{name_b} (BLUE CORNER)</div>
      <div class="kpi">{fb.get('landed', 0)} <span style="font-size:16px;color:#94a3b8">/ {fb.get('thrown', 0)} thrown</span></div>
      <div>Accuracy: <strong>{fb.get('accuracy', 0)}%</strong> · Head: {fb.get('head_landed', 0)}/{fb.get('head_thrown', 0)} · Body: {fb.get('body_landed', 0)}/{fb.get('body_thrown', 0)}</div>
      <div style="color:#94a3b8;font-size:12px;margin-top:6px">Ring Center Control: {fb.get('center_control_pct', 50)}% · Avg Velocity: {fb.get('avg_velocity', 0)} torso/s</div>
    </div>
  </div>
  <div class="card" style="margin-bottom:20px">
    <h3 style="margin:0 0 8px;font-size:14px;text-transform:uppercase;color:#94a3b8">Punch Type Breakdown (Landed / Thrown)</h3>
    <table><thead><tr><th>Type</th><th>{name_a}</th><th>{name_b}</th></tr></thead><tbody>
      {_type_row('Jab', 'jab')}{_type_row('Cross', 'cross')}{_type_row('Hook', 'hook')}{_type_row('Uppercut', 'uppercut')}
    </tbody></table>
  </div>
  <div class="card" style="margin-bottom:20px">
    <h3 style="margin:0 0 8px;font-size:14px;text-transform:uppercase;color:#94a3b8">Round-by-Round Comparison</h3>
    <table><thead><tr><th>Round</th><th>{name_a}</th><th>{name_b}</th><th>Edge</th></tr></thead><tbody>{round_rows}</tbody></table>
  </div>
  <div class="card">
    <h3 style="margin:0 0 8px;font-size:14px;text-transform:uppercase;color:#94a3b8">Verified Punch Event Log ({len(active_events)} total)</h3>
    <table><thead><tr><th>Time</th><th>Rnd</th><th>Fighter</th><th>Type</th><th>Zone</th><th>Outcome</th><th>View</th><th>QA</th></tr></thead><tbody>{event_rows}</tbody></table>
  </div>
</div>
</body></html>"""
