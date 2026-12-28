"""Benchmark punch-outcome prediction on referee-labelled Olympic boxing video.

Dataset: "Olympic Boxing Punch Classification Video Dataset" (Kaggle, piotrstefaskiue),
labelled frame by frame by licensed boxing referees into 8 classes:
  head/body left/right hand = landed, block left/right = blocked, miss left/right = missed.

What this script does:
  1. For each annotated punch, measures the same pose/geometry features the app uses
     on a short window around the last annotated frame (contact frame), in one camera.
  2. Compares predictions with the referee label:
       - always-missed baseline
       - current physics rules
       - our production model (trained on the user's amateur sparring; zero-shot here)
       - RandomForest trained on the other videos (leave-one-video-out, honest cross-fight)
  3. Saves measured events + report under backend/data/.

Usage (from backend/):
  python -u scripts/benchmark_olympic.py --tasks task_kam2_gh078416 --max-events 6
  python -u scripts/benchmark_olympic.py --tasks task_kam2_gh078416,task_kam2_gh098416,task_kam2_gh188416
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from app import feedback as fb  # noqa: E402
from app.measured_features import extract_event_features_from_session  # noqa: E402
from app.pipeline.sequence_model import FULL_SEQ_VERSION, SEQ_VERSION, build_full_pose_sequence, build_pose_sequence  # noqa: E402
from app.pipeline.config import PipelineConfig, detect_capabilities  # noqa: E402
from app.pipeline.geometry_features import _single_view_distances, compute_geometry_features  # noqa: E402
from app.pipeline.glove_physics import evaluate_impact_physics  # noqa: E402
from app.pipeline.pipeline_runner import _load_pose_model  # noqa: E402
from app.pipeline.pose_fusion import COCO_INDEX_MAP, joint_angle_deg, torso_scale  # noqa: E402
from app.pipeline.punch_engine import check_dual_view_hit  # noqa: E402
from train_eval_measured import _make_model, _metrics, _physics_rules, _show  # noqa: E402

OUTCOMES = ["landed", "blocked", "missed"]
EVENTS_PATH = ROOT / "data" / "olympic_eval_events.json"
REPORT_PATH = ROOT / "data" / "olympic_benchmark_report.json"
DEFAULT_DATA_ROOT = Path(os.environ.get("TEMP", "/tmp")) / "rv_kaggle" / "extracted" / "Olympic Boxing Punch Classification Video Dataset"
DEFAULT_TASKS = "task_kam2_gh078416,task_kam2_gh098416,task_kam2_gh188416"


def parse_label(lbl: str):
    s = (lbl or "").lower().replace("ł", "l").replace("ą", "a")
    hand = "left" if "lewa" in s else ("right" if "prawa" in s else None)
    if hand is None:
        return None
    if "glowa" in s:
        return hand, "landed", "head"
    if "korpus" in s:
        return hand, "landed", "body"
    if "blok" in s:
        return hand, "blocked", "head"
    if "chybienie" in s:
        return hand, "missed", "head"
    return None


def _find_video(task_dir: Path) -> Optional[Path]:
    vids = sorted(glob.glob(str(task_dir / "data" / "*.mp4")))
    return Path(vids[0]) if vids else None


def _video_fps(path: Path) -> float:
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 50.0)
    cap.release()
    return fps or 50.0


def load_existing() -> Dict[str, dict]:
    if not EVENTS_PATH.exists():
        return {}
    try:
        rows = json.loads(EVENTS_PATH.read_text(encoding="utf-8"))
        return {str(r["key"]): r for r in rows}
    except Exception:
        return {}


def save_events(events: Dict[str, dict]) -> None:
    EVENTS_PATH.write_text(json.dumps(list(events.values())), encoding="utf-8")


def measure_event_single_view(
    pose_model: object,
    video: Path,
    ts: float,
    hand: str,
    target_zone: str,
    window: float,
    stride: int,
    config: PipelineConfig,
    device: str,
    use_half: bool,
    distance_m: float = 1.5,
) -> Optional[Dict[str, object]]:
    """Measure features for one referee-marked punch in a single fixed camera video.

    No identity metadata exists in this dataset, so people are tracked by box continuity and
    the two most mobile tracks are taken as the two boxers (the referee moves much less).
    The boxer with the faster annotated hand near contact is the attacker.
    """
    import cv2

    cap = cv2.VideoCapture(str(video))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 50.0)
    f0 = max(0, int(round((ts - window) * fps)))
    f1 = int(round((ts + window) * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    raw_frames = []
    for fno in range(f0, f1 + 1):
        ok, fr = cap.read()
        if not ok:
            break
        if (fno - f0) % max(1, stride) == 0:
            raw_frames.append((fno, fr))
    cap.release()
    if len(raw_frames) < 5:
        return None
    imgs = [fr for _, fr in raw_frames]
    preds: List[object] = []
    try:
        for i in range(0, len(imgs), 4):
            preds.extend(list(pose_model.predict(imgs[i:i + 4], imgsz=config.yolo_imgsz, half=use_half, classes=[0], device=device, verbose=False)))
    except Exception:
        return None
    h0, w0 = raw_frames[0][1].shape[:2]
    frames: List[Dict[str, object]] = []
    for (fno, _fr), res in zip(raw_frames, preds):
        dets = []
        boxes = getattr(res, "boxes", None)
        kpts = getattr(res, "keypoints", None)
        if boxes is not None and kpts is not None and len(boxes) > 0:
            bxy = boxes.xyxy.cpu().numpy()
            kxy = kpts.xy.cpu().numpy()
            kcf = kpts.conf.cpu().numpy() if kpts.conf is not None else np.ones(kxy.shape[:2])
            for j in range(len(bxy)):
                bh = float(bxy[j][3] - bxy[j][1]) / h0
                if bh < 0.05 or bh > 0.85:
                    continue
                pose = {}
                for name, kp_i in COCO_INDEX_MAP.items():
                    if kp_i < len(kxy[j]):
                        pose[name] = [
                            round(float(kxy[j][kp_i][0]) / w0, 4),
                            round(float(kxy[j][kp_i][1]) / h0, 4),
                            round(float(kcf[j][kp_i]), 3),
                        ]
                dets.append({
                    "bbox": [float(bxy[j][0]) / w0, float(bxy[j][1]) / h0, float(bxy[j][2]) / w0, float(bxy[j][3]) / h0],
                    "pose": pose,
                })
        frames.append({"t": fno / fps, "dets": dets})

    # Track people across the window by nearest bbox centre.
    tracks: List[Dict[str, object]] = []
    for fi, fd in enumerate(frames):
        used_t: set[int] = set()
        used_d: set[int] = set()
        pairs = []
        for ti, tr in enumerate(tracks):
            lb = tr["last_bbox"]
            lc = ((lb[0] + lb[2]) * 0.5, (lb[1] + lb[3]) * 0.5)  # type: ignore[index]
            for di, d in enumerate(fd["dets"]):  # type: ignore[index]
                db = d["bbox"]
                dc = ((db[0] + db[2]) * 0.5, (db[1] + db[3]) * 0.5)
                dist = float(np.hypot(lc[0] - dc[0], lc[1] - dc[1]))
                if dist < 0.10:
                    pairs.append((dist, ti, di))
        pairs.sort()
        for _dist, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti); used_d.add(di)
            tracks[ti]["frames"][fi] = fd["dets"][di]  # type: ignore[index]
            tracks[ti]["last_bbox"] = fd["dets"][di]["bbox"]  # type: ignore[index]
        for di, d in enumerate(fd["dets"]):  # type: ignore[index]
            if di not in used_d:
                tracks.append({"frames": {fi: d}, "last_bbox": d["bbox"]})

    eff_fps = fps / float(max(1, stride))

    def _hand_peak(tr: Dict[str, object]) -> Tuple[float, float, List[Tuple[float, float]]]:
        """Return (annotated-hand peak speed, all-hand peak speed, annotated wrist series with frame index)."""
        fr_map: Dict[int, dict] = tr["frames"]  # type: ignore[assignment]
        prev = None
        peak_h = 0.0
        peak_all = 0.0
        series: List[Tuple[int, float]] = []
        for fi in sorted(fr_map):
            det = fr_map[fi]
            pose = det["pose"]
            tl = max(0.06, torso_scale(pose))
            w = pose.get(f"{hand}_wrist")
            sp_h = 0.0
            if w and prev is not None and fi == prev[0] + 1:
                sp_h = float(np.hypot(w[0] - prev[1][0], w[1] - prev[1][1])) * eff_fps / tl
            for hh in ("left", "right"):
                ww = pose.get(f"{hh}_wrist")
                if ww and prev is not None and fi == prev[0] + 1:
                    pw = prev[2].get(f"{hh}_wrist") if prev[2] else None
                    if pw:
                        peak_all = max(peak_all, float(np.hypot(ww[0] - pw[0], ww[1] - pw[1])) * eff_fps / tl)
            peak_h = max(peak_h, sp_h)
            series.append((fi, sp_h))
            prev = (fi, w if w else (0.0, 0.0), pose)
        return peak_h, peak_all, series

    scored = []
    for tr in tracks:
        fr_map = tr["frames"]  # type: ignore[assignment]
        if len(fr_map) < max(4, int(0.4 * len(frames))):
            continue
        peak_h, peak_all, _series = _hand_peak(tr)
        scored.append((0.5 * peak_h + 0.5 * peak_all, peak_h, tr))
    scored.sort(key=lambda x: -x[0])
    if len(scored) < 2:
        return None
    two = scored[:2]
    attacker = two[0][2] if two[0][1] >= two[1][1] else two[1][2]
    defender = two[1][2] if attacker is two[0][2] else two[0][2]
    a_map: Dict[int, dict] = attacker["frames"]  # type: ignore[assignment]
    d_map: Dict[int, dict] = defender["frames"]  # type: ignore[assignment]

    steps: List[Dict[str, object]] = []
    for fi, fd in enumerate(frames):
        a = a_map.get(fi)
        d = d_map.get(fi)
        steps.append({"t": float(fd["t"]), "att": (a["pose"] if a else None), "dfd": (d["pose"] if d else None)})
    # Hold the last pose over short gaps so kinematics stay continuous.
    last_a = None
    last_d = None
    for st in steps:
        if st["att"] is None:
            st["att"] = last_a
        else:
            last_a = st["att"]
        if st["dfd"] is None:
            st["dfd"] = last_d
        else:
            last_d = st["dfd"]

    vel_list: List[float] = []
    head_series: List[Optional[Tuple[float, float]]] = []
    guard_series: List[Optional[Tuple[float, float]]] = []
    prev_w = None
    for st in steps:
        ap = st["att"]
        w = ap.get(f"{hand}_wrist") if ap else None
        tl = max(0.06, torso_scale(ap)) if ap else 0.16
        vel = float(np.hypot(w[0] - prev_w[0], w[1] - prev_w[1])) * eff_fps / tl if (w and prev_w) else 0.0
        vel_list.append(vel)
        prev_w = (w[0], w[1]) if w else None
        dp = st["dfd"]
        nose = dp.get("nose") if dp else None
        head_series.append((nose[0], nose[1]) if nose else None)
        if dp:
            pts = [dp.get(k) for k in ("left_wrist", "right_wrist", "left_elbow", "right_elbow")]
            pts = [(p[0], p[1]) for p in pts if p]
            guard_series.append((float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts]))) if pts else None)
        else:
            guard_series.append(None)

    cand = [i for i, st in enumerate(steps) if abs(float(st["t"]) - ts) <= 0.12]
    if not cand:
        cand = list(range(len(steps)))
    best_i = cand[0]
    best_score = 1e9
    for i in cand:
        st = steps[i]
        if not (st["att"] and st["dfd"]):
            continue
        dist = _single_view_distances(st["att"], st["dfd"], hand, head_r_min=config.head_r_min)
        vals = [v for v in (dist.get("glove_to_head"), dist.get("glove_to_body")) if v is not None]
        if vals and min(vals) < best_score:
            best_score = min(vals)
            best_i = i
    st = steps[best_i]
    if not (st["att"] and st["dfd"]):
        return None
    pose_seq = build_pose_sequence(steps, hand, float(st["t"]), eff_fps)
    pose_full = build_full_pose_sequence(steps, hand, float(st["t"]), eff_fps)
    att_pose, dfd_pose = st["att"], st["dfd"]
    hit = check_dual_view_hit(
        att_pose, None, dfd_pose, None, hand, "in_range",
        require_both_views=False, hit_margin=config.hit_margin,
        hit_margin_torso_ratio=config.hit_margin_torso_ratio, head_r_min=config.head_r_min,
    )
    phys = evaluate_impact_physics(
        vel_list, best_i, eff_fps, head_series, float(st["t"]), audio_transients=None,
        target_zone=str(hit["target_zone"]), decel_threshold=config.deceleration_spike_threshold,
        head_snap_threshold=config.head_snap_accel_threshold, audio_z_threshold=config.audio_transient_z_threshold,
    )
    vel_pk = max(vel_list[max(0, best_i - 3): best_i + 1]) if vel_list else 0.0
    w_kp = att_pose.get(f"{hand}_wrist")
    s_kp = att_pose.get(f"{hand}_shoulder")
    e_kp = att_pose.get(f"{hand}_elbow")
    tl = max(0.06, torso_scale(att_pose))
    ext = float(np.hypot(w_kp[0] - s_kp[0], w_kp[1] - s_kp[1])) / tl if (w_kp and s_kp) else 1.0
    elbow = joint_angle_deg(s_kp, e_kp, w_kp) if (w_kp and s_kp and e_kp) else 160.0
    geom = compute_geometry_features(
        att_front=att_pose, att_back=None, dfd_front=dfd_pose, dfd_back=None, hand=hand,
        vel_list=vel_list, rel_idx=best_i, eff_fps=eff_fps, dfd_head_series=head_series,
        dfd_guard_series=guard_series, timestamp_s=float(st["t"]), audio_transients=None,
        front_hit=bool(hit["front_hit"]), back_hit=False, front_conf=1.0, back_conf=0.0,
        cam_b_fallback="single_view", distance_m=float(distance_m), head_r_min=config.head_r_min,
    )
    if vel_pk > config.max_realistic_velocity_torso_per_sec or ext > config.max_realistic_extension:
        return None
    return {
        "peak_velocity": round(float(vel_pk), 2),
        "deceleration": float(phys["deceleration"]),
        "head_snap_accel": float(phys["head_snap_accel"]),
        "audio_peak_z": 0.0,
        "front_hit": bool(hit["front_hit"]),
        "back_hit": False,
        "distance_m": float(distance_m),
        "extension": round(float(ext), 3),
        "elbow_angle": round(float(elbow), 1),
        "view_source": "front",
        "target_zone": str(target_zone),
        "geometry_features": geom,
        "pose_seq": pose_seq,
        "sequence_version": SEQ_VERSION if pose_seq else None,
        "pose_full": pose_full,
        "full_sequence_version": FULL_SEQ_VERSION if pose_full else None,
        "measurement": {
            "contact_frame_time_s": round(float(st["t"]), 3),
            "time_error_s": round(float(st["t"]) - ts, 3),
            "samples": len(steps),
            "single_view": True,
            "audio_measured": False,
        },
    }


def measure_tasks(
    data_root: Path,
    tasks: List[str],
    max_events: int,
    window: float,
    stride: int,
    events: Dict[str, dict],
    force: bool,
) -> None:
    config = PipelineConfig()
    path = Path(config.yolo_pose_model)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise SystemExit(f"pose model missing: {path}")
    config.yolo_pose_model = str(path)
    caps = detect_capabilities()
    use_cuda = caps.get("device") == "cuda"
    pose_model, _ = _load_pose_model(config, use_cuda)

    for task in tasks:
        task_dir = data_root / task
        ann_path = task_dir / "annotations.json"
        video = _find_video(task_dir)
        if not ann_path.exists() or video is None:
            print(f"[{task}] missing annotations/video, skip", flush=True)
            continue
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        tracks = ann[0].get("tracks", []) if isinstance(ann, list) and ann else []
        fps = _video_fps(video)
        done = 0
        t0 = time.time()
        for ti, tr in enumerate(tracks):
            if max_events and done >= max_events:
                break
            parsed = parse_label(str(tr.get("label", "")))
            if parsed is None:
                continue
            hand, outcome, zone = parsed
            frames = sorted(int(sh.get("frame", 0)) for sh in (tr.get("shapes") or []) if isinstance(sh, dict))
            if not frames:
                continue
            contact_frame = frames[-1]
            ts = contact_frame / fps
            key = f"{task}:{ti}:{tr.get('frame')}:{contact_frame}"
            if not force and key in events and events[key].get("features") and (events[key]["features"] or {}).get("pose_full"):
                continue
            best = None
            best_fid = None
            try:
                best = measure_event_single_view(
                    pose_model, video, ts, hand, zone, window, stride, config,
                    device=str(caps.get("device", "cpu")), use_half=bool(config.half_precision and caps.get("device") == "cuda"),
                    distance_m=1.5,
                )
                best_fid = "pair" if best is not None else None
            except Exception:
                best = None
            if best is None:
                events[key] = {
                    "key": key, "task": task, "video": str(video), "track_index": ti,
                    "referee_label": str(tr.get("label")), "outcome": outcome, "zone": zone, "hand": hand,
                    "contact_frame": contact_frame, "timestamp": round(ts, 3), "features": None,
                }
                continue
            events[key] = {
                "key": key, "task": task, "video": str(video), "track_index": ti,
                "referee_label": str(tr.get("label")), "outcome": outcome, "zone": zone, "hand": hand,
                "contact_frame": contact_frame, "timestamp": round(ts, 3), "attacker_candidate": best_fid,
                "features": best,
            }
            done += 1
            if done % 10 == 0:
                save_events(events)
                rate = (time.time() - t0) / max(1, done)
                print(f"[{task}] measured {done} events ({rate:.2f}s/event)", flush=True)
        save_events(events)
        n_task = sum(1 for r in events.values() if r.get("task") == task and r.get("features"))
        print(f"[{task}] done: {done} new, {n_task} usable events for this task", flush=True)


def _rf_loto(X: np.ndarray, y: np.ndarray, groups: np.ndarray, name: str = "rf31_full", base_only: bool = False) -> tuple[dict, dict]:
    preds = np.zeros(len(y), dtype=int)
    per_task: Dict[str, dict] = {}
    for g in np.unique(groups):
        test = groups == g
        train = ~test
        if len(np.unique(y[train])) < 2:
            preds[test] = 2
            continue
        clf = _make_model(name)
        Xtr = X[train][:, : len(fb.BASE_FEATURE_NAMES)] if base_only else X[train]
        Xte = X[test][:, : len(fb.BASE_FEATURE_NAMES)] if base_only else X[test]
        clf.fit(Xtr, y[train])
        preds[test] = clf.predict(Xte)
        per_task[str(g)] = {"n": int(test.sum()), "acc": round(100.0 * float((preds[test] == y[test]).mean()), 1)}
    return _metrics(y, preds), per_task


def evaluate(events: Dict[str, dict]) -> dict:
    rows = [r for r in events.values() if r.get("features")]
    if not rows:
        raise SystemExit("no measured events to evaluate")
    feats = [r["features"] for r in rows]
    X = np.vstack([fb.extract_feature_vector(f) for f in feats])
    y = np.array([OUTCOMES.index(r["outcome"]) for r in rows], dtype=int)
    groups = np.array([r["task"] for r in rows])
    print("\n### Olympic referee-labelled events measured:", len(rows))
    print("  per class:", dict(Counter(OUTCOMES[i] for i in y)))
    print("  per task:", dict(Counter(groups.tolist())))
    report: dict = {"n_events": int(len(rows)), "class_counts": dict(Counter(OUTCOMES[i] for i in y)), "tasks": sorted(set(groups.tolist())), "models": {}}

    m = _metrics(y, np.full(len(y), 2, dtype=int)); _show("Baseline: always missed (referee data)", m); report["models"]["always_missed"] = m
    maj = int(np.bincount(y, minlength=3).argmax())
    m = _metrics(y, np.full(len(y), maj, dtype=int)); _show(f"Baseline: always {OUTCOMES[maj]} (majority class, referee data)", m); report["models"]["always_majority"] = m
    cfg = PipelineConfig()
    m = _metrics(y, _physics_rules(feats, cfg)); _show("Current physics rules (referee data)", m); report["models"]["physics_rules"] = m

    bundle = fb.load_punch_classifier()
    if bundle is not None:
        classes = [str(c) for c in bundle["classes"]]
        preds = []
        for f in feats:
            try:
                p, _ = fb.predict_punch_outcome(bundle, f)
            except Exception:
                p = "missed"
            preds.append(OUTCOMES.index(p) if p in OUTCOMES else 3)
        preds_arr = np.array(preds)
        acc = round(100.0 * float((preds_arr == y).mean()), 1)
        print(f"\n== Production model ({bundle.get('model_label')}, trained on amateur data) zero-shot on referee data ==")
        print(f"  accuracy {acc}% (not_punch predictions counted as errors: {int((preds_arr == 3).sum())})")
        m3 = _metrics(y, np.clip(preds_arr, 0, 2))
        for name in OUTCOMES:
            pc = m3["per_class"][name]
            print("  %-9s P %5.1f%%  R %5.1f%%  n=%d" % (name, pc["precision"], pc["recall"], pc["n"]))
        print("  rows=actual, cols=pred (not_punch folded to missed only for display):")
        for name, row in zip(OUTCOMES, m3["cm"]):
            print("   %-9s %s" % (name, row))
        report["models"]["production_zero_shot"] = {"acc": acc, "not_punch_preds": int((preds_arr == 3).sum()), **m3}

    for label, name, base_only in (("RF all features, leave-one-video-out", "rf31_full", False), ("RF base 12 features, leave-one-video-out", "rf12_base", True)):
        m, per_task = _rf_loto(X, y, groups, name=name, base_only=base_only)
        _show(label + " (referee data)", m)
        print("  per held-out video:", per_task)
        report["models"][name + "_lovo"] = {**m, "per_task": per_task}

    # RF trained on the user's measured amateur labels, tested on referee data (cross-fight)
    latest: dict[tuple[str, str], dict] = {}
    for line in fb.FEEDBACK_JSONL_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            latest[(str(r.get("session_id")), str(r.get("event_id")))] = r
    amateur = [r for r in latest.values() if fb.is_training_eligible(r) and fb._normalize_label(str(r.get("human_label"))) in OUTCOMES]
    if len(amateur) >= 20:
        Xa = np.vstack([fb.extract_feature_vector(r.get("features") or {}) for r in amateur])
        ya = np.array([OUTCOMES.index(fb._normalize_label(str(r.get("human_label")))) for r in amateur], dtype=int)
        clf = _make_model("rf12_base")
        clf.fit(Xa[:, : len(fb.BASE_FEATURE_NAMES)], ya)
        preds = clf.predict(X[:, : len(fb.BASE_FEATURE_NAMES)])
        m = _metrics(y, preds)
        _show(f"RF trained on {len(amateur)} amateur human labels -> tested on referee data (base 12 features)", m)
        report["models"]["amateur_rf12_to_olympic"] = m

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nreport:", REPORT_PATH)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--tasks", default=DEFAULT_TASKS)
    ap.add_argument("--max-events", type=int, default=0, help="max new events per task (0 = all)")
    ap.add_argument("--window", type=float, default=0.30)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    events = load_existing()
    if not args.eval_only:
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
        measure_tasks(Path(args.data_root), tasks, args.max_events, args.window, args.stride, events, args.force)
    evaluate(events)


if __name__ == "__main__":
    main()
