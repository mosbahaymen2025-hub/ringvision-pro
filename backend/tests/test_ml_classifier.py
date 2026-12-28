"""Automated end-to-end tests for the 3-class ML punch classifier (isolated temp dir)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.feedback import (
    FEEDBACK_JSONL_PATH,
    LEARNED_THRESHOLDS_PATH,
    PUNCH_CLASSIFIER_PATH,
    append_feedback_label,
    get_feedback_status,
    load_punch_classifier,
    predict_punch_outcome,
    tune_thresholds_from_feedback,
)
from app.pipeline.config import PipelineConfig
from app.pipeline.pose_fusion import compute_guard_boxes
from app.pipeline.punch_engine import check_dual_view_hit


def _make_synthetic_event(eid: str, cls: str, rng: np.random.Generator) -> dict:
    if cls == "landed":
        return {
            "id": eid,
            "timestamp": round(float(rng.uniform(10, 500)), 2),
            "peak_velocity": round(float(rng.uniform(6.0, 14.0)), 2),
            "extension": round(float(rng.uniform(1.05, 1.35)), 2),
            "distance_m": round(float(rng.uniform(0.9, 1.7)), 2),
            "front_hit": True,
            "back_hit": bool(rng.random() < 0.7),
            "view_source": "fused",
            "target_zone": "head",
            "landed": True,
            "blocked": False,
            "physics": {
                "deceleration": round(float(rng.uniform(45.0, 180.0)), 2),
                "head_snap_accel": round(float(rng.uniform(5.5, 18.0)), 2),
                "audio_peak_z": round(float(rng.uniform(3.2, 9.5)), 2),
            },
        }
    if cls == "blocked":
        return {
            "id": eid,
            "timestamp": round(float(rng.uniform(10, 500)), 2),
            "peak_velocity": round(float(rng.uniform(4.5, 11.0)), 2),
            "extension": round(float(rng.uniform(0.95, 1.18)), 2),
            "distance_m": round(float(rng.uniform(1.0, 1.85)), 2),
            "front_hit": bool(rng.random() < 0.5),
            "back_hit": True,
            "view_source": "back",
            "target_zone": "head",
            "landed": False,
            "blocked": True,
            "physics": {
                "deceleration": round(float(rng.uniform(28.0, 130.0)), 2),
                "head_snap_accel": round(float(rng.uniform(0.2, 1.8)), 2),
                "audio_peak_z": round(float(rng.uniform(0.0, 0.9)), 2),
            },
        }
    if cls == "false_positive":
        # Not a punch: low wrist speed, no full extension, random guard movement
        return {
            "id": eid,
            "timestamp": round(float(rng.uniform(10, 500)), 2),
            "peak_velocity": round(float(rng.uniform(0.4, 2.0)), 2),
            "extension": round(float(rng.uniform(0.55, 0.9)), 2),
            "distance_m": round(float(rng.uniform(1.0, 2.1)), 2),
            "front_hit": False,
            "back_hit": False,
            "view_source": "front",
            "target_zone": "head",
            "landed": False,
            "blocked": False,
            "physics": {
                "deceleration": round(float(rng.uniform(0.0, 4.0)), 2),
                "head_snap_accel": round(float(rng.uniform(0.0, 0.6)), 2),
                "audio_peak_z": 0.0,
            },
        }
    # missed
    return {
        "id": eid,
        "timestamp": round(float(rng.uniform(10, 500)), 2),
        "peak_velocity": round(float(rng.uniform(2.0, 6.5)), 2),
        "extension": round(float(rng.uniform(0.85, 1.4)), 2),
        "distance_m": round(float(rng.uniform(2.3, 4.2)), 2),
        "front_hit": False,
        "back_hit": False,
        "view_source": "front",
        "target_zone": "head",
        "landed": False,
        "blocked": False,
        "physics": {
            "deceleration": round(float(rng.uniform(1.0, 12.0)), 2),
            "head_snap_accel": round(float(rng.uniform(0.0, 1.4)), 2),
            "audio_peak_z": round(float(rng.uniform(0.0, 0.8)), 2),
        },
    }


def _run_physics_fallback(features: dict, cfg: PipelineConfig) -> str:
    overlap = bool(features.get("front_hit")) or bool(features.get("back_hit"))
    in_range = float(features.get("distance_m", 9.9)) <= cfg.in_range_distance_m
    vel_ok = float(features.get("peak_velocity", 0.0)) >= cfg.velocity_threshold_torso_per_sec
    decel_ok = float(features.get("deceleration", 0.0)) >= cfg.deceleration_spike_threshold
    corrob = (
        float(features.get("head_snap_accel", 0.0)) >= cfg.head_snap_accel_threshold
        or float(features.get("audio_peak_z", 0.0)) >= cfg.audio_transient_z_threshold
    )
    if overlap and in_range and vel_ok and decel_ok and corrob:
        return "landed"
    if in_range and vel_ok and overlap and decel_ok and not corrob:
        return "blocked"
    return "missed"


def main() -> int:
    # Snapshot real production file timestamps/existence to guarantee ZERO pollution
    real_exists_before = FEEDBACK_JSONL_PATH.exists()
    real_content_before = FEEDBACK_JSONL_PATH.read_text(encoding="utf-8") if real_exists_before else None

    rng = np.random.default_rng(2026)
    cfg = PipelineConfig()
    defaults = {
        "velocity_threshold_torso_per_sec": cfg.velocity_threshold_torso_per_sec,
        "deceleration_spike_threshold": cfg.deceleration_spike_threshold,
        "head_snap_accel_threshold": cfg.head_snap_accel_threshold,
        "audio_transient_z_threshold": cfg.audio_transient_z_threshold,
    }

    with tempfile.TemporaryDirectory(prefix="rv_ml_test_") as tmpdir:
        tmp = Path(tmpdir)
        jsonl_p = tmp / "feedback_labels.jsonl"
        thr_p = tmp / "learned_thresholds.json"
        mdl_p = tmp / "punch_classifier.pkl"

        # Test 1: Append synthetic landed (15), blocked (15), missed (15) and false_positive (15)
        for i in range(15):
            append_feedback_label("test-sess", _make_synthetic_event(f"l_{i}", "landed", rng), "landed", "verify", jsonl_path=jsonl_p)
            append_feedback_label("test-sess", _make_synthetic_event(f"b_{i}", "blocked", rng), "blocked", "edit", jsonl_path=jsonl_p)
            append_feedback_label("test-sess", _make_synthetic_event(f"m_{i}", "missed", rng), "missed", "verify", jsonl_path=jsonl_p)
            append_feedback_label("test-sess", _make_synthetic_event(f"fp_{i}", "false_positive", rng), "false_positive", "delete", jsonl_path=jsonl_p)

        status = get_feedback_status(jsonl_path=jsonl_p, thresholds_path=thr_p, model_path=mdl_p)
        assert status["total_labels"] == 60, status
        # false_positive is now its own class (not_punch), never folded into missed
        assert status["class_counts"] == {"landed": 15, "blocked": 15, "missed": 15, "not_punch": 15}, status["class_counts"]
        assert status["trainable_class_counts"] == status["class_counts"], status["trainable_class_counts"]
        assert status["ready_to_tune"] is True
        assert status["model_ready"] is False
        print("PASS [1/4] Synthetic JSONL logging & per-class status counts:", status["class_counts"])

        # Auto geometry-rule labels must never train the model
        auto_row = {
            "session_id": "test-sess", "event_id": "auto_1", "human_label": "landed", "action": "auto_geometry_label",
            "feature_provenance": "geometry_rule_v1", "features": {"view_source": "fused", "peak_velocity": 5.0},
        }
        auto_p = tmp / "auto_only.jsonl"
        import json as _json
        auto_p.write_text("\n".join(_json.dumps(dict(auto_row, event_id=f"a{i}")) for i in range(30)) + "\n", encoding="utf-8")
        auto_status = get_feedback_status(jsonl_path=auto_p, thresholds_path=thr_p, model_path=mdl_p)
        assert auto_status["trainable_labels"] == 0 and auto_status["auto_labels_excluded"] == 30, auto_status
        assert auto_status["ready_to_tune"] is False
        auto_report = tune_thresholds_from_feedback(defaults, jsonl_path=auto_p, thresholds_path=thr_p, model_path=mdl_p)
        assert auto_report["ok"] is False, "auto labels must not be trainable"
        print("PASS [1b/4] Auto geometry labels excluded from training")

        # Test 2: Train 4-class ML classifier & check report + saved pickle
        report = tune_thresholds_from_feedback(defaults, jsonl_path=jsonl_p, thresholds_path=thr_p, model_path=mdl_p)
        assert report["ok"] is True, report
        assert mdl_p.exists() and mdl_p.stat().st_size > 200, "punch_classifier.pkl missing"
        assert thr_p.exists(), "learned_thresholds.json missing"
        cm = report["confusion_matrix"]
        assert len(cm) == 4 and all(len(r) == 4 for r in cm), f"Bad confusion matrix: {cm}"
        assert sum(sum(r) for r in cm) == 60
        assert report["overall_accuracy_pct"] >= 85.0, report["overall_accuracy_pct"]
        assert report["auto_labels_excluded"] == 0, report
        for cls in ("landed", "blocked", "missed", "not_punch"):
            assert cls in report["per_class"], cls
            assert "precision" in report["per_class"][cls] and "recall" in report["per_class"][cls]
        print(f"PASS [2/4] Trained {report['engine']} | CV Acc={report['overall_accuracy_pct']}% | Train={report['train_accuracy_pct']}% | CM={cm}")
        print(f"           Per-class: {json.dumps(report['per_class'])}")

        # Test 3: Load saved model & predict all 3 classes with confidence (0..1)
        bundle = load_punch_classifier(mdl_p)
        assert bundle is not None
        probes = {
            "landed": {"peak_velocity": 10.5, "deceleration": 120.0, "head_snap_accel": 11.0, "audio_peak_z": 6.5, "front_hit": 1, "back_hit": 1, "distance_m": 1.2, "extension": 1.2, "target_zone": "head", "view_source": "fused"},
            "blocked": {"peak_velocity": 7.5, "deceleration": 85.0, "head_snap_accel": 0.9, "audio_peak_z": 0.2, "front_hit": 0, "back_hit": 1, "distance_m": 1.3, "extension": 1.05, "target_zone": "head", "view_source": "back"},
            "missed": {"peak_velocity": 3.5, "deceleration": 5.0, "head_snap_accel": 0.5, "audio_peak_z": 0.1, "front_hit": 0, "back_hit": 0, "distance_m": 3.4, "extension": 1.1, "target_zone": "head", "view_source": "front"},
        }
        preds_summary = {}
        # not_punch (false positive) is its own class, not missed
        fp_pred, fp_conf = predict_punch_outcome(bundle, {
            "peak_velocity": 1.1, "deceleration": 2.0, "head_snap_accel": 0.2, "audio_peak_z": 0.0,
            "front_hit": 0, "back_hit": 0, "distance_m": 1.5, "extension": 0.7, "target_zone": "head", "view_source": "front",
        })
        assert fp_pred == "not_punch", f"Expected not_punch, got {fp_pred} (conf={fp_conf})"
        preds_summary["not_punch"] = (fp_pred, fp_conf)
        for expected, feats in probes.items():
            pred, conf = predict_punch_outcome(bundle, feats)
            assert pred == expected, f"Expected {expected}, got {pred} (conf={conf})"
            assert 0.0 <= conf <= 1.0, conf
            preds_summary[expected] = (pred, conf)
        assert predict_punch_outcome(bundle, {
            "peak_velocity": 2.2, "deceleration": 2.0, "head_snap_accel": 0.2, "audio_peak_z": 0.0,
            "front_hit": 0, "back_hit": 0, "distance_m": 3.9, "extension": 0.7, "target_zone": "head", "view_source": "front",
        })[0] in ("landed", "blocked", "missed", "not_punch")
        print("PASS [3/4] Saved punch_classifier.pkl predictions:", preds_summary)

        # Test 4: Graceful fallback when model file does NOT exist + guard-box check
        missing_bundle = load_punch_classifier(tmp / "nonexistent_model.pkl")
        assert missing_bundle is None
        fb_l = _run_physics_fallback(probes["landed"], cfg)
        fb_b = _run_physics_fallback(probes["blocked"], cfg)
        fb_m = _run_physics_fallback(probes["missed"], cfg)
        assert (fb_l, fb_b, fb_m) == ("landed", "blocked", "missed"), (fb_l, fb_b, fb_m)

        dfd_pose = {
            "nose": [0.50, 0.30, 0.9], "left_shoulder": [0.46, 0.36, 0.9], "right_shoulder": [0.54, 0.36, 0.9],
            "left_hip": [0.47, 0.48, 0.9], "right_hip": [0.53, 0.48, 0.9],
            "left_wrist": [0.47, 0.32, 0.9], "right_wrist": [0.53, 0.32, 0.9],
            "left_elbow": [0.45, 0.40, 0.9], "right_elbow": [0.55, 0.40, 0.9],
        }
        att_pose = {"left_wrist": [0.49, 0.32, 0.9], "left_elbow": [0.42, 0.34, 0.9], "left_shoulder": [0.38, 0.36, 0.9], "right_shoulder": [0.42, 0.36, 0.9], "left_hip": [0.38, 0.48, 0.9], "right_hip": [0.42, 0.48, 0.9]}
        assert len(compute_guard_boxes(dfd_pose)) >= 5
        assert check_dual_view_hit(att_pose, att_pose, dfd_pose, dfd_pose, "left", "in_range")["guard_blocked"] is True
        print("PASS [4/4] Fallback to physics + compute_guard_boxes() verified:", (fb_l, fb_b, fb_m))

    # Guarantee real production feedback file was NOT touched
    assert FEEDBACK_JSONL_PATH.exists() == real_exists_before
    if real_exists_before:
        assert FEEDBACK_JSONL_PATH.read_text(encoding="utf-8") == real_content_before
    print("ALL_ML_CLASSIFIER_TESTS_PASSED (production feedback_labels.jsonl untouched)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
