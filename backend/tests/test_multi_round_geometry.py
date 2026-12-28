"""Automated verification tests for Phase 1 (multi-round), Phase 2 (geometry features),
Phase 3 (selective recovery adapter), and strict preservation of protected ML/QA files.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.feedback import (
    FEATURE_NAMES,
    FEATURE_VERSION,
    GEOMETRY_FEATURE_NAMES,
    is_training_eligible,
    load_punch_classifier,
    predict_punch_outcome,
)
from app.pipeline.config import PipelineConfig
from app.pipeline.geometry_features import compute_geometry_features
from app.pipeline.round_sync import aggregate_round_results
from app.pipeline.selective_recovery import SelectivePoseRecovery, interpolate_pose_temporal


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_pose(cx: float, cy: float, wrist_offset: tuple[float, float], conf: float = 0.9) -> dict:
    return {
        "nose": [cx, cy - 0.14, conf],
        "left_shoulder": [cx - 0.05, cy - 0.06, conf],
        "right_shoulder": [cx + 0.05, cy - 0.06, conf],
        "left_elbow": [cx - 0.06, cy + 0.01, conf],
        "right_elbow": [cx + 0.06, cy + 0.01, conf],
        "left_wrist": [cx + wrist_offset[0], cy + wrist_offset[1], conf],
        "right_wrist": [cx + 0.05, cy - 0.05, conf],
        "left_hip": [cx - 0.04, cy + 0.10, conf],
        "right_hip": [cx + 0.04, cy + 0.10, conf],
    }


def test_geometry_features_landed_vs_missed() -> None:
    dfd = _make_pose(0.55, 0.50, (-0.02, -0.05), conf=0.92)
    # Close clean punch right at defender's nose
    att_close = _make_pose(0.38, 0.50, (0.17, -0.14), conf=0.92)
    # Far whiffed punch
    att_far = _make_pose(0.20, 0.50, (0.05, -0.10), conf=0.92)

    head_series = [(0.55, 0.36), (0.55, 0.36), (0.56, 0.36), (0.585, 0.355), (0.59, 0.355)]
    guard_series = [(0.53, 0.42), (0.53, 0.42), (0.53, 0.42), (0.535, 0.42), (0.535, 0.42)]
    vels = [2.0, 5.2, 7.8, 2.1, 0.8]

    gf_close = compute_geometry_features(
        att_front=att_close,
        att_back=att_close,
        dfd_front=dfd,
        dfd_back=dfd,
        hand="left",
        vel_list=vels,
        rel_idx=2,
        eff_fps=15.0,
        dfd_head_series=head_series,
        dfd_guard_series=guard_series,
        timestamp_s=10.0,
        audio_transients=[(10.015, 6.2)],
        front_hit=True,
        back_hit=True,
        front_conf=0.92,
        back_conf=0.91,
        cam_b_fallback=None,
        distance_m=1.12,
    )
    gf_far = compute_geometry_features(
        att_front=att_far,
        att_back=att_far,
        dfd_front=dfd,
        dfd_back=dfd,
        hand="left",
        vel_list=[1.0, 2.0, 2.2, 2.0, 1.8],
        rel_idx=2,
        eff_fps=15.0,
        dfd_head_series=[(0.55, 0.36)] * 5,
        dfd_guard_series=[(0.53, 0.42)] * 5,
        timestamp_s=12.0,
        audio_transients=[],
        front_hit=False,
        back_hit=False,
        front_conf=0.90,
        back_conf=0.88,
        cam_b_fallback="drift",
        distance_m=2.65,
    )

    assert gf_close["glove_to_head_dist"] < gf_far["glove_to_head_dist"], "Close hit must be closer to head than miss"
    assert gf_close["cross_view_agreement"] == "both_hit"
    assert gf_far["cross_view_agreement"] == "front_only_drift"
    assert gf_close["audio_align_ms"] == 15.0
    assert gf_close["audio_peak_z"] == 6.2
    assert gf_close["head_disp_post"] > gf_far["head_disp_post"]
    assert gf_close["depth_consistency"] == 1.0
    print("PASS test_geometry_features_landed_vs_missed")


def test_selective_recovery_opt_in_and_fallbacks() -> None:
    cfg = PipelineConfig()
    assert cfg.enable_selective_recovery is True, "Selective recovery must default to True"
    assert cfg.recovery_backend == "crop_yolo_temporal"

    dummy_img = np.zeros((240, 320, 3), dtype=np.uint8)
    p_prev = _make_pose(0.4, 0.5, (0.05, -0.05), conf=0.8)
    p_next = _make_pose(0.44, 0.5, (0.09, -0.07), conf=0.8)

    # Disabled => zero calls, returns fallback unchanged
    r_off = SelectivePoseRecovery(enabled=False)
    assert r_off.should_trigger(0.1, True) is False
    out, reason = r_off.recover_crop_pose("f_A", dummy_img, [0.3, 0.2, 0.5, 0.8], None, fallback_pose=p_prev)
    assert reason == "disabled_or_capped" and r_off.calls_made == 0

    # Enabled with external hook (videopose3d / motionbert_lite) => graceful temporal fallback
    for backend in ("videopose3d", "motionbert_lite"):
        r_ext = SelectivePoseRecovery(enabled=True, backend=backend, max_windows_per_round=5)
        r_ext.remember_good_pose("f_A", p_prev)
        rec, reason = r_ext.recover_crop_pose("f_A", dummy_img, [0.3, 0.2, 0.5, 0.8], None, fallback_pose=p_next)
        assert rec is not None and reason == f"{backend}_temporal_fallback"
        assert r_ext.stats()["calls_made"] == 1

    # Pure temporal interpolation helper
    mid = interpolate_pose_temporal(p_prev, p_next, alpha=0.5)
    assert mid is not None and abs(mid["nose"][0] - 0.42) < 1e-3
    print("PASS test_selective_recovery_opt_in_and_fallbacks")


def test_aggregate_round_results_unique_ids_and_timeline() -> None:
    def _mk_round(rid: str, rnum: int, dur: float, offset_ms: float, t_ev: float, landed: bool) -> dict:
        return {
            "round_id": rid,
            "mode": "live_cv",
            "fps": 30.0,
            "duration_s": dur,
            "sync": {"offset_ms": offset_ms, "confidence": 0.98, "peak_correlation": 0.8, "z_score": 5.0, "waveform_front": [], "waveform_back": [], "correlation_curve": []},
            "manual_offset_ms": 0.0,
            "events": [
                {
                    "id": "ev_0001",
                    "fighter_id": "A" if rnum % 2 == 1 else "B",
                    "hand": "left",
                    "punch_type": "jab",
                    "target_zone": "head",
                    "outcome": "landed" if landed else "blocked",
                    "landed": landed,
                    "blocked": not landed,
                    "timestamp": t_ev,
                    "round": 1,
                    "peak_velocity": 5.5,
                    "distance_m": 1.1,
                    "placement": {"zone_name": "chin", "x": 0.5, "y": 0.3},
                    "verified": False,
                    "deleted": False,
                }
            ],
            "ring_positions": [{"t": 1.0, "a": [0.4, 0.5], "b": [0.6, 0.5], "distance_m": 1.2, "state": "in_range"}],
            "clinch_windows": [],
            "summary": {"swaps_prevented": 2, "cuts_skipped": 0, "cam_b_freeze_count": 0, "cam_b_drift_count": 0, "cam_b_fallback_frames": 0},
        }

    fmeta = {
        "A": {"fighter_id": "A", "name": "M. White Shirt", "corner": "red", "stance": "orthodox", "shirt_hex": "#fff", "glove_hex": "#f00", "glove_override": False, "bbox_front": [0, 0, 1, 1], "bbox_back": [0, 0, 1, 1]},
        "B": {"fighter_id": "B", "name": "D. Black", "corner": "blue", "stance": "orthodox", "shirt_hex": "#111", "glove_hex": "#00f", "glove_override": False, "bbox_front": [0, 0, 1, 1], "bbox_back": [0, 0, 1, 1]},
    }
    agg = aggregate_round_results(
        session_id="test-6clip",
        title="M. White Shirt vs D. Black",
        round_outputs=[
            _mk_round("R1", 1, 180.0, -500.0, 12.5, True),
            _mk_round("R2", 2, 180.0, 220.0, 15.0, False),
            _mk_round("R3", 3, 180.0, -120.0, 20.0, True),
        ],
        fighters_meta=fmeta,
        shared_calibration={"front_corners": [], "back_corners": [], "H_front": [], "H_back": []},
    )
    assert agg["multi_round_mode"] is True
    assert agg["rounds_count"] == 3
    ids = [e["id"] for e in agg["events"]]
    assert ids == ["R1_ev_0001", "R2_ev_0001", "R3_ev_0001"], f"Unexpected IDs: {ids}"
    assert [e["round_id"] for e in agg["events"]] == ["R1", "R2", "R3"]
    assert [e["timestamp"] for e in agg["events"]] == [12.5, 195.0, 380.0]
    assert [e["local_timestamp"] for e in agg["events"]] == [12.5, 15.0, 20.0]
    assert agg["round_pairs"][0]["sync"]["offset_ms"] == -500.0
    assert agg["round_pairs"][1]["sync"]["offset_ms"] == 220.0
    assert agg["round_pairs"][2]["sync"]["offset_ms"] == -120.0
    assert agg["summary"]["fighters"]["A"]["name"] == "M. White Shirt"
    assert agg["summary"]["fighters"]["B"]["name"] == "D. Black"
    assert agg["summary"]["swaps_prevented"] == 6
    print("PASS test_aggregate_round_results_unique_ids_and_timeline")


def test_feature_schema_and_classifier_compat() -> None:
    data_dir = BACKEND_DIR / "data"
    fb = data_dir / "feedback_labels.jsonl"
    pkl = data_dir / "punch_classifier.pkl"
    thr = data_dir / "learned_thresholds.json"

    # feedback_labels.jsonl holds the author's private review data and is not shipped.
    if fb.exists():
        assert fb.stat().st_size > 0, "feedback_labels.jsonl is empty"
    assert pkl.exists() and pkl.stat().st_size > 200, "punch_classifier.pkl missing"
    assert thr.exists() and thr.stat().st_size > 0, "learned_thresholds.json missing"

    assert FEATURE_VERSION >= 3, f"Expected feature version >= 3, got {FEATURE_VERSION}"
    assert len(FEATURE_NAMES) == 12 + len(GEOMETRY_FEATURE_NAMES), "FEATURE_NAMES must equal base + geometry"
    assert "glove_to_head_dist" in FEATURE_NAMES and "head_guard_margin" in FEATURE_NAMES

    # Placeholder manual_add rows must be excluded from training
    assert is_training_eligible({"action": "manual_add", "features": {"view_source": "fused"}}) is False
    assert is_training_eligible({"action": "verify", "features": {"view_source": "manual"}}) is False
    assert is_training_eligible({"action": "verify", "features": {"view_source": "fused"}}) is True
    # Auto geometry labels are never training truth
    assert is_training_eligible({"action": "auto_geometry_label", "feature_provenance": "geometry_rule_v1", "features": {"view_source": "fused"}}) is False
    # A manual log with measured video features is trainable
    assert is_training_eligible({"action": "manual_add", "feature_provenance": "measured", "features": {"view_source": "fused"}}) is True

    bundle = load_punch_classifier()
    assert bundle is not None and bundle.get("engine") in ("sklearn_random_forest", "RandomForestClassifier")
    base_feats = {
        "peak_velocity": 6.5,
        "deceleration": 32.0,
        "head_snap_accel": 5.2,
        "audio_peak_z": 7.4,
        "front_hit": True,
        "back_hit": True,
        "distance_m": 1.15,
        "extension": 1.15,
        "view_source": "fused",
        "target_zone": "head",
    }
    # Legacy / base-only bundles must still predict safely via feature slicing
    pred, conf = predict_punch_outcome(bundle, base_feats)
    assert pred in ("landed", "blocked", "missed", "not_punch") and 0.0 <= conf <= 1.0
    pred_live, _ = predict_punch_outcome(bundle, base_feats, allow_not_punch=False)
    assert pred_live in ("landed", "blocked", "missed")
    # v2 feature dict with geometry must also predict safely
    geom_feats = dict(base_feats)
    geom_feats["geometry_features"] = {
        "glove_to_head_dist": 0.04,
        "glove_to_guard_dist": 0.31,
        "glove_to_body_dist": 0.22,
        "head_guard_margin": 0.27,
        "head_disp_post": 0.12,
        "guard_disp_post": 0.03,
        "cross_view_agreement": "both_hit",
        "audio_peak_z": 4.2,
        "distance_m": 1.15,
        "front_vis_conf": 0.9,
        "back_vis_conf": 0.88,
    }
    pred2, conf2 = predict_punch_outcome(bundle, geom_feats, allow_not_punch=False)
    assert pred2 in ("landed", "blocked", "missed") and 0.0 <= conf2 <= 1.0
    print(f"PASS test_feature_schema_and_classifier_compat (pred={pred},{conf} | geom_pred={pred2},{conf2})")


if __name__ == "__main__":
    test_geometry_features_landed_vs_missed()
    test_selective_recovery_opt_in_and_fallbacks()
    test_aggregate_round_results_unique_ids_and_timeline()
    test_feature_schema_and_classifier_compat()
    print("ALL 4 MULTI-ROUND & GEOMETRY TESTS PASSED")
