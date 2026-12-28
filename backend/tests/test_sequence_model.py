"""Tests for pose-sequence features and sequence blending in predict_punch_outcome."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import feedback as fb  # noqa: E402
from app.pipeline.sequence_model import (  # noqa: E402
    SEQ_CHANNELS,
    SEQ_DIM,
    SEQ_LEN,
    SEQ_VERSION,
    build_pose_sequence,
    sequence_vector,
)


def _pose(shift: float = 0.0) -> dict:
    return {
        "nose": [0.55, 0.30], "left_shoulder": [0.40, 0.38], "right_shoulder": [0.44, 0.38],
        "left_hip": [0.40, 0.50], "right_hip": [0.44, 0.50],
        "left_wrist": [0.52 + shift, 0.33], "right_wrist": [0.42, 0.36],
        "left_elbow": [0.48, 0.36], "right_elbow": [0.40, 0.40],
    }


def _steps() -> list:
    steps = []
    for i in range(25):
        t = i / 30.0
        shift = 0.06 if i < 12 else (-0.02 if i > 12 else 0.0)
        steps.append({"t": t, "att": _pose(shift), "dfd": _pose(0.0)})
    return steps


def test_build_sequence_shape_and_values() -> None:
    steps = _steps()
    contact = 12 / 30.0
    seq = build_pose_sequence(steps, "left", contact, 30.0)
    assert seq is not None
    assert seq["version"] == SEQ_VERSION
    assert seq["n"] == SEQ_LEN
    assert seq["channels"] == list(SEQ_CHANNELS)
    assert len(seq["frames"]) == SEQ_LEN and all(len(r) == len(SEQ_CHANNELS) for r in seq["frames"])
    vec = sequence_vector({"pose_seq": seq})
    assert vec is not None and vec.shape == (SEQ_DIM,)
    assert np.all(np.isfinite(vec))
    # wrist_x must dip at contact (index 6) relative to the start (index 0)
    wx = [r[0] for r in seq["frames"]]
    assert wx[6] < wx[0] - 0.3, (wx[0], wx[6])
    # wrist speed peaks before contact
    sp = [r[3] for r in seq["frames"]]
    assert max(sp) > 1.0


def test_sequence_missing_and_gaps() -> None:
    assert build_pose_sequence([], "left", 1.0, 30.0) is None
    assert build_pose_sequence(_steps(), "left", 100.0, 30.0) is None  # window far outside
    # missing defender poses still give a vector (interpolated / zero-filled)
    steps = [{"t": s["t"], "att": s["att"], "dfd": None} for s in _steps()]
    seq = build_pose_sequence(steps, "left", 12 / 30.0, 30.0)
    assert seq is not None
    vec = sequence_vector({"pose_seq": seq})
    assert vec is not None and np.all(np.isfinite(vec))
    assert sequence_vector({}) is None
    assert sequence_vector({"pose_seq": {"version": 99, "channels": list(SEQ_CHANNELS), "frames": seq["frames"]}}) is None


def test_blend_changes_prediction_only_with_sequence() -> None:
    class FixedModel:
        classes_ = np.array([0, 1, 2, 3])

        def predict_proba(self, X):
            return np.tile(np.array([[0.15, 0.15, 0.60, 0.10]]), (len(X), 1))

    class SeqModel:
        classes_ = np.array([0, 1, 2])

        def predict_proba(self, X):
            return np.tile(np.array([[0.95, 0.03, 0.02]]), (len(X), 1))

    bundle = {
        "model": FixedModel(), "classes": list(fb.CLASSES),
        "feature_names": list(fb.BASE_FEATURE_NAMES),
    }
    feats = {"peak_velocity": 6.0, "deceleration": 20.0, "head_snap_accel": 5.0, "front_hit": 1,
             "extension": 1.0, "distance_m": 1.4, "target_zone": "head", "view_source": "front"}
    p0, c0 = fb.predict_punch_outcome(bundle, feats, allow_not_punch=False)
    assert p0 == "missed" and 0.0 <= c0 <= 1.0
    seq = build_pose_sequence(_steps(), "left", 0.4, 30.0)
    assert seq is not None
    bundle["seq_model"] = SeqModel()
    bundle["seq_classes"] = ["landed", "blocked", "missed"]
    bundle["seq_weight"] = 0.7
    p1, c1 = fb.predict_punch_outcome(bundle, {**feats, "pose_seq": seq}, allow_not_punch=False)
    assert p1 == "landed" and 0.0 <= c1 <= 1.0
    # without pose_seq the sequence model is ignored
    p2, _ = fb.predict_punch_outcome(bundle, feats, allow_not_punch=False)
    assert p2 == "missed"
    # allow_not_punch keeps the not_punch class available from the main model
    bundle["seq_weight"] = 0.0
    p3, _ = fb.predict_punch_outcome(bundle, {**feats, "pose_seq": seq}, allow_not_punch=True)
    assert p3 in ("landed", "blocked", "missed", "not_punch")


if __name__ == "__main__":
    test_build_sequence_shape_and_values()
    test_sequence_missing_and_gaps()
    test_blend_changes_prediction_only_with_sequence()
    print("ALL SEQUENCE MODEL TESTS PASSED")
