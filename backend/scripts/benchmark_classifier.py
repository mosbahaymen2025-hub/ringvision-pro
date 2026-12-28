"""Before-vs-after 5-fold CV benchmark on the cleaned, trainable feedback label set.

Before: current base 12 features (peak_velocity, deceleration, head_snap, audio, hits, distance, extension, zone, view).
After:  base 12 + geometry features from geometry_features.py.
Both use the same stratified folds (seed 42) and the same RandomForestClassifier
(120 trees, max_depth=6, class_weight="balanced").
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.feedback import (  # noqa: E402
    BASE_FEATURE_NAMES,
    CLASS_TO_IDX,
    CLASSES,
    FEATURE_NAMES,
    FEATURE_VERSION,
    _compute_metrics,
    _fit_fold_model,
    _normalize_label,
    _stratified_folds,
    extract_feature_vector,
    is_training_eligible,
    load_feedback_labels,
)

REPORT_PATH = BACKEND_DIR / "data" / "classifier_benchmark.json"


def run_cv(X: np.ndarray, y: np.ndarray, splits: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[Dict[str, object], str]:
    oof_pred = np.zeros_like(y)
    engine = "unknown"
    for trn_idx, val_idx in splits:
        fold_clf, engine = _fit_fold_model(X[trn_idx], y[trn_idx])
        oof_pred[val_idx] = fold_clf.predict(X[val_idx])  # type: ignore[attr-defined]
    return _compute_metrics(y, oof_pred), engine


def main() -> int:
    rows = load_feedback_labels()
    latest: Dict[str, Dict[str, object]] = {}
    for r in rows:
        latest[f"{r.get('session_id')}:{r.get('event_id')}"] = r

    all_rows = list(latest.values())
    trainable = [r for r in all_rows if is_training_eligible(r)]
    excluded = len(all_rows) - len(trainable)

    X_full = np.vstack([extract_feature_vector(s.get("features") or {}) for s in trainable])  # type: ignore[arg-type]
    y = np.asarray(
        [CLASS_TO_IDX[_normalize_label(str(s.get("human_label", "missed")))] for s in trainable],
        dtype=int,
    )

    class_counts = {CLASSES[i]: int(np.sum(y == i)) for i in range(len(CLASSES))}
    geom_rows = sum(
        1
        for s in trainable
        if isinstance((s.get("features") or {}).get("geometry_features"), dict)  # type: ignore[union-attr]
        and (s.get("features") or {}).get("geometry_features")  # type: ignore[union-attr]
    )
    session_counts: Dict[str, int] = {}
    for s in trainable:
        sid = str(s.get("session_id"))
        session_counts[sid] = session_counts.get(sid, 0) + 1

    present_min = int(min(c for c in class_counts.values() if c > 0))
    n_splits = max(2, min(5, present_min))
    splits = _stratified_folds(y, n_splits=n_splits, seed=42)

    X_before = X_full[:, : len(BASE_FEATURE_NAMES)]
    X_after = X_full

    before_metrics, before_engine = run_cv(X_before, y, splits)
    after_metrics, after_engine = run_cv(X_after, y, splits)

    report: Dict[str, object] = {
        "feature_version": FEATURE_VERSION,
        "feature_counts": {"before": len(BASE_FEATURE_NAMES), "after": len(FEATURE_NAMES)},
        "dataset": {
            "total_labeled_rows": len(all_rows),
            "trainable_rows": len(trainable),
            "excluded_placeholder_rows": excluded,
            "rows_with_geometry_features": geom_rows,
            "session_counts": session_counts,
            "class_counts": class_counts,
        },
        "cv_folds": n_splits,
        "cv_seed": 42,
        "before": {
            "label": "12 base features + class_weight=balanced",
            "engine": before_engine,
            **before_metrics,
        },
        "after": {
            "label": "12 base + geometry features + class_weight=balanced",
            "engine": after_engine,
            **after_metrics,
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== Dataset ===")
    print(json.dumps(report["dataset"], indent=2))
    print(f"Feature counts: before={len(BASE_FEATURE_NAMES)} after={len(FEATURE_NAMES)} | folds={n_splits}")
    for key in ("before", "after"):
        m = report[key]  # type: ignore[assignment]
        print(f"\n=== {key.upper()}: {m['label']} ({m['engine']}) ===")  # type: ignore[index]
        print(f"Overall accuracy: {m['overall_accuracy_pct']}%")  # type: ignore[index]
        print(f"{'class':<8} {'precision':>9} {'recall':>7} {'f1':>6} {'support':>8}")
        for cls in CLASSES:
            pc = m["per_class"][cls]  # type: ignore[index]
            print(f"{cls:<8} {pc['precision']:>9} {pc['recall']:>7} {pc['f1']:>6} {pc['support']:>8}")
        print(f"Confusion matrix ({CLASSES}): {m['confusion_matrix']}")  # type: ignore[index]
    print(f"\nSaved report to {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
