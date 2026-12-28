"""Human-in-the-loop feedback dataset & 4-class ML classifier (landed / blocked / missed / not_punch).

Training rules (dataset v3, 2026-12-27):
  - Only human labels with measured video features are training-eligible.
  - Auto geometry-rule labels (`geometry_rule_v1`) are never used for training.
  - Manual logs with placeholder constants are never used for training.
  - A human false positive is its own class (`not_punch`), not `missed`.
"""

from __future__ import annotations

import json
import pickle
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .pipeline.config import DATA_DIR
from .pipeline.sequence_model import sequence_vector

FEEDBACK_JSONL_PATH = DATA_DIR / "feedback_labels.jsonl"
LEARNED_THRESHOLDS_PATH = DATA_DIR / "learned_thresholds.json"
PUNCH_CLASSIFIER_PATH = DATA_DIR / "punch_classifier.pkl"
MIN_LABELS_TO_TUNE = 20
MIN_PER_CLASS_OUTCOME = 10
DEFAULT_NOT_PUNCH_GATE_THRESHOLD = 0.50

CLASSES: Tuple[str, str, str, str] = ("landed", "blocked", "missed", "not_punch")
OUTCOME_CLASSES: Tuple[str, str, str] = ("landed", "blocked", "missed")
CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
FEATURE_VERSION = 3
BASE_FEATURE_NAMES: Tuple[str, ...] = (
    "peak_velocity",
    "deceleration",
    "head_snap_accel",
    "audio_peak_z",
    "front_hit",
    "back_hit",
    "distance_m",
    "extension",
    "target_zone_head",
    "view_front",
    "view_back",
    "view_fused",
)
GEOMETRY_FEATURE_NAMES: Tuple[str, ...] = (
    "glove_to_head_dist",
    "glove_to_guard_dist",
    "glove_to_body_dist",
    "head_guard_margin",
    "approach_speed",
    "pre_impact_decel",
    "head_disp_post",
    "guard_disp_post",
    "depth_consistency",
    "audio_align_ms",
    "front_vis_conf",
    "back_vis_conf",
    "geo_audio_peak_z",
    "geo_distance_m",
    "agree_both_hit",
    "agree_single_hit",
    "agree_both_miss",
    "agree_front_only",
    "cam_b_fallback",
)
FEATURE_NAMES: Tuple[str, ...] = BASE_FEATURE_NAMES + GEOMETRY_FEATURE_NAMES
MODEL_VERSION_LABEL = f"v{FEATURE_VERSION}-geom{len(FEATURE_NAMES)}-balanced"

_lock = threading.Lock()


def _normalize_label(raw_label: str) -> str:
    """Map a human QA label into one of the 4 canonical ML classes.

    `false_positive` means "this AI event is not a punch", so it maps to `not_punch`
    and never to `missed`.
    """
    lbl = str(raw_label or "missed").strip().lower()
    if lbl == "landed":
        return "landed"
    if lbl == "blocked":
        return "blocked"
    if lbl in ("false_positive", "not_punch", "not_a_punch", "no_punch"):
        return "not_punch"
    return "missed"


def _geometry_dict(features: Dict[str, object]) -> Dict[str, object]:
    """Return the nested geometry feature dict from a stored label row or live feature dict."""
    for key in ("geometry_features", "geometry"):
        geom = features.get(key)
        if isinstance(geom, dict):
            return geom
    return {}


def _num_or(value: object, default: float) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except Exception:
        return default


def is_training_eligible(row: Dict[str, object]) -> bool:
    """True only for human labels that carry measured video features.

    Rejected: auto geometry-rule labels, manual placeholder rows, and rows that
    were never measured (no provenance and manual feature source).
    """
    feat = row.get("features") or {}
    if not isinstance(feat, dict) or not feat:
        return False
    prov = str(row.get("feature_provenance", "") or "").lower()
    if prov.startswith("geometry_rule"):
        return False  # auto label, not human truth
    if prov in ("manual_placeholder", "manual_unmeasured"):
        return False
    view_source = str(feat.get("view_source", "")).lower()
    if view_source == "manual":
        return False
    if str(row.get("action", "")).lower() == "manual_add" and prov != "measured":
        return False
    return True


def extract_feature_vector(features: Dict[str, object]) -> np.ndarray:
    """Encode an event feature dict into the feature vector (base 12 + geometry features)."""
    zone = str(features.get("target_zone", "head")).lower()
    vsrc = str(features.get("view_source", "fused")).lower()
    base = np.asarray([
        float(features.get("peak_velocity", 0.0)),
        float(features.get("deceleration", 0.0)),
        float(features.get("head_snap_accel", 0.0)),
        float(features.get("audio_peak_z", 0.0)),
        float(int(bool(features.get("front_hit", False)))),
        float(int(bool(features.get("back_hit", False)))),
        float(features.get("distance_m", 1.8)),
        float(features.get("extension", 1.0)),
        1.0 if zone == "head" else 0.0,
        1.0 if vsrc == "front" else 0.0,
        1.0 if vsrc == "back" else 0.0,
        1.0 if vsrc not in ("front", "back") else 0.0,
    ], dtype=np.float64)

    geom = _geometry_dict(features)
    has_geom = bool(geom)

    def g(key: str, default: float = -1.0) -> float:
        return _num_or(geom.get(key), default) if has_geom else default

    agreement = str(geom.get("cross_view_agreement", "") or "").lower() if has_geom else ""
    guide = np.asarray([
        g("glove_to_head_dist"),
        g("glove_to_guard_dist"),
        g("glove_to_body_dist"),
        g("head_guard_margin"),
        g("approach_speed", 0.0),
        g("pre_impact_decel", 0.0),
        g("head_disp_post", 0.0),
        g("guard_disp_post", 0.0),
        g("depth_consistency"),
        g("audio_align_ms"),
        g("front_vis_conf", 0.0),
        g("back_vis_conf", 0.0),
        g("audio_peak_z", -1.0),
        g("distance_m"),
        1.0 if agreement == "both_hit" else 0.0,
        1.0 if agreement == "single_hit" else 0.0,
        1.0 if agreement == "both_miss" else 0.0,
        1.0 if agreement.startswith("front_only") else 0.0,
        1.0 if geom.get("cam_b_fallback") is not None else 0.0,
    ], dtype=np.float64)
    return np.concatenate([base, guide])


def append_feedback_label(
    session_id: str,
    event: Dict[str, object],
    human_label: str,  # "landed" | "blocked" | "missed" | "false_positive"
    action: str,       # "verify" | "edit" | "delete" | "manual_add"
    jsonl_path: Optional[Path] = None,
    measured_features: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Append one QA label to feedback_labels.jsonl with its measured features.

    measured_features: feature dict measured from the video for this event
    (see app.measured_features). When given, it replaces placeholder values and
    the row is stored with feature_provenance='measured'.
    """
    path = jsonl_path or FEEDBACK_JSONL_PATH
    phys = event.get("physics") or {}
    if not isinstance(phys, dict):
        phys = {}
    src: Dict[str, object] = measured_features if isinstance(measured_features, dict) else event
    geom = src.get("geometry_features")
    geom_dict = dict(geom) if isinstance(geom, dict) else {}
    is_manual = (
        str(src.get("view_source", "")).lower() == "manual"
        or str(src.get("source", "")).lower() == "human"
    )
    if measured_features is not None:
        provenance = "measured"
    else:
        provenance = str(event.get("feature_provenance") or ("manual_placeholder" if is_manual else "measured"))

    def _pf(key: str, default: float = 0.0) -> float:
        if measured_features is not None:
            try:
                return float(src.get(key, default))  # type: ignore[arg-type]
            except Exception:
                return default
        if key in phys:
            try:
                return float(phys[key])  # type: ignore[arg-type]
            except Exception:
                return default
        try:
            return float(event.get(key, default))  # type: ignore[arg-type]
        except Exception:
            return default

    ai_outcome = str(
        event.get("outcome")
        or ("landed" if event.get("landed") else ("blocked" if event.get("blocked") else "missed"))
    )
    record: Dict[str, object] = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "event_id": event.get("id"),
        "timestamp": event.get("timestamp"),
        "action": action,
        "human_label": human_label,
        "label_class": _normalize_label(human_label),
        "ai_outcome": ai_outcome,
        "ai_landed": bool(event.get("landed", False)),
        "ai_blocked": bool(event.get("blocked", False)),
        "feature_version": FEATURE_VERSION,
        "feature_provenance": provenance,
        "features": {
            "peak_velocity": _pf("peak_velocity"),
            "deceleration": _pf("deceleration"),
            "head_snap_accel": _pf("head_snap_accel"),
            "audio_peak_z": _pf("audio_peak_z"),
            "front_hit": int(bool(_pf("front_hit"))),
            "back_hit": int(bool(_pf("back_hit"))),
            "distance_m": _pf("distance_m"),
            "extension": _pf("extension"),
            "view_source": str(src.get("view_source", "fused")),
            "target_zone": str(src.get("target_zone", "head")),
            "geometry_features": geom_dict,
            "pose_seq": src.get("pose_seq") if isinstance(src.get("pose_seq"), dict) else None,
            "pose_full": src.get("pose_full") if isinstance(src.get("pose_full"), dict) else None,
        },
    }
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    return record


def load_feedback_labels(jsonl_path: Optional[Path] = None) -> List[Dict[str, object]]:
    path = jsonl_path or FEEDBACK_JSONL_PATH
    if not path.exists():
        return []
    rows: List[Dict[str, object]] = []
    with _lock:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def get_feedback_status(
    jsonl_path: Optional[Path] = None,
    thresholds_path: Optional[Path] = None,
    model_path: Optional[Path] = None,
) -> Dict[str, object]:
    rows = load_feedback_labels(jsonl_path)
    latest: Dict[str, Dict[str, object]] = {}
    for r in rows:
        latest[f"{r.get('session_id')}:{r.get('event_id')}"] = r

    raw_counts: Dict[str, int] = {"landed": 0, "blocked": 0, "missed": 0, "false_positive": 0, "not_punch": 0}
    class_counts: Dict[str, int] = {c: 0 for c in CLASSES}
    for r in latest.values():
        lbl = str(r.get("human_label", ""))
        if lbl in raw_counts:
            raw_counts[lbl] += 1
        class_counts[_normalize_label(lbl)] += 1

    total = len(latest)
    thr_p = thresholds_path or LEARNED_THRESHOLDS_PATH
    mdl_p = model_path or PUNCH_CLASSIFIER_PATH

    learned: Optional[Dict[str, object]] = None
    if thr_p.exists():
        try:
            learned = json.loads(thr_p.read_text(encoding="utf-8"))
        except Exception:
            learned = None

    model_bundle = load_punch_classifier(mdl_p)
    model_info: Optional[Dict[str, object]] = None
    if model_bundle is not None:
        fnames = model_bundle.get("feature_names") or []
        model_info = {
            "model_label": model_bundle.get("model_label"),
            "feature_version": model_bundle.get("feature_version"),
            "feature_count": len(fnames) if isinstance(fnames, list) else 0,
            "engine": model_bundle.get("engine"),
            "cv_accuracy_pct": model_bundle.get("cv_accuracy_pct"),
            "trained_at": model_bundle.get("trained_at"),
            "sequence_model": bool(model_bundle.get("seq_model") is not None),
            "seq_cv_macro_f1_pct": model_bundle.get("seq_cv_macro_f1_pct"),
        }

    trainable_rows = [r for r in latest.values() if is_training_eligible(r)]
    trainable = len(trainable_rows)
    trainable_class_counts: Dict[str, int] = {c: 0 for c in CLASSES}
    for r in trainable_rows:
        trainable_class_counts[_normalize_label(str(r.get("human_label", "")))] += 1
    auto_excluded = sum(
        1 for r in latest.values() if str(r.get("feature_provenance", "") or "").lower().startswith("geometry_rule")
    )
    outcome_min = min(trainable_class_counts[c] for c in OUTCOME_CLASSES)
    return {
        "total_labels": total,
        "trainable_labels": trainable,
        "excluded_placeholders": total - trainable,
        "auto_labels_excluded": auto_excluded,
        "trainable_class_counts": trainable_class_counts,
        "min_per_class": MIN_PER_CLASS_OUTCOME,
        "raw_records": len(rows),
        "min_required": MIN_LABELS_TO_TUNE,
        "ready_to_tune": (total >= MIN_LABELS_TO_TUNE and trainable >= MIN_LABELS_TO_TUNE and outcome_min >= MIN_PER_CLASS_OUTCOME),
        "counts": raw_counts,
        "class_counts": class_counts,
        "model_ready": mdl_p.exists(),
        "model_label": (model_info or {}).get("model_label") or MODEL_VERSION_LABEL,
        "model_info": model_info,
        "model_path": str(mdl_p),
        "jsonl_path": str(jsonl_path or FEEDBACK_JSONL_PATH),
        "learned_thresholds": learned,
    }


def _softmax(z: np.ndarray) -> np.ndarray:
    z_shift = z - z.max(axis=1, keepdims=True)
    e = np.exp(np.clip(z_shift, -30.0, 30.0))
    return e / (e.sum(axis=1, keepdims=True) + 1e-12)


class NumpySoftmaxClassifier:
    """Pure-NumPy L2-regularized 3-class softmax logistic regression (picklable)."""

    def __init__(self, reg: float = 0.25, lr: float = 0.35, steps: int = 700) -> None:
        self.reg = reg
        self.lr = lr
        self.steps = steps
        self.mean: np.ndarray = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        self.std: np.ndarray = np.ones(len(FEATURE_NAMES), dtype=np.float64)
        self.W: np.ndarray = np.zeros((len(FEATURE_NAMES), len(CLASSES)), dtype=np.float64)
        self.b: np.ndarray = np.zeros(len(CLASSES), dtype=np.float64)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpySoftmaxClassifier":
        n, d = X.shape
        k = len(CLASSES)
        self.mean = X.mean(axis=0)
        self.std = np.where(X.std(axis=0) < 1e-6, 1.0, X.std(axis=0))
        Xn = (X - self.mean) / self.std

        self.W = np.zeros((d, k), dtype=np.float64)
        self.b = np.zeros(k, dtype=np.float64)
        Y = np.eye(k, dtype=np.float64)[y]

        # Inverse-frequency sample weights so imbalanced landed/blocked/missed classes train fairly
        counts = np.bincount(y, minlength=k).astype(np.float64)
        cls_w = np.where(counts > 0, n / (k * np.maximum(1.0, counts)), 0.0)
        sw = cls_w[y][:, None]

        denom = max(1.0, float(sw.sum()))
        for _ in range(self.steps):
            P = _softmax(Xn @ self.W + self.b)
            diff = (P - Y) * sw
            gW = (Xn.T @ diff) / denom + (self.reg / n) * self.W
            gb = diff.sum(axis=0) / denom
            self.W -= self.lr * gW
            self.b -= self.lr * gb
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xn = (X - self.mean) / self.std
        return _softmax(Xn @ self.W + self.b)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    k = len(CLASSES)
    cm = np.zeros((k, k), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        cm[int(yt), int(yp)] += 1

    per_class: Dict[str, Dict[str, object]] = {}
    for i, name in enumerate(CLASSES):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        support = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[name] = {
            "precision": round(prec * 100.0, 1),
            "recall": round(rec * 100.0, 1),
            "f1": round(f1 * 100.0, 1),
            "support": support,
        }

    overall_acc = float((y_true == y_pred).mean()) if len(y_true) > 0 else 0.0
    return {
        "overall_accuracy_pct": round(overall_acc * 100.0, 1),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "labels": list(CLASSES),
    }


def _stratified_folds(y: np.ndarray, n_splits: int = 5, seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    folds: List[List[int]] = [[] for _ in range(n_splits)]
    for cls in range(len(CLASSES)):
        idxs = np.where(y == cls)[0].copy()
        rng.shuffle(idxs)
        for j, idx in enumerate(idxs):
            folds[j % n_splits].append(int(idx))
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    all_idx = set(range(len(y)))
    for i in range(n_splits):
        val = np.asarray(sorted(folds[i]), dtype=int)
        if len(val) == 0:
            continue
        trn = np.asarray(sorted(all_idx - set(folds[i])), dtype=int)
        splits.append((trn, val))
    return splits


def _try_sklearn_rf(X: np.ndarray, y: np.ndarray, seed: int = 42):
    """Use scikit-learn RandomForestClassifier if installed; else return None."""
    try:
        from sklearn.ensemble import RandomForestClassifier  # type: ignore
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=-1)
        clf.fit(X, y)
        return clf
    except Exception:
        return None


def _fit_fold_model(X: np.ndarray, y: np.ndarray) -> Tuple[object, str, int]:
    """Fit on the base-12 features only (geometry features added noise on human data).

    Returns (model, engine_name, n_features_used).
    """
    n_base = len(BASE_FEATURE_NAMES)
    sk = _try_sklearn_rf(X[:, :n_base], y)
    if sk is not None:
        return sk, "sklearn_random_forest", n_base
    return NumpySoftmaxClassifier().fit(X, y), "numpy_softmax_logreg", X.shape[1]


def tune_thresholds_from_feedback(
    current_defaults: Dict[str, float],
    jsonl_path: Optional[Path] = None,
    thresholds_path: Optional[Path] = None,
    model_path: Optional[Path] = None,
) -> Dict[str, object]:
    """
    Train & cross-validate a 3-class ML classifier (landed / blocked / missed) from
    feedback_labels.jsonl, save the model to punch_classifier.pkl, and also update
    interpretable fallback thresholds in learned_thresholds.json.
    """
    thr_p = thresholds_path or LEARNED_THRESHOLDS_PATH
    mdl_p = model_path or PUNCH_CLASSIFIER_PATH
    rows = load_feedback_labels(jsonl_path)
    latest: Dict[str, Dict[str, object]] = {}
    for r in rows:
        latest[f"{r.get('session_id')}:{r.get('event_id')}"] = r

    all_samples = list(latest.values())
    samples = [s for s in all_samples if is_training_eligible(s)]
    excluded_placeholders = len(all_samples) - len(samples)
    auto_excluded = sum(
        1 for s in all_samples if str(s.get("feature_provenance", "") or "").lower().startswith("geometry_rule")
    )
    sample_classes = Counter(_normalize_label(str(s.get("human_label", "missed"))) for s in samples)
    outcome_counts = {c: int(sample_classes.get(c, 0)) for c in OUTCOME_CLASSES}
    if len(samples) < MIN_LABELS_TO_TUNE or any(v < MIN_PER_CLASS_OUTCOME for v in outcome_counts.values()):
        return {
            "ok": False,
            "error": (
                f"Need at least {MIN_LABELS_TO_TUNE} human-measured labels and {MIN_PER_CLASS_OUTCOME} each of "
                f"landed / blocked / missed. Now: trainable={len(samples)}, outcome counts={outcome_counts}, "
                f"not_punch={int(sample_classes.get('not_punch', 0))}. Auto geometry labels "
                f"({auto_excluded}) and placeholder rows are not used for training."
            ),
            "total_labels": len(samples),
            "trainable_labels": len(samples),
            "excluded_placeholders": excluded_placeholders,
            "auto_labels_excluded": auto_excluded,
            "outcome_counts": outcome_counts,
            "min_required": MIN_LABELS_TO_TUNE,
            "min_per_class": MIN_PER_CLASS_OUTCOME,
        }

    X = np.vstack([extract_feature_vector(s.get("features") or {}) for s in samples])  # type: ignore[arg-type]
    y = np.asarray([CLASS_TO_IDX[_normalize_label(str(s.get("human_label", "missed")))] for s in samples], dtype=int)

    # 1. Stratified K-Fold cross-validation (robust honest generalization metrics)
    class_counts = np.bincount(y, minlength=len(CLASSES))
    present_min = int(class_counts[class_counts > 0].min()) if np.any(class_counts > 0) else 2
    n_splits = max(2, min(5, present_min))
    splits = _stratified_folds(y, n_splits=n_splits)

    oof_pred = np.zeros_like(y)
    engine_name = "numpy_softmax_logreg"
    n_feat = len(FEATURE_NAMES)
    for trn_idx, val_idx in splits:
        fold_clf, engine_name, n_feat = _fit_fold_model(X[trn_idx], y[trn_idx])
        oof_pred[val_idx] = fold_clf.predict(X[val_idx][:, :n_feat])  # type: ignore[attr-defined]

    cv_metrics = _compute_metrics(y, oof_pred)
    # Outcome-only CV: punch rows only (landed / blocked / missed). The not_punch rows are
    # easy to spot and must not inflate the accuracy shown to the user.
    out_mask = y != CLASS_TO_IDX["not_punch"]
    cv_out = cv_metrics["overall_accuracy_pct"] if not bool(out_mask.any()) else round(float((oof_pred[out_mask] == y[out_mask]).mean()) * 100.0, 1)
    out_f1s = [float(cv_metrics["per_class"][c]["f1"]) / 100.0 for c in OUTCOME_CLASSES]
    cv_out_macro_f1 = round(float(np.mean(out_f1s)) * 100.0, 1)

    # 2. Fit final model on all labeled samples & persist punch_classifier.pkl
    final_clf, engine_name, n_feat = _fit_fold_model(X, y)
    final_pred = final_clf.predict(X[:, :n_feat])  # type: ignore[attr-defined]
    train_acc = round(float((final_pred[out_mask] == y[out_mask]).mean()) * 100.0, 1) if bool(out_mask.any()) else round(float((final_pred == y).mean()) * 100.0, 1)
    feature_names = list(BASE_FEATURE_NAMES) if n_feat == len(BASE_FEATURE_NAMES) else list(FEATURE_NAMES)
    tune_label = f"v{FEATURE_VERSION}-base{n_feat}-tuned-{'rf' if 'random_forest' in engine_name else 'logreg'}"

    # 2b. Split models: binary punch-vs-not_punch gate (all rows) + 3-class outcome model
    #     (punch rows only). On the same folds, the punch-only model predicts outcome better
    #     than the 4-class model. The legacy 4-class model stays in the bundle as fallback.
    outcome_model = None
    gate_model = None
    gate_probs = None
    split_cv_out = cv_out
    split_cv_f1 = cv_out_macro_f1
    split_per_class: Dict[str, Dict[str, float]] = {}
    split_confusion: List[List[int]] = []
    gate_cv_precision: Optional[float] = None
    gate_cv_recall: Optional[float] = None
    split_train_acc = train_acc
    outcome_feature_names = feature_names
    gate_feature_names = feature_names
    if "random_forest" in engine_name and bool(out_mask.any()):
        y_punch = out_mask.astype(int)
        y_out = y[out_mask]
        outcome_idx = np.where(out_mask)[0]
        # Own stratified folds per task: the gate is binary (all rows), the outcome
        # model is 3-class (real punch rows only).
        gate_folds = _stratified_folds(y_punch, n_splits=n_splits)
        if not gate_folds:
            gate_folds = [(np.arange(len(y_punch)), np.array([], dtype=int))]
        oof_gate = np.zeros(len(y_punch), dtype=int)
        for trn_idx, val_idx in gate_folds:
            if len(val_idx) == 0:
                continue
            if len(np.unique(y_punch[trn_idx])) >= 2:
                gclf, _ge, nf_g = _fit_fold_model(X[trn_idx], y_punch[trn_idx])
                oof_gate[val_idx] = gclf.predict(X[val_idx][:, :nf_g])  # type: ignore[attr-defined]
            else:
                oof_gate[val_idx] = 1
        y_out_counts = np.bincount(y_out, minlength=len(OUTCOME_CLASSES))
        n_out_splits = max(2, min(5, int(y_out_counts[y_out_counts > 0].min())))
        oof_split = np.zeros(len(y_out), dtype=int)
        for trn_idx, val_idx in _stratified_folds(y_out, n_splits=n_out_splits):
            if len(val_idx) == 0:
                continue
            if len(np.unique(y_out[trn_idx])) < 2:
                oof_split[val_idx] = 0
                continue
            oclf, _oe, nf_o = _fit_fold_model(X[outcome_idx[trn_idx]], y_out[trn_idx])
            oof_split[val_idx] = oclf.predict(X[outcome_idx[val_idx]][:, :nf_o])  # type: ignore[attr-defined]
        split_cv_out = round(float((oof_split == y_out).mean()) * 100.0, 1)
        f1s: List[float] = []
        for ci, cname in enumerate(OUTCOME_CLASSES):
            tp = int(((oof_split == ci) & (y_out == ci)).sum())
            fp = int(((oof_split == ci) & (y_out != ci)).sum())
            fn = int(((oof_split != ci) & (y_out == ci)).sum())
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
            f1s.append(f1)
            split_per_class[cname] = {
                "precision": round(prec * 100.0, 1),
                "recall": round(rec * 100.0, 1),
                "f1": round(f1 * 100.0, 1),
                "support": int((y_out == ci).sum()),
            }
        split_cv_f1 = round(float(np.mean(f1s)) * 100.0, 1)
        split_confusion = [[int(((y_out == i) & (oof_split == j)).sum()) for j in range(3)] for i in range(3)]
        gate_tp = int(((oof_gate == 1) & (y_punch == 1)).sum())
        gate_kept = int((oof_gate == 1).sum())
        gate_cv_recall = round(gate_tp / max(1, int(y_punch.sum())) * 100.0, 1)
        gate_cv_precision = round(gate_tp / max(1, gate_kept) * 100.0, 1)
        gate_probs = {"precision_pct": gate_cv_precision, "recall_pct": gate_cv_recall, "kept": gate_kept, "real_punches": int(y_punch.sum())}
        outcome_model, outcome_engine, nf_o = _fit_fold_model(X[outcome_idx], y_out)
        gate_model, gate_engine, nf_g = _fit_fold_model(X, y_punch)
        outcome_feature_names = list(BASE_FEATURE_NAMES) if nf_o == len(BASE_FEATURE_NAMES) else list(FEATURE_NAMES)
        gate_feature_names = list(BASE_FEATURE_NAMES) if nf_g == len(BASE_FEATURE_NAMES) else list(FEATURE_NAMES)
        split_train_acc = round(float((outcome_model.predict(X[outcome_idx][:, :nf_o]) == y_out).mean()) * 100.0, 1)  # type: ignore[attr-defined]

    model_bundle = {
        "version": 2,
        "feature_version": FEATURE_VERSION,
        "model_label": tune_label,
        "feature_count": n_feat,
        "engine": engine_name,
        "training_scope": "human_measured_only",
        "auto_labels_excluded": True,
        "classes": list(CLASSES),
        "feature_names": feature_names,
        "model": final_clf,
        "outcome_model": outcome_model,
        "outcome_classes": list(OUTCOME_CLASSES),
        "outcome_feature_names": outcome_feature_names,
        "gate_model": gate_model,
        "gate_classes": [0, 1],
        "gate_feature_names": gate_feature_names,
        "gate_cv": gate_probs,
        "cv_accuracy_pct": split_cv_out,
        "cv_macro_f1_pct": split_cv_f1,
        "four_class_cv_outcome_accuracy_pct": cv_out,
        "gate_cv_precision_pct": gate_cv_precision,
        "gate_cv_recall_pct": gate_cv_recall,
        "all_class_cv_accuracy_pct": cv_metrics["overall_accuracy_pct"],
        "train_accuracy_pct": split_train_acc,
        "n_train_rows": int(len(y)),
        "class_counts": {CLASSES[i]: int(class_counts[i]) for i in range(len(CLASSES))},
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    with _lock:
        mdl_p.parent.mkdir(parents=True, exist_ok=True)
        backup_dir = mdl_p.parent / "backups"
        backup_dir.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        if mdl_p.exists():
            try:
                import shutil
                shutil.copy2(mdl_p, backup_dir / f"{mdl_p.stem}.{stamp}{mdl_p.suffix}")
            except Exception:
                pass
        with open(mdl_p, "wb") as fh:
            pickle.dump(model_bundle, fh)

    # 3. Also grid-search interpretable physical fallback thresholds for learned_thresholds.json
    #    (only real punch outcomes: landed vs not-landed; not_punch rows are excluded here)
    mask3 = y != CLASS_TO_IDX["not_punch"]
    X3 = X[mask3]
    y_bin = (y[mask3] == CLASS_TO_IDX["landed"]).astype(np.float64)
    best_acc = -1.0
    best_thr = dict(current_defaults)
    for vel_thr in (2.5, 3.1, 3.8, 4.5):
        for decel_thr in (14.0, 18.0, 24.0, 32.0):
            for snap_thr in (2.5, 3.5, 4.8, 6.0):
                for audio_thr in (2.0, 2.5, 3.5):
                    overlap = (X3[:, 4] + X3[:, 5]) >= 1.0
                    in_range = X3[:, 6] <= 2.2
                    vel_ok = (X3[:, 0] >= vel_thr) & (X3[:, 0] <= 28.0)
                    decel_ok = X3[:, 1] >= decel_thr
                    corr = (X3[:, 2] >= snap_thr) | (X3[:, 3] >= audio_thr)
                    pred = (overlap & in_range & vel_ok & decel_ok & corr).astype(np.float64)
                    acc = float((pred == y_bin).mean())
                    if acc > best_acc:
                        best_acc = acc
                        best_thr = {
                            "velocity_threshold_torso_per_sec": vel_thr,
                            "deceleration_spike_threshold": decel_thr,
                            "head_snap_accel_threshold": snap_thr,
                            "audio_transient_z_threshold": audio_thr,
                        }

    old_pred = (
        ((X3[:, 4] + X3[:, 5]) >= 1.0)
        & (X3[:, 6] <= 2.2)
        & (X3[:, 0] >= current_defaults["velocity_threshold_torso_per_sec"])
        & (X3[:, 0] <= 28.0)
        & (X3[:, 1] >= current_defaults["deceleration_spike_threshold"])
        & ((X3[:, 2] >= current_defaults["head_snap_accel_threshold"]) | (X3[:, 3] >= current_defaults["audio_transient_z_threshold"]))
    ).astype(np.float64)
    old_acc = round(float((old_pred == y_bin).mean()) * 100.0, 1) if len(y_bin) else 0.0

    ready_for_rerun = bool(
        float(split_cv_out) >= 70.0
        and len(samples) >= MIN_LABELS_TO_TUNE
        and min(outcome_counts.values()) >= MIN_PER_CLASS_OUTCOME
    )

    payload: Dict[str, object] = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "model_label": tune_label,
        "engine": engine_name,
        "model_path": str(mdl_p),
        "total_labels": len(samples),
        "trainable_labels": len(samples),
        "excluded_placeholders": excluded_placeholders,
        "auto_labels_excluded": auto_excluded,
        "training_scope": "human_measured_only",
        "feature_version": FEATURE_VERSION,
        "feature_count": n_feat,
        "class_counts": {CLASSES[i]: int(class_counts[i]) for i in range(len(CLASSES))},
        "outcome_counts": outcome_counts,
        "cv_folds": n_splits,
        "overall_accuracy_pct": cv_out,
        "macro_f1_pct": cv_out_macro_f1,
        "all_class_accuracy_pct": cv_metrics["overall_accuracy_pct"],
        "train_accuracy_pct": split_train_acc,
        "per_class": cv_metrics["per_class"],
        "confusion_matrix": cv_metrics["confusion_matrix"],
        "labels": cv_metrics["labels"],
        "outcome_model_cv_accuracy_pct": split_cv_out,
        "outcome_model_cv_macro_f1_pct": split_cv_f1,
        "outcome_model_per_class": split_per_class,
        "outcome_model_confusion_matrix": split_confusion,
        "outcome_model_labels": list(OUTCOME_CLASSES),
        "four_class_cv_outcome_accuracy_pct": cv_out,
        "gate_cv_precision_pct": gate_cv_precision,
        "gate_cv_recall_pct": gate_cv_recall,
        "ready_for_rerun": ready_for_rerun,
        "old_thresholds": current_defaults,
        "new_thresholds": best_thr,
        "old_accuracy_pct": old_acc,
        "new_accuracy_pct": round(best_acc * 100.0, 1),
    }
    with _lock:
        thr_p.parent.mkdir(parents=True, exist_ok=True)
        thr_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return {"ok": True, **payload}


def load_punch_classifier(model_path: Optional[Path] = None) -> Optional[Dict[str, object]]:
    """Load saved punch_classifier.pkl bundle if available, returning None on missing/corrupt."""
    path = model_path or PUNCH_CLASSIFIER_PATH
    if not path.exists():
        return None
    try:
        with open(path, "rb") as fh:
            bundle = pickle.load(fh)
        if isinstance(bundle, dict) and "model" in bundle and "classes" in bundle:
            return bundle
    except Exception:
        return None
    return None


def _model_input(
    bundle: Dict[str, object], features: Dict[str, object]
) -> Tuple[np.ndarray, object, np.ndarray]:
    """Slice the full feature vector to the width the bundle was trained on."""
    x_full = extract_feature_vector(features)
    model = bundle["model"]
    feat_names = bundle.get("feature_names")
    if isinstance(feat_names, list) and len(feat_names) == len(FEATURE_NAMES):
        x = x_full.reshape(1, -1)
    elif isinstance(feat_names, list) and len(feat_names) == len(BASE_FEATURE_NAMES):
        # Legacy v1 bundle trained on the base 12 features only
        x = x_full[:len(BASE_FEATURE_NAMES)].reshape(1, -1)
    else:
        expected = int(getattr(model, "n_features_in_", x_full.shape[0]))
        x = x_full[:expected].reshape(1, -1)
    return x, model, x_full


def _sliced_probs(
    model: object,
    feat_names: object,
    classes: List[str],
    x_full: np.ndarray,
) -> Optional[np.ndarray]:
    """Class-aligned probabilities for one model; None if it has no predict_proba."""
    if not hasattr(model, "predict_proba"):
        return None
    if isinstance(feat_names, list) and len(feat_names) == len(FEATURE_NAMES):
        x = x_full.reshape(1, -1)
    elif isinstance(feat_names, list) and len(feat_names) == len(BASE_FEATURE_NAMES):
        x = x_full[:len(BASE_FEATURE_NAMES)].reshape(1, -1)
    else:
        expected = int(getattr(model, "n_features_in_", x_full.shape[0]))
        x = x_full[:expected].reshape(1, -1)
    probs = np.asarray(model.predict_proba(x)[0], dtype=float)  # type: ignore[attr-defined]
    model_cls = [str(c) for c in getattr(model, "classes_", classes)]
    targets = [str(c) for c in classes]
    if len(model_cls) == len(targets) and all(c.lstrip("-").isdigit() for c in model_cls):
        # Integer-encoded model classes (0..K-1) are already in target order.
        return probs
    return np.asarray([float(probs[model_cls.index(c)]) if c in model_cls else 0.0 for c in targets], dtype=float)


def _apply_seq_blend(
    bundle: Dict[str, object], features: Dict[str, object], three: np.ndarray, total_mass: float
) -> np.ndarray:
    """Blend the optional pose-sequence model into 3 outcome probabilities.

    The returned 3 probabilities always sum to `total_mass` (= P(punch)).
    """
    seq_model = bundle.get("seq_model")
    if seq_model is not None and hasattr(seq_model, "predict_proba"):
        vec = sequence_vector(features)
        if vec is not None:
            try:
                sp = np.asarray(seq_model.predict_proba(vec.reshape(1, -1))[0], dtype=float)  # type: ignore[attr-defined]
                s_cls = [str(c) for c in (bundle.get("seq_classes") or OUTCOME_CLASSES)]
                s_three = np.asarray([float(sp[s_cls.index(c)]) if c in s_cls else 0.0 for c in OUTCOME_CLASSES], dtype=float)
                w = float(bundle.get("seq_weight", 0.5))
                main3 = three / (three.sum() + 1e-12)
                blended = (1.0 - w) * main3 + w * (s_three / (s_three.sum() + 1e-12))
                blended = blended / (blended.sum() + 1e-12)
                return blended * float(total_mass)
            except Exception:
                pass
    return three / (three.sum() + 1e-12) * float(total_mass)


def _outcome_probabilities(
    bundle: Dict[str, object], features: Dict[str, object]
) -> Tuple[Optional[np.ndarray], Optional[float]]:
    """Return (3 outcome probabilities, P(not_punch) or None); (None, None) if no predict_proba."""
    x_full = extract_feature_vector(features)
    outcome_model = bundle.get("outcome_model")
    if outcome_model is not None:
        # Split bundle: outcome model is 3-class (trained on real punches only); the
        # binary gate model gives P(punch). Outcome probabilities are scaled by P(punch).
        three = _sliced_probs(
            outcome_model,
            bundle.get("outcome_feature_names") or bundle.get("feature_names"),
            list(bundle.get("outcome_classes") or OUTCOME_CLASSES),
            x_full,
        )
        if three is None:
            return None, None
        p_punch = 1.0
        gate_model = bundle.get("gate_model")
        if gate_model is not None:
            g = _sliced_probs(
                gate_model,
                bundle.get("gate_feature_names") or bundle.get("feature_names"),
                ["0", "1"],
                x_full,
            )
            if g is not None:
                p_punch = float(np.clip(g[1], 0.0, 1.0))
        three = three / (three.sum() + 1e-12)
        three = _apply_seq_blend(bundle, features, three, p_punch)
        return three, float(1.0 - p_punch)
    # Legacy single-model bundle (4-class, or 3-class without a gate).
    classes = [str(c) for c in bundle["classes"]]  # type: ignore[arg-type]
    raw = _sliced_probs(bundle["model"], bundle.get("feature_names"), classes, x_full)
    if raw is None:
        return None, None
    three = np.asarray([float(raw[classes.index(c)]) if c in classes else 0.0 for c in OUTCOME_CLASSES], dtype=float)
    p_np: Optional[float] = float(raw[classes.index("not_punch")]) if "not_punch" in classes else None
    total_mass = 1.0 - p_np if p_np is not None else 1.0
    three = _apply_seq_blend(bundle, features, three, total_mass)
    return three, p_np


def predict_punch_gate(
    bundle: Dict[str, object],
    features: Dict[str, object],
    threshold: float = DEFAULT_NOT_PUNCH_GATE_THRESHOLD,
) -> Tuple[bool, float]:
    """Punch vs no-punch gate for live AI candidate events.

    Returns (keep, p_punch). P(punch) = 1 - P(not_punch) from a 4-class bundle.
    Bundles without a `not_punch` class keep every candidate.
    """
    three, p_np = _outcome_probabilities(bundle, features)
    if three is None or p_np is None:
        return True, 1.0
    p_punch = float(np.clip(three.sum(), 0.0, 1.0))
    return bool(p_punch >= float(threshold)), round(p_punch, 3)


def predict_punch_outcome(
    bundle: Dict[str, object],
    features: Dict[str, object],
    allow_not_punch: bool = True,
) -> Tuple[str, float]:
    """
    Predict punch outcome ('landed' | 'blocked' | 'missed'; 4-class bundles can also
    say 'not_punch') and confidence score (0..1) from a loaded punch_classifier.pkl bundle.

    Set allow_not_punch=False for the live pipeline, where event existence is already
    decided by the detector and an outcome class is required.
    """
    three, p_np = _outcome_probabilities(bundle, features)
    if three is not None:
        if p_np is not None and allow_not_punch:
            dist = np.asarray([three[0], three[1], three[2], p_np], dtype=float)
            names = list(OUTCOME_CLASSES) + ["not_punch"]
            idx = int(np.argmax(dist))
            return names[idx], round(float(np.clip(dist[idx], 0.0, 0.99)), 3)
        idx = int(np.argmax(three))
        return OUTCOME_CLASSES[idx], round(float(np.clip(three[idx], 0.0, 0.99)), 3)
    # Model without predict_proba (plain classifier): class-index prediction.
    x, model, _x_full = _model_input(bundle, features)
    classes = list(bundle["classes"])  # type: ignore[arg-type]
    idx = int(model.predict(x)[0])  # type: ignore[attr-defined]
    if not allow_not_punch and str(classes[idx]) == "not_punch":
        return "missed", 0.5
    return str(classes[idx]), 0.8
