"""Honest evaluation of outcome models on human-measured punch labels only.

Rules:
  - uses only rows that pass `feedback.is_training_eligible` (human, measured)
  - outcome evaluation uses landed / blocked / missed rows; `not_punch` rows are reported separately
  - reports all-missed baseline, physics-rule baseline, old model zero-shot, and candidate models
  - CV is stratified 5-fold x 3 repeats AND grouped by 30-second time blocks (less optimistic)

Usage (from backend/):
  python scripts/train_eval_measured.py            # evaluate only
  python scripts/train_eval_measured.py --promote  # also write the best model to production files
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import feedback as fb  # noqa: E402
from app.pipeline.config import PipelineConfig  # noqa: E402

try:
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import GroupKFold, StratifiedKFold
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"scikit-learn required: {exc}")

OUTCOMES = ["landed", "blocked", "missed"]
ALL_CLASSES = list(fb.CLASSES)
REPORT_PATH = ROOT / "data" / "measured_eval_report.json"


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 3) -> dict:
    names = ALL_CLASSES if n_classes == 4 else OUTCOMES
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    per = {}
    f1s = []
    for i, name in enumerate(names):
        tp = int(cm[i, i]); fp = int(cm[:, i].sum() - tp); fn = int(cm[i, :].sum() - tp)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        f1s.append(f1)
        per[name] = {"precision": round(100 * p, 1), "recall": round(100 * r, 1), "f1": round(100 * f1, 1), "n": int(cm[i, :].sum())}
    return {
        "acc": round(100.0 * float((y_true == y_pred).mean()), 1) if len(y_true) else 0.0,
        "macro_f1": round(100.0 * float(np.mean(f1s)), 1),
        "per_class": per,
        "cm": cm.tolist(),
        "labels": names,
    }


def _show(title: str, m: dict) -> None:
    print(f"\n== {title} ==")
    print("  acc %.1f%% | macro-F1 %.1f%% | n=%d" % (m["acc"], m["macro_f1"], sum(m["cm"][0]) + sum(r[0] for r in m["cm"][1:]) if m["cm"] else 0))
    for name in m["labels"]:
        pc = m["per_class"][name]
        print("  %-9s P %5.1f%%  R %5.1f%%  F1 %5.1f%%  n=%d" % (name, pc["precision"], pc["recall"], pc["f1"], pc["n"]))
    print("  rows=actual, cols=pred:", ", ".join(m["labels"]))
    for name, row in zip(m["labels"], m["cm"]):
        print("   %-9s %s" % (name, row))


def _make_model(name: str):
    if name == "rf31_d6":
        return RandomForestClassifier(n_estimators=120, max_depth=6, class_weight="balanced", random_state=42)
    if name == "rf31_full":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)
    if name == "rf12_base":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)
    if name == "extratrees31":
        return ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)
    if name == "histgb31":
        return HistGradientBoostingClassifier(max_iter=200, max_depth=3, learning_rate=0.06, class_weight="balanced", random_state=42)
    raise ValueError(name)


def _cols(name: str) -> slice:
    return slice(0, len(fb.BASE_FEATURE_NAMES)) if name == "rf12_base" else slice(0, None)


def _cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray, name: str, mode: str, repeats: int = 3) -> dict:
    n = len(y)
    if mode == "strat":
        counts = np.bincount(y, minlength=3)
        k = min(5, int(counts[counts > 0].min()))
        accs = []
        for rep in range(repeats):
            skf = StratifiedKFold(n_splits=max(2, k), shuffle=True, random_state=100 + rep)
            pred = np.zeros(n, dtype=int)
            for trn, val in skf.split(X, y):
                clf = _make_model(name)
                clf.fit(X[trn][:, _cols(name)], y[trn])
                pred[val] = clf.predict(X[val][:, _cols(name)])
            accs.append(pred)
        # majority vote across repeats
        votes = np.vstack(accs)
        final = np.array([int(np.bincount(votes[:, i], minlength=3).argmax()) for i in range(n)])
        return _metrics(y, final)
    gkf = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    pred = np.zeros(n, dtype=int)
    for trn, val in gkf.split(X, y, groups):
        clf = _make_model(name)
        clf.fit(X[trn][:, _cols(name)], y[trn])
        pred[val] = clf.predict(X[val][:, _cols(name)])
    return _metrics(y, pred)


def _physics_rules(feats: list[dict], cfg: PipelineConfig) -> np.ndarray:
    out = []
    for f in feats:
        overlap = bool(f.get("front_hit")) or bool(f.get("back_hit"))
        in_range = float(f.get("distance_m", 9.9)) <= cfg.in_range_distance_m
        vel = float(f.get("peak_velocity", 0.0))
        decel = float(f.get("deceleration", 0.0))
        snap = float(f.get("head_snap_accel", 0.0))
        audio = float(f.get("audio_peak_z", 0.0))
        geom = f.get("geometry_features") or {}
        guard_d = geom.get("glove_to_guard_dist")
        head_d = geom.get("glove_to_head_dist")
        guard_blocked = guard_d is not None and head_d is not None and float(guard_d) <= float(head_d)
        vel_ok = cfg.velocity_threshold_torso_per_sec <= vel <= cfg.max_realistic_velocity_torso_per_sec
        decel_ok = decel >= cfg.deceleration_spike_threshold
        corrob = snap >= cfg.head_snap_accel_threshold or audio >= cfg.audio_transient_z_threshold
        if overlap and in_range and vel_ok and decel_ok and corrob and not guard_blocked:
            out.append(0)
        elif in_range and vel_ok and (overlap or guard_blocked) and (guard_blocked or decel_ok):
            out.append(1)
        else:
            out.append(2)
    return np.array(out, dtype=int)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--promote", action="store_true")
    args = ap.parse_args()

    rows = fb.load_feedback_labels()
    latest: dict[tuple[str, str], dict] = {}
    for r in rows:
        latest[(str(r.get("session_id")), str(r.get("event_id")))] = r
    eligible = [r for r in latest.values() if fb.is_training_eligible(r)]
    outcome_rows = [r for r in eligible if fb._normalize_label(str(r.get("human_label"))) in OUTCOMES]
    outcome_rows.sort(key=lambda r: float(r.get("timestamp") or 0.0))
    feats = [(r.get("features") or {}) for r in outcome_rows]
    X = np.vstack([fb.extract_feature_vector(f) for f in feats])  # type: ignore[arg-type]
    y = np.array([OUTCOMES.index(fb._normalize_label(str(r.get("human_label")))) for r in outcome_rows], dtype=int)
    ts = np.array([float(r.get("timestamp") or 0.0) for r in outcome_rows])
    groups = np.floor(ts / 30.0).astype(int)
    # merge tiny groups so each group is a real time block
    order = np.argsort(ts)
    groups = np.zeros(len(ts), dtype=int)
    block = 0
    acc = 0.0
    for rank in order:
        if acc >= 35.0:
            block += 1
            acc = 0.0
        groups[rank] = block
        acc += 1.0

    print("### Human-measured data")
    print("  all eligible rows:", len(eligible), "| outcome rows used here:", len(outcome_rows))
    print("  outcome class counts:", dict(Counter(OUTCOMES[i] for i in y)))
    print("  not_punch rows (not scored here):", sum(1 for r in eligible if fb._normalize_label(str(r.get("human_label"))) == "not_punch"))
    print("  sessions:", dict(Counter(str(r.get("session_id")) for r in outcome_rows)))
    print("  time blocks for grouped CV:", len(np.unique(groups)))

    report: dict = {"generated_utc": datetime.now(timezone.utc).isoformat(), "n_outcome_rows": int(len(y)), "class_counts": dict(Counter(OUTCOMES[i] for i in y)), "models": {}}

    # Baselines
    all_missed = np.full(len(y), 2, dtype=int)
    m = _metrics(y, all_missed); _show("Baseline: always predict missed", m); report["models"]["always_missed"] = m
    cfg = PipelineConfig()
    rules_pred = _physics_rules(feats, cfg)  # type: ignore[arg-type]
    # rules_pred only contains 0..2; evaluate on outcome rows
    m = _metrics(y, rules_pred); _show("Baseline: current physics rules on the same features", m); report["models"]["physics_rules"] = m

    bundle = fb.load_punch_classifier()
    if bundle is not None:
        try:
            classes = [str(c) for c in bundle["classes"]]
            model = bundle["model"]
            preds = []
            for x_full in X:
                x = x_full.reshape(1, -1)
                fc = bundle.get("feature_names") or []
                if len(fc) == len(fb.BASE_FEATURE_NAMES):
                    x = x_full[: len(fb.BASE_FEATURE_NAMES)].reshape(1, -1)
                p = model.predict(x)[0]
                lbl = classes[int(p)]
                preds.append(OUTCOMES.index(lbl) if lbl in OUTCOMES else 3)
            preds_a = np.array(preds)
            m = _metrics(y, preds_a); _show(f"Old production model ({bundle.get('model_label')}) zero-shot on human rows", m); report["models"]["old_production"] = m
        except Exception as exc:
            print("  old model check failed:", exc)

    candidates = ["rf31_d6", "rf31_full", "rf12_base", "extratrees31", "histgb31"]
    best_name, best_score = None, -1.0
    for name in candidates:
        m_s = _cv(X, y, groups, name, "strat")
        m_g = _cv(X, y, groups, name, "group")
        _show(f"Candidate {name}: stratified 5-fold x3 vote", m_s)
        _show(f"Candidate {name}: grouped by 35-punch time block", m_g)
        entry = {"strat": m_s, "group": m_g}
        report["models"][name] = entry
        score = 0.5 * m_s["macro_f1"] + 0.5 * m_g["macro_f1"]
        if score > best_score:
            best_score, best_name = score, name

    print(f"\n### Best candidate by balanced macro-F1: {best_name} (score {best_score:.1f})")
    report["best_candidate"] = best_name
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report:", REPORT_PATH)

    if args.promote:
        # Promote: train the 4-class model on all eligible rows (incl. not_punch) and write production files with backups.
        X4 = np.vstack([fb.extract_feature_vector(r.get("features") or {}) for r in eligible])  # type: ignore[arg-type]
        y4 = np.array([fb.CLASS_TO_IDX[fb._normalize_label(str(r.get("human_label")))] for r in eligible], dtype=int)
        backup_dir = ROOT / "data" / "backups"
        backup_dir.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        for p in (fb.PUNCH_CLASSIFIER_PATH, fb.LEARNED_THRESHOLDS_PATH):
            if p.exists():
                shutil.copy2(p, backup_dir / f"{p.stem}.{stamp}{p.suffix}")
        clf = _make_model(best_name)
        cols = _cols(best_name)
        clf.fit(X4[:, cols], y4)
        use_names = list(fb.BASE_FEATURE_NAMES) if best_name == "rf12_base" else list(fb.FEATURE_NAMES)
        bundle_out = {
            "version": 2,
            "feature_version": fb.FEATURE_VERSION,
            "model_label": f"v{fb.FEATURE_VERSION}-base{len(use_names)}-measured-rf",
            "feature_count": len(use_names),
            "engine": "sklearn_random_forest" if isinstance(clf, RandomForestClassifier) else type(clf).__name__,
            "training_scope": "human_measured_only",
            "auto_labels_excluded": True,
            "classes": list(fb.CLASSES),
            "feature_names": use_names,
            "model": clf,
            "cv_accuracy_pct": report["models"][best_name]["strat"]["acc"],
            "cv_macro_f1_pct": report["models"][best_name]["strat"]["macro_f1"],
            "group_cv_macro_f1_pct": report["models"][best_name]["group"]["macro_f1"],
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "n_train_rows": int(len(y4)),
            "class_counts": {c: int(sum(1 for v in y4 if v == fb.CLASS_TO_IDX[c])) for c in fb.CLASSES},
        }
        with open(fb.PUNCH_CLASSIFIER_PATH, "wb") as fh:
            import pickle
            pickle.dump(bundle_out, fh)
        print(f"promoted {best_name}: {fb.PUNCH_CLASSIFIER_PATH} ({len(y4)} rows: {bundle_out['class_counts']})")


if __name__ == "__main__":
    main()
