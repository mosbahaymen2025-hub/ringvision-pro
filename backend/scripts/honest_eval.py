"""Honest evaluation of the punch-outcome classifier (human labels only, auto labels excluded).

Dataset v3 rules (see docs/PRO_PLAN.md, Phase 0):
  - only human labels with measured video features are training-eligible
  - auto geometry-rule labels are never used for training
  - a human false positive is its own class `not_punch`, not `missed`

What it prints:
  1. What the label store really contains (auto / placeholder / human measured).
  2. What the old CV number measured (agreement with auto geometry labels).
  3. What real human-measured outcome labels exist (counts per class).
  4. Model check on those human rows (in-sample; no CV below MIN_PER_CLASS).
  5. Where the AI false positives (human deletes) come from.

Run from backend/:  python scripts/honest_eval.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import feedback as fb  # noqa: E402

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import confusion_matrix
    HAS_SK = True
except Exception:  # pragma: no cover
    HAS_SK = False

CLASSES = ["landed", "blocked", "missed"]
ALL_CLASSES = list(fb.CLASSES)


def metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str] | None = None) -> dict:
    names = classes or CLASSES
    idx = list(range(len(names)))
    cm = confusion_matrix(y_true, y_pred, labels=idx)
    out = {"cm": cm.tolist(), "per_class": {}}
    for i, name in enumerate(names):
        tp = int(cm[i, i]); fp = int(cm[:, i].sum() - tp); fn = int(cm[i, :].sum() - tp)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        out["per_class"][name] = {"precision": round(100 * p, 1), "recall": round(100 * r, 1), "support": int(cm[i, :].sum())}
    out["acc"] = round(100.0 * float((y_true == y_pred).mean()), 1) if len(y_true) else 0.0
    return out


def show(title: str, m: dict, classes: list[str] | None = None) -> None:
    names = classes or CLASSES
    print(f"\n== {title} ==")
    print("  accuracy: %.1f%%" % m["acc"])
    for name in names:
        pc = m["per_class"][name]
        print("  %-9s P %5.1f%%  R %5.1f%%  n=%d" % (name, pc["precision"], pc["recall"], pc["support"]))
    print("  rows=actual, cols=pred (%s):" % ", ".join(names))
    for name, row in zip(names, m["cm"]):
        print("   %-9s %s" % (name, row))


def stratified_folds(y: np.ndarray, n_splits: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_splits)]
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for k, i in enumerate(idx):
            folds[k % n_splits].append(i)
    return [np.array(f) for f in folds if len(f)]


def cv_score(X: np.ndarray, y: np.ndarray, n_splits: int = 5) -> dict:
    pred = np.zeros_like(y)
    counts = np.bincount(y, minlength=len(CLASSES))
    k = min(n_splits, int(counts[counts > 0].min()))
    for val in stratified_folds(y, max(2, k)):
        trn = np.setdiff1d(np.arange(len(y)), val)
        clf = RandomForestClassifier(n_estimators=120, max_depth=6, class_weight="balanced", random_state=42)
        clf.fit(X[trn], y[trn])
        pred[val] = clf.predict(X[val])
    return metrics(y, pred)


def category(r: dict) -> str:
    pv = str(r.get("feature_provenance", "") or "")
    a = str(r.get("action", ""))
    if pv.startswith("geometry_rule"):
        return "auto_geometry_rule"
    if pv.startswith("mapped"):
        return "mapped_from_old_session"
    if a == "delete":
        return "human_false_positive(delete)"
    if a == "manual_add":
        return "human_manual_add"
    return "human_verify_or_edit"


def main() -> None:
    rows = fb.load_feedback_labels()
    latest: dict[str, dict] = {}
    for r in rows:
        latest[f"{r.get('session_id')}:{r.get('event_id')}"] = r

    cats = Counter(category(r) for r in latest.values())
    elig = Counter((category(r), fb.is_training_eligible(r)) for r in latest.values())

    print("### 1. What the label store really contains (latest label per session:event)")
    for c in sorted(cats):
        print("  %-32s total=%4d  trainable=%4d  excluded=%4d" % (c, cats[c], elig[(c, True)], elig[(c, False)]))

    trainable = [r for r in latest.values() if fb.is_training_eligible(r)]
    print("\n  training-eligible rows (human measured only): %d" % len(trainable))
    for c in sorted(cats):
        sub = [r for r in trainable if category(r) == c]
        if sub:
            print("    %-32s %4d  classes=%s" % (c, len(sub), dict(Counter(fb._normalize_label(str(r.get("human_label"))) for r in sub))))
    raw_human = Counter((category(r), str(r.get("human_label"))) for r in latest.values() if not category(r).startswith(("auto", "mapped")))
    print("\n  raw human labels (before class mapping):")
    for k in sorted(raw_human):
        print("    %-30s %-15s %d" % (k[0], k[1], raw_human[k]))

    # ---- 2. what the old CV number measured ----
    auto_rows = [r for r in latest.values() if category(r) == "auto_geometry_rule"]
    print(f"\n### 2. What the old 95.7%% CV measured: auto geometry labels only (n={len(auto_rows)}; excluded from training now)")
    if auto_rows and HAS_SK:
        Xa = np.vstack([fb.extract_feature_vector(r.get("features") or {}) for r in auto_rows])
        ya = np.array([fb.CLASS_TO_IDX[fb._normalize_label(str(r.get("human_label")))] for r in auto_rows])
        show("RandomForest on AUTO geometry labels, 5-fold CV (circular: labels come from the same rules)", cv_score(Xa, ya))
        print("  all-missed baseline on auto labels: %.1f%%" % (100.0 * float((ya == 2).mean())))
    else:
        print("  (no auto rows)")

    # ---- 3. human-measured outcome labels ----
    human_measured = [r for r in trainable if category(r) != "auto_geometry_rule"]
    cc = Counter(fb._normalize_label(str(r.get("human_label"))) for r in human_measured)
    print("\n### 3. Human-measured labels available for training (n=%d)" % len(human_measured))
    print("  classes:", {c: int(cc.get(c, 0)) for c in ALL_CLASSES})
    outcome_rows = [r for r in human_measured if fb._normalize_label(str(r.get("human_label"))) in CLASSES]
    print("  real punch-outcome rows (landed/blocked/missed): %d" % len(outcome_rows))
    print("  not_punch rows (AI false positives removed by the reviewer): %d" % int(cc.get("not_punch", 0)))
    print("  rows with measured geometry_features: %d" % sum(1 for r in human_measured if bool((r.get("features") or {}).get("geometry_features"))))

    # ---- 4. model check on human outcome rows ----
    if outcome_rows:
        Xh = np.vstack([fb.extract_feature_vector(r.get("features") or {}) for r in outcome_rows])
        yh = np.array([fb.CLASS_TO_IDX[fb._normalize_label(str(r.get("human_label")))] for r in outcome_rows])
        print("\n### 4. Model check on human-measured outcome rows (n=%d)" % len(outcome_rows))
        bundle = fb.load_punch_classifier()
        if bundle is not None:
            try:
                model = bundle["model"]
                classes = list(bundle.get("classes", CLASSES))
                expected = int(getattr(model, "n_features_in_", Xh.shape[1]))
                Xuse = Xh[:, :expected]
                pred = [classes.index(str(classes[int(p)])) if str(classes[int(p)]) != "not_punch" else 3 for p in model.predict(Xuse)]
                pred3 = np.array(pred)
                keep = pred3 < 3
                if keep.any():
                    show("CURRENT model (%s) on these rows (IN-SAMPLE, not a generalization score)" % bundle.get("model_label"), metrics(yh[keep], pred3[keep]))
                print("  rows predicted not_punch: %d" % int((~keep).sum()))
            except Exception as exc:
                print("  could not score current model:", exc)
        counts = np.bincount(yh, minlength=3)
        if counts.min() >= fb.MIN_PER_CLASS_OUTCOME:
            show("RandomForest on human outcome rows only, stratified CV", cv_score(Xh, yh))
        else:
            print("  stratified CV not reported: need >= %d per class, have %s" % (fb.MIN_PER_CLASS_OUTCOME, counts.tolist()))

    # ---- 5. human false positives (deletes) ----
    fps = [r for r in latest.values() if category(r) == "human_false_positive(delete)"]
    print("\n### 5. Where the AI false positives came from (human deletes, n=%d)" % len(fps))
    if fps:
        feat = [r.get("features") or {} for r in fps]
        vs = Counter(str(f.get("view_source")) for f in feat)
        tz = Counter(str(f.get("target_zone")) for f in feat)
        vel = np.array([float(f.get("peak_velocity", 0.0)) for f in feat])
        dist = np.array([float(f.get("distance_m", 0.0)) for f in feat])
        snap = np.array([float(f.get("head_snap_accel", 0.0)) for f in feat])
        audio = np.array([float(f.get("audio_peak_z", 0.0)) for f in feat])
        print("  view_source:", dict(vs))
        print("  target_zone:", dict(tz))
        print("  peak_velocity: median %.2f  p25 %.2f  p75 %.2f" % tuple(np.percentile(vel, [50, 25, 75])))
        print("  distance_m: median %.2f  p25 %.2f  p75 %.2f" % tuple(np.percentile(dist, [50, 25, 75])))
        print("  audio_peak_z == 0: %.0f%% of false positives" % (100.0 * float((audio == 0).mean())))
        print("  head_snap_accel > 6: %.0f%% of false positives" % (100.0 * float((snap > 6).mean())))
        print("  per-session:", dict(Counter(str(r.get("session_id")) for r in fps)))

    print("\n### 6. What can be trained right now")
    status = fb.get_feedback_status()
    print("  ready_to_tune:", status["ready_to_tune"], "| trainable:", status["trainable_labels"], "| min_required:", status["min_required"], "| min_per_class:", status["min_per_class"])
    print("  trainable class counts:", status["trainable_class_counts"])


if __name__ == "__main__":
    main()
