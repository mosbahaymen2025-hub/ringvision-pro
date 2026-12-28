"""Honest evaluation of pose-sequence models for punch outcome (landed / blocked / missed).

Compares, on the same rows and the same folds:
  - RF base-12 features only (current production approach)
  - sequence-only model on the 13 x 10 pose sequence around contact
  - blend of both (probability average)

Two datasets:
  - amateur human-measured labels (stratified 5-fold x3 AND grouped by 35-punch time blocks)
  - Olympic referee-labelled events (leave-one-video-out), when --olympic is given

Usage (from backend/):
  python scripts/train_eval_sequence.py
  python scripts/train_eval_sequence.py --promote
  python scripts/train_eval_sequence.py --olympic
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from app import feedback as fb  # noqa: E402
from app.pipeline.sequence_model import SEQ_CHANNELS, SEQ_VERSION, sequence_vector  # noqa: E402
from train_eval_measured import _make_model, _metrics, _show  # noqa: E402

OUTCOMES = ["landed", "blocked", "missed"]
REPORT_PATH = ROOT / "data" / "sequence_eval_report.json"
OLYMPIC_EVENTS = ROOT / "data" / "olympic_eval_events.json"
N_BASE = len(fb.BASE_FEATURE_NAMES)


def _seq_clf(kind: str):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "logreg":
        return Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced", random_state=42)),
        ])
    if kind == "mlp":
        return Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("sc", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(24,), alpha=2.0, max_iter=1500, random_state=42)),
        ])
    raise ValueError(kind)


def _proba(clf, X: np.ndarray, n_classes: int = 3) -> np.ndarray:
    p = clf.predict_proba(X)
    out = np.zeros((len(X), n_classes), dtype=float)
    for j, c in enumerate(getattr(clf, "classes_", np.arange(n_classes))):
        out[:, int(c)] = p[:, j]
    return out


def _fit_base(Xb: np.ndarray, y: np.ndarray):
    clf = _make_model("rf12_base")
    clf.fit(Xb, y)
    return clf


def _fit_seq(kind: str, Xs: np.ndarray, y: np.ndarray):
    clf = _seq_clf(kind)
    clf.fit(Xs, y)
    return clf


def _eval_models(Xb: np.ndarray, Xs: np.ndarray, y: np.ndarray, splits, title: str, w: float = 0.5) -> dict:
    """Run every candidate over the same list of (train_idx, test_idx) splits."""
    names = ["rf12_only", "seq_logreg", "seq_mlp", "blend_logreg", "blend_mlp"]
    preds = {n: np.zeros(len(y), dtype=int) for n in names}
    proba_sum = {n: np.zeros((len(y), 3), dtype=float) for n in names}
    counts = np.zeros(len(y), dtype=float)
    for trn, tst in splits:
        if len(np.unique(y[trn])) < 2:
            for n in names:
                proba_sum[n][tst] += np.eye(3)[2]
            counts[tst] += 1
            continue
        base = _fit_base(Xb[trn], y[trn])
        pb = _proba(base, Xb[tst])
        proba_sum["rf12_only"][tst] += pb
        for kind in ("logreg", "mlp"):
            sm = _fit_seq(kind, Xs[trn], y[trn])
            ps = _proba(sm, Xs[tst])
            proba_sum[f"seq_{kind}"][tst] += ps
            proba_sum[f"blend_{kind}"][tst] += (1.0 - w) * pb + w * ps
        counts[tst] += 1
    out = {}
    for n in names:
        p = proba_sum[n] / np.maximum(1.0, counts[:, None])
        preds[n] = np.argmax(p, axis=1)
    print(f"\n##### {title}  (n={len(y)}, blend weight={w})")
    res = {}
    for n in names:
        m = _metrics(y, preds[n])
        print(f"  {n:<14} acc {m['acc']:5.1f}%  macro-F1 {m['macro_f1']:5.1f}%  "
              f"landed R {m['per_class']['landed']['recall']:5.1f}%  blocked R {m['per_class']['blocked']['recall']:5.1f}%  "
              f"missed R {m['per_class']['missed']['recall']:5.1f}%")
        res[n] = m
    return res


def _strat_splits(y: np.ndarray, repeats: int = 3) -> list:
    from sklearn.model_selection import StratifiedKFold
    counts = np.bincount(y, minlength=3)
    k = min(5, int(counts[counts > 0].min()))
    splits = []
    for rep in range(repeats):
        skf = StratifiedKFold(n_splits=max(2, k), shuffle=True, random_state=100 + rep)
        splits.extend(list(skf.split(np.zeros(len(y)), y)))
    return splits


def _group_splits(groups: np.ndarray) -> list:
    from sklearn.model_selection import GroupKFold
    return list(GroupKFold(n_splits=min(5, len(np.unique(groups)))).split(np.zeros(len(groups)), groups=groups))


def eval_amateur(rows: list, promote: bool = False) -> dict:
    feats = [r["features"] for r in rows]
    Xb = np.vstack([fb.extract_feature_vector(f)[:N_BASE] for f in feats])
    Xs = np.vstack([sequence_vector(f) for f in feats])
    y = np.array([OUTCOMES.index(str(r["outcome"])) for r in rows], dtype=int)
    ts = np.array([float(r.get("timestamp") or 0.0) for r in rows])
    order = np.argsort(ts)
    groups = np.zeros(len(ts), dtype=int)
    block, acc = 0, 0.0
    for rank in order:
        if acc >= 35.0:
            block += 1
            acc = 0.0
        groups[rank] = block
        acc += 1.0
    print("\n### Amateur human-measured rows WITH pose sequence:", len(rows), dict(Counter(OUTCOMES[i] for i in y)))
    strat = _eval_models(Xb, Xs, y, _strat_splits(y), "Amateur: stratified 5-fold x3 (averaged probabilities)")
    grp = _eval_models(Xb, Xs, y, _group_splits(groups), "Amateur: grouped by 35-punch time block")
    res = {"n": int(len(rows)), "class_counts": dict(Counter(OUTCOMES[i] for i in y)), "strat": strat, "group": grp}
    # pick best candidate by average macro-F1 of strat + group
    best, best_score = None, -1.0
    for n in strat:
        sc = 0.5 * strat[n]["macro_f1"] + 0.5 * grp[n]["macro_f1"]
        if sc > best_score:
            best, best_score = n, sc
    res["best_candidate"] = best
    res["best_score"] = round(best_score, 1)
    print(f"  best by mean macro-F1: {best} ({best_score:.1f})")

    if promote and best is not None and best != "rf12_only":
        kind = best.replace("blend_", "").replace("seq_", "")
        w = 0.5
        seq_model = _fit_seq(kind, Xs, y)
        bundle = fb.load_punch_classifier()
        if bundle is None:
            raise SystemExit("no production bundle to extend; run train_eval_measured.py --promote first")
        backup_dir = ROOT / "data" / "backups"
        backup_dir.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        shutil.copy2(fb.PUNCH_CLASSIFIER_PATH, backup_dir / f"punch_classifier.{stamp}.pkl")
        base_label = str(bundle.get("model_label") or "model")
        if "+seq" not in base_label:
            base_label = base_label + "+seq"
        bundle["seq_model"] = seq_model
        bundle["seq_classes"] = list(OUTCOMES)
        bundle["seq_feature_names"] = list(SEQ_CHANNELS)
        bundle["seq_version"] = SEQ_VERSION
        bundle["seq_weight"] = w if best.startswith("blend") else 1.0
        bundle["seq_n_train_rows"] = int(len(y))
        bundle["seq_cv_macro_f1_pct"] = float(strat[best]["macro_f1"])
        bundle["seq_group_cv_macro_f1_pct"] = float(grp[best]["macro_f1"])
        bundle["seq_trained_at"] = datetime.now(timezone.utc).isoformat()
        bundle["model_label"] = base_label
        bundle["cv_accuracy_pct"] = strat[best]["acc"]
        bundle["cv_macro_f1_pct"] = strat[best]["macro_f1"]
        bundle["group_cv_macro_f1_pct"] = grp[best]["macro_f1"]
        with open(fb.PUNCH_CLASSIFIER_PATH, "wb") as fh:
            pickle.dump(bundle, fh)
        print(f"PROMOTED sequence model '{best}' into {fb.PUNCH_CLASSIFIER_PATH} (label {base_label})")
        res["promoted"] = best
    return res


def eval_olympic() -> dict:
    if not OLYMPIC_EVENTS.exists():
        print("no olympic events file")
        return {}
    evs = [r for r in json.loads(OLYMPIC_EVENTS.read_text(encoding="utf-8")) if r.get("features")]
    rows = []
    for r in evs:
        f = r["features"]
        if sequence_vector(f) is None:
            continue
        rows.append({"features": f, "outcome": r["outcome"], "task": r["task"]})
    if len(rows) < 30:
        print("not enough Olympic events with pose sequence:", len(rows))
        return {"n": len(rows)}
    Xb = np.vstack([fb.extract_feature_vector(r["features"])[:N_BASE] for r in rows])
    Xs = np.vstack([sequence_vector(r["features"]) for r in rows])
    y = np.array([OUTCOMES.index(r["outcome"]) for r in rows], dtype=int)
    groups = np.array([r["task"] for r in rows])
    splits = _group_splits(groups)
    print("\n### Olympic referee events WITH pose sequence:", len(rows), dict(Counter(OUTCOMES[i] for i in y)),
          "| videos:", len(np.unique(groups)))
    res = _eval_models(Xb, Xs, y, splits, "Olympic referee: leave-one-video-out")
    res_full = {"n": int(len(rows)), "videos": int(len(np.unique(groups))), "class_counts": dict(Counter(OUTCOMES[i] for i in y)), "lovo": res}
    return res_full


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--promote", action="store_true")
    ap.add_argument("--olympic", action="store_true", help="also evaluate the Olympic referee events")
    args = ap.parse_args()

    rows = fb.load_feedback_labels()
    latest: dict[tuple[str, str], dict] = {}
    for r in rows:
        latest[(str(r.get("session_id")), str(r.get("event_id")))] = r
    eligible = [r for r in latest.values() if fb.is_training_eligible(r)]
    seq_rows = []
    for r in eligible:
        lbl = fb._normalize_label(str(r.get("human_label")))
        if lbl not in OUTCOMES:
            continue
        f = r.get("features") or {}
        if isinstance(f, dict) and sequence_vector(f) is not None:
            seq_rows.append({"features": f, "outcome": lbl, "timestamp": r.get("timestamp"), "event_id": r.get("event_id")})
    seq_rows.sort(key=lambda r: float(r.get("timestamp") or 0.0))

    report: dict = {"generated_utc": datetime.now(timezone.utc).isoformat(), "seq_version": SEQ_VERSION}
    if len(seq_rows) >= 20:
        report["amateur"] = eval_amateur(seq_rows, promote=args.promote)
    else:
        print("Not enough human outcome rows with pose_seq:", len(seq_rows))
        report["amateur"] = {"n": len(seq_rows)}
    if args.olympic:
        report["olympic"] = eval_olympic()
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nreport:", REPORT_PATH)


if __name__ == "__main__":
    main()
