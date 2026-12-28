"""Compare the app's calls with the human-verified labels for one session.

Prints:
  - counts per class: human labels vs AI calls
  - agreement % (accuracy) and per-class precision / recall
  - confusion matrix (rows = human, cols = AI)

Two views of the AI side:
  - ai_at_label_time : the call stored when the human label was saved (`ai_outcome`)
  - current_model    : the production model applied to the stored measured features

Usage (from backend/):
  python scripts/compare_with_human.py --session rv-bfe18007
  python scripts/compare_with_human.py --session rv-9faea0a7
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import feedback as fb  # noqa: E402

OUT = ["landed", "blocked", "missed"]


def _conf_matrix(pairs: list[tuple[str, str]], labels: list[str]) -> list[list[int]]:
    idx = {c: i for i, c in enumerate(labels)}
    cm = [[0] * len(labels) for _ in labels]
    for h, a in pairs:
        if h in idx and a in idx:
            cm[idx[h]][idx[a]] += 1
    return cm


def _table(title: str, pairs: list[tuple[str, str]], n_fp: int = 0) -> dict:
    n = len(pairs)
    ok = sum(1 for h, a in pairs if h == a)
    cm = _conf_matrix(pairs, OUT)
    print(f"\n== {title} ==")
    if n == 0:
        print("  no rows")
        return {}
    print(f"  punches compared: {n} | agreement: {ok}/{n} = {100.0 * ok / n:.1f}%")
    print("  per class (human n | AI n | recall | precision):")
    for i, c in enumerate(OUT):
        h_n = sum(cm[i])
        a_n = sum(cm[r][i] for r in range(3))
        rec = 100.0 * cm[i][i] / h_n if h_n else 0.0
        prec = 100.0 * cm[i][i] / a_n if a_n else 0.0
        print(f"    {c:<8} human {h_n:3d}  AI {a_n:3d}  recall {rec:5.1f}%  precision {prec:5.1f}%")
    print("  rows = human, cols = AI  (landed, blocked, missed)")
    for i, c in enumerate(OUT):
        print(f"    {c:<8} {cm[i]}")
    if n_fp:
        print(f"  AI false positives the human deleted (not a punch): {n_fp}")
    return {"n": n, "agreement_pct": round(100.0 * ok / n, 1), "cm": cm, "human_counts": {c: sum(cm[i]) for i, c in enumerate(OUT)},
            "ai_counts": {c: sum(cm[r][i] for r in range(3)) for i, c in enumerate(OUT)}, "human_deleted_false_positives": n_fp}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="rv-bfe18007")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rows = fb.load_feedback_labels()
    latest: dict[tuple[str, str], dict] = {}
    for r in rows:
        latest[(str(r.get("session_id")), str(r.get("event_id")))] = r
    sel = [r for (s, _e), r in latest.items() if s == args.session]

    punch_pairs_time: list[tuple[str, str]] = []
    punch_pairs_model: list[tuple[str, str]] = []
    fp_time = 0
    fp_model = 0
    bundle = fb.load_punch_classifier()
    for r in sel:
        lbl = fb._normalize_label(str(r.get("human_label", "")))
        ai_t = fb._normalize_label(str(r.get("ai_outcome") or ""))
        cur = None
        if bundle is not None and fb.is_training_eligible(r):
            try:
                cur, _c = fb.predict_punch_outcome(bundle, r.get("features") or {}, allow_not_punch=False)
            except Exception:
                cur = None
        if lbl == "not_punch":
            if ai_t in OUT:
                fp_time += 1
            if cur is not None:
                fp_model += 1
            continue
        punch_pairs_time.append((lbl, ai_t))
        if cur is not None:
            punch_pairs_model.append((lbl, cur))

    print(f"session {args.session}: human-labelled rows {len(sel)}")
    res = {
        "session": args.session,
        "rows": len(sel),
        "ai_at_label_time": _table("AI call stored when the label was saved", punch_pairs_time, fp_time),
        "current_model": _table(f"Current production model ({bundle.get('model_label') if bundle else 'none'}) on the same rows", punch_pairs_model, fp_model),
    }
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("\nwritten:", args.out)


if __name__ == "__main__":
    main()
