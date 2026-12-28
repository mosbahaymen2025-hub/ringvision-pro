"""Temporal convolutional network (TCN) on two-person pose sequences (Olympic referee data).

Input per punch: 16 frames around contact x 52 channels (attacker + defender 13 keypoints in
attacker-centric torso units), plus the 12 single-frame base features. Trained with
leave-one-video-out (LOVO), so every test punch comes from a video the model never saw.

Usage (from backend/):
  python -u scripts/train_eval_tcn.py              # evaluate LOVO
  python -u scripts/train_eval_tcn.py --save       # also save model for all data -> data/tcn_punch_outcome.pt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from app import feedback as fb  # noqa: E402
from app.pipeline.sequence_model import FULL_N_CH, FULL_SEQ_LEN, full_pose_array  # noqa: E402
from train_eval_measured import _make_model, _metrics  # noqa: E402

OUTCOMES = ["landed", "blocked", "missed"]
EVENTS_PATH = ROOT / "data" / "olympic_eval_events.json"
REPORT_PATH = ROOT / "data" / "tcn_eval_report.json"
MODEL_PATH = ROOT / "data" / "tcn_punch_outcome.pt"
N_BASE = len(fb.BASE_FEATURE_NAMES)


def _load_torch():
    import torch
    import torch.nn as nn
    return torch, nn


class TCNModel:
    def __init__(self, base_dim: int = 0, hid: int = 64, n_classes: int = 3):
        torch, nn = _load_torch()
        self.torch = torch
        self.base_dim = base_dim
        cin = FULL_N_CH
        layers = []
        for cout, dil in ((hid, 1), (hid, 1), (hid * 2, 2), (hid * 2, 4)):
            layers += [nn.Conv1d(cin, cout, 3, padding=dil, dilation=dil), nn.BatchNorm1d(cout), nn.ReLU()]
            cin = cout
        self.conv = nn.Sequential(*layers)
        self.base = nn.Sequential(nn.Linear(base_dim, 32), nn.ReLU()) if base_dim else None
        self.head = nn.Sequential(
            nn.Linear(cin * 2 + (32 if base_dim else 0), 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, n_classes)
        )

    def parameters(self):
        params = list(self.conv.parameters()) + list(self.head.parameters())
        if self.base is not None:
            params += list(self.base.parameters())
        return params

    def to(self, dev):
        self.conv.to(dev)
        self.head.to(dev)
        if self.base is not None:
            self.base.to(dev)
        return self

    def train(self, mode: bool = True):
        self.conv.train(mode)
        self.head.train(mode)
        if self.base is not None:
            self.base.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def __call__(self, x, b=None):
        torch = self.torch
        h = self.conv(x)
        feat = torch.cat([h.mean(-1), h.amax(-1)], dim=1)
        if self.base is not None:
            if b is None:
                raise ValueError("base features required")
            feat = torch.cat([feat, self.base(b)], dim=1)
        return self.head(feat)


def _train_one(Xs: np.ndarray, Bs: np.ndarray, y: np.ndarray, trn: np.ndarray, use_base: bool,
               epochs: int = 35, batch: int = 64, lr: float = 2e-3, seed: int = 42):
    torch, nn = _load_torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mu = Xs[trn].mean(axis=(0, 1), keepdims=True)
    sd = Xs[trn].std(axis=(0, 1), keepdims=True) + 1e-6
    X = ((Xs - mu) / sd).astype(np.float32)  # (N, 16, 52)
    bmu = Bs[trn].mean(0)
    bsd = Bs[trn].std(0) + 1e-6
    B = ((Bs - bmu) / bsd).astype(np.float32)
    xt = torch.tensor(X.transpose(0, 2, 1), dtype=torch.float32, device=dev)
    bt = torch.tensor(B, dtype=torch.float32, device=dev)
    yt = torch.tensor(y, dtype=torch.long, device=dev)
    counts = np.bincount(y[trn], minlength=3).astype(np.float32)
    w = torch.tensor(len(trn) / (3.0 * np.maximum(counts, 1.0)), dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    model = TCNModel(base_dim=N_BASE if use_base else 0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ep in range(epochs):
        model.train()
        order = rng.permutation(trn)
        for i in range(0, len(order), batch):
            sl = order[i:i + batch]
            if len(sl) < 2:
                continue
            xb = xt[sl] * (1.0 + 0.05 * torch.randn(len(sl), 1, 1, device=dev)) + 0.03 * torch.randn(len(sl), FULL_N_CH, FULL_SEQ_LEN, device=dev)
            out = model(xb, bt[sl] if use_base else None)
            loss = loss_fn(out, yt[sl])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    model.eval()

    def predict(idx: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            idx_t = torch.tensor(np.asarray(idx), dtype=torch.long, device=dev)
            probs = torch.softmax(model(xt[idx_t], bt[idx_t] if use_base else None), dim=1)
            return probs.cpu().numpy()

    return model, predict, {"mu": mu.astype(float), "sd": sd.astype(float), "bmu": bmu.astype(float), "bsd": bsd.astype(float)}


def _rf_proba(Xb: np.ndarray, y: np.ndarray, trn: np.ndarray, tst: np.ndarray) -> np.ndarray:
    clf = _make_model("rf12_base")
    clf.fit(Xb[trn], y[trn])
    return _proba(clf, Xb[tst])


def _proba(clf, X: np.ndarray, n_classes: int = 3) -> np.ndarray:
    p = clf.predict_proba(X)
    out = np.zeros((len(X), n_classes), dtype=float)
    for j, c in enumerate(getattr(clf, "classes_", np.arange(n_classes))):
        out[:, int(c)] = p[:, j]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--epochs", type=int, default=35)
    args = ap.parse_args()

    events = json.loads(EVENTS_PATH.read_text(encoding="utf-8"))
    rows = []
    for r in events:
        f = r.get("features") or {}
        seq = full_pose_array(f) if isinstance(f, dict) else None
        if seq is None:
            continue
        rows.append((r, f, seq))
    if len(rows) < 60:
        raise SystemExit(f"not enough events with pose_full: {len(rows)}")
    Xs = np.stack([seq for _, _, seq in rows])
    Bs = np.vstack([fb.extract_feature_vector(f)[:N_BASE] for _, f, _ in rows])
    y = np.array([OUTCOMES.index(r["outcome"]) for r, _, _ in rows], dtype=int)
    groups = np.array([r["task"] for r, _, _ in rows])
    vids = sorted(set(groups.tolist()))
    hand_flag = np.array([1.0 if r.get("hand") == "right" else 0.0 for r, _, _ in rows], dtype=np.float32)
    Xs = np.concatenate([Xs, np.repeat(hand_flag[:, None, None], FULL_SEQ_LEN, axis=1)], axis=2) if False else Xs
    print(f"### TCN evaluation: {len(rows)} events, {len(vids)} videos, classes {dict(Counter(OUTCOMES[i] for i in y))}", flush=True)
    report: dict = {"n": int(len(rows)), "videos": len(vids), "class_counts": dict(Counter(OUTCOMES[i] for i in y)), "models": {}}

    P = {k: np.zeros((len(y), 3), dtype=float) for k in ("rf12", "tcn_seq", "tcn_seq_base", "blend_seq_base_rf12")}
    t0 = time.time()
    for g in vids:
        tst = np.where(groups == g)[0]
        trn = np.where(groups != g)[0]
        P["rf12"][tst] = _rf_proba(Bs, y, trn, tst)
        _m1, pred1, _ = _train_one(Xs, Bs, y, trn, use_base=False, epochs=args.epochs)
        P["tcn_seq"][tst] = pred1(tst)
        _m2, pred2, _ = _train_one(Xs, Bs, y, trn, use_base=True, epochs=args.epochs)
        p2 = pred2(tst)
        P["tcn_seq_base"][tst] = p2
        P["blend_seq_base_rf12"][tst] = 0.5 * p2 + 0.5 * P["rf12"][tst]
        print(f"  [{time.time() - t0:5.0f}s] held out {g} (n={len(tst)}): "
              f"rf12 {100.0 * (P['rf12'][tst].argmax(1) == y[tst]).mean():.0f}%  "
              f"tcn+base {100.0 * (p2.argmax(1) == y[tst]).mean():.0f}%  "
              f"blend {100.0 * (P['blend_seq_base_rf12'][tst].argmax(1) == y[tst]).mean():.0f}%", flush=True)

    def show(name: str, proba: np.ndarray) -> None:
        m = _metrics(y, proba.argmax(1))
        pc = m["per_class"]
        print(f"  {name:<20} acc {m['acc']:5.1f}% macro-F1 {m['macro_f1']:5.1f}% | "
              f"landed P {pc['landed']['precision']:4.1f} R {pc['landed']['recall']:4.1f} | "
              f"blocked P {pc['blocked']['precision']:4.1f} R {pc['blocked']['recall']:4.1f} | "
              f"missed P {pc['missed']['precision']:4.1f} R {pc['missed']['recall']:4.1f}", flush=True)
        report["models"][name] = m

    print("\n### Leave-one-video-out results", flush=True)
    maj = int(np.bincount(y, minlength=3).argmax())
    show(f"always_{OUTCOMES[maj]}", np.eye(3)[np.full(len(y), maj)])
    for k in ("rf12", "tcn_seq", "tcn_seq_base", "blend_seq_base_rf12"):
        show(k, P[k])
    # per-video acc for the best candidate
    best = max(("rf12", "tcn_seq", "tcn_seq_base", "blend_seq_base_rf12"), key=lambda k: report["models"][k]["macro_f1"])
    report["best"] = best
    per_vid = {}
    for g in vids:
        sel = groups == g
        per_vid[g] = {"n": int(sel.sum()), "acc": round(100.0 * float((P[best][sel].argmax(1) == y[sel]).mean()), 1)}
    report["per_video_best"] = per_vid
    print(f"  best: {best} | per-video acc: {per_vid}", flush=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report:", REPORT_PATH, flush=True)

    if args.save:
        trn_all = np.arange(len(y))
        torch, _nn = _load_torch()
        model, _, stats = _train_one(Xs, Bs, y, trn_all, use_base=True, epochs=args.epochs)
        torch.save({
            "state_dict": model.conv.state_dict(),
            "base_state_dict": model.base.state_dict() if model.base is not None else None,
            "head_state_dict": model.head.state_dict(),
            "stats": stats, "classes": OUTCOMES, "n_base": N_BASE, "seq_len": FULL_SEQ_LEN,
            "seq_ch": FULL_N_CH, "lovo_macro_f1_pct": report["models"]["tcn_seq_base"]["macro_f1"],
        }, MODEL_PATH)
        print("saved model:", MODEL_PATH, flush=True)


if __name__ == "__main__":
    main()
