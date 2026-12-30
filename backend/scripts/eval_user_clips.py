"""Evaluate v2 models on the user's own clips (front view, back view, fused) and test
few-shot learning from the user's reviewed labels (3 chronological blocks).

Data: %TEMP%/rv_hf/user_clips_<session>.npy (N, 2, 24, 128, 128, 3), view 0 = front, 1 = back.
Labels: 104 outcome clips (landed/blocked/missed) + 173 other clips (false_positive/not_punch = no landed punch).
Writes user_eval_report.json.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_common import HF, OUT, MODELS, load_model, run_infer, to_probs3, metrics

SESSION = "rv-9faea0a7"


def cv_probe(X, y, k=3, Cs=(0.01, 0.1, 1.0)):
    """Chronological k-block CV (rows are already in time order). Returns dict C -> (acc, f1, oof)."""
    n = len(y)
    bounds = [int(round(i * n / k)) for i in range(k + 1)]
    out = {}
    for C in Cs:
        oof = np.zeros(n, dtype=int)
        for b in range(k):
            lo, hi = bounds[b], bounds[b + 1]
            tr = np.ones(n, dtype=bool); tr[lo:hi] = False
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
            clf.fit(X[tr], y[tr])
            oof[lo:hi] = clf.predict(X[lo:hi])
        out[C] = (float(accuracy_score(y, oof) * 100), float(f1_score(y, oof, average="macro") * 100), oof)
    return out


def main():
    t0 = time.time()
    clips = np.load(HF / f"user_clips_{SESSION}.npy", mmap_mode="r")
    umeta = json.load(open(HF / f"user_clips_{SESSION}_meta.json", encoding="utf-8"))
    N = len(umeta)
    labels = [m["label"] for m in umeta]
    ts = np.array([m["timestamp"] for m in umeta])
    y3 = np.array([OUT.index(l) if l in OUT else -1 for l in labels])
    y_land = (y3 == 0).astype(int)
    out_idx = np.where(y3 >= 0)[0]
    order = np.argsort(ts)  # already sorted, but be safe
    print(f"user clips N={N} outcome={len(out_idx)} landed={int(y_land.sum())} label_counts="
          f"{ {l: labels.count(l) for l in sorted(set(labels))} }", flush=True)

    avail = [t for t in MODELS if (HF / f"v2_model_{t}.pt").exists()]
    res = {"session": SESSION, "n_clips": N, "n_outcome": int(len(out_idx)), "n_landed": int(y_land.sum()),
           "label_counts": {l: labels.count(l) for l in sorted(set(labels))}, "models": {}}

    P_store, F_store = {}, {}
    for tag in avail:
        cf = HF / f"user_eval_{tag}.npz"
        if cf.exists():
            z = np.load(cf)
            Pf, Pb, Ef, Eb = z["Pf"], z["Pb"], z["Ef"], z["Eb"]
        else:
            backbone, ncls, frames = MODELS[tag]
            picks = np.round(np.linspace(0, 23, frames)).astype(int)
            sz = 224 if backbone == "s3d" else 0
            m = load_model(tag, head=True)
            Pf = to_probs3(run_infer(m, clips, range(N), picks, view=0, size=sz), ncls)
            Pb = to_probs3(run_infer(m, clips, range(N), picks, view=1, size=sz), ncls)
            del m
            me = load_model(tag, head=False)
            Ef = run_infer(me, clips, range(N), picks, view=0, batch=16)
            Eb = run_infer(me, clips, range(N), picks, view=1, batch=16)
            del me
            torch.cuda.empty_cache()
            np.savez(cf, Pf=Pf, Pb=Pb, Ef=Ef, Eb=Eb)
        P_store[tag] = (Pf, Pb, 0.5 * (Pf + Pb))
        F_store[tag] = (Ef, Eb, np.concatenate([Ef, Eb], 1))
        r = {}
        for nm, P in zip(("front", "back", "fused"), P_store[tag]):
            r[nm] = {"outcome": metrics(P[out_idx], y3[out_idx]),
                     "landed_detect_auc": round(float(roc_auc_score(y_land, P[:, 0])), 3)}
        # also simple average of front+back in prob space = fused; add max-prob? keep simple
        res["models"][tag] = r
        of, ob, ofu = r["front"]["outcome"], r["back"]["outcome"], r["fused"]["outcome"]
        print(f"ZERO-SHOT {tag:<12} front acc {of['acc']:5.1f}/F1 {of['macro_f1']:5.1f} | "
              f"back {ob['acc']:5.1f}/{ob['macro_f1']:5.1f} | fused {ofu['acc']:5.1f}/{ofu['macro_f1']:5.1f} | "
              f"AUC landed front {r['front']['landed_detect_auc']:.3f} back {r['back']['landed_detect_auc']:.3f} fused {r['fused']['landed_detect_auc']:.3f}", flush=True)

    # Few-shot: learn from the user's 104 labels, chronological 3-block CV
    res["few_shot"] = {}
    feats = {}
    for tag in avail:
        Pf, Pb, Pfus = P_store[tag]
        Ef, Eb, Efus = F_store[tag]
        feats[f"{tag}:probs6"] = np.concatenate([Pf, Pb], 1)
        feats[f"{tag}:emb_front"] = Ef
        feats[f"{tag}:emb_back"] = Eb
        feats[f"{tag}:emb_fused"] = Efus
        feats[f"{tag}:probs_fused3"] = Pfus
    for nm, X in feats.items():
        Xo, yo = X[out_idx], y3[out_idx]
        o = cv_probe(Xo, yo)
        bestC = max(o, key=lambda c: (o[c][0], o[c][1]))
        acc, f1, oof = o[bestC]
        res["few_shot"][nm] = {"best_C": bestC, "cv_acc": round(acc, 1), "cv_macro_f1": round(f1, 1),
                               "per_C": {str(c): {"acc": round(o[c][0], 1), "f1": round(o[c][1], 1)} for c in o}}
        print(f"FEW-SHOT 3-block CV {nm:<24} acc {acc:5.1f} F1 {f1:5.1f} (C={bestC})", flush=True)
    # binary landed vs rest over all N clips
    res["few_shot_binary_landed"] = {}
    for tag in avail:
        Pf, Pb, Pfus = P_store[tag]
        Ef, Eb, Efus = F_store[tag]
        for nm, X in ((f"{tag}:probs6", np.concatenate([Pf, Pb], 1)), (f"{tag}:emb_fused", Efus)):
            Xs = X[order]; ys = y_land[order]
            n = len(ys)
            bounds = [int(round(i * n / 3)) for i in range(4)]
            for C in (0.01, 0.1, 1.0):
                oof = np.zeros(n, dtype=float)
                for b in range(3):
                    lo, hi = bounds[b], bounds[b + 1]
                    tr = np.ones(n, dtype=bool); tr[lo:hi] = False
                    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
                    clf.fit(Xs[tr], ys[tr])
                    oof[lo:hi] = clf.predict_proba(Xs[lo:hi])[:, 1]
                pr = (oof >= 0.5).astype(int)
                auc = float(roc_auc_score(ys, oof))
                tp = int(((pr == 1) & (ys == 1)).sum()); fp = int(((pr == 1) & (ys == 0)).sum())
                fn = int(((pr == 0) & (ys == 1)).sum())
                prec = tp / max(1, tp + fp) * 100; rec = tp / max(1, tp + fn) * 100
                res["few_shot_binary_landed"][f"{nm}|C={C}"] = {"auc": round(auc, 3), "precision": round(prec, 1),
                                                                 "recall": round(rec, 1), "tp": tp, "fp": fp, "fn": fn}
                print(f"FEW-SHOT BINARY LANDED {nm:<22} C={C:<4} AUC {auc:.3f} P {prec:5.1f} R {rec:5.1f} tp{tp} fp{fp} fn{fn}", flush=True)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(HF / "user_eval_report.json", "w"), indent=2)
    print("saved", HF / "user_eval_report.json", flush=True)


if __name__ == "__main__":
    main()
