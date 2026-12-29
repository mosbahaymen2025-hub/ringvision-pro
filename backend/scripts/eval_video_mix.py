import json
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
OUT = ["landed", "blocked", "missed"]
def load(f):
    z = np.load(f); return z["P"], z["y"], z["rows"]
P2, y, rows = load("video_probs_grouped16.npz")
P3, y3, r3 = load("video_probs_grouped16_r3d.npz"); PS, ys, rs = load("video_probs_grouped_s3d224.npz")
PM, ym, rm = load("frame_probs_montage.npz")
assert (y3 == y).all() and (ys == y).all() and (ym == y).all() and (r3 == rows).all() and (rs == rows).all() and (rm == rows).all()
def rep(P):
    pr = P.argmax(1); p, r, fc, s = precision_recall_fscore_support(y, pr, labels=[0, 1, 2], zero_division=0)
    return {"acc": round(float(accuracy_score(y, pr) * 100), 1), "macro_f1": round(float(f1_score(y, pr, average="macro") * 100), 1),
            "per_class_f1": {OUT[i]: round(float(fc[i] * 100), 1) for i in range(3)}, "per_class_recall": {OUT[i]: round(float(r[i] * 100), 1) for i in range(3)},
            "confusion": confusion_matrix(y, pr, labels=[0, 1, 2]).tolist()}
res = {"n_test": int(len(y)), "single_methods": {}, "mixes": []}
for k, P in [("r2plus1d_18_16f", P2), ("r3d_18_16f", P3), ("s3d_16f", PS), ("frame_cnn_montage4", PM)]:
    res["single_methods"][k] = rep(P); r = res["single_methods"][k]
    print(f"{k:<22} acc {r['acc']:5.1f} F1 {r['macro_f1']:5.1f} | L {r['per_class_f1']['landed']:4.1f} B {r['per_class_f1']['blocked']:4.1f} M {r['per_class_f1']['missed']:4.1f}")
mix = []
for a in range(0, 11):
    for b in range(0, 11 - a):
        for c in range(0, 11 - a - b):
            for d in (0, 1):
                if a + b + c == 0: continue
                w2, w3, ws = a / 10, b / 10, c / 10; wm = 0.1 * d
                tot = w2 + w3 + ws + wm
                P = (w2 * P2 + w3 * P3 + ws * PS + wm * PM) / tot
                r = rep(P); mix.append({"w_r2": round(w2/tot, 2), "w_r3d": round(w3/tot, 2), "w_s3d": round(ws/tot, 2), "w_mont": round(wm/tot, 2), **r})
res["mixes"] = mix
res["top_acc"] = sorted(mix, key=lambda m: (m["acc"], m["macro_f1"]), reverse=True)[:10]
res["top_f1"] = sorted(mix, key=lambda m: (m["macro_f1"], m["acc"]), reverse=True)[:5]
for label, m in [("r2+r3d 50/50", {"w_r2": .5, "w_r3d": .5, "w_s3d": 0.0, "w_mont": 0.0, **rep(0.5 * P2 + 0.5 * P3)}),
                 ("r2 .6 r3d .3 mont .1", {"w_r2": .6, "w_r3d": .3, "w_s3d": 0.0, "w_mont": 0.1, **rep(0.6 * P2 + 0.3 * P3 + 0.1 * PM)}),
                 ("r2+r3d+s3d equal", {"w_r2": 1/3, "w_r3d": 1/3, "w_s3d": 1/3, "w_mont": 0.0, **rep((P2 + P3 + PS) / 3)})]:
    print(f"{label:<22} acc {m['acc']:5.1f} F1 {m['macro_f1']:5.1f} | L {m['per_class_f1']['landed']:4.1f} B {m['per_class_f1']['blocked']:4.1f} M {m['per_class_f1']['missed']:4.1f}")
    res.setdefault("fixed", {})[label] = m
json.dump(res, open("comparison_with_s3d.json", "w"), indent=2)
print("TOP by acc:")
for m in res["top_acc"][:6]:
    print(f"  w=({m['w_r2']},{m['w_r3d']},{m['w_s3d']},{m['w_mont']}) acc {m['acc']:5.1f} F1 {m['macro_f1']:5.1f}")
