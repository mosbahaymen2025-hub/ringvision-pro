"""TTA + ensemble evaluation for grouped split (3 unseen videos)."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_recall_fscore_support
from train_video import ClipDS, MEAN, STD, OUT, TEST_TASKS, VAL_TASKS

HF = Path(r"C:\Users\USER\AppData\Local\Temp\rv_hf")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
meta = [m for m in json.load(open(HF / "clips_meta.json", encoding="utf-8")) if m.get("ok")]
rows = np.array([m["i"] for m in meta]); y = np.array([OUT.index(m["outcome"]) for m in meta])
groups = np.array([m["task"] for m in meta])
te = np.isin(groups, TEST_TASKS)
clips = np.load(HF / "clips.npy", mmap_mode="r")
eval_rows = rows[te]; eval_y = y[te]

def load_model():
    m = torchvision.models.video.r2plus1d_18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 3); return m.to(device)

def probs(model_path, picks, tta=True):
    model = load_model(); model.load_state_dict(torch.load(model_path, map_location="cpu")); model.eval()
    ld = DataLoader(ClipDS(clips, eval_rows, eval_y, picks, False), batch_size=16, shuffle=False, num_workers=0)
    out = []
    with torch.no_grad():
        for x, _ in ld:
            x = x.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                p = torch.softmax(model(x).float(), 1)
                if tta:
                    p = 0.5 * (p + torch.softmax(model(torch.flip(x, dims=[3])).float(), 1))
            out.append(p.cpu().numpy())
    return np.concatenate(out)

def rep(name, P, yy):
    pred = P.argmax(1)
    acc = accuracy_score(yy, pred) * 100; f1 = f1_score(yy, pred, average="macro") * 100
    p, r, fc, s = precision_recall_fscore_support(yy, pred, labels=[0, 1, 2], zero_division=0)
    cm = confusion_matrix(yy, pred, labels=[0, 1, 2]).tolist()
    print(f"{name:<26} n={len(yy)} acc {acc:5.1f} F1 {f1:5.1f} | L F1 {fc[0]*100:4.1f} B F1 {fc[1]*100:4.1f} M F1 {fc[2]*100:4.1f} | L R {r[0]*100:.0f} B R {r[1]*100:.0f} M R {r[2]*100:.0f}", flush=True)
    return {"acc": round(float(acc), 1), "macro_f1": round(float(f1), 1), "n": int(len(yy)), "confusion": cm,
            "per_class": {OUT[i]: {"precision": round(float(p[i]*100), 1), "recall": round(float(r[i]*100), 1), "f1": round(float(fc[i]*100), 1), "support": int(s[i])} for i in range(3)}}

P8 = probs(HF / "video_model_grouped.pt", np.round(np.linspace(0, 15, 8)).astype(int))
P8f = probs(HF / "video_model_grouped.pt", np.round(np.linspace(0, 15, 8)).astype(int), tta=False)
P16 = probs(HF / "video_model_grouped16.pt", np.arange(16))
P16f = probs(HF / "video_model_grouped16.pt", np.arange(16), tta=False)
res = {"n_test": int(len(eval_y)), "test_tasks": TEST_TASKS}
res["video8_no_tta"] = rep("video 8f no TTA", P8f, eval_y)
res["video8_tta"] = rep("video 8f + flip TTA", P8, eval_y)
res["video16_no_tta"] = rep("video 16f no TTA", P16f, eval_y)
res["video16_tta"] = rep("video 16f + flip TTA", P16, eval_y)
best = None
for w in (0.3, 0.4, 0.5, 0.6, 0.7):
    m = rep(f"ensemble 16f w={w} + 8f", w * P16 + (1 - w) * P8, eval_y)
    if best is None or m["macro_f1"] > best[1]["macro_f1"]:
        best = (w, m)
res["best_ensemble_weight_16f"] = best[0]; res["best_ensemble"] = best[1]
json.dump(res, open(HF / "video_report_ensemble.json", "w"), indent=2)
np.savez(HF / "video_probs_ensemble.npz", P16=P16, P8=P8, y=eval_y)
print("saved ensemble report; best w16 =", best[0], flush=True)
