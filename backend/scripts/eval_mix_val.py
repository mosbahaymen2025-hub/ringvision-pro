"""Pick mix weights on the validation videos, then evaluate on the 3 unseen test videos."""
import json
from pathlib import Path
import numpy as np, torch, torch.nn as nn
import torchvision
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from train_video import ClipDS, OUT, MEAN, STD, TEST_TASKS, VAL_TASKS

HF = Path(r"C:\Users\USER\AppData\Local\Temp\rv_hf")
device = torch.device("cuda")
import importlib.util
spec = importlib.util.spec_from_file_location("tfc", HF / "train_frame_cnn.py")
tfc = importlib.util.module_from_spec(spec); spec.loader.exec_module(tfc)

meta = [m for m in json.load(open(HF / "clips_meta.json", encoding="utf-8")) if m.get("ok")]
rows = np.array([m["i"] for m in meta]); y = np.array([OUT.index(m["outcome"]) for m in meta]); groups = np.array([m["task"] for m in meta])
te = np.isin(groups, TEST_TASKS); va = np.isin(groups, VAL_TASKS)
clips = np.load(HF / "clips.npy", mmap_mode="r")

def video_probs(backbone, ckpt, idx_mask, frames=16):
    V = torchvision.models.video
    if backbone == "r2plus1d_18":
        m = V.r2plus1d_18(weights=None); m.fc = nn.Linear(m.fc.in_features, 3)
    elif backbone == "r3d_18":
        m = V.r3d_18(weights=None); m.fc = nn.Linear(m.fc.in_features, 3)
    else:
        m = V.s3d(weights=None); m.fc = nn.Linear(m.fc.in_features, 1)
        # s3d classifier is Sequential; rebuild below if needed
        if not hasattr(m, "fc") or not isinstance(m.fc, nn.Linear):
            m.fc = nn.Linear(1024, 3)
    sd = torch.load(ckpt, map_location="cpu")
    if backbone == "s3d":
        # s3d head: classifier[0] Conv3d(1024->512), classifier[1] ReLU, classifier[2] Dropout, classifier[3] Conv3d(512->num_classes,1)
        last_key = [k for k in sd.keys() if k.startswith("classifier.") and k.endswith("weight")][-1]
        shape = sd[last_key].shape
        m.classifier[3] = nn.Conv3d(shape[1], 3, kernel_size=1)
    m.load_state_dict(sd); m = m.to(device); m.eval()
    picks = np.round(np.linspace(0, 15, frames)).astype(int)
    ld = DataLoader(ClipDS(clips, rows[idx_mask], y[idx_mask], picks, False), batch_size=16, shuffle=False)
    ps = []
    with torch.no_grad():
        for x, _ in ld:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                lo = m(x.to(device))
            ps.append(torch.softmax(lo.float(), 1).cpu().numpy())
    return np.concatenate(ps), y[idx_mask], rows[idx_mask]

def frame_probs(idx_mask):
    m = torchvision.models.resnet18(weights=None); m.fc = nn.Linear(m.fc.in_features, 3)
    m.load_state_dict(torch.load(HF / "frame_model_montage.pt", map_location="cpu")); m = m.to(device); m.eval()
    ld = DataLoader(tfc.FrameDS(clips, rows[idx_mask], y[idx_mask], "montage", False), batch_size=64, shuffle=False)
    ps = []
    with torch.no_grad():
        for x, _ in ld:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                lo = m(x.to(device))
            ps.append(torch.softmax(lo.float(), 1).cpu().numpy())
    return np.concatenate(ps), y[idx_mask], rows[idx_mask]

def metrics(P, yy):
    pr = P.argmax(1); p, r, f1c, s = precision_recall_fscore_support(yy, pr, labels=[0, 1, 2], zero_division=0)
    return {"acc": round(float(accuracy_score(yy, pr) * 100), 1), "macro_f1": round(float(f1_score(yy, pr, average="macro") * 100), 1),
            "per_class_f1": {OUT[i]: round(float(f1c[i] * 100), 1) for i in range(3)}, "confusion": confusion_matrix(yy, pr, labels=[0, 1, 2]).tolist()}

V2, yv, _ = video_probs("r2plus1d_18", HF / "video_model_grouped16.pt", va)
V3, yv3, _ = video_probs("r3d_18", HF / "video_model_grouped16_r3d.pt", va)
FM, yvf, _ = frame_probs(va)
assert (yv == yv3).all() and (yv == yvf).all()
T2 = np.load(HF / "video_probs_grouped16.npz"); T3 = np.load(HF / "video_probs_grouped16_r3d.npz"); TM = np.load(HF / "frame_probs_montage.npz")
yt = T2["y"]; assert (T3["y"] == yt).all() and (TM["y"] == yt).all()
res = {"n_val": int(len(yv)), "n_test": int(len(yt)), "val": {}, "selected_on_val": None, "test": {}}
for nm, P in [("r2plus1d_18_16f", V2), ("r3d_18_16f", V3), ("frame_cnn_montage4", FM)]:
    res["val"][nm] = metrics(P, yv); print("VAL", nm, res["val"][nm]["acc"], res["val"][nm]["macro_f1"], flush=True)
best = None
grid = []
for w2i in range(0, 21):
    for w3i in range(0, 21 - w2i):
        w2, w3 = w2i / 20, w3i / 20; wm = round(1 - w2 - w3, 2)
        m = metrics(w2 * V2 + w3 * V3 + wm * FM, yv); grid.append({"w_r2": w2, "w_r3d": w3, "w_mont": wm, **m})
        key = (m["acc"], m["macro_f1"])
        if best is None or key > best[0]: best = (key, {"w_r2": w2, "w_r3d": w3, "w_mont": wm, **m})
res["val_grid_top5"] = sorted(grid, key=lambda g: (g["acc"], g["macro_f1"]), reverse=True)[:5]
res["selected_on_val"] = best[1]; s = best[1]
print("SELECTED on VAL:", s["w_r2"], s["w_r3d"], s["w_mont"], "val acc", s["acc"], "f1", s["macro_f1"], flush=True)
cands = [("val_selected", s["w_r2"], s["w_r3d"], s["w_mont"]), ("50_50_r2_r3", 0.5, 0.5, 0.0), ("0.6_0.3_0.1_mont", 0.6, 0.3, 0.1), ("0.4_0.4_0.2_mont", 0.4, 0.4, 0.2), ("0.5_0.3_0.2_mont", 0.5, 0.3, 0.2)]
for nm, w2, w3, wm in cands:
    Pv = w2 * V2 + w3 * V3 + wm * FM; Pt = w2 * T2["P"] + w3 * T3["P"] + wm * TM["P"]
    res["test"][nm] = {"weights": [w2, w3, wm], "val": metrics(Pv, yv), "test": metrics(Pt, yt)}
    t = res["test"][nm]["test"]
    print(f"TEST {nm:<18} w={w2}/{w3}/{wm} acc {t['acc']:5.1f} F1 {t['macro_f1']:5.1f} | L {t['per_class_f1']['landed']:4.1f} B {t['per_class_f1']['blocked']:4.1f} M {t['per_class_f1']['missed']:4.1f}", flush=True)
json.dump(res, open(HF / "val_selected_mix_report.json", "w"), indent=2)
