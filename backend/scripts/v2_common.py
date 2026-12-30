"""Shared pieces for the v2 (128px, 24-frame, all 29 Olympic videos) model evaluation."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import Dataset, DataLoader

HF = Path(r"C:\Users\USER\AppData\Local\Temp\rv_hf")
OUT = ["landed", "blocked", "missed"]
L8 = ["head_left_hand", "head_right_hand", "body_left_hand", "body_right_hand",
      "block_left_hand", "block_right_hand", "miss_left_hand", "miss_right_hand"]
L8_TO_OUT = np.array([0, 0, 0, 0, 1, 1, 2, 2])
TEST_TASKS = ["task_kam2_gh078416", "task_kam2_gh098416", "task_kam2_gh188416"]
VAL_TASKS = ["task_kam2_gh108416", "task_kam2_gh198416", "task_kam2_gh208416"]
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)

# tag -> (backbone, head, n_frames)
MODELS = {
    "r2_16f_3c": ("r2plus1d_18", 3, 16),
    "r3d_16f_3c": ("r3d_18", 3, 16),
    "swin_16f_3c": ("swin3d_t", 3, 16),
    "r2_24f_3c": ("r2plus1d_18", 3, 24),
    "r2_16f_8c": ("r2plus1d_18", 8, 16),
}


def build_model(backbone, ncls):
    V = torchvision.models.video
    if backbone == "r2plus1d_18":
        m = V.r2plus1d_18(weights=None)
    elif backbone == "r3d_18":
        m = V.r3d_18(weights=None)
    elif backbone == "swin3d_t":
        m = V.swin3d_t(weights=None)
    elif backbone == "s3d":
        m = V.s3d(weights=None)
    else:
        m = V.mvit_v2_s(weights=None)
    if backbone == "s3d":
        last = m.classifier[-1]
        m.classifier[-1] = nn.Conv3d(last.in_channels, ncls, kernel_size=1)
    elif hasattr(m, "fc") and isinstance(m.fc, nn.Linear):
        m.fc = nn.Linear(m.fc.in_features, ncls)
    elif hasattr(m, "head") and isinstance(m.head, nn.Linear):
        m.head = nn.Linear(m.head.in_features, ncls)
    else:
        raise SystemExit("no final layer for " + backbone)
    return m


def strip_head(m, backbone):
    if backbone in ("r2plus1d_18", "r3d_18", "mvit_v2_s"):
        m.fc = nn.Identity()
    elif backbone == "swin3d_t":
        m.head = nn.Identity()
    elif backbone == "s3d":
        m.classifier = nn.Identity()
    return m


def load_model(tag, head=True, device="cuda"):
    backbone, ncls, _ = MODELS[tag]
    m = build_model(backbone, ncls)
    sd = torch.load(HF / f"v2_model_{tag}.pt", map_location="cpu")
    m.load_state_dict(sd)
    if not head:
        strip_head(m, backbone)
    return m.to(device).eval()


class ViewDS(Dataset):
    """clips: (N, T, H, W, 3) array or mmap; idx: list of row ids; view: None or int (user clips are (N, 2, T, ...))."""

    def __init__(self, clips, idx, picks, view=None, train=False, size=0):
        self.clips, self.idx, self.picks, self.view, self.size = clips, list(idx), np.asarray(picks), view, size

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        clip = self.clips[i] if self.view is None else self.clips[i, self.view]
        fr = np.asarray(clip[self.picks], dtype=np.float32) / 255.0
        x = torch.from_numpy(fr).permute(3, 0, 1, 2)
        if self.size and x.shape[-1] != self.size:
            x = torch.nn.functional.interpolate(x[None], size=(x.shape[1], self.size, self.size),
                                                mode="bilinear", align_corners=False)[0]
        return (x - MEAN) / STD


def run_infer(model, clips, idx, picks, view=None, size=0, batch=16, device="cuda"):
    ld = DataLoader(ViewDS(clips, idx, picks, view, size=size), batch_size=batch, shuffle=False, num_workers=0)
    outs = []
    with torch.no_grad():
        for x in ld:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                lo = model(x.to(device, non_blocking=True))
            outs.append(lo.float().cpu().numpy())
    return np.concatenate(outs)


def to_probs3(logits, ncls):
    z = logits - logits.max(1, keepdims=True)
    P = np.exp(z); P = P / P.sum(1, keepdims=True)
    if ncls == 8:
        P = np.stack([P[:, 0:4].sum(1), P[:, 4:6].sum(1), P[:, 6:8].sum(1)], 1)
    return P


def load_v2():
    meta = [m for m in json.load(open(HF / "clips24_128_meta.json", encoding="utf-8")) if m.get("ok")]
    rows = np.array([m["i"] for m in meta])
    y8 = np.array([L8.index(m["label8"]) for m in meta])
    y3 = L8_TO_OUT[y8]
    groups = np.array([m["task"] for m in meta])
    clips = np.load(HF / "clips24_128.npy", mmap_mode="r")
    return dict(meta=meta, rows=rows, y8=y8, y3=y3, groups=groups, clips=clips)


def metrics(P, y):
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
    pr = P.argmax(1)
    p, r, f1c, s = precision_recall_fscore_support(y, pr, labels=[0, 1, 2], zero_division=0)
    return {
        "acc": round(float(accuracy_score(y, pr) * 100), 1),
        "macro_f1": round(float(f1_score(y, pr, average="macro") * 100), 1),
        "per_class_f1": {OUT[i]: round(float(f1c[i] * 100), 1) for i in range(3)},
        "per_class_recall": {OUT[i]: round(float(r[i] * 100), 1) for i in range(3)},
        "confusion": confusion_matrix(y, pr, labels=[0, 1, 2]).tolist(),
    }


def abstention(P, y, thresholds):
    """Coverage and accuracy of the clips kept when max-prob >= threshold."""
    conf = P.max(1)
    pred = P.argmax(1)
    rows = []
    for t in thresholds:
        keep = conf >= t
        n = int(keep.sum())
        if n == 0:
            rows.append({"threshold": t, "kept": 0, "coverage": 0.0, "acc_kept": None, "landed_precision_kept": None})
            continue
        acc = float((pred[keep] == y[keep]).mean() * 100)
        lp = None
        if (pred[keep] == 0).sum() > 0:
            lp = float((y[keep][pred[keep] == 0] == 0).mean() * 100)
        rows.append({"threshold": t, "kept": n, "coverage": round(n / len(y) * 100, 1),
                     "acc_kept": round(acc, 1), "landed_precision_kept": None if lp is None else round(lp, 1)})
    return rows
