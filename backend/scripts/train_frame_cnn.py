"""CompuBox-like two-stage test: 2D CNN on key-frame montage (4 frames) and single contact frame."""
import json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split

HF = Path(r"C:\Users\USER\AppData\Local\Temp\rv_hf")
OUT = ["landed", "blocked", "missed"]
TEST_TASKS = ["task_kam2_gh078416", "task_kam2_gh098416", "task_kam2_gh188416"]
VAL_TASKS = ["task_kam2_gh108416", "task_kam2_gh198416", "task_kam2_gh208416"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
device = torch.device("cuda")

def montage(clip, picks):
    fr = [np.asarray(clip[k]) for k in picks]           # 4 x 96 x 96 x 3
    top = np.concatenate([fr[0], fr[1]], axis=1); bot = np.concatenate([fr[2], fr[3]], axis=1)
    return np.concatenate([top, bot], axis=0)           # 192 x 192 x 3

class FrameDS(Dataset):
    def __init__(self, clips, rows, y, mode, train):
        self.clips, self.rows, self.y, self.mode, self.train = clips, rows, y, mode, train
    def __len__(self): return len(self.rows)
    def __getitem__(self, k):
        c = self.clips[self.rows[k]]
        if self.mode == "montage":
            img = montage(c, [6, 9, 12, 14])
        elif self.mode == "contact":
            img = np.asarray(c[12])
        else:
            img = np.asarray(c[13])
        x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)
        if img.shape[0] != 192:
            x = torch.nn.functional.interpolate(x[None], size=(160, 160), mode="bilinear", align_corners=False)[0]
        if self.train:
            if torch.rand(1).item() < 0.5: x = torch.flip(x, dims=[2])
            x = (x * (0.9 + 0.2 * torch.rand(1).item()) + (-0.08 + 0.16 * torch.rand(1).item())).clamp(0, 1)
        return (x - MEAN) / STD, int(self.y[k])

def evaluate(model, ld):
    model.eval(); ps, ys = [], []
    with torch.no_grad():
        for x, yy in ld:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                lo = model(x.to(device))
            ps.append(torch.softmax(lo.float(), 1).cpu().numpy()); ys.append(yy.numpy())
    P = np.concatenate(ps); yy = np.concatenate(ys); pr = P.argmax(1)
    return accuracy_score(yy, pr)*100, f1_score(yy, pr, average="macro")*100, P, yy

def run(mode, epochs=8, lr=3e-4, batch=32, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    meta = [m for m in json.load(open(HF / "clips_meta.json", encoding="utf-8")) if m.get("ok")]
    rows = np.array([m["i"] for m in meta]); y = np.array([OUT.index(m["outcome"]) for m in meta]); groups = np.array([m["task"] for m in meta])
    clips = np.load(HF / "clips.npy", mmap_mode="r")
    te = np.isin(groups, TEST_TASKS); va = np.isin(groups, VAL_TASKS); tr = ~(te | va)
    tr_ld = DataLoader(FrameDS(clips, rows[tr], y[tr], mode, True), batch_size=batch, shuffle=True, drop_last=True)
    va_ld = DataLoader(FrameDS(clips, rows[va], y[va], mode, False), batch_size=64)
    te_ld = DataLoader(FrameDS(clips, rows[te], y[te], mode, False), batch_size=64)
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 3); model = model.to(device)
    counts = np.bincount(y[tr], minlength=3).astype(float)
    cw = torch.tensor(counts.sum() / (3.0 * np.maximum(counts, 1.0)), dtype=torch.float32).to(device)
    crit = nn.CrossEntropyLoss(weight=cw)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")
    best_f1, best_state, t0 = -1.0, None, time.time()
    for ep in range(1, epochs + 1):
        model.train(); ls = 0.0; nb = 0
        for x, yy in tr_ld:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = crit(model(x.to(device)), yy.to(device))
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); ls += float(loss.item()); nb += 1
        sched.step()
        va_acc, va_f1, _, _ = evaluate(model, va_ld)
        print(f"[{mode}] epoch {ep}/{epochs} loss {ls/max(1,nb):.3f} val_acc {va_acc:.1f} val_f1 {va_f1:.1f}", flush=True)
        if va_f1 > best_f1:
            best_f1 = va_f1; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    acc, f1, P, yy = evaluate(model, te_ld); pr = P.argmax(1)
    p, r, fc, s = precision_recall_fscore_support(yy, pr, labels=[0, 1, 2], zero_division=0); cm = confusion_matrix(yy, pr, labels=[0, 1, 2])
    print(f"[{mode}] TEST acc {acc:.1f} macro_f1 {f1:.1f} | landed F1 {fc[0]*100:.1f} blocked F1 {fc[1]*100:.1f} missed F1 {fc[2]*100:.1f} | conf {cm.tolist()} ({time.time()-t0:.0f}s)", flush=True)
    rep = {"mode": mode, "backbone": "resnet18(ImageNet)", "test_acc": round(float(acc), 1), "test_macro_f1": round(float(f1), 1), "n_test": int(len(yy)), "epochs": epochs, "lr": lr,
           "best_val_f1": round(float(best_f1), 1), "per_class": {OUT[i]: {"precision": round(float(p[i]*100),1), "recall": round(float(r[i]*100),1), "f1": round(float(fc[i]*100),1), "support": int(s[i])} for i in range(3)}, "confusion": cm.tolist()}
    json.dump(rep, open(HF / f"frame_report_{mode}.json", "w"), indent=2)
    np.savez(HF / f"frame_probs_{mode}.npz", P=P, y=yy, rows=rows[te], groups=groups[te])
    torch.save(model.state_dict(), HF / f"frame_model_{mode}.pt")

if __name__ == "__main__":
    import sys
    modes = sys.argv[1:] or ["montage", "contact"]
    for m in modes: run(m)
