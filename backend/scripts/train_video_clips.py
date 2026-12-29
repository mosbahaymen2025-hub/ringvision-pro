"""Train a raw-video clip classifier (r2plus1d_18) on Olympic punch clips."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

HF = Path(r"C:\Users\USER\AppData\Local\Temp\rv_hf")
OUT = ["landed", "blocked", "missed"]
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)
TEST_TASKS = ["task_kam2_gh078416", "task_kam2_gh098416", "task_kam2_gh188416"]
VAL_TASKS = ["task_kam2_gh108416", "task_kam2_gh198416", "task_kam2_gh208416"]


class ClipDS(Dataset):
    def __init__(self, clips, rows, y, picks, train, size=0):
        self.clips, self.rows, self.y, self.picks, self.train, self.size = clips, rows, y, picks, train, size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        clip = self.clips[self.rows[k]]
        fr = clip[self.picks].astype(np.float32) / 255.0          # (T, H, W, 3)
        x = torch.from_numpy(fr).permute(3, 0, 1, 2)              # (3, T, H, W)
        if self.size and x.shape[-1] != self.size:
            x = torch.nn.functional.interpolate(x[None], size=(x.shape[1], self.size, self.size), mode="trilinear", align_corners=False)[0]
        if self.train:
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[3])
            x = x * (0.9 + 0.2 * torch.rand(1).item()) + (-0.08 + 0.16 * torch.rand(1).item())
            x = x.clamp(0.0, 1.0)
        return (x - MEAN) / STD, int(self.y[k])


def evaluate(model, loader, device, n=3):
    model.eval()
    probs, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(x)
            probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
            ys.append(y.numpy())
    P = np.concatenate(probs); yy = np.concatenate(ys)
    pred = P.argmax(1)
    acc = accuracy_score(yy, pred) * 100
    f1 = f1_score(yy, pred, average="macro") * 100
    return acc, f1, P, yy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["grouped", "random"], default="grouped")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="")
    ap.add_argument("--backbone", default="r2plus1d_18", choices=["r2plus1d_18", "r3d_18", "s3d", "mvit_v2_s"])
    ap.add_argument("--resize", type=int, default=0)
    args = ap.parse_args()
    tag = args.tag or args.split
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = json.load(open(HF / "clips_meta.json", encoding="utf-8"))
    ok = [m for m in meta if m.get("ok")]
    rows = np.array([m["i"] for m in ok])
    y = np.array([OUT.index(m["outcome"]) for m in ok])
    groups = np.array([m["task"] for m in ok])
    clips = np.load(HF / "clips.npy", mmap_mode="r")
    picks = np.round(np.linspace(0, 15, args.frames)).astype(int)

    if args.split == "grouped":
        te = np.isin(groups, TEST_TASKS); va = np.isin(groups, VAL_TASKS)
        tr = ~(te | va)
    else:
        idx = np.arange(len(y))
        tr, te_all = train_test_split(idx, test_size=0.2, random_state=args.seed, stratify=y)
        va, te = train_test_split(te_all, test_size=0.5, random_state=args.seed, stratify=y[te_all])
    print(f"split={args.split} train={tr.sum()} val={va.sum()} test={te.sum()} classes_train={np.bincount(y[tr], minlength=3).tolist()}", flush=True)

    rsize = args.resize or (160 if args.backbone == "s3d" else 0)
    tr_ds = ClipDS(clips, rows[tr], y[tr], picks, True, rsize)
    va_ds = ClipDS(clips, rows[va], y[va], picks, False, rsize)
    te_ds = ClipDS(clips, rows[te], y[te], picks, False, rsize)
    tr_ld = DataLoader(tr_ds, batch_size=args.batch, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    va_ld = DataLoader(va_ds, batch_size=16, shuffle=False, num_workers=0)
    te_ld = DataLoader(te_ds, batch_size=16, shuffle=False, num_workers=0)

    V = torchvision.models.video
    if args.backbone == "r2plus1d_18":
        model = V.r2plus1d_18(weights=V.R2Plus1D_18_Weights.KINETICS400_V1)
    elif args.backbone == "r3d_18":
        model = V.r3d_18(weights=V.R3D_18_Weights.KINETICS400_V1)
    elif args.backbone == "s3d":
        model = V.s3d(weights=V.S3D_Weights.KINETICS400_V1)
    else:
        model = V.mvit_v2_s(weights=V.MViT_V2_S_Weights.KINETICS400_V1)
    if args.backbone == "s3d":
        last = model.classifier[-1]
        model.classifier[-1] = nn.Conv3d(last.in_channels, 3, kernel_size=1)
    elif hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
        model.fc = nn.Linear(model.fc.in_features, 3)
    elif hasattr(model, "head") and isinstance(model.head, nn.Linear):
        model.head = nn.Linear(model.head.in_features, 3)
    else:
        raise SystemExit("no final layer found")
    model = model.to(device)
    counts = np.bincount(y[tr], minlength=3).astype(float)
    cw = torch.tensor(counts.sum() / (3.0 * np.maximum(counts, 1.0)), dtype=torch.float32).to(device)
    crit = nn.CrossEntropyLoss(weight=cw)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")

    best_f1, best_state = -1.0, None
    t_all = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); loss_sum = 0.0; nb = 0
        for x, yy in tr_ld:
            x = x.to(device, non_blocking=True); yy = yy.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = crit(model(x), yy)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            loss_sum += float(loss.item()); nb += 1
        sched.step()
        va_acc, va_f1, _, _ = evaluate(model, va_ld, device)
        print(f"epoch {ep}/{args.epochs} loss {loss_sum/max(1,nb):.3f} val_acc {va_acc:.1f} val_f1 {va_f1:.1f} ({time.time()-t0:.0f}s)", flush=True)
        if va_f1 > best_f1:
            best_f1 = va_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    te_acc, te_f1, P, yy = evaluate(model, te_ld, device)
    pred = P.argmax(1)
    p, r, f1c, s = precision_recall_fscore_support(yy, pred, labels=[0, 1, 2], zero_division=0)
    cm = confusion_matrix(yy, pred, labels=[0, 1, 2])
    print(f"TEST[{args.split}] acc {te_acc:.1f} macro_f1 {te_f1:.1f} n={len(yy)}", flush=True)
    for i, c in enumerate(OUT):
        print(f"  {c:<8} P {p[i]*100:5.1f} R {r[i]*100:5.1f} F1 {f1c[i]*100:5.1f} support {int(s[i])}", flush=True)
    print("  confusion (rows=true landed/blocked/missed):", cm.tolist(), flush=True)
    torch.save(model.state_dict(), HF / f"video_model_{tag}.pt")
    report = {"split": args.split, "tag": tag, "backbone": args.backbone, "resize": (args.resize or (160 if args.backbone == "s3d" else 0)), "test_acc": round(float(te_acc), 1), "test_macro_f1": round(float(te_f1), 1),
              "n_test": int(len(yy)), "n_train": int(tr.sum()), "epochs": args.epochs, "frames": args.frames, "lr": args.lr,
              "per_class": {OUT[i]: {"precision": round(float(p[i]*100), 1), "recall": round(float(r[i]*100), 1),
                                     "f1": round(float(f1c[i]*100), 1), "support": int(s[i])} for i in range(3)},
              "confusion": cm.tolist(), "best_val_f1": round(float(best_f1), 1),
              "seconds": round(time.time() - t_all), "test_tasks": TEST_TASKS if args.split == "grouped" else None}
    json.dump(report, open(HF / f"video_report_{tag}.json", "w"), indent=2)
    np.savez(HF / f"video_probs_{tag}.npz", P=P, y=yy, groups=groups[te], rows=rows[te])
    print("saved", HF / f"video_model_{tag}.pt", flush=True)


if __name__ == "__main__":
    main()
