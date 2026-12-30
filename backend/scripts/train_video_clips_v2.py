"""Train a raw-video punch classifier on all 29 Olympic videos (24x128x128 clips).

Supports 3-class outcome head or 8-class punch head (collapsed to 3 at test),
several backbones (r2plus1d_18, r3d_18, swin3d_t, s3d, mvit_v2_s).
Same grouped split as the first experiment: test = gh078416, gh098416, gh188416;
val = gh108416, gh198416, gh208416; train = the other 23 videos.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_recall_fscore_support

HF = Path(r"C:\Users\USER\AppData\Local\Temp\rv_hf")
OUT = ["landed", "blocked", "missed"]
L8 = ["head_left_hand", "head_right_hand", "body_left_hand", "body_right_hand",
      "block_left_hand", "block_right_hand", "miss_left_hand", "miss_right_hand"]
L8_TO_OUT = np.array([0, 0, 0, 0, 1, 1, 2, 2])
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)
TEST_TASKS = ["task_kam2_gh078416", "task_kam2_gh098416", "task_kam2_gh188416"]
VAL_TASKS = ["task_kam2_gh108416", "task_kam2_gh198416", "task_kam2_gh208416"]
C3 = torch.tensor(L8_TO_OUT)


class ClipDS(Dataset):
    def __init__(self, clips, rows, y, picks, train, size=0, hflip=False):
        self.clips, self.rows, self.y, self.picks, self.train, self.size = clips, rows, y, picks, train, size
        self.hflip = hflip

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        clip = self.clips[self.rows[k]]
        fr = clip[self.picks].astype(np.float32) / 255.0
        x = torch.from_numpy(fr).permute(3, 0, 1, 2)
        if self.size and x.shape[-1] != self.size:
            x = torch.nn.functional.interpolate(x[None], size=(x.shape[1], self.size, self.size), mode="bilinear", align_corners=False)[0]
        if self.hflip:
            x = torch.flip(x, dims=[3])
        if self.train:
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[3])
            x = x * (0.9 + 0.2 * torch.rand(1).item()) + (-0.08 + 0.16 * torch.rand(1).item())
            x = x.clamp(0.0, 1.0)
        return (x - MEAN) / STD, int(self.y[k])


def evaluate(model, loader, device, out_mode="3"):
    model.eval()
    probs, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(x)
            P = torch.softmax(logits.float(), 1).cpu().numpy()
            if out_mode == "8":
                P3 = np.stack([P[:, 0:4].sum(1), P[:, 4:6].sum(1), P[:, 6:8].sum(1)], 1)
            else:
                P3 = P
            probs.append(P3)
            ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def map3(P8):
    return np.stack([P8[:, 0:4].sum(1), P8[:, 4:6].sum(1), P8[:, 6:8].sum(1)], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="")
    ap.add_argument("--backbone", default="r2plus1d_18", choices=["r2plus1d_18", "r3d_18", "s3d", "swin3d_t", "mvit_v2_s"])
    ap.add_argument("--resize", type=int, default=0)
    ap.add_argument("--head", choices=["3", "8"], default="3")
    ap.add_argument("--data", default="clips24_128.npy")
    ap.add_argument("--meta", default="clips24_128_meta.json")
    ap.add_argument("--limit-train", type=int, default=0)
    args = ap.parse_args()
    tag = args.tag or f"{args.backbone}_{args.frames}f_{args.head}c"
    ncls = int(args.head)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = json.load(open(HF / args.meta, encoding="utf-8"))
    ok = [m for m in meta if m.get("ok")]
    rows = np.array([m["i"] for m in ok])
    y8 = np.array([L8.index(m["label8"]) for m in ok])
    y3 = np.array(L8_TO_OUT)[y8]
    y = y8 if ncls == 8 else y3
    groups = np.array([m["task"] for m in ok])
    clips = np.load(HF / args.data, mmap_mode="r")
    nslot = clips.shape[1]
    picks = np.round(np.linspace(0, nslot - 1, args.frames)).astype(int)

    te = np.isin(groups, TEST_TASKS); va = np.isin(groups, VAL_TASKS)
    tr = ~(te | va)
    if args.limit_train:
        rng = np.random.RandomState(args.seed)
        idx_tr = np.where(tr)[0]
        tr = np.zeros_like(tr); tr[rng.choice(idx_tr, min(args.limit_train, len(idx_tr)), replace=False)] = True
    print(f"train={tr.sum()} val={va.sum()} test={te.sum()} frames={args.frames}/{nslot} head={ncls} "
          f"classes_train={np.bincount(y[tr], minlength=ncls).tolist()}", flush=True)

    rsize = args.resize or (224 if args.backbone == "s3d" else 0)
    tr_ds = ClipDS(clips, rows[tr], y[tr], picks, True, rsize)
    va_ds = ClipDS(clips, rows[va], y[va], picks, False, rsize)
    te_ds = ClipDS(clips, rows[te], y[te], picks, False, rsize)
    tr_ld = DataLoader(tr_ds, batch_size=args.batch, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    eb = 4 if args.backbone in ("swin3d_t", "s3d") else 16
    va_ld = DataLoader(va_ds, batch_size=eb, shuffle=False, num_workers=0)
    te_ld = DataLoader(te_ds, batch_size=eb, shuffle=False, num_workers=0)

    V = torchvision.models.video
    if args.backbone == "r2plus1d_18":
        model = V.r2plus1d_18(weights=V.R2Plus1D_18_Weights.KINETICS400_V1)
    elif args.backbone == "r3d_18":
        model = V.r3d_18(weights=V.R3D_18_Weights.KINETICS400_V1)
    elif args.backbone == "s3d":
        model = V.s3d(weights=V.S3D_Weights.KINETICS400_V1)
    elif args.backbone == "swin3d_t":
        ckpt = Path(r"C:\Users\USER\.cache\torch\hub\checkpoints\swin3d_t-7615ae03.pth")
        model = V.swin3d_t(weights=None)
        sd = torch.load(ckpt, map_location="cpu")
        missing, unexpected = model.load_state_dict({k.replace("head.weight", "head.weight"): v for k, v in sd.items()
                                                     if not k.startswith("head.")}, strict=False)
        print("swin pretrained loaded; missing", [m for m in missing if "head" not in m][:3], "unexpected", unexpected[:3], flush=True)
    else:
        model = V.mvit_v2_s(weights=V.MViT_V2_S_Weights.KINETICS400_V1)
    if args.backbone == "s3d":
        last = model.classifier[-1]
        model.classifier[-1] = nn.Conv3d(last.in_channels, ncls, kernel_size=1)
    elif hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
        model.fc = nn.Linear(model.fc.in_features, ncls)
    elif hasattr(model, "head") and isinstance(model.head, nn.Linear):
        model.head = nn.Linear(model.head.in_features, ncls)
    else:
        raise SystemExit("no final layer found")
    model = model.to(device)
    counts = np.bincount(y[tr], minlength=ncls).astype(float)
    cw = torch.tensor(counts.sum() / (ncls * np.maximum(counts, 1.0)), dtype=torch.float32).to(device)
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
        P3v, yv = evaluate(model, va_ld, device, "8" if ncls == 8 else "3")
        yv = np.asarray(yv).astype(int)
        truev = L8_TO_OUT[yv] if ncls == 8 else yv
        pr = P3v.argmax(1)
        va_acc = accuracy_score(truev, pr) * 100
        va_f1 = f1_score(truev, pr, average="macro") * 100
        peak = torch.cuda.max_memory_allocated() / 1048576 if device.type == "cuda" else 0
        print(f"epoch {ep}/{args.epochs} loss {loss_sum/max(1,nb):.3f} val_acc {va_acc:.1f} val_f1 {va_f1:.1f} "
              f"({time.time()-t0:.0f}s, peakVRAM {peak:.0f}MB)", flush=True)
        if va_f1 > best_f1:
            best_f1 = va_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    P3t, yt = evaluate(model, te_ld, device, "8" if ncls == 8 else "3")
    yt = np.asarray(yt).astype(int)
    pred = P3t.argmax(1)
    true3 = L8_TO_OUT[yt] if ncls == 8 else yt
    te_acc = accuracy_score(true3, pred) * 100
    te_f1 = f1_score(true3, pred, average="macro") * 100
    p, r, f1c, s = precision_recall_fscore_support(true3, pred, labels=[0, 1, 2], zero_division=0)
    cm = confusion_matrix(true3, pred, labels=[0, 1, 2])
    print(f"TEST acc {te_acc:.1f} macro_f1 {te_f1:.1f} n={len(true3)}", flush=True)
    for i, c in enumerate(OUT):
        print(f"  {c:<8} P {p[i]*100:5.1f} R {r[i]*100:5.1f} F1 {f1c[i]*100:5.1f} support {int(s[i])}", flush=True)
    print("  confusion:", cm.tolist(), flush=True)
    torch.save(model.state_dict(), HF / f"v2_model_{tag}.pt")
    report = {"tag": tag, "backbone": args.backbone, "frames": args.frames, "head": ncls, "resize": rsize,
              "test_acc": round(float(te_acc), 1), "test_macro_f1": round(float(te_f1), 1), "n_test": int(len(true3)),
              "n_train": int(tr.sum()), "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
              "per_class": {OUT[i]: {"precision": round(float(p[i]*100), 1), "recall": round(float(r[i]*100), 1),
                                     "f1": round(float(f1c[i]*100), 1), "support": int(s[i])} for i in range(3)},
              "confusion": cm.tolist(), "best_val_f1": round(float(best_f1), 1),
              "seconds": round(time.time() - t_all), "test_tasks": TEST_TASKS}
    json.dump(report, open(HF / f"v2_report_{tag}.json", "w"), indent=2)
    np.savez(HF / f"v2_probs_{tag}.npz", P=P3t, y=true3, y8=y8[te], groups=groups[te], rows=rows[te])
    print("saved", HF / f"v2_model_{tag}.pt", flush=True)


if __name__ == "__main__":
    main()
