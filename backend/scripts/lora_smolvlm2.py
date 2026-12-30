"""Fine-tune SmolVLM2-2.2B with manual LoRA (no peft) on the Olympic punch clips.

Vision tower stays frozen; LoRA (rank r) is added to the language-model attention and MLP
projections. Trained on a stratified subset of training videos, tested on the same 3 unseen
videos (183 clips). Writes v2_vlm_lora_probs.npz and report JSON.
"""
import os
os.environ["DISABLE_KERNEL_MAPPING"] = "1"
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

HF = Path(r"C:\Users\USER\AppData\Local\Temp\rv_hf")
MODEL = str(HF / "smolvlm2")
OUT = ["landed", "blocked", "missed"]
L8 = ["head_left_hand", "head_right_hand", "body_left_hand", "body_right_hand",
      "block_left_hand", "block_right_hand", "miss_left_hand", "miss_right_hand"]
L8_TO_OUT = np.array([0, 0, 0, 0, 1, 1, 2, 2])
TEST_TASKS = ["task_kam2_gh078416", "task_kam2_gh098416", "task_kam2_gh188416"]
VAL_TASKS = ["task_kam2_gh108416", "task_kam2_gh198416", "task_kam2_gh208416"]
PROMPT = ("These images are frames of one short boxing clip, in time order. An attacker throws one punch. "
          "Did the punch LAND on the head or body, get BLOCKED by the opponent's glove or arm, or MISS everything? "
          "Answer with exactly one word: landed, blocked, or missed.")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=dev))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        out = self.base(x)
        # compute LoRA in float32 for stability, cast back
        dt = out.dtype
        h = (x.float() @ self.lora_a.t()) @ self.lora_b.t()
        return out + (h * self.scale).to(dt)


def add_lora(model, r, alpha, targets=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")):
    n = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        leaf = name.split(".")[-1]
        if leaf not in targets:
            continue
        if "vision" in name:
            continue
        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], LoRALinear(module, r, alpha))
        n += 1
    return n


def build_inputs(proc, clip, picks, answer=None):
    frames = [Image.fromarray(np.asarray(clip[k])).convert("RGB") for k in picks]
    content = [{"type": "image", "url": im} for im in frames] + [{"type": "text", "text": PROMPT}]
    msgs = [{"role": "user", "content": content}]
    if answer is None:
        inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        return inputs, None
    prompt_inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
    n_prompt = prompt_inputs["input_ids"].shape[1]
    msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    full = proc.apply_chat_template(msgs, add_generation_prompt=False, tokenize=True, return_dict=True, return_tensors="pt")
    labels = full["input_ids"].clone()
    labels[:, :n_prompt] = -100
    # also mask padding
    if "attention_mask" in full:
        labels[full["attention_mask"] == 0] = -100
    full["labels"] = labels
    return full, n_prompt


def parse(t):
    s = t.lower().strip()
    for lab in ("blocked", "landed", "missed"):
        if s.startswith(lab):
            return lab
    for lab in ("blocked", "landed", "missed"):
        if lab in s:
            return lab
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--train-clips", type=int, default=1200)
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--tag", default="lora")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    from transformers import AutoProcessor, AutoModelForImageTextToText
    proc = AutoProcessor.from_pretrained(MODEL)
    ip = proc.image_processor
    ip.do_image_splitting = False
    ip.max_image_size = {"longest_edge": 256}
    try:
        from transformers.image_utils import SizeDict
        ip.size = SizeDict(longest_edge=256)
    except Exception:
        ip.size = {"longest_edge": 256}
    grid = ip.max_image_size["longest_edge"] // 14
    proc.image_seq_len = (grid * grid) // 9
    model = AutoModelForImageTextToText.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="cuda", attn_implementation="eager")
    for p in model.parameters():
        p.requires_grad = False
    n_lora = add_lora(model, args.rank, args.alpha)
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        print("gradient checkpointing enabled", flush=True)
    except Exception as e:
        print("gc enable failed:", str(e)[:120], flush=True)
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"lora modules {n_lora}, trainable params {sum(p.numel() for p in params)}", flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    meta = [m for m in json.load(open(HF / "clips24_128_meta.json", encoding="utf-8")) if m.get("ok")]
    clips = np.load(HF / "clips24_128.npy", mmap_mode="r")
    nslot = clips.shape[1]
    picks = np.round(np.linspace(0, nslot - 1, args.frames)).astype(int)
    groups = np.array([m["task"] for m in meta])
    y3 = L8_TO_OUT[np.array([L8.index(m["label8"]) for m in meta])]
    rows = np.array([m["i"] for m in meta])
    te = np.isin(groups, TEST_TASKS); va = np.isin(groups, VAL_TASKS); tr = ~(te | va)
    tr_idx = np.where(tr)[0]
    had = np.array([m.get("had", False) for m in meta])
    # prefer already-extracted rows (had=True was set by previous failed run? fall back to all)
    rng = np.random.RandomState(args.seed)
    if args.train_clips and args.train_clips < len(tr_idx):
        # stratified by class
        sel = []
        for c in range(3):
            ci = tr_idx[y3[tr_idx] == c]
            k = int(round(args.train_clips * len(ci) / len(tr_idx)))
            sel.extend(rng.choice(ci, min(k, len(ci)), replace=False).tolist())
        tr_idx = np.array(sel)
    print(f"train clips {len(tr_idx)} test {te.sum()} val {va.sum()}", flush=True)

    def eval_split(mask, limit=0):
        model.eval()
        idxs = np.where(mask)[0]
        if limit:
            idxs = idxs[:limit]
        P, Y = [], []
        t0 = time.time()
        with torch.no_grad():
            for j, i in enumerate(idxs):
                inputs, _ = build_inputs(proc, clips[rows[i]], picks, None)
                inputs = {k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in inputs.items()}
                gen = model.generate(**inputs, max_new_tokens=3, do_sample=False)
                n_in = inputs["input_ids"].shape[1]
                ans = proc.batch_decode(gen[:, n_in:], skip_special_tokens=True)[0]
                pred = parse(ans)
                probs = np.zeros(3)
                if pred in OUT:
                    probs[OUT.index(pred)] = 1.0
                else:
                    probs[:] = 1 / 3
                P.append(probs); Y.append(int(y3[i]))
                if (j + 1) % 25 == 0:
                    print(f"  eval {j+1}/{len(idxs)} {(time.time()-t0)/(j+1):.2f}s/clip vram {torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
        P = np.array(P); Y = np.array(Y)
        acc = (P.argmax(1) == Y).mean() * 100
        from sklearn.metrics import f1_score
        f1 = f1_score(Y, P.argmax(1), average="macro") * 100
        preds = P.argmax(1)
        dist = {OUT[c]: int((preds == c).sum()) for c in range(3)}
        print(f"  EVAL n={len(Y)} acc {acc:.1f} macro_f1 {f1:.1f} pred_dist {dist}", flush=True)
        return P, Y, acc, f1

    # dry bench / training
    model.train()
    scaler = torch.amp.GradScaler("cuda")
    t0 = time.time(); loss_acc = 0.0; n_ok = 0
    order = rng.permutation(len(tr_idx))
    step = 0; ptr = 0; opt.zero_grad(set_to_none=True)
    n_bench = args.bench if args.bench else args.steps
    while step < n_bench:
        batch_rows = []
        for _ in range(args.grad_accum):
            batch_rows.append(tr_idx[order[ptr % len(order)]]); ptr += 1
        for i in batch_rows:
            answer = OUT[int(y3[i])]
            inputs, n_prompt = build_inputs(proc, clips[rows[i]], picks, answer)
            inputs = {k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in inputs.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = model(**inputs)
                loss = out.loss / args.grad_accum
            scaler.scale(loss).backward()
            loss_acc += float(loss.item()) * args.grad_accum; n_ok += 1
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        step += 1
        if args.bench:
            print(f"bench step {step} loss {loss_acc/max(1,n_ok):.3f} {(time.time()-t0)/step:.2f}s/step "
                  f"peakVRAM {torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
            if step == 1: print("input keys", list(inputs.keys()), "seq", inputs["input_ids"].shape, flush=True)
        elif step % 20 == 0:
            print(f"step {step}/{args.steps} loss {loss_acc/max(1,n_ok):.3f} {(time.time()-t0)/step:.2f}s/step "
                  f"peakVRAM {torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
            loss_acc = 0.0; n_ok = 0
        if args.bench and step >= args.bench:
            break
    if args.bench:
        print("bench done", flush=True)
        return
    Pv, Yv, vacc, vf1 = eval_split(va)
    Pt, Yt, tacc, tf1 = eval_split(te, args.eval_limit)
    np.savez(HF / f"vlm_{args.tag}_probs.npz", P=Pt, y=Yt, val_P=Pv, val_y=Yv)
    rep = {"tag": args.tag, "model": "SmolVLM2-2.2B-Instruct + LoRA (manual, vision frozen)", "rank": args.rank,
           "frames": args.frames, "steps": args.steps, "batch_eff": args.batch * args.grad_accum, "train_clips": int(len(tr_idx)),
           "lr": args.lr, "val_acc": round(float(vacc), 1), "val_f1": round(float(vf1), 1),
           "test_acc": round(float(tacc), 1), "test_macro_f1": round(float(tf1), 1), "n_test": int(len(Yt)),
           "pred_dist": {OUT[c]: int((Pt.argmax(1) == c).sum()) for c in range(3)},
           "seconds": round(time.time() - t0)}
    json.dump(rep, open(HF / f"vlm_{args.tag}_report.json", "w"), indent=2)
    print("saved", rep, flush=True)


if __name__ == "__main__":
    main()
