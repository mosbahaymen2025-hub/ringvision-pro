"""Zero-shot SmolVLM2-2.2B on the 183 unseen-video test clips."""
import os
os.environ["DISABLE_KERNEL_MAPPING"] = "1"
import json, sys, time, re
from pathlib import Path
import torch
from PIL import Image
import numpy as np

HF = Path(r"C:\Users\USER\AppData\Local\Temp\rv_hf")
MODEL = str(HF / "smolvlm2")
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0
idx = json.load(open(HF / "vlm_test_index.json"))
outp = HF / "vlm_preds.jsonl"
done = set()
if outp.exists():
    for line in open(outp, encoding="utf-8"):
        try: done.add(json.loads(line)["row"])
        except Exception: pass
todo = [x for x in idx if x["row"] not in done]
if LIMIT: todo = todo[:LIMIT]
print("todo", len(todo), "done", len(done), flush=True)
if not todo: sys.exit(0)

from transformers import AutoProcessor, AutoModelForImageTextToText
proc = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForImageTextToText.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="cuda", attn_implementation="eager")
model.eval()
ip = proc.image_processor
ip.do_image_splitting = False
ip.max_image_size = {"longest_edge": 256}
try:
    from transformers.image_utils import SizeDict
    ip.size = SizeDict(longest_edge=256)
except Exception as e:
    print("SizeDict fail", e, flush=True)
    ip.size = {"longest_edge": 256}
_grid = ip.max_image_size["longest_edge"] // 14
proc.image_seq_len = (_grid * _grid) // 9  # SmolVLM: ((img//14)^2)/(3^2) tokens per image
print("img cfg", ip.size, "tokens/img", proc.image_seq_len, flush=True)
print("model loaded", flush=True)
PROMPT = ("This is a short boxing clip: an attacker throws one punch at the opponent. "
          "Look carefully at the fist and the opponent. Did the punch LAND on the head or body, "
          "get BLOCKED by the opponent's glove or arm, or MISS everything? "
          "Answer with exactly one word: landed, blocked, or missed.")
def parse(t):
    s = t.lower().strip()
    for lab in ("blocked", "landed", "missed"):
        if lab in s: return lab
    if "block" in s or "parry" in s or "guard" in s: return "blocked"
    if "miss" in s: return "missed"
    if "land" in s or "hit" in s: return "landed"
    return "other:" + s[:20]
clips = np.load(HF / "clips.npy", mmap_mode="r")
t0 = time.time(); n = 0
with open(outp, "a", encoding="utf-8") as f:
    for x in todo:
        picks = np.round(np.linspace(0, 15, 8)).astype(int)
        frames = [Image.fromarray(np.asarray(clips[x["row"]][k])).convert("RGB") for k in picks]
        content = [{"type": "image", "url": im} for im in frames] + [{"type": "text", "text": "These 8 images are frames of one short boxing clip, in time order. " + PROMPT}]
        msgs = [{"role": "user", "content": content}]
        try:
            inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
            inputs = {k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in inputs.items()}
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=6, do_sample=False)
            n_in = inputs["input_ids"].shape[1]
            if n == 0: print("input tokens", n_in, "keys", list(inputs.keys()), flush=True)
            ans = proc.batch_decode(gen[:, n_in:], skip_special_tokens=True)[0].strip()
            rec = {"row": x["row"], "y": x["y"], "raw": ans, "pred": parse(ans)}
        except Exception as e:
            rec = {"row": x["row"], "y": x["y"], "raw": "", "pred": "error", "err": str(e)[:200]}
            print("ERR", x["row"], str(e)[:200], flush=True)
        f.write(json.dumps(rec) + "\n"); f.flush(); n += 1
        if n % 10 == 0:
            print(f"n={n}/{len(todo)} avg {(time.time()-t0)/n:.1f}s/clip vram {torch.cuda.memory_reserved()/1e9:.1f}GB", flush=True)
print("finished", n, "clips in", round(time.time()-t0), "s", flush=True)
