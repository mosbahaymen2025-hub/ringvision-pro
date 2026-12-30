"""Cut punch clips for all 29 Olympic videos from the local Kaggle annotations.

Output: %TEMP%/rv_hf/clips24_128.npy  (N, 24, 128, 128, 3) uint8 RGB
        %TEMP%/rv_hf/clips24_128_meta.json
Each clip = 24 frames over the window end_frame-36 .. end_frame+10 (50 fps),
square crop around the referee punch box (side = max(w,h)*2.6, min 220 px),
resized to 128x128. Test/val tasks stay the same as the earlier 96 px set.
"""
import json, time
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HF = Path(r"C:\Users\USER\AppData\Local\Temp\rv_hf")
KAGGLE = Path(r"C:\Users\USER\AppData\Local\Temp\rv_kaggle\extracted\Olympic Boxing Punch Classification Video Dataset")
OUT = HF / "clips24_128.npy"
T, S = 24, 128
SPAN = (-36, 10)
PL2EN = {
    "Blok lewą ręką": "block_left_hand",
    "Blok prawą ręką": "block_right_hand",
    "Chybienie lewą ręką": "miss_left_hand",
    "Chybienie prawą ręką": "miss_right_hand",
    "Głowa lewą ręką": "head_left_hand",
    "Głowa prawą ręką": "head_right_hand",
    "Korpus lewą ręką": "body_left_hand",
    "Korpus prawą ręką": "body_right_hand",
}
L8_TO_OUTCOME = {
    "head_left_hand": "landed", "head_right_hand": "landed", "body_left_hand": "landed", "body_right_hand": "landed",
    "miss_left_hand": "missed", "miss_right_hand": "missed",
    "block_left_hand": "blocked", "block_right_hand": "blocked",
}


def main():
    evs = json.load(open(ROOT / "backend" / "data" / "olympic_eval_events.json", encoding="utf-8"))
    vids = {e["task"]: e["video"] for e in evs}
    tasks = sorted(p.name for p in KAGGLE.iterdir() if p.is_dir())
    meta = []
    for task in tasks:
        ann = json.load(open(KAGGLE / task / "annotations.json", encoding="utf-8"))
        tracks = ann[0]["tracks"]
        for ti, tr in enumerate(tracks):
            l8 = PL2EN[tr["label"]]
            shapes = tr["shapes"]
            inside = [s for s in shapes if not s.get("outside")]
            end_frame = max(s["frame"] for s in inside) if inside else tr["frame"]
            first = shapes[0]["points"]
            meta.append(dict(i=len(meta), label8=l8, outcome=L8_TO_OUTCOME[l8], task=task, track=ti,
                             file=f"{task}:{ti}", end_frame=int(end_frame), contact_frame=int(tr["frame"]),
                             bbox=[float(v) for v in first], frames=[], ok=False))
    print("tracks", len(meta), "tasks", len(tasks), flush=True)
    mm = np.lib.format.open_memmap(OUT, mode="w+", dtype=np.uint8, shape=(len(meta), T, S, S, 3))
    by_task = defaultdict(lambda: defaultdict(list))
    for m in meta:
        x1, y1, x2, y2 = m["bbox"]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        side = max(max(x2 - x1, y2 - y1) * 2.6, 220.0)
        m["crop"] = [cx, cy, side]
        m["frames"] = [int(m["end_frame"] + int(round(v))) for v in np.linspace(SPAN[0], SPAN[1], T)]
        by_task[m["task"]][m["i"]] = m["frames"]
    t_all = time.time()
    for k, task in enumerate(tasks):
        v = vids.get(task)
        if not v or not Path(v).exists():
            print("MISSING", task, flush=True); continue
        cap = cv2.VideoCapture(v)
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        needed = defaultdict(list)
        for i in by_task[task]:
            fr = [min(max(f, 0), max(0, n - 1)) for f in meta[i]["frames"]]
            meta[i]["frames"] = fr
            for slot, f in enumerate(fr):
                needed[f].append((i, slot))
        crops = {}
        for i in by_task[task]:
            cx, cy, side = meta[i]["crop"]
            side_i = int(round(min(side, min(W, H))))
            x0 = int(round(cx - side_i / 2)); y0 = int(round(cy - side_i / 2))
            x0 = max(0, min(x0, W - side_i)); y0 = max(0, min(y0, H - side_i))
            crops[i] = (x0, y0, side_i)
        got = 0; idx = 0; t0 = time.time()
        while True:
            ok = cap.grab()
            if not ok:
                break
            if idx in needed:
                ok2, frame = cap.retrieve()
                if ok2:
                    for i, slot in needed[idx]:
                        x0, y0, sw = crops[i]
                        crop = frame[y0:y0 + sw, x0:x0 + sw]
                        if crop.size == 0:
                            continue
                        mm[i, slot] = cv2.resize(crop, (S, S), interpolation=cv2.INTER_AREA)[:, :, ::-1]
                        got += 1
            idx += 1
        cap.release()
        for i in by_task[task]:
            meta[i]["ok"] = True
        print(f"[{k+1}/{len(tasks)}] {task} tracks={len(by_task[task])} frames={idx} crops={got} "
              f"{time.time()-t0:.0f}s elapsed={time.time()-t_all:.0f}s", flush=True)
    mm.flush()
    json.dump(meta, open(HF / "clips24_128_meta.json", "w", encoding="utf-8"))
    print("DONE clips", len(meta), "ok", sum(m["ok"] for m in meta), "total_s", round(time.time() - t_all), flush=True)


if __name__ == "__main__":
    main()
