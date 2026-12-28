import csv, json, time, cv2
from pathlib import Path
from collections import defaultdict
import numpy as np

HF = Path(r"C:\Users\USER\AppData\Local\Temp\rv_hf")
ROOT = Path(r"C:\Users\USER\.gemini\antigravity\scratch\ringvision-pro\backend")
OUT = HF / "clips.npy"
T, S = 16, 96
OUTCOME = {'head_left_hand': 'landed', 'head_right_hand': 'landed', 'body_left_hand': 'landed', 'body_right_hand': 'landed',
           'miss_left_hand': 'missed', 'miss_right_hand': 'missed', 'block_left_hand': 'blocked', 'block_right_hand': 'blocked'}

rows = list(csv.DictReader(open(HF / 'metadata.csv', encoding='utf-8')))
evs = json.load(open(ROOT / 'data' / 'olympic_eval_events.json', encoding='utf-8'))
vids = {e['task']: e['video'] for e in evs}
N = len(rows)
print('rows', N, 'tasks', len({r['task'] for r in rows}), 'missing videos', [t for t in {r['task'] for r in rows} if t not in vids], flush=True)
mm = np.lib.format.open_memmap(OUT, mode='w+', dtype=np.uint8, shape=(N, T, S, S, 3))
meta = [dict(i=i, label8=r['label'], outcome=OUTCOME.get(r['label'], r['label']), task=r['task'],
             file=r['file_name'], frames=[], ok=False) for i, r in enumerate(rows)]
by_task = defaultdict(lambda: defaultdict(list))
for i, r in enumerate(rows):
    try:
        x1, y1, x2, y2 = [float(v) for v in json.loads(r['bbox'])]
    except Exception:
        x1, y1, x2, y2 = 760.0, 340.0, 1160.0, 740.0
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(max(x2 - x1, y2 - y1) * 2.6, 220.0)
    frames = [int(r['end_frame']) + int(round(v)) for v in np.linspace(-30, 8, T)]
    meta[i]['crop'] = [cx, cy, side]
    meta[i]['frames_req'] = frames
    by_task[r['task']][i] = frames

t_all = time.time()
for ti, task in enumerate(sorted(by_task)):
    v = vids.get(task)
    if not v or not Path(v).exists():
        print('MISSING', task, flush=True); continue
    cap = cv2.VideoCapture(v)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    needed = defaultdict(list)
    for i, frames in by_task[task].items():
        frames = [min(max(f, 0), max(0, n - 1)) for f in frames]
        meta[i]['frames'] = frames
        for slot, f in enumerate(frames):
            needed[f].append((i, slot))
    crops = {}
    for i in by_task[task]:
        cx, cy, side = meta[i]['crop']
        x0 = int(round(cx - side / 2)); y0 = int(round(cy - side / 2))
        side_i = int(round(side))
        x0 = max(0, min(x0, max(0, W - side_i))); y0 = max(0, min(y0, max(0, H - side_i)))
        crops[i] = (x0, y0, min(side_i, W), min(side_i, H))
    got = 0; idx = 0; t0 = time.time()
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx in needed:
            ok2, frame = cap.retrieve()
            if ok2:
                for i, slot in needed[idx]:
                    x0, y0, sw, sh = crops[i]
                    crop = frame[y0:y0 + sh, x0:x0 + sw]
                    if crop.size == 0:
                        continue
                    mm[i, slot] = cv2.resize(crop, (S, S), interpolation=cv2.INTER_AREA)[:, :, ::-1]
                    got += 1
        idx += 1
    cap.release()
    for i in by_task[task]:
        meta[i]['ok'] = True
    print(f'[{ti+1}/{len(by_task)}] {task} frames={idx} crops={got} {time.time()-t0:.0f}s elapsed={time.time()-t_all:.0f}s', flush=True)
mm.flush()
json.dump(meta, open(HF / 'clips_meta.json', 'w', encoding='utf-8'))
print('DONE rows', N, 'ok', sum(m['ok'] for m in meta), 'total_s', round(time.time() - t_all), flush=True)
