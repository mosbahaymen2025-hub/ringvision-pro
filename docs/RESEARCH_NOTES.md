# RingVision Pro — Research notes: similar apps, overhead camera, labelled data

Status: 2026-12-27. These notes answer three questions:
1. How do other products solve the same problem?
2. What does a camera above the ring add for amateur sparring?
3. What real, referee-labelled data can we test on?

---

## 1. Similar products (boxing and other sports)

### Boxing / combat sports
| Product | What it does | What we can take |
|---|---|---|
| **CompuBox** (TV stat crew) | Two trained humans, four keys per fighter (jab/power thrown/landed), about 2% claimed error. Counts a deflected punch if it ends on the head or body. | The 2-mode idea: **Stats mode** (CompuBox-like) and **Scoring mode** (boxing rules). Never mix them in one number. Always print the mode next to the number. |
| **Tracer** (tracer-technologies.com) | Phone or fixed cameras around the ring, lined up by sound. Shows punches by type, "landed, and how clean" (touch to full commit), head/body, top-down ring map, 15-second pressure chart. | Evidence-first UI: ring map, punch by type and target, a **quality score** ("how clean") separate from landed/missed. |
| **HITAI** (hitai.pro) | One 1080p 30 fps camera, live JSON/WebSocket/overlays in <200 ms. Claims landed vs missed vs blocked, power within ±3% of sensor reference, ring control, pace. | Live output format (JSON + overlays). Note: their "single camera" sales pitch matches the research warning below: single view struggles with occlusion. |
| **ROUND** (roundboxingapp.com) | Phone camera on tripod, solo drills: counts punches, ±0.03 s punch speed, checks guard after each punch, technique breakdown with one drill. | Self-training mode: **one metric + one drill** at the moment of the mistake. Good model for solo amateur use without a coach. |
| **Shadow** (shadowboxing.ai) | On-device pose + custom boxing models; punch detection, type, defence moves; round replay. | Runs on the device; every label links back to a moment in the video. |
| **Atomoss / Jab AI** | Wrist sensors (accelerometer) + optional phone camera beta; 11 landmarks, 101 movement features, 4.5 s window. | The feature recipe: normalise around hips, sequence of movement, not one frame. Also shows the sensor + camera fusion option. |
| **CompuBox Reimagined** (open source, shangar21/compubox) | ActionNet (punch type), HitNet (land vs not land, 79.5% test accuracy with fine-tuned AlexNet); annotated clips dataset. | Simple two-model split: **detect/type** and **land-or-not**. We already have the same split (detector then outcome model). |
| **UFC fighter tracking** (Masneri, ZED stereo cameras + glove accelerometers) | Vision found the strike; accelerometers decided hit vs miss and type. | Honest lesson: pure vision "punched" does not prove "connected". Fusion with a second signal (3rd camera, or sensor) adds truth. |
| **fighter-analyzer** (GitHub) | One broadcast camera -> 2D pose, 3D body, floor positions, events, stats graded against official UFCStats. | Grade our counts **against published numbers** (our Olympic dataset benchmark does this). |

### Other sports (same function, different game)
| Product | Function | Lesson for RingVision |
|---|---|---|
| **SwingVision** (tennis/pickleball) | 1–2 phones track ball, court, players; line calls; auto highlights; ITF-approved test. | Placement geometry (forced to stay within a known court) makes calls reliable. A ring with known corners is our "court". |
| **HomeCourt** (basketball) | One phone tracks shots and makes/misses, release time, improvement charts. | Track a simple event with a clear binary outcome and show progress over sessions. |
| **Sportsbox AI** (golf) | Phone video -> pose -> 3D movement checkpoints and drills. | Pose checkpoints + one drill per fault. |
| **Trace** (soccer) | Cameras -> automatic match indexing and highlights. | Auto-generate a review list (only the moments that matter), so a coach does not watch 20 minutes. |

---

## 2. An overhead (top-down) camera for amateur sparring

### Why it helps
- The current two cameras (front/back, roughly level) lose a glove when a body hides it. In the
  user's own review, 97 of 173 false positives came from the back camera.
- From above, the left/right gap between two fighters is always visible. You can see:
  - both shoulders and both gloves as points on the ring plane;
  - where the glove is relative to the opponent's head and body line;
  - if the glove goes past the head (miss), stops at the glove/forearm (block), or reaches the
    head (candidate landed);
  - ring position, centre control, pressure, corner work — all without a homography guess.
- Research: HistoTrack++ (2025) uses overhead boxing footage (40 h, 75 athletes, 23 FPS, 0.95
  MOTA) with a fine-tuned YOLOv8 detector and a histogram-guided tracker. Overhead depth imaging
  got 97.3% punch-type accuracy on 14 elite boxers (2017).

### Limits (be honest)
- A top view flattens height. A punch that stops at the forehead and one that passes over the head
  can look similar. Uppercuts and ducks are harder from above.
- The head can be hidden by the gloves and shoulders in a tight guard.
- A single top camera cannot measure glove height (z) or body weight behind the punch.
- So the top camera should be a **third view**, not a replacement: top for ring-plane contact,
  front/back for height and body posture.

### Practical setup (amateur gym, low cost)
1. Mount one phone or action camera above the ring centre, 3–3.5 m high, lens pointing down,
   non-fisheye if possible (or calibrate lens distortion; a GoPro "wide" lens gave a research team
   calibration trouble).
2. Record 1080p or 4K at 50–60 fps. Light the ring from above and the sides; turn off backlight
   from windows.
3. Use a 4-corner ring calibration (same as now) in the top view.
4. Sync the three cameras with one hand clap (audio) or a visible flash. Check sync once per session.
5. For each frame: track both fighters (top + front/back), find the attacker by shoulder rotation
   and wrist speed, and compute glove-to-head distance in metres on the ring plane.
6. Contact frame = smallest glove-to-head/body distance with closing speed above a threshold.
7. Fuse: top decides **where** (hit / guard / air), front/back decide **height and target**.
8. Keep the 3-view agreement as a confidence value: if all views agree, high confidence; if the
   top view says hit and both side views are occluded, mark "needs review".

### What to build in code (next phase)
- Add a `top` camera option to the session (`round_pairs[].top_video_path`, optional) and to the
  player. The pipeline already fuses two views; add the top view as a third pose source and as the
  ring-plane truth.
- Event engine v2: compute per-frame glove-to-head distance in ring metres, contact frame at the
  local minimum, and store the 3D position + distances in the event.
- Test set: the user's amateur sparring (top + front + back) and the Olympic dataset below.

---

## 3. Real labelled data with numbers

### 3.1 Olympic Boxing Punch Classification Video Dataset
- Kaggle: `piotrstefaskiue/olympic-boxing-punch-classification-video-dataset` (3.3 GB, 2021
  Polish youth league, 4 GoPro cameras at 50 fps, 1080p).
- Licensed boxing referees labelled punches frame by frame into 8 classes:
  head left/right hand, body left/right hand, block left/right hand, miss left/right hand.
- For our task: head/body = **landed**, block = **blocked**, miss = **missed**.
- HF mirror metadata (`NealBeans/BoxingDataset`): 2,278 punch clips from 17 source videos, with
  start/end time and frame, class and bounding box. Source clips are from Kaggle.
- This is the closest public data to "a fight with official numbers": referee labels with real
  video, not synthetic, not our own rules.

### 3.2 Others
- **BoxingVI** (2025): 6,915 punch clips from 20 YouTube sparring videos, 6 punch types, temporal
  boundaries and pose; no landed/blocked labels.
- **BoxMAC** (2024): 15 pro boxers, 60k frames, 13 action labels (jab, cross, block, slip, ...),
  not landed/blocked.
- **BoxingPose / Entropy 2024** paper on the same Kaggle data: 95% balanced accuracy but only
  **49% F1 for punch frames** with a single static camera. That is the bar for detection, not 95%.

### 3.3 What we will measure on the Olympic data (benchmark v1)
Given each referee-labelled punch (time + hand + class):
1. Run pose on a 0.8 s window (both cameras if the video has a synchronized pair, else the view
   named in the metadata).
2. Measure the same features the pipeline uses (speed, extension, decel, head snap, distance to
   head/guard/body).
3. Predict landed / blocked / missed with (a) the current AI rules, (b) the current classifier,
   (c) a model trained on this dataset (leave-one-video-out).
4. Compare with the referee label: per-class precision, recall, F1, confusion matrix, and the
   always-missed baseline.
5. Adjust one thing at a time and re-run. Report every run honestly.

This tests the **outcome** step on real referee truth. It does not test the detector yet; the same
data can later test detection because a class label exists only on clips with a real punch.

---

## Sources
- Tracer: https://tracer-technologies.com/
- HITAI: https://hitai.pro/boxing-analytics
- ROUND: https://roundboxingapp.com/
- Shadow: https://shadowboxing.ai/how-shadow-works
- Atomoss Jab AI: https://atomoss.com/jab-ai
- SwingVision ITF approval report: https://www.itftennis.com/media/15294/pat-25-037-approval-report-swingvision.pdf
- Sportsbox AI / HomeCourt / Trace / SportsEye: https://www.sportseye.si/
- CompuBox Reimagined: https://github.com/shangar21/compubox and https://shangar.ddns.net/media/papers/Compubox_3.pdf
- UFC fighter tracking (ZED + accelerometers): https://stefanomasneri.com/projects/ufc-fighter-tracking.html
- fighter-analyzer: https://github.com/Gigisk/fighter-analyzer
- HistoTrack++ (overhead boxing): https://link.springer.com/article/10.1007/s11265-025-01972-9
- Overhead depth imagery boxing (2017): https://www.sciencedirect.com/science/article/pii/S1077214217300668
- Overhead depth boxing (ICIP 2015): https://dl.acm.org/doi/10.1109/ICIP.2015.7351667
- Markerless 3D boxing velocity (Pose2Sim, multi-camera): https://github.com/JeremyDataHub/boxing-velocity-markerless
- Olympic Boxing dataset: https://www.kaggle.com/datasets/piotrstefaskiue/olympic-boxing-punch-classification-video-dataset
- Entropy 2024 paper: https://www.mdpi.com/1099-4300/26/8/617
- BoxingVI: https://github.com/Bikudebug/BoxingVI , https://arxiv.org/html/2511.16524
- BoxMAC: https://arxiv.org/html/2412.18204v1
- Single/multi-camera reliability thesis (2024): https://ro.ecu.edu.au/theses/2860
