# RingVision Pro — Plan to reach a trustworthy, pro-level punch outcome engine

Status: 2026-12-27. This plan covers the 7 points from the audit, plus the web research on boxing
rules and punch-stat counting. It is written to be honest: a "near-perfect" punch judge needs real
labeled fights, a better event model and a sequence model. The steps below are ordered so each one
can be measured.

**Progress (2026-12-27, later the same day):**
- Phase 0 item 3 (label capture fix) is **done**: 4 classes incl. `not_punch`, auto labels and
  placeholders excluded from training, measured features for manual logs, `feature_version` stored.
  112 manual events of `rv-9faea0a7` were backfilled with real video features (282 human-measured
  rows: 25 landed / 40 blocked / 44 missed / 173 not_punch). New model `v3-base12-measured-rf`
  promoted (old files backed up in `backend/data/backups/`).
- Honest same-fight CV: **51.4% accuracy / 51.1% macro-F1** (was 39% for the old auto-label model).
- Referee-labelled benchmark (Olympic dataset, first 3 videos, 171 punches): 24–32% accuracy
  across methods — **not usable yet**; see `docs/EVAL_RESULTS.md` for every number and diagnosis.
- Similar products, overhead-camera design and labelled datasets: `docs/RESEARCH_NOTES.md`.
- Phase 0 item 4 (review R2/R3 of `rv-bfe18007`) is **open** (needs the human reviewer).
- Phase 1 (event engine v2) and Phase 2 (sequence model) are **not started**; they are the next
  work and the benchmark shows why they are needed.

---

## A. What the audit found today (honest numbers)

Script: `backend/scripts/honest_eval.py` (human labels only; auto labels excluded).

Training data the app actually uses (`feedback_labels.jsonl`, latest label per event; 682 rows
count as trainable):

| Source of row | Rows | Labels used as | Counts as human truth? |
|---|---:|---|---|
| Auto geometry rule (`geometry_rule_v1`) | 512 | missed 381 / blocked 109 / landed 22 | No. These labels come from the same geometry rules the model learns. |
| Human false positives (`delete`) | 164 (+9 excluded placeholders) | **missed** (by `_normalize_label("false_positive")`) | No. A false positive is "not a punch", not "missed". |
| Human verify/edit on AI events (measured features) | 1 | blocked | Yes, but n = 1. |
| Human verify/edit on manual events | 89 | excluded (placeholder features) | No usable features. |
| Human manual_add | 14 | excluded (placeholder features) | No usable features. |
| Mapped from the old single-video session | 5 | missed 2 / blocked 1 / landed 2 | Yes, small; in-sample for the model. |

Key results:
- **The "95.7% CV accuracy" is rule-copying.** A Random Forest on the 512 auto labels only gets
  **95.5%** in 5-fold CV (landed P 90.5% / R 86.4%, blocked P 84.5% / R 100%, missed P 99.7% / R 94.8%).
  The all-missed baseline on those labels is 74.4%. The number tells us the model learned the
  geometry rule, not real boxing truth.
- **Human-measured 3-class labels with usable features: 6 rows total** (2 landed, 2 blocked, 2 missed).
  On 6 rows a fresh Random Forest gets 33% in CV. The current model gets 5/6 in-sample.
- **89 of 90 verified/edited outcomes sit on manually logged events** with hard-coded placeholder
  features (`view_source = manual`, peak_velocity 4.9, decel 26, head_snap 12, audio 4, extension
  1.18, distance 1.05). `is_training_eligible()` rejects every one of them. Your verified landed /
  blocked / missed calls never reached the model.
- No human feedback row has `geometry_features`; the 19 geometry inputs the model depends on come
  only from auto rows.
- The 512 auto rows for `rv-bfe18007` are stale: they were made for the old AI R1 events, which
  were replaced by your verified review today.
- Human false positives (173 deletes) show the detector weak spots: 159/173 were head-zone events,
  97/173 triggered from the back camera (occlusion), 80% had `audio_peak_z = 0` (audio is useless
  in the open yard), median peak velocity 4.9, median distance 1.6 m.

Conclusion: the outcome model has never been trained on real outcome truth. Before any modelling,
fix how labels are captured, and build a real labeled set.

---

## B. The 7 points, in depth

### 1. Fix the event first: detection and the contact frame
**Why:** an outcome label and a timestamp are only right if the event exists and sits on the real
contact frame. Today the AI misses many punches (R1 of this fight had 89 events; your review found
about 100 real punches in the same clip, plus 173 false positives you deleted) and some events fire
0.7–0.9 s early (for example the old `R1_ev_0059` at 263.13 s: the visible left jab lands at
263.8–264.0 s).

**What "contact frame" means:** the first frame where the attacking glove reaches the target
(head or legal body area). In a clean punch the glove is at full extension and the head or body
starts to react 1–3 frames later.

**How to build it (dual camera):**
- Keep both cameras. For each sampled frame, get pose keypoints (wrists, elbows, shoulders, head,
  hips) in both views (already done by the pipeline).
- Map both views to 3D on the ring plane (the existing front/back homography and sync offset).
  Keep the camera whose view of the contact is not blocked; flag occlusion when a body covers the
  gloves.
- Track four gloves and two heads/bodies. For each attacker glove, compute the 3D distance to the
  opponent's head centre and to the body target box, and the closing speed. A punch candidate is a
  fast approach (wrist speed over threshold) with a local minimum in glove-to-target distance.
- **Contact frame = frame of that minimum** (or the frame where distance crosses the target radius).
  The minimum must come within ±2 frames of the predicted contact; then the event time error is
  under about 35 ms at 60 fps.
- Add checks that fix the known failure modes: minimum punch speed, minimum arm extension, glove
  moving toward the opponent (not pulling back), event merge (NMS) within 250 ms, and a pass that
  does not fire when the hand is on its own line (guard adjustment, feint, clinch).
- Keep the rule-based detector as the recall net, then score each candidate with the model below.

**Research evidence:**
- Single static camera, Olympic boxing (Entropy 2024, 312,774 frames, 3.62% punch frames):
  95% balanced accuracy but **punch-frame F1 only 49%**. The authors say one camera misses details
  and propose multi-camera. This is a warning for any single-view detector.
- Skeleton-based synthetic study (ST-GCN++, 2024): 17-keypoint time series, 94% punch-type and
  88% hit/miss accuracy on **synthetic** 3D videos where "hit" is collider contact, not judges.
- Depth camera study (2017, 14 elite boxers): 97.3% punch-type accuracy using hand trajectories,
  direction, arm-pose ratios and speed. Punch type only, not landed/blocked.
- Audio: a 2026 thesis failed to learn hit vs block from sound on a small noisy dataset. Our data
  agrees: 80% of false positives have audio peak z = 0. Treat audio as a weak extra signal only.

**Measure:** on reviewed clips, report event recall (how many of your real punches were found),
event precision (how many predicted events are real punches), and time error distribution
(median, p90, share within 100 ms). Target: recall ≥ 90% of visible punches, p90 time error ≤ 100 ms.

### 2. Label rules: move from 3 classes to a clear set
The rules research says "landed" is not one thing. Judges ask "clean scoring blow"; CompuBox asks
"did it connect inside the scoring area" (a deflected punch can count if it ends on the head or
body). We must not mix them.

Use this label set (full guide in `docs/LABEL_GUIDE.md`):
- Outcome: **landed**, **blocked**, **deflected/graze**, **missed**, **clinch tap**, **not a punch**.
- Extra: punch type (jab / cross / hook / uppercut / overhand), target (head / body), hand, and a
  rules flag "scores" (Scoring mode).
- Time error note when the event frame is off by more than 0.1 s.

Why this helps the model: "blocked" (glove/arm stops the punch) and "deflected/graze" (touches the
target without clean contact) are different physical events. Today both collapse into "missed" or
wrongly into "landed". "Not a punch" must be a separate class (or a separate detector target), not
"missed".

### 3. Separate real labels from auto labels; fix label capture
- Never train the reported model on auto geometry labels. Keep them only as a comparison baseline
  and as weak pre-training if needed, always evaluated separately.
- Stop mapping `false_positive` to `missed`. A false positive is "not a punch" (class 4) or a
  detector error, not a missed punch.
- **Fix capture so every human label has measured features:**
  - Label AI events themselves (Verify / Edit / False Positive) instead of logging manual punches.
  - When a reviewer logs a manual punch, compute its measured features from the video at that time
    (run pose on a ±1 s window around the logged time and store the same feature dict as AI
    events), not placeholder constants.
  - Store every event's measured features (`physics`, `geometry_features`, kinematic path) in the
    session cache, so labels and model inputs always match.
  - Version the feedback rows (`feature_version`, frame window, camera sync version).
- Also apply your verified review to R2 and R3, and keep one rule: a label from another session is
  copied only with its measured features, never as a placeholder.

### 4. Evaluation protocol (honest by design)
- Split by **fight / clip**, not by event row: train on N-1 fights, test on the unseen fight
  (leave-one-fight-out). Same-fight CV is reported only as a secondary number.
- Report **per-class precision, recall, F1, confusion matrix**, and the all-missed baseline.
- Report **PR-AUC** and **calibration** (Brier score; reliability curve). The model must not be
  confidently wrong.
- Report detector metrics separately from outcome metrics (point 1 vs point 2).
- Measure the **human agreement ceiling**: two reviewers label the same 10% of events twice.
  The model cannot beat that. Target at least 85% agreement on the 3 main outcomes.
- Always report sample counts next to every number (for example "landed P 82% on n=34").
- Ablation: geometry features only vs sequence model; with/without audio; front-only vs dual camera.
- Do not report a CV number that includes auto labels.

### 5. Model: see the punch motion, not 31 numbers
Current model: Random Forest (120 trees, depth 6, balanced) on 31 hand-made numbers from one event
frame. That cannot tell a hit on the head from a hit on the guard.

Proposed model v3:
- **Input per event:** a short clip of pose data around the event: ±0.6 s at 30 fps (36 frames).
  Channels per frame: wrist positions (4), head centre, torso box corners, elbow angles, glove-to-
  target distances, closing speeds, arm extension, occlusion flags for both cameras.
- **Coordinates:** attacker-centric: origin at the attacker's shoulder midpoint, x along the
  shoulder line, y up, scale by torso length. This makes the model independent of body size,
  camera distance and fighter position.
- **Backbone:** per-camera encoder (1D CNN or small GRU/transformer) + cross-view fusion; two
  heads: (a) contact outcome class, (b) punch type + hand. Optional third head: punch quality
  score (for Scoring mode).
- **Baseline to beat:** the current rule thresholds (`learned_thresholds.json`) and a Gradient
  Boosting model on engineered contact features (contact distance, pre-impact deceleration, head
  displacement, guard displacement, view agreement). Compare on the same human test set.
- **Uncertainty:** calibrated probabilities; if max probability < threshold (for example 0.75) or
  cameras are occluded at contact → output "needs review" instead of a forced label.
- **Research anchors:** ST-GCN++ got 88% hit/miss on synthetic collider data; depth-camera
  trajectory features got 97% punch type on 14 elite boxers; our target — 85–90% outcome accuracy
  on real human labels of unseen fights, reported per class with abstention — is realistic only
  with enough labels.
- Data structure first: store the pose sequence for every event (cache or sidecar `.npz`), keyed
  by session + event id; add augmentation (mirror, small time shift, camera jitter) for training.

### 6. Product: make the app honest and usable at pro level
- **States per event:** AI call + confidence, "needs review" when low confidence, verified call
  by a reviewer, and a visible reason code (contact distance, occlusion, audio not used, etc.).
- **Evidence view:** clicking an event shows the contact frame in both cameras, the glove-target
  distance curve, and a 0.5 s replay. The reviewer should see why the model made the call.
- **Two modes:** "Stats (CompuBox-like)" and "Scoring (rules)". Each shows its label definition
  next to the numbers; export says which mode was used.
- **Counts must match the labels:** false positives are reported as "AI false calls removed",
  not folded into "missed".
- **Versioning:** keep `classifier_model`, `dataset_version`, `feature_version` in the session
  cache. Re-scoring an old session with a new model creates a new version, never a silent change.
- **QA tools you already have:** timeline, ledger, quick log, tune button. Add: time-error field,
  reviewer name, double-review sampling, and a "disagreement" list.

### 7. Data collection and the improvement loop
- **What to collect:** 10–20 fights minimum (amateurs and pros, different people, venues, camera
  positions, light). Aim for several hundred real labels per class across the set; landed and
  blocked are the hard, rare classes.
- **How to label:** review AI events in QA Review (Verify / Edit / False Positive) and log missed
  punches. Use the guide. A random 10% gets a second reviewer.
- **Active learning:** the model picks the events and windows where it is least sure and no one has
  labeled yet; reviewers label those first. This gives the most value per review hour.
- **Loop:** add labels → rebuild dataset version → retrain → run the honest leave-one-fight-out
  eval → compare with the current model (gate) → shadow mode on one fight → promote or roll back.
- **Gate to promote:** no per-class precision/recall drop more than 3 points vs the current model,
  calibration acceptable, no increase in confident errors.
- **Do not overfit to one fighter pair or one camera setup.** Keep a held-out fight that no
  training or tuning ever touched.

---

## C. Phased roadmap (ordered, each phase has a test)

Phase 0 — Data truth (1–2 days, no model change):
1. Add the honest eval script (done: `backend/scripts/honest_eval.py`).
2. Adopt `docs/LABEL_GUIDE.md` (done).
3. Fix feedback capture: measured features for manual logs, false positives as their own class,
   feature_version stored, exclude auto labels from training (done: `backend/app/feedback.py`,
   `backend/app/measured_features.py`, `scripts/backfill_manual_measured_features.py`,
   `scripts/train_eval_measured.py`; results in `docs/EVAL_RESULTS.md`).
4. Review R2/R3 AI events in the guide's label set (open).

Phase 1 — Event engine v2 (1–2 weeks):
- Dual-camera glove/head 3D contact detector + contact frame; store pose track per event.
- Test on reviewed clips: recall, precision, time error. Gate: p90 time error ≤ 100 ms, recall ≥ 90%
  of visible punches, false positives clearly below today's rate.

Phase 2 — Outcome model v3 (2–4 weeks):
- Sequence features + per-view encoder; train on human labels only; calibrate; abstain state.
- Leave-one-fight-out report; compare with rule baseline and GB model.

Phase 3 — Data scale (ongoing):
- 10–20 fights, double-labeled subset, measure human agreement ceiling; expand with active learning.

Phase 4 — Pro product polish:
- Evidence replay, modes, versions, exports, reviewer audit; privacy and local processing.

## D. Realistic expectations
- No published system (and no human stat crew) is perfect. CompuBox is two trained humans and
  claims about 2% error, and still gets criticized for grazes and flurries. Research-grade
  single-camera punch detection is at 49% F1 on punch frames. A synthetic pose model is at 88%
  hit/miss only on synthetic data.
- What we can reach with this plan: a system that beats the current rule-based guesses on real
  human labels, knows when it is unsure, and shows its evidence. "Pro level" here means:
  measured on unseen fights, per-class numbers reported honestly, and no confident wrong calls
  hidden in a single accuracy number.

## E. Sources
- IBA Technical & Competition Rules (fouls, scoring): https://www.iba.sport/wp-content/uploads/2026/06/20260415-IBA-Technical-Competition-Rules.pdf ; 2024 rules: https://www.iba.sport/wp-content/uploads/2023/04/20240303-IBA-Technical-Competition-Rules-v7-clean.pdf
- World Boxing Competition Rules 2026 (scoring blow 7.2.2, target area): https://worldboxing.org/wp-content/uploads/2026/10/World-Boxing-Competition-Rules-March-2026-v5.0.pdf ; 2024: https://worldboxing.org/wp-content/uploads/2024/11/World-Boxing-Competition-Rules-Nov-2024-Approved.pdf
- WBC Amateur Rules 2026 (blocked/deflected/glancing do not count): https://torneoverdeyoro.com/wp-content/uploads/2026/04/WBC-AMATEUR-RULES-UPDATED-2026.pdf
- VABL Amateur Boxing Rule Book 2026 (knuckle part; slaps/cuffs/pushes): https://vabl.com.au/VABL_Rule_Book_2026.pdf
- Ontario amateur combative sport rules – boxing (six criteria): http://www.ontario.ca/document/amateur-combative-sport-rules-boxing/part-i-overview
- ABC Unified Rules of Boxing: https://www.abcboxing.com/unified-rules ; ABC Boxing Judge Manual 2024: https://www.abcboxing.com/wp-content/uploads/2025/10/ABC-BOXING-JUDGE-MANUAL.pdf
- CompuBox how it works: https://www.boxingscene.com/articles/what-compubox-can-and-cant-tell-us-about-a-fight ; https://boxingnewsonline.net/news/compubox-was-never-designed-to-score-fights-but-theres-no-way-that-timothy-bradley-beat-manny-pacquiao ; https://www.techtimes.com/articles/57888/20150604/inner-workings-compubox-boxings-statistics-generator-30-years-counting.htm
- CompuBox definitions (landed/deflected): https://helpcenter.paddypower.com/app/answers/detail/boxing-rules
- Single-camera Olympic punch detection (Entropy 2024): https://www.mdpi.com/1099-4300/26/8/617
- Skeleton ST-GCN++ hit/miss (2024): https://www.scitepress.org/Papers/2024/130184/130184.pdf
- Depth-camera punch classification (2017): https://www.sciencedirect.com/science/article/pii/S1077214217300668
- Smart Boxer IMU + video (PLOS ONE 2025): https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0322490
- Punch trackers accuracy (Sensors 2021): https://www.mdpi.com/1424-8220/21/9/2968
