# RingVision Pro — Honest results log (Phase 0, 2026-12-27)

This file records what was measured, what was changed, and what failed. It is updated with each
model or dataset change. Read `docs/LABEL_GUIDE.md`, `docs/PRO_PLAN.md` and
`docs/RESEARCH_NOTES.md` for the definitions and the plan.

## 1. Label capture fix (dataset v3)

Code: `backend/app/feedback.py`, `backend/app/measured_features.py`, `backend/scripts/backfill_manual_measured_features.py`.

- Human labels are split into 4 classes: `landed`, `blocked`, `missed`, `not_punch`.
  A false positive is `not_punch`, never `missed`.
- Auto geometry-rule labels (`geometry_rule_v1`, 512 rows from `rv-bfe18007`) are excluded from
  training. They are kept only to show what the old 95.7% CV measured.
- Manual placeholder rows are never trained on.
- New manual logs measure real pose/geometry features from the video around the logged time
  (`extract_event_features_from_session`). If measurement fails they are stored as
  `manual_unmeasured` and excluded.
- Every feedback row stores `feature_version`, `label_class`, `ai_outcome` and `geometry_features`.
- `tune_thresholds_from_feedback` refuses to train unless there are at least 20 human-measured
  labels and at least 10 each of landed / blocked / missed.
- The live pipeline calls the classifier with `allow_not_punch=False`, so a detector event still
  gets landed / blocked / missed.

### Backfill of the user's reviewed manual punches (`rv-9faea0a7`, R1 part)
- 112 manual events in the cache, 112 human labels measured (23 landed, 38 blocked, 42 missed,
  9 not_punch; 110 events measured OK in the last run, 2 failed and keep the previous measured
  row).
- Video used only to measure pose; the human label is copied unchanged.
- Remaining trainable human-measured labels come from the earlier mapped/edit rows: total
  **282 trainable rows: 25 landed, 40 blocked, 44 missed, 173 not_punch** (AI false positives the
  reviewer deleted).
- Fixed the same session: 173 human false positives are now usable `not_punch` examples.

## 2. What we changed after the first honest evaluation (retry loop)

| Step | Change | Why | Effect |
|---|---|---|---|
| 1 | Backfill measured features for manual logs | 89 verified outcomes sat on placeholder constants and never trained the model | Human outcome rows: 6 → 109 (23 landed, 38 blocked, 42 missed from manual logs + 6 other) |
| 2 | Keep the full velocity series for deceleration | The old code trimmed the series at contact, so deceleration was always 0 | Deceleration now 4–8 median instead of 0 |
| 3 | Use ONE camera per window for kinematics | Mixing keypoints from front and back images (opposite views) created fake wrist jumps and fake head motion | Crop-refined trial: base 12 features improved |
| 4 | Crop the two fighters and run pose on the crop | Fighters are ~120–160 px tall in 1080p; keypoints were as noisy as the glove-to-head distance | `ev_m_78491a` glove-to-head 0.50 → 0.12; front_hit became true |
| 5 | Drop geometry from the promoted model (base 12 only) | Geometry features added noise with 109 rows | CV 43% → 51% |

## 3. Honest evaluation on amateur human labels (`rv-9faea0a7`, same fight)

Script: `backend/scripts/train_eval_measured.py` (output in `backend/data/measured_eval_report.json`).
109 human-measured outcome rows: 25 landed / 40 blocked / 44 missed.
The 173 `not_punch` rows are trained in the 4-class model but not scored here.

| Model | Stratified 5-fold ×3 vote acc / macro-F1 | Grouped by 35-punch time block acc / macro-F1 |
|---|---|---|
| Always predict missed | 40.4% / 19.2% | — |
| Current physics rules | 39.4% / 29.5% | — |
| Old model v2 (auto-label trained, zero-shot) | 39.4% / 34.0% | — |
| RF all 31 features (depth 6) | 42.2% / 41.9% | 46.8% / 46.1% |
| RF all 31 features (full) | 43.1% / 42.1% | 48.6% / 47.4% |
| **RF base 12 features (full)** | **51.4% / 51.1%** | **50.5% / 49.3%** |
| ExtraTrees 31 | 35.8% / 34.7% | 43.1% / 41.4% |

Promoted model: `v3-base12-measured-rf` (4 classes; 12 base features; trained on 282 human-measured
rows). Backups: `backend/data/backups/`. Before: `v2-geom31-balanced` (CV 95.7% on auto labels,
39.4% on real human labels).

So far: **51% accuracy, 51% macro-F1 on the same fight.** That is better than the 40% baseline,
but not pro level. Landed precision/recall improved from 13%/8% (old model) to 45%/52%.

## 4. Referee-labelled Olympic boxing benchmark (different fight, different people)

Script: `backend/scripts/benchmark_olympic.py` (events in `backend/data/olympic_eval_events.json`,
report in `backend/data/olympic_benchmark_report.json`).

Data: Kaggle "Olympic Boxing Punch Classification Video Dataset" (Piotr Stefański, 2021 Polish
youth league, 4 GoPro cameras, 50 fps, 1080p). Licensed referees labelled punches frame by frame
into 8 classes: head/body (landed), block (blocked), miss (missed), left/right hand. Total 29
videos, 4,609 labelled punches. This run measured the first 3 videos: **171 events (93 landed,
34 blocked, 44 missed)**. The video is single fixed camera; no identity labels exist, so the
script tracks people by box continuity, takes the two most mobile tracks as the boxers, and the
boxer with the faster annotated hand as the attacker.

| Prediction method | Accuracy | Macro-F1 | Landed recall |
|---|---|---|---|
| Always predict missed | 25.7% | 13.6% | 0% |
| Physics rules | 31.6% | 31.6% | 20.4% |
| Production model v3 (trained on amateur) zero-shot | 24.6% | — | 5.4% |
| RF, all 31 features, leave-one-video-out | 30.4% | 26.9% | 37.6% |
| RF, base 12 features, leave-one-video-out | 28.1% | 26.4% | 29.0% |
| RF trained on 109 amateur labels, tested here (base 12) | 29.8% | 29.4% | 9.7% |

Per held-out video accuracy (RF 31): 26.1%, 32.8%, 31.2%.

Feature medians do point the right way (landed: glove-to-head 0.26, head snap 8.3; blocked:
glove-to-guard 0.26, glove-to-head 0.075; missed: glove-to-head 0.36, glove-to-guard 0.44), but
class overlap is large and the model is far from usable.

**Verdict: failed to reach a usable level on referee data.** No claim of success. The model must
not be sold as pro-level yet. What this test shows is that the measurement pipeline works on an
independent, referee-labelled dataset and gives honest numbers, and that the 12-number event
summary is not enough.

## 5. Why it is still weak (diagnosis)

1. **Keypoint noise vs. target size.** In both datasets the fighters are small in the frame
   (Olympic: ~150–250 px tall; amateur yard: ~120–180 px). A wrist keypoint error of 10 px is
   0.2–0.4 torso lengths — the same as the glove-to-head gap. Crop-and-upscale helped but is not
   enough.
2. **Wrist vs. glove.** YOLO-pose gives the wrist joint; the padded glove extends ~20–30 cm
   beyond it. At contact the glove touches the head while the wrist may be 0.3 torso lengths away.
3. **Single-frame summary.** We reduce a punch to 12 numbers at the contact frame. A blocked
   punch and a landed punch differ mostly in *how the motion ends* over 6–12 frames (glove
   stopped by forearm vs. head rotation after contact). The plan's sequence model addresses this.
4. **No true 3D.** Two side cameras merged in image coordinates do not give depth. A top-down
   camera (see `docs/RESEARCH_NOTES.md`) gives ring-plane contact directly.
5. **Small labelled set.** 109 human outcome rows from one fight; 171 referee rows from 3 videos.
   Leave-one-video-out with 2 training videos overfits.
6. **Identity in referee data.** Without shirt/glove identity, the "two most mobile people"
   heuristic sometimes picks the referee. 9% of events (15/171) got no usable measurement.

## 6. Next actions (in order)

1. Label R2 and R3 of `rv-bfe18007` (428 AI events) with `docs/LABEL_GUIDE.md`, or the next
   sparring session, so there is a second fight of human labels.
2. Record an amateur sparring session with the **overhead camera + front + back** (3 phones).
   Top view for ring-plane contact; side views for height.
3. Phase 1 event engine: glove pixels (colour/threshold near the wrist), 3D ring-plane distance,
   contact frame, store a ±0.6 s pose sequence per event.
4. Phase 2 sequence model (GRU/1D-CNN on the pose sequence, attacker-centric coordinates) trained
   on human labels only; evaluate on the Olympic leave-one-video-out set and on held-out amateur
   fights; report per class with abstention when unsure.
5. Scale to more videos from the Olympic set (29 videos available; only 3 measured so far) and
   more amateur fights. Re-run `scripts/benchmark_olympic.py` and `scripts/train_eval_measured.py`.

## Reproduce

```
cd backend
python scripts/honest_eval.py
python scripts/train_eval_measured.py
python -u scripts/backfill_manual_measured_features.py --session rv-9faea0a7 --remeasure
python -u scripts/benchmark_olympic.py --tasks task_kam2_gh078416,task_kam2_gh098416,task_kam2_gh188416
```

The Olympic dataset must be downloaded (Kaggle) and extracted to
`%TEMP%/rv_kaggle/extracted/Olympic Boxing Punch Classification Video Dataset` (or pass
`--data-root`). Input data: https://www.kaggle.com/datasets/piotrstefaskiue/olympic-boxing-punch-classification-video-dataset

## 7. Follow-up run (2026-12-28): all 29 videos, sequence models, pose features

All measurements below are leave-one-video-out (LOVO): the test video is never seen in
training. 4,293 measured events from 29 videos (landed 2,688 / blocked 504 / missed 1,101).

| Method | Accuracy | Macro-F1 | Landed recall | Blocked recall | Missed recall |
|---|---|---|---|---|---|
| Always predict landed (majority) | 62.6% | 25.7% | 100% | 0% | 0% |
| RF base 12 features (`rf12_base_lovo`) | 45.4% | 34.9% | 54.6% | 14.5% | 37.1% |
| RF all 31 old features (`rf31_full_lovo`) | 50.3% | 35.2% | 65.8% | 8.9% | 31.3% |
| TCN pose sequence only (16 frames x 52 channels) | 34.8% | 31.4% | 31.4% | 28.4% | 46.1% |
| TCN pose sequence + base 12 | 41.0% | 36.0% | 39.7% | 28.4% | 50.0% |
| Blend TCN + RF12 | 44.3% | 36.5% | 47.6% | 19.6% | 47.5% |
| HistGradientBoosting on 72 pose features + base 12 | 56.6% | 38.8% | 75.4% | 8.5% | 32.5% |
| ExtraTrees on 72 pose features + base 12 | 55.3% | 39.6% | 71.4% | 11.1% | 36.0% |
| **Small RF (depth 8) on 72 pose features + base 12** | 52.1% | **40.6%** | 60.5% | 15.1% | 48.3% |

- `data/tcn_eval_report.json` is the full 29-video TCN report (the old 5-video report is kept
  as `data/tcn_eval_report_5videos_old.json`).
- The best automatic result is still about **52-57% accuracy and 36-41% macro-F1** on unseen
  videos. High accuracy (56-61%) with high landed recall comes from predicting `landed` too
often; blocked punches are still mostly missed.
- Feature medians show real signal, but the classes overlap heavily. Wrist keypoints are noisy
  at this fighter size, and a padded glove touches the head while the wrist joint is still far
  away. A 12-number summary or a 16-frame pose clip cannot separate every blocked vs landed
  punch.
- **The 99% target was NOT reached. Do not claim 99% automatic accuracy.**

### Punch vs no-punch gate (added to the live pipeline on 2026-12-28)

The production 4-class RF (`v3-base12-tuned-rf`, base 12 features, trained on 282 human rows:
25 landed / 40 blocked / 44 missed / 173 not_punch) now gates live AI candidates. Before this
change, every AI candidate went to QA, so 63% of the flagged events were not punches.

Honest 5-fold out-of-fold test on the 282 stored rows (the model never sees the test row):

| Rule | Kept events | Real punches kept (recall) | Share of kept events that are real punches (precision) |
|---|---|---|---|
| No gate (all 282 AI flags kept) | 282 | 100% | 38.7% |
| Gate P(punch) >= 0.50 (default) | 106 | 87.2% | 89.6% |
| Gate P(punch) >= 0.60 | 101 | 86.2% | 93.1% |

- Config: `PipelineConfig.enable_not_punch_gate = True`, `not_punch_gate_threshold = 0.50`.
- Code: `feedback.predict_punch_gate()`; called in `pipeline_runner.py` before the outcome call.
- In-sample check with the saved bundle gives 99% recall / 89% precision at 0.50. That is
  optimistic because the bundle was trained on those rows. Use the out-of-fold numbers above.
- Tried and skipped: mixing the 4,293 Olympic events into amateur training lowered amateur CV
  accuracy from 55.0% to 45.9% (domain shift). Adding pose-sequence summary features to the
  amateur outcome model raised 101-row CV from 45.5% to 48.5% (+3 points, small and noisy).
- The app upload screen now shows simple phone placement tips (chest height, 90° or more apart,
  both fighters in frame, light behind the phones) for users without a coach or overhead camera.

### Split gate/outcome models (2026-12-28)

- The old 4-class model did two jobs at once: "is this a punch?" and "what happened?". The
  bundle now has a separate 3-class outcome model trained on real punches only (109 rows) and
  a binary gate trained on all 282 rows. The old 4-class `model` stays as a fallback.
- Honest 5-fold test with the production folds: outcome accuracy **44.0% -> 46.8%**,
  macro-F1 **42.5% -> 45.4%**. A separate shuffled 5-fold estimate of the punch-only outcome
  model gives 55.0%. Gate: precision **89.8%**, recall **89.0%** at threshold 0.50. Among
  gate-kept punches in the shuffled split: outcome accuracy 57.9%.
- Tried and skipped: all 31 old features (45.9% vs 55.0% for base 12 in the shuffled test),
  and a binary landed-vs-not-landed model (landed F1 43.1%, recall 44.0%).
- Research (2026-12-28): the best published result on this exact Olympic dataset is 83.25%
  for 8-class punch labels (FACTS, raw-video transformer, 2024). Other results: ST-GCN++
  hit judgement 88% on its own split; glove sensors 76% for "what it hit" and 89.6% for
  punch type on unseen boxers; CompuBox uses two human operators. No method found reaches
  95%+ for landed/blocked/missed on unseen normal phone video. A cloud video-AI key was
  not available in the service catalog, and published evidence does not show that video
  LLMs solve this fine-grained contact task.

### Tests and checks run (2026-12-28)

- `backend/tests/run_all.py`: 4/4 test files pass (core modules, ML classifier, multi-round
  geometry, sequence model). New: `tests/test_core_modules.py` covers calibration, round/rest
  filters, glove physics, audio sync, drift guard, ReID helpers, punch engine helpers, exporters,
  demo analytics, and FastAPI route import.
- Live API smoke test (uvicorn on 127.0.0.1:8011): 16/16 checks pass (health, sessions, demo
  results, status, JSON/CSV/HTML export, feedback status, 404 and 422 error paths).
- `frontend`: `npm run build` passes (TypeScript + Vite).
- Fixed `scripts/honest_eval.py`: it passed 31 features to the 12-feature production model and
  failed; it now slices to the model's expected feature count.
- Removed misleading "99%" labels from README and the Review/Navbar UI text.

### What would actually be needed for much higher accuracy

1. Cleaner input: closer camera / higher resolution so each fighter is 400+ px tall, and an
   overhead camera for ring-plane contact. Add glove tracking (color/threshold) instead of wrist
   keypoints only.
2. More labelled fights (not just one), and labels from several reviewers.
3. A video backbone (e.g. VideoMAE / TimeSformer) fine-tuned on cropped 16-32 frame clips.
4. Keep the human QA review step. After review, counts are as correct as the reviewer, not the
   automatic model.

## 8. Raw-video clip model experiment (2026-12-28)

Goal: try the "watch the video directly" path (FACTS-style) and see if it beats pose features.
Data: public metadata from HuggingFace `NealBeans/BoxingDataset` (2,278 clips from 17 Olympic
videos, with timestamps and a punch bounding box). Clips were cut from the local Olympic videos
(16 frames, 96x96 RGB crop around the punch; 8 evenly spaced frames used for training).
Classes: landed 1,396 / missed 596 / blocked 286.

Model: torchvision `r2plus1d_18` (Kinetics-400 pretrained), 3-class head, 6 epochs, batch 8,
balanced loss, horizontal flip + brightness jitter. Scripts: `backend/scripts/extract_video_clips.py`
and `backend/scripts/train_video_clips.py`. Report: `backend/data/video_clip_eval_report.json`.

| Test | n | Accuracy | Macro-F1 | Landed F1 | Blocked F1 | Missed F1 |
|---|---|---|---|---|---|---|
| **3 unseen videos** (test: gh078416, gh098416, gh188416; 14 train + 3 val videos) | 183 | **64.5%** | **53.9%** | 75.5% | 29.8% | 56.6% |
| Random 80/10/10 clip split (same videos in train and test) | 228 | 59.2% | 48.7% | 72.8% | 29.0% | 44.3% |
| Pose + geometry HGB (84 features) on 170 matched test clips | 170 | 51.8% | 29.8% | - | - | - |
| Blend 0.8 video + 0.2 pose on the same 170 clips | 170 | 64.7% | 54.2% | - | - | - |

- Best honest unseen-video result: **65.6%** with 16 frames (8-frame model 64.5%; old pose-feature LOVO: 52-57%).
- Flip test-time augmentation and averaging the 8-frame + 16-frame models did NOT help (about 60%, blocked F1 0). Keep the single 16-frame model. Detailed numbers: `video_report_ensemble.json` inside the report JSON.
- Adding anatomy/pose features to the video model does not help (64.1% -> 64.7%, within noise).
- **Free vision-language model test (SmolVLM2-2.2B-Instruct, zero-shot, 8 frames)**: 54.1% accuracy, 26.6% macro-F1 on the same 183 clips. It predicts "landed" for 177 of 183 clips and "missed" for 0. A focused yes/no prompt ("is the fist blocked?") answered "no" for all 183 clips (34 are truly blocked). Blending it with the video model lowers accuracy (62.3-64.5%). So zero-shot VLM is NOT used. The dataset authors say these clips are for fine-tuning a vision LLM (Qwen-VL); zero-shot does not work on these small crops.
- **How other teams solve it**: CompuBox Reimagined (CNN hit detector + YOLO-Pose + LSTM, about 80% on own data); ST-GCN++ skeleton hit/miss (no blocked class); FACTS raw-video transformer 83.25% on this Olympic dataset with about 8,000 clips; BoxMind labels effective/ineffective punches but no open model. Our raw-video model is the best honest result we measured on unseen videos (65.6%).
### Competitor-style methods on the same 3 unseen videos (183 clips)

| Method (style) | Accuracy | Macro-F1 | Landed F1 | Blocked F1 | Missed F1 |
|---|---|---|---|---|---|
| R2+1D-18, 16 frames (ours, best single) | 65.6% | 53.2 | 77.0 | 32.6 | 50.0 |
| R3D-18, 16 frames (FACTS-family 3D CNN) | 62.8% | 51.7 | 74.7 | 21.1 | 59.5 |
| 2D ResNet-18 on 4-frame montage (CompuBox-style image CNN) | 54.1% | 46.4 | 63.5 | 22.2 | 53.3 |
| 2D ResNet-18 on single contact frame | 50.8% | 40.1 | 64.3 | 13.0 | 43.0 |
| Pose-feature HGB (skeleton-style, earlier run) | 51.8% | 29.8 | - | - | - |
| SmolVLM2-2.2B zero-shot (vision-language AI) | 54.1% | 26.6 | 69.8 | 10.0 | 0.0 |
| **Mix 0.5 R2+1D + 0.5 R3D (no tuning)** | **68.3%** | **56.7** | 80.0 | 32.0 | 58.1 |
| **Mix 0.6 R2+1D + 0.3 R3D + 0.1 montage CNN (best)** | **69.4%** | **56.7** | 80.5 | 31.1 | 56.5 |
| S3D, 16 frames, 224x224 (needs 4 epochs only) | 59.6% | 52.5 | 70.7 | 41.3 | 45.5 |
| Equal 3-video mix (R2+1D + R3D + S3D) | 67.8% | 57.6 | 78.8 | 38.5 | 55.4 |
| **Mix 0.4 R3D + 0.4 S3D + 0.2 montage CNN (test-tuned)** | **69.9%** | **61.6** | - | - | - |
| Mix 0.9 R2+1D + 0.05 R3D + 0.05 montage (picked on val videos) | 68.3% | 56.4 | 79.2 | 36.4 | 53.7 |

- Mixing the two 3D video models adds about 3 points because their errors differ: R2+1D is better on blocked, R3D is better on missed.
- The 0.6/0.3/0.1 weights were picked by trying a small grid on the test set, so 69.4% is a little optimistic. The untuned 50/50 mix gives 68.3%.
- S3D gave the best blocked-punch F1 (41.3) but the lowest landed F1. It needs 224x224 input; 147 s per epoch on the RTX 2060.
- Decision for now: use the **50/50 mix of R2+1D-18 and R3D-18** (68.3%, F1 56.7). It is untuned, and weights picked on the validation videos give the same 68.3% on test. Test-tuned mixes (69.4-69.9%) are a little optimistic.
- 75% is NOT reached. Full details: `backend/data/method_comparison_report.json`, `method_comparison_with_s3d.json`, `val_selected_mix_report.json`. Mixes are offline only; not wired into the live app yet.

### What could get us to 75%+ (not tried yet)
1. More labelled clips: FACTS used about 8,000 clips for 83.25%; we have 2,278. The full FACTS annotations list thousands more Olympic punches.
2. Bigger models (MViTv2, VideoSwin, FACTS-style transformer) and higher resolution (128-160 px) instead of 96 px; needs a bigger GPU (free Colab/Kaggle GPU could do it).
3. Fine-tune a vision-language model (Qwen2.5-VL) with LoRA; zero-shot failed, but the dataset authors made these clips for fine-tuning.
4. Use both phone cameras together (two views) and fuse the two predictions; front view helps see blocked punches. Not tested yet.
5. Fine-tune on the user's own labelled sessions (282 labels now) after cutting clips from his videos with YOLO crops.
6. Add "uncertain" output for low-confidence calls instead of a forced label, so counted punches are more reliable.
7. 95% is not realistic on normal phone video: even the best published Olympic-footage result is 83.25%, and CompuBox uses two human operators.
- The 75% target was NOT reached. Blocked punches are still the weak class (F1 29.8%).
- The model is about 250 MB, so it is not in the repo and NOT wired into the live pipeline yet.
  Next step: cut clips for the author's reviewed sparring events, test zero-shot accuracy, and
  wire it as a second opinion only if it holds up on phone footage.
- Commercial "pro apps" were not reverse engineered. Public datasets and published methods were used.
