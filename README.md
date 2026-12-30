# RingVision Pro — Multi-View Boxing Analytics

A full-stack combat sports analytics app. It uses two smartphone cameras (front and back) to find punches and call each punch landed, blocked, or missed.

> **Honest accuracy note:** the automatic landed/blocked/missed call is NOT 99% accurate. On referee-labelled videos it never saw, it gets about 50–57% of punches right. On the author's own sparring video it gets about 47% in 5-fold tests. A yes/no gate now removes most false AI flags: among the events it keeps, about 90% are real punches, and it keeps about 89% of real punches (honest 5-fold test). The outcome model now trains only on real punches. Use the **QA Review** tab to check and correct the calls. The real numbers, research notes, and tests are in `docs/EVAL_RESULTS.md`. A new offline raw-video clip model on bigger 128 px clips (4,609 clips) scored 71.0% on 3 unseen Olympic videos (macro-F1 65.3%); a simple mix of models reaches 71.6-72.1% (macro-F1 about 63%), better than 52-57% with pose features, but it is not wired into the live app yet. 95% was NOT reached.
>
> **Phone setup (no coach or overhead camera needed):** put two phones at chest height, 90° or more apart, with both fighters in frame and the light behind the phones. The upload screen shows these tips.

---

## Quick Start (Windows, for a friend who downloaded this repo)

You need:
- Python 3.10–3.13 (on Windows: `winget install Python.Python.3.13`)
- Node.js 18+ only if you want to change the web UI (on Windows: `winget install OpenJS.NodeJS.LTS`)
- FFmpeg on PATH only for real video audio sync (on Windows: `winget install Gyan.FFmpeg`)
- Optional: an NVIDIA GPU. CPU works, but it is slower.

Steps:

1. On GitHub, click **Code → Download ZIP** and extract it. (Or run `git clone`.)
2. Open a terminal in the `backend` folder:
   ```powershell
   cd backend
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements-gpu.txt
   python run.py
   ```
   `requirements-gpu.txt` installs the full video stack (torch, ultralytics). The first run can download the `yolo11s.pt` detector weights.
3. Open **http://127.0.0.1:8000/** in a browser. The repo already includes the built web UI (`frontend/dist`), so Node.js is not needed just to use the app.
4. To change the UI: in a second terminal run `cd frontend`, `npm install`, `npm run dev`, then open **http://localhost:5173/**.

Keep the backend terminal open while you use the app. If you close it, the app stops working.

What is NOT in this repo: the author's personal videos, review labels, caches, and the Olympic dataset. The production model `backend/data/punch_classifier.pkl` was trained on the author's sparring labels, so results on other people's videos can be lower.

---

## Architecture Overview

```
ringvision-pro/
├── backend/                          # Python + FastAPI + OpenCV + PyTorch/YOLO pipeline
│   ├── requirements.txt              # Core API + lightweight CV dependencies
│   ├── requirements-gpu.txt          # Full CUDA/MPS stack (torch, ultralytics, lapx)
│   ├── run.py                        # Local dev server launcher (port 8000)
│   └── app/
│       ├── main.py                   # REST API, HTTP Range video streaming, exports
│       ├── schemas.py                # Pydantic models
│       ├── store.py                  # Session & real-time recalculation store
│       ├── exporter.py               # JSON, CSV, and broadcast HTML Report exports
│       ├── preview.html              # Zero-build instant interactive broadcast preview
│       └── pipeline/
│           ├── config.py             # Hardware probe (CUDA/MPS/CPU) & thresholds
│           ├── lighting.py           # LAB-space CLAHE + Farneback/LK optical flow
│           ├── audio_sync.py         # FFT audio cross-correlation + transient detector
│           ├── calibration.py        # 4-corner homography (cv2 / pure-NumPy DLT SVD)
│           ├── reid_tracker.py       # HSV histograms + anti-swap ReID + ByteTrack hook
│           ├── pose_fusion.py        # Dual-view YOLOv8-Pose + occlusion fallback fusion
│           ├── glove_physics.py      # Glove ROI, recoil decel, head-snap, audio pop
│           ├── punch_engine.py       # Temporal state machine, clinch gate, NMS, hitboxes
│           ├── demo_generator.py     # Physics-consistent 3-round sparring dataset
│           └── pipeline_runner.py    # End-to-end orchestrator (live CV + fallback mode)
└── frontend/                         # React 18 + Vite + TypeScript + Tailwind CSS
    ├── package.json
    ├── vite.config.ts                # Dev proxy (/api -> 127.0.0.1:8000)
    └── src/
        ├── App.tsx                   # Shared playback clock, keyboard shortcuts, tabs
        ├── api.ts                    # Typed REST API client
        ├── types.ts                  # TypeScript telemetry interfaces
        ├── utils/canvasRenderer.ts   # Dual-view Canvas 2D fight & CV overlay renderer
        └── components/
            ├── Navbar.tsx
            ├── SetupWizard.tsx       # Upload → Audio Sync → 4-Corner Homography → ReID
            ├── DualVideoPlayer.tsx   # Synced Front+Back player + overlays + 0.25x
            ├── CompuBoxPanel.tsx     # Live CompuBox, range state, anti-swap stats
            ├── TimelineScrubber.tsx  # Dual-lane markers + clinch bands + tooltips
            ├── DashboardView.tsx     # Live analysis dashboard + output chart
            ├── ReviewView.tsx        # Human-in-the-loop QA (manual verify/correct events)
            ├── TacticalView.tsx      # Ring heatmap, silhouettes, rounds, exchanges
            └── RingRadar.tsx         # Reusable 2D top-down homography radar
```

---

## Implemented Pipeline Features (Sections 1–10)

1. **Video Ingestion & Auto-Sync**: Upload `front_cam.mp4` + `back_cam.mp4`, FFT audio waveform cross-correlation (aligning bells, claps, impacts), plus manual millisecond offset slider & `-1f/+1f` frame nudging.
2. **Anti-Swap Boxer Identification**: Frame 1 bounding-box setup, LAB-CLAHE-normalized HSV shirt & glove histograms (with optional manual glove-color override), global optimal pairing + temporal continuity check so Boxer A (Red) and Boxer B (Blue) never swap IDs.
3. **Dual-View Pose Estimation & Occlusion Handling**: YOLOv8-Pose / MediaPipe keypoint extraction per camera with automatic fallback from occluded (low-confidence) view to the opposing high-confidence view.
4. **Hybrid Kinematic + Spatial Punch Engine**: Velocity spike, elbow extension/retraction, 180–220ms per-hand temporal NMS deduplication, trajectory classification (**Jab, Cross, Hook, Uppercut**), and **dual-view hitbox intersection** requirement for Landed vs Missed/Blocked.
5. **Human-in-the-Loop QA Layer**: A 4-class ML gate (landed / blocked / missed / no-punch) drops live candidates that look like no punch. Then a filterable timeline review screen gives 0.25x slow-motion inspection, click-to-jump markers, one-click Verify / Delete False Positive, editable punch type/zone/outcome, and real-time CompuBox recalculation. Automatic calls are not 99% accurate; manual review is how you get reliable numbers.
6. **4-Corner Camera Calibration & Homography**: Click 4 ring corners per camera (`cv2.findHomography` / DLT SVD) to project fighters onto a top-down 2D ring radar measuring real meter separation (`In-Range`, `Out-of-Range`, `Clinch`).
7. **Glove Physics & Impact Confirmation**: Sudden glove deceleration (recoil), defender nose/ear micro head-snap within 1–3 frames, and optional audio transient ("thud/pop") spike cross-referencing.
8. **Temporal Sequence Classifier & Clinch Gate**: Sliding 12–16 frame window enforcing `Guard → Initiation → Peak Extension → Retraction`; pauses strict punch triggers when fighters stay within clinch distance for >0.7s.
9. **Lighting Normalization & Motion Blur Robustness**: LAB-space CLAHE before HSV color extraction + Farneback/Lucas-Kanade optical flow around glove ROIs.
10. **Tactical Analytics Dashboard**: Animated Ring Control density heatmap, anatomical Punch Placement silhouette heatmaps, Round-by-Round volume/accuracy decay & momentum curve, and Exchange-by-Exchange breakdown table.

---

## Step-by-Step Local Setup

### 1. Start the Backend API (Works Immediately!)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run.py
```

Open **http://127.0.0.1:8000/** to launch the **Zero-Build Instant Broadcast Preview** immediately, or **http://127.0.0.1:8000/docs** for interactive Swagger API docs.

#### Optional: Enable Live GPU-Accelerated CV Inference (CUDA / MPS)

For real frame-by-frame YOLOv8/YOLO11 + ByteTrack + Pose inference on uploaded MP4 files:

```powershell
# Install PyTorch matching your GPU first (https://pytorch.org/get-started/locally/)
pip install -r requirements-gpu.txt
```

And ensure `ffmpeg` is installed on your `PATH` for real MP4 audio track extraction. The backend automatically detects CUDA, MPS, or CPU via `/api/health`.

### 2. Start the Full React + TypeScript + Tailwind Frontend

Requires **Node.js 18+ LTS** (on Windows: `winget install OpenJS.NodeJS.LTS`):

```powershell
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173/** (API requests to `/api` automatically proxy to `http://127.0.0.1:8000`).

To serve the React app directly from FastAPI in production:

```powershell
cd frontend
npm run build
# FastAPI automatically detects and mounts frontend/dist at /
```

---

## Ringside Keyboard Shortcuts

| Key | Action |
|---|---|
| `Space` | Play / Pause synchronized dual feed |
| `←` / `→` | Step `-1` / `+1` frame (at 60fps) |
| `A` | Log missed/uncounted punch for **Boxer A (Red Corner)** at playhead |
| `B` | Log missed/uncounted punch for **Boxer B (Blue Corner)** at playhead |
| `V` | Verify currently selected punch event |
| `D` / `Delete` | Delete selected event as false positive (in QA Review tab) |
