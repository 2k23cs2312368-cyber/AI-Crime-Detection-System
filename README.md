# AI-Driven Crime & Suspicious Activity Detection System

A modular computer vision monitoring application built with **Python**, **OpenCV**, **YOLOv8 (Ultralytics)**, **ByteTrack**, and **Streamlit**.

---

## 📌 Key Features

- **Real-Time / Video Object Detection (YOLOv8):** Processes uploaded pre-recorded clips (`.mp4`, `.avi`, `.mov`, `.mkv`) with configurable confidence, IoU, frame skipping, and aspect-ratio-preserving resizing.
- **Multi-Session-Safe Model Loading & Validation:** Loads local weights strictly from the approved `models/` directory (blocking path traversal and remote auto-downloads) with read-only weight sharing and isolated per-session detector/tracker clones.
- **Person Tracking (ByteTrack):** Uses a version-controlled `configs/bytetrack.yaml`, feeds a low-confidence floor for second-stage occlusion association, filters outputs back to the UI confidence threshold, and supports clean tracker resets between runs.
- **Restricted-Area Boundary Monitoring:** Supports preset and strictly validated custom normalized polygons, ground-contact (`bottom_center`) testing, spatial hysteresis, frame-skip-aware temporal grace periods, entry cooldowns, unique entrant counting, and inactive track pruning.
- **Loitering Detection & Overlays:** Measures continuous dwell time inside the restricted zone (preserved across brief occlusions), raises `LOITERING` alerts once per continuous stay, and draws high-contrast polygon labels, dwell timers, and loitering badges directly onto video frames and keyframes.
- **Interactive Streamlit Dashboard:** Features reliable Start/Stop controls with partial-result preservation, cached first-frame polygon preview, alert-aware keyframe selection (prioritizing loitering → restricted-area alerts → peak detections), interactive event-log filters (event type, track ID, minimum confidence), and snapshotted stream diagnostics.
- **Hardened Event Exports:** Exports chronological event logs to RFC-4180 CSV (with formula-injection neutralization) and strict RFC-8259 JSON (handling NumPy scalars and non-finite values safely), including snapshotted run-configuration metadata.
- **Alert Snapshot Export (PNG & ZIP):** Captures JPEG-compressed visual snapshots for `RESTRICTED_ENTRY` and `LOITERING` alert events (capped at 10 snapshots per run to bound session memory) and provides individual PNG downloads plus a combined ZIP archive.

---

## 🗂️ Project Structure

```text
AI-Crime-Detection-System/
├── .gitignore                  # Ignores venvs, caches, weights, sample media, secrets, IDE files
├── README.md                   # Project guide, setup, usage, and disclaimers
├── requirements.txt            # Runtime dependencies with explicit upper bounds
├── requirements-dev.txt        # Development/test dependencies (pytest)
├── app.py                      # Streamlit web dashboard entry point
├── configs/
│   ├── config.yaml             # System, model, video, rule, and tracking settings
│   └── bytetrack.yaml          # Project-local ByteTrack tracker parameters
├── data/
│   ├── sample_videos/          # Folder for user-supplied test video clips
│   └── sample_images/          # Folder for test frames and snapshots
├── models/
│   └── yolov8n.pt              # YOLOv8 Nano weights (ignored by git)
├── src/
│   ├── __init__.py             # Core package marker
│   ├── detector.py             # YOLOv8 detection & ByteTrack tracking wrapper
│   └── utils.py                # Validation, geometry, state machine, rendering, export helpers
└── tests/
    ├── test_phase1.py          # Hysteresis, grace period, cooldown, and config tests
    ├── test_phase2.py          # Coordinate scaling, conf filtering, throttling, keyframe tests
    ├── test_milestone3.py      # Temp-file cleanup, caching, resize, loitering, export tests
    ├── test_phase2a.py         # P0 safety, session isolation, stop/cleanup, FPS, reset tests
    ├── test_phase2b.py         # P1 polygon validation, pruning, device, config, export hardening
    ├── test_phase2c.py         # P2 overlays, label pills, keyframe priority, filters, branding
    ├── test_phase2d.py         # Phase 2D validation, YOLOv8n/ByteTrack smoke & AppTest suite
    └── test_snapshot_export.py # Alert snapshot capture, PNG/ZIP export, cap & cleanup tests
```

---

## ⚙️ Setup Instructions

### 1. Create and Activate a Virtual Environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

*(On Command Prompt use `venv\Scripts\activate.bat`; on macOS/Linux use `source venv/bin/activate`.)*

### 2. Install Dependencies

Runtime dependencies:
```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

Test dependencies (optional):
```powershell
pip install -r requirements-dev.txt
```

Key dependencies declared in `requirements.txt`: `ultralytics`, `opencv-python`, `numpy`, `Pillow`, `torch`, `lap`, `streamlit`, `pandas`, and `PyYAML` (all bounded to tested major versions).

### 3. Verify Model Weights

Ensure `models/yolov8n.pt` exists inside the project's `models/` directory. Arbitrary external paths and remote URLs are blocked by validation.

---

## 🚀 Usage

### Launch the Streamlit Dashboard

```powershell
streamlit run app.py
```

1. Adjust detection, frame-skip, tracking, zone preset/custom polygon, and loitering settings in the sidebar.
2. Upload a pre-recorded sample video (`.mp4`, `.avi`, `.mov`, or `.mkv`).
3. Expand **Preview Monitored Restricted Area on First Frame** to confirm the polygon placement.
4. Click **Start Detection** (or **Stop** to halt early while keeping partial results).
5. Filter the recorded event log by event type, track ID, or confidence, and export reports as **CSV** or **JSON**.
6. Expand **Alert Snapshots** to preview captured alert frames and download individual **PNG** images or all snapshots as a **ZIP** archive.

### Run the Test Suite

```powershell
pytest -p no:cacheprovider -v
```

---

## ⚙️ Configuration Notes (`configs/config.yaml`)

- `system.device`: `"cpu"`, `"cuda"`, or `"mps"` (falls back safely to `"cpu"` when unavailable).
- `tracking.tracker_type`: Defaults to `configs/bytetrack.yaml` (project-local ByteTrack parameters).
- `suspicious_rules.monitored_classes`: Reference list of COCO classes (`person`, `knife`, `scissors`, `backpack`, `handbag`, `suitcase`). Set `filter_to_monitored_classes: true` to restrict YOLOv8 inference outputs to this list. Restricted-area and loitering rules currently evaluate tracked `person` entities.

---

## ⚠️ Important Limitations & Ethical Disclaimers

- **Object Detection ≠ Crime Detection:** YOLOv8 detects visual object categories, not criminal intent, legality, or context. Restricted-area and loitering alerts are deterministic spatial/temporal heuristics for human review only.
- **Privacy:** Only pre-recorded sample clips are supported; live webcams and private CCTV feeds are disabled by default.
- **Technical Constraints:** CPU inference speed depends on resolution and `frame_skip`; low lighting, occlusion, and brief ID switches can affect accuracy.

---

## ✅ Current Status

- [x] Virtual environment setup and bounded dependency declarations (`requirements.txt`, `requirements-dev.txt`).
- [x] YOLOv8 detection and ByteTrack tracking pipeline with local `configs/bytetrack.yaml`.
- [x] Restricted-area monitoring, spatial hysteresis, grace period, cooldown, and loitering detection.
- [x] Hardened multi-session Streamlit dashboard, event-log filters, alerts, and CSV/JSON exports.
- [x] Phase 2A (P0 critical fixes), Phase 2B (P1 reliability & config), and Phase 2C (P2 dashboard & visualization).
- [x] Phase 2D (extended validation, real YOLOv8n/ByteTrack smoke test, and Streamlit `AppTest` suite).
- [x] Alert Snapshot Export (JPEG-compressed alert capture with individual PNG and combined ZIP downloads).
