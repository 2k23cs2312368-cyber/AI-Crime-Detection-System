# AI-Based Crime & Suspicious Activity Detection System

A beginner-friendly, modular computer vision system built with **Python**, **OpenCV**, **YOLOv8 (Ultralytics)**, and **Streamlit**.

---

## 📌 Project Overview
This project is being developed step-by-step to explore how modern computer vision can be applied to surveillance and monitoring tasks:

1. **Phase 1: Basic Video Object Detection**  
   Ingest sample video clips and run standard object detection using YOLOv8 to identify objects of interest (e.g., people, bags, vehicles, or specific items).
2. **Phase 2: Suspicious Activity Detection Heuristics**  
   Build explicit, testable rule-based logic on top of object detections (e.g., restricted zone violations, prolonged loitering, or detection of restricted objects).
3. **Phase 3: Streamlit Web Dashboard**  
   Build a clean web interface to upload and play sample videos, visualize detections with bounding boxes, tweak detection thresholds, and view alert summaries.

---

## 🗂️ Project Structure
```text
crime detection/
├── .gitignore              # Ignores virtual environments, cache, large models, and videos
├── README.md               # Project guide, architecture, setup instructions, and limitations
├── requirements.txt        # List of required Python packages
├── configs/
│   └── config.yaml         # Configuration (video paths, confidence thresholds, classes)
├── data/
│   ├── sample_videos/      # Folder for sample video clips (CCTV / test clips)
│   └── sample_images/      # Folder for test frames and snapshots
├── models/                 # Folder where model weights (e.g., yolov8n.pt) will reside
├── src/
│   ├── __init__.py         # Marks src as a Python package
│   ├── detector.py         # YOLOv8 object detection wrapper
│   └── utils.py            # Helper routines (config parsing, drawing bounding boxes)
└── app.py                  # Streamlit web interface entry point
```

---

## ⚙️ Setup Instructions (Step-by-Step for VS Code)

### 1. Open the Integrated Terminal in VS Code
Press ``Ctrl + ` `` (backtick) or select **Terminal > New Terminal** from the top menu.

### 2. Create a Virtual Environment
Using a virtual environment ensures dependencies for this project don't conflict with your global Python setup:
```powershell
python -m venv venv
```

### 3. Activate the Virtual Environment
- **On Windows (PowerShell in VS Code):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
  *(If you see an execution policy error, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` in PowerShell first).*
- **On Windows (Command Prompt):**
  ```cmd
  venv\Scripts\activate.bat
  ```

Once activated, you will see `(venv)` at the beginning of your terminal prompt line.

### 4. Install Dependencies
```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

---

## ⚠️ Important System Limitations & Reality Checks

### 1. Object Detection $\neq$ Crime Detection
- **YOLOv8 is an object detector:** It detects bounding boxes for categories it was trained on (such as `person`, `knife`, `backpack`, `car`).
- **Intent cannot be detected by raw bounding boxes:** Computer vision models cannot judge intent, legality, or moral context. A person holding an object does not inherently constitute a crime.
- **How suspicious activity is determined:** In real-world software, "suspicious activity" must be modeled through clearly defined, deterministic rules (such as loitering in a restricted bounding polygon after a given duration, or high-confidence detection of prohibited objects in specific locations).

### 2. Privacy & Camera Feeds
- **Sample Videos Only:** To protect privacy and adhere to safety standards, this project strictly uses pre-recorded sample videos. Live webcams or private surveillance feeds are never accessed without explicit permission.

### 3. Technical Constraints
- **Hardware Dependency:** Inference speed (Frames Per Second) is significantly faster on NVIDIA GPUs with CUDA than on standard CPUs.
- **Lighting & Occlusions:** Low-resolution security footage, glare, shadows, and occluded objects increase false positive and false negative rates.
- **Human-in-the-Loop:** Automated alert systems must always serve as an assistant to human reviewers, never as an autonomous decision-maker.

---

## 🚀 Current Status
- [x] Initial workspace inspection and file structure created.
- [ ] Virtual environment setup and dependency verification.
- [ ] Implementation of basic video object detection pipeline.
- [ ] Suspicious activity heuristic logic and alerts.
- [ ] Streamlit user interface development.
