"""
app.py - Streamlit User Interface for Milestone 1 & 2

Milestone 1: Video Ingestion & Real-Time Object Detection using YOLOv8.
Milestone 2: Multi-Object Person Tracking (ByteTrack) & Restricted-Area Entry Detection.

Ethical & Technical Disclaimer:
- Pre-trained YOLOv8 identifies standard objects (people, bags, vehicles, items).
- Person tracking assigns persistent IDs across frames using ByteTrack.
- Restricted-area monitoring is an automated spatial heuristic (outside -> inside transition).
  Entering a monitored zone is NOT evidence or proof of criminal behavior.
"""

import json
from pathlib import Path
import time
from typing import Dict, List
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.detector import ActivityDetector
from src.utils import (
    RestrictedAreaTracker,
    cleanup_temp_file,
    draw_restricted_polygon,
    export_event_log_csv,
    export_event_log_json,
    get_default_polygon_preset,
    get_video_properties,
    load_config,
    render_keyframe_preview,
    resize_frame_aspect,
    resolve_device,
    save_uploaded_video,
    scale_detections,
    scale_polygon,
    should_render_ui_frame,
    sync_uploaded_video_session,
)

# -----------------------------------------------------------------------------
# 1. Page Configuration & Layout
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Crime & Activity Detection - Milestone 2",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ AI-Based Crime & Suspicious Activity Detection System")
st.subheader("Milestone 2: Person Tracking & Restricted-Area Monitoring")

# Ethical & Project Status Banner
st.warning(
    "⚠️ **Important Note:** This milestone implements **Person Tracking (ByteTrack)** "
    "and **Restricted-Area Boundary Monitoring**. "
    "Restricted-area detection flags when a tracked individual enters a user-defined zone. "
    "**Entering a monitored boundary is a spatial security event and does not prove criminal intent or guilt.**"
)

# -----------------------------------------------------------------------------
# 2. Configuration & Sidebar Controls
# -----------------------------------------------------------------------------
config_data = {}
try:
    config_data = load_config("configs/config.yaml")
except Exception:
    config_data = {
        "system": {
            "confidence_threshold": 0.45,
            "iou_threshold": 0.45,
            "device": "cpu",
        },
        "model": {"name": "yolov8n.pt", "weights_dir": "models"},
        "video": {
            "target_width": 640,
            "target_height": 480,
            "ui_refresh_interval_sec": 0.25,
        },
        "suspicious_rules": {"loitering_time_seconds": 15},
        "tracking": {
            "lost_frame_grace_period": 20,
            "entry_cooldown_seconds": 10.0,
            "hysteresis_margin_px": 10.0,
        },
    }

system_cfg = config_data.get("system", {})
cfg_device = resolve_device(system_cfg.get("device", "cpu"))
cfg_conf_thresh = min(1.0, max(0.05, float(system_cfg.get("confidence_threshold", 0.25))))
cfg_iou_thresh = min(1.0, max(0.05, float(system_cfg.get("iou_threshold", 0.45))))

video_cfg = config_data.get("video", {})
cfg_ui_refresh_sec = float(video_cfg.get("ui_refresh_interval_sec", 0.25))
cfg_target_width = video_cfg.get("target_width")
cfg_target_height = video_cfg.get("target_height")

suspicious_cfg = config_data.get("suspicious_rules", {})
cfg_loitering_sec = float(suspicious_cfg.get("loitering_time_seconds", 15.0))

tracking_cfg = config_data.get("tracking", {})
cfg_grace_period = int(tracking_cfg.get("lost_frame_grace_period", 20))
cfg_cooldown = float(tracking_cfg.get("entry_cooldown_seconds", 10.0))
cfg_hysteresis = float(tracking_cfg.get("hysteresis_margin_px", 10.0))
cfg_tracker_conf = float(tracking_cfg.get("tracker_conf_thresh", 0.10))

default_model_dir = config_data.get("model", {}).get("weights_dir", "models")
default_model_name = config_data.get("model", {}).get("name", "yolov8n.pt")
default_model_path = str(Path(default_model_dir) / default_model_name)

st.sidebar.header("⚙️ Detection Settings")

# Model Path setting
model_path = st.sidebar.text_input(
    "Model Weights Path",
    value=default_model_path,
    help="Path to the YOLOv8 weights file (yolov8n.pt)",
)

# Confidence Threshold Slider (Default loaded from config.yaml)
conf_threshold = st.sidebar.slider(
    "Detection Confidence Threshold",
    min_value=0.05,
    max_value=1.00,
    value=cfg_conf_thresh,
    step=0.05,
    help=(
        "Lower values (e.g., 0.15 - 0.25) detect smaller or distant CCTV people; "
        "higher values (> 0.45) filter out uncertain detections."
    ),
)

# Processing Speed Optimization (Frame Skip)
frame_skip = st.sidebar.selectbox(
    "Frame Processing Speed",
    options=[1, 2, 3, 5],
    index=1,
    format_func=lambda x: f"Process every {x} frame(s)"
    if x > 1
    else "Process every frame (Higher CPU load)",
    help="Skipping frames allows smoother playback on standard CPU hardware.",
)

st.sidebar.markdown("---")
st.sidebar.header("🎯 Milestone 2: Tracking & Restricted Area")

# Toggle for Milestone 2 features
enable_tracking = st.sidebar.checkbox(
    "Enable Person Tracking & Restricted Area",
    value=True,
    help="Assigns persistent IDs to people via ByteTrack and monitors polygon boundary entries.",
)

zone_preset_name = "Center"
custom_polygon_str = ""

if enable_tracking:
    zone_preset_choice = st.sidebar.selectbox(
        "Restricted Area Zone Preset",
        options=[
            "Center Zone (Default)",
            "Right Doorway / Entrance",
            "Left Boundary / Perimeter",
            "Bottom Walkway",
            "Custom Polygon Coordinates",
        ],
        index=0,
    )

    if "Right" in zone_preset_choice:
        zone_preset_name = "right"
    elif "Left" in zone_preset_choice:
        zone_preset_name = "left"
    elif "Bottom" in zone_preset_choice:
        zone_preset_name = "bottom"
    elif "Custom" in zone_preset_choice:
        zone_preset_name = "custom"
        custom_polygon_str = st.sidebar.text_area(
            "Custom Normalized Vertices [[x1, y1], [x2, y2], ...]",
            value="[[0.25, 0.30], [0.75, 0.30], [0.85, 0.85], [0.15, 0.85]]",
            help="Values between 0.0 and 1.0 representing polygon corners relative to frame dimensions.",
        )
    else:
        zone_preset_name = "center"

    with st.sidebar.expander("🛠️ Advanced Tracking Calibration", expanded=False):
        grace_period = st.slider(
            "Lost Frame Grace Period (Frames)",
            min_value=1,
            max_value=60,
            value=cfg_grace_period,
            help="Number of frames to preserve inside status during brief occlusions (e.g. 20 frames ≈ 0.8s).",
        )
        cooldown_sec = st.slider(
            "Alert Cooldown (Seconds)",
            min_value=1.0,
            max_value=30.0,
            value=cfg_cooldown,
            step=1.0,
            help="Minimum seconds before the same track ID can trigger another entry alert.",
        )
        hysteresis_px = st.slider(
            "Boundary Hysteresis (Pixels)",
            min_value=0.0,
            max_value=30.0,
            value=cfg_hysteresis,
            step=1.0,
            help="Pixel buffer around restricted boundary to prevent edge oscillation and chatter.",
        )
        loitering_sec = st.slider(
            "Loitering Time Threshold (Seconds)",
            min_value=1.0,
            max_value=120.0,
            value=cfg_loitering_sec,
            step=1.0,
            help="Continuous stay duration inside the restricted zone before triggering a loitering alert.",
        )
else:
    grace_period = cfg_grace_period
    cooldown_sec = cfg_cooldown
    hysteresis_px = cfg_hysteresis
    loitering_sec = cfg_loitering_sec

st.sidebar.markdown("---")
st.sidebar.info(
    "**Technology Stack:**\n"
    "- Python 3\n"
    "- OpenCV (Video Decoding & Polygon Geometry)\n"
    "- Ultralytics YOLOv8 + ByteTrack (Tracking)\n"
    "- Streamlit (Interactive UI)"
)

# -----------------------------------------------------------------------------
# 3. Model Initialization (Cached for Performance)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading YOLOv8 Model Weights...")
def get_cached_detector(
    weights_path: str, device: str = "cpu", tracker_conf: float = 0.10
) -> ActivityDetector:
    """Initializes and caches the YOLOv8 detector by resource settings only."""
    detector = ActivityDetector(
        model_path=weights_path,
        device=device,
        tracker_conf_thresh=tracker_conf,
    )
    success, message = detector.load_model()
    if not success:
        st.error(f"❌ {message}")
    return detector


detector = get_cached_detector(model_path, cfg_device, cfg_tracker_conf)
detector.conf_thresh = conf_threshold
detector.iou_thresh = cfg_iou_thresh
detector.tracker_conf_thresh = cfg_tracker_conf

if detector.model is None:
    st.error(
        "❌ YOLOv8 model could not be loaded. Please ensure `models/yolov8n.pt` exists."
    )
    st.stop()
else:
    st.sidebar.success("✅ Model loaded successfully")

# -----------------------------------------------------------------------------
# 4. Video Upload & File Validation
# -----------------------------------------------------------------------------
st.write("### 📹 Step 1: Upload a Sample Video")
uploaded_file = st.file_uploader(
    "Choose a sample test video clip (e.g., CCTV or public test footage):",
    type=["mp4", "avi", "mov", "mkv"],
    help="Upload pre-recorded video clips only. Webcams and private feeds are disabled by default for privacy.",
)

temp_video_path = sync_uploaded_video_session(st.session_state, uploaded_file)

if uploaded_file is None:
    st.info(
        "💡 **Getting Started:** Upload any sample video (`.mp4`, `.avi`, or `.mov`) to begin testing object detection. "
        "You can also use sample clips stored in `data/sample_videos/`."
    )
else:
    if temp_video_path is None:
        st.error(
            "❌ Failed to process uploaded video. Please check file permissions and try again."
        )
    else:
        # Validate video integrity
        is_valid, props, error_msg = get_video_properties(temp_video_path)

        if not is_valid:
            st.error(f"❌ Video Validation Error: {error_msg}")
        else:
            width = props["width"]
            height = props["height"]

            # Compute restricted area polygon based on preset or custom coords
            if zone_preset_name == "custom":
                try:
                    norm_pts = json.loads(custom_polygon_str)
                    polygon = np.array(
                        [
                            [int(pt[0] * width), int(pt[1] * height)]
                            for pt in norm_pts
                        ],
                        dtype=np.int32,
                    )
                except Exception:
                    st.warning(
                        "⚠️ Invalid custom polygon format. Falling back to Center preset."
                    )
                    polygon = get_default_polygon_preset(
                        "center", width, height
                    )
            else:
                polygon = get_default_polygon_preset(
                    zone_preset_name, width, height
                )

            # Display Video Properties
            st.write("### 📊 Step 2: Video Properties & Monitored Zone")
            col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
            col_m1.metric("Resolution", f"{width} x {height} px")
            col_m2.metric("Frame Rate", f"{props['fps']} FPS")
            col_m3.metric("Total Frames", f"{props['total_frames']}")
            col_m4.metric("Duration", f"{props['duration_sec']} sec")
            col_m5.metric(
                "Sample Brightness",
                f"{props['sample_brightness']} / 255",
                help="Average pixel intensity. Values near 0 indicate black/dark frames.",
            )

            # Preview polygon on initial frame
            if enable_tracking:
                with st.expander(
                    "🗺️ Preview Monitored Restricted Area on First Frame",
                    expanded=False,
                ):
                    cap_preview = cv2.VideoCapture(temp_video_path)
                    ret_prev, frame_prev = cap_preview.read()
                    cap_preview.release()
                    if ret_prev and frame_prev is not None:
                        preview_vis = draw_restricted_polygon(
                            frame_prev.copy(), polygon, is_alert=False
                        )
                        preview_rgb = cv2.cvtColor(
                            preview_vis, cv2.COLOR_BGR2RGB
                        )
                        st.image(
                            preview_rgb,
                            caption=f"Restricted Area Zone [{zone_preset_name.capitalize()} Preset]",
                            use_container_width=True,
                        )

            st.write("### 🎬 Step 3: Run Video Tracking & Detection")

            start_col, stop_col = st.columns([1, 5])
            start_btn = start_col.button(
                "▶️ Start Detection", type="primary", use_container_width=True
            )
            stop_btn = stop_col.button(
                "⏹️ Stop", type="secondary", use_container_width=False
            )

            # Processing UI containers
            col_video, col_stats = st.columns([3, 2])
            video_placeholder = col_video.empty()
            progress_bar = st.progress(0.0)
            status_text = st.empty()

            with col_stats:
                st.markdown("#### Real-Time Tracking & Alert Feed")
                zone_status_placeholder = st.empty()
                current_frame_placeholder = st.empty()
                cumulative_placeholder = st.empty()
                alert_banner_placeholder = st.empty()
                fps_placeholder = st.empty()

            # If previous results exist and user hasn't pressed start, display keyframe
            if (
                not start_btn
                and st.session_state.get("best_frame") is not None
            ):
                video_placeholder.image(
                    st.session_state["best_frame"],
                    caption="📸 Keyframe with Detections & Monitored Area (Saved for review)",
                    channels="RGB",
                    use_container_width=True,
                )

            if start_btn:
                # Reset tracker so IDs start fresh from 1
                detector.reset_tracker()
                zone_tracker = (
                    RestrictedAreaTracker(
                        polygon,
                        lost_frame_grace_period=grace_period,
                        entry_cooldown_seconds=cooldown_sec,
                        hysteresis_margin_px=hysteresis_px,
                        loitering_time_seconds=loitering_sec,
                    )
                    if enable_tracking
                    else None
                )

                cap = cv2.VideoCapture(temp_video_path)
                total_frames = props["total_frames"]
                frame_count = 0
                processed_count = 0
                frames_with_detections = 0
                black_frames_count = 0
                max_confidence_observed = 0.0
                cumulative_counts: Dict[str, int] = {}
                seen_person_ids: set = set()
                best_annotated_frame = None
                best_keyframe_snapshot = None
                last_processed_snapshot = None
                max_detections_in_frame = 0
                recent_alerts: List[str] = []
                last_ui_update = 0.0
                last_zone_state = None

                start_time = time.time()
                status_text.info(
                    "🔄 Processing video frames with tracking engine..."
                )

                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break

                    frame_count += 1

                    # Frame skip for smoother CPU playback
                    if frame_count % frame_skip != 0:
                        continue

                    processed_count += 1

                    # Check for black frames only on frames that are actually processed
                    if frame.max() == 0:
                        black_frames_count += 1

                    # Resize oversized frames while preserving aspect ratio (config.yaml)
                    infer_frame, _, _ = resize_frame_aspect(
                        frame,
                        target_width=cfg_target_width,
                        target_height=cfg_target_height,
                    )

                    now = time.time()
                    should_render_ui = should_render_ui_frame(
                        processed_count, now, last_ui_update, cfg_ui_refresh_sec
                    )

                    # Run YOLOv8 detection or ByteTrack tracking (skipping plot() when UI render is throttled)
                    annotated_bgr, detections, class_counts = (
                        detector.detect_frame(
                            infer_frame,
                            enable_tracking=enable_tracking,
                            render=should_render_ui,
                        )
                    )

                    # Ensure bounding boxes, polygon, and hysteresis margin share
                    # the exact same (width x height) coordinate scale
                    frame_h, frame_w = infer_frame.shape[:2]
                    if frame_w > 0 and frame_h > 0 and (frame_w != width or frame_h != height):
                        detections = scale_detections(
                            detections, width / float(frame_w), height / float(frame_h)
                        )
                        draw_poly = scale_polygon(
                            polygon, frame_w / float(width), frame_h / float(height)
                        )
                    else:
                        draw_poly = polygon

                    is_zone_alert = False
                    inside_ids: List[int] = []
                    new_alerts: List[Dict] = []
                    new_loitering: List[Dict] = []
                    active_loitering_ids: List[int] = []

                    # Process restricted area entry & loitering events on every processed frame
                    if enable_tracking and zone_tracker is not None:
                        new_alerts, is_zone_alert, inside_ids = (
                            zone_tracker.update(
                                detections,
                                frame_idx=frame_count,
                                fps=props["fps"],
                            )
                        )
                        new_loitering = list(zone_tracker.new_loitering_alerts)
                        active_loitering_ids = sorted(zone_tracker.active_loitering_ids)

                        # Record new entry and loitering alert messages
                        for a in new_alerts:
                            recent_alerts.append(a["message"])
                        for la in new_loitering:
                            recent_alerts.append(la["message"])

                    # Render overlay & video preview only when UI refresh interval is met
                    if should_render_ui:
                        if enable_tracking and zone_tracker is not None:
                            annotated_bgr = draw_restricted_polygon(
                                annotated_bgr, draw_poly, is_alert=is_zone_alert
                            )

                            bc_scale_x = frame_w / float(width) if width > 0 else 1.0
                            bc_scale_y = frame_h / float(height) if height > 0 else 1.0
                            for d in detections:
                                if (
                                    d.get("label") == "person"
                                    and "bottom_center" in d
                                ):
                                    bc = d["bottom_center"]
                                    pt_x = int(round(bc[0] * bc_scale_x))
                                    pt_y = int(round(bc[1] * bc_scale_y))
                                    pt_color = (
                                        (0, 0, 255)
                                        if d.get("is_inside_restricted")
                                        else (0, 255, 0)
                                    )
                                    cv2.circle(
                                        annotated_bgr,
                                        (pt_x, pt_y),
                                        5,
                                        pt_color,
                                        -1,
                                    )

                        annotated_rgb = cv2.cvtColor(
                            annotated_bgr, cv2.COLOR_BGR2RGB
                        )
                        video_placeholder.image(
                            annotated_rgb,
                            channels="RGB",
                            use_container_width=True,
                        )

                    # Update cumulative tracking on every processed frame
                    if detections:
                        frames_with_detections += 1
                        for d in detections:
                            label = d["label"]
                            cumulative_counts[label] = (
                                cumulative_counts.get(label, 0) + 1
                            )
                            if label == "person" and d.get("track_id") is not None:
                                seen_person_ids.add(d["track_id"])
                            if d["confidence"] > max_confidence_observed:
                                max_confidence_observed = d["confidence"]

                        if len(detections) > max_detections_in_frame:
                            max_detections_in_frame = len(detections)
                            best_keyframe_snapshot = {
                                "frame_bgr": infer_frame.copy(),
                                "detections": [dict(d) for d in detections],
                                "is_zone_alert": is_zone_alert,
                                "yolo_result": detector.last_filtered_result,
                            }

                    last_processed_snapshot = {
                        "frame_bgr": infer_frame,
                        "detections": detections,
                        "is_zone_alert": is_zone_alert,
                        "inside_ids": inside_ids,
                        "yolo_result": detector.last_filtered_result,
                        "was_rendered": should_render_ui,
                    }

                    # Throttled periodic progress, FPS, and text summaries
                    if should_render_ui:
                        last_ui_update = now
                        current_progress = (
                            min(frame_count / total_frames, 1.0)
                            if total_frames > 0
                            else 0.0
                        )
                        progress_bar.progress(current_progress)

                        elapsed = now - start_time
                        current_fps = (
                            round(processed_count / elapsed, 1)
                            if elapsed > 0
                            else 0.0
                        )
                        fps_placeholder.metric(
                            "Inference Speed", f"{current_fps} FPS"
                        )

                        if detections:
                            current_text = "**Current Frame Detections:**\n"
                            for d in detections:
                                tid_str = (
                                    f" [ID #{d['track_id']}]"
                                    if d.get("track_id") is not None
                                    else ""
                                )
                                current_text += f"- {d['label'].capitalize()}{tid_str} ({d['confidence']:.2f})\n"
                            current_frame_placeholder.markdown(current_text)
                        else:
                            current_frame_placeholder.markdown(
                                "_Current frame: No objects above threshold._"
                            )

                        if cumulative_counts:
                            cum_text = "**Cumulative Detections Across Video:**\n"
                            for cls_name, total in cumulative_counts.items():
                                cum_text += (
                                    f"- **{cls_name.capitalize()}**: {total} total\n"
                                )
                            cumulative_placeholder.markdown(cum_text)
                        else:
                            cumulative_placeholder.markdown(
                                f"_Searching for objects (conf ≥ {conf_threshold:.2f})..._"
                            )

                    # Event-driven Zone status pill (only update when state changes)
                    if enable_tracking:
                        zone_state = (
                            is_zone_alert,
                            tuple(inside_ids),
                            tuple(active_loitering_ids),
                        )
                        if zone_state != last_zone_state:
                            last_zone_state = zone_state
                            if is_zone_alert:
                                ids_str = ", ".join(f"#{i}" for i in inside_ids)
                                loiter_suffix = (
                                    f" | Loitering: {', '.join(f'#{i}' for i in active_loitering_ids)}"
                                    if active_loitering_ids
                                    else ""
                                )
                                zone_status_placeholder.error(
                                    f"🚨 **Restricted Zone: ACTIVE ALERT** (Person {ids_str} inside{loiter_suffix})"
                                )
                            else:
                                zone_status_placeholder.success(
                                    "🟢 **Restricted Zone: CLEAR**"
                                )

                    # Event-driven Live Alert Feed (only update when new alerts arrive)
                    if (new_alerts or new_loitering) and recent_alerts:
                        alert_banner_placeholder.warning(
                            "**Latest Security Alerts:**\n"
                            + "\n".join(
                                f"- {msg}" for msg in recent_alerts[-3:]
                            )
                        )

                cap.release()

                # Final UI flush after video processing completes
                progress_bar.progress(1.0)
                final_elapsed = time.time() - start_time
                final_fps = (
                    round(processed_count / final_elapsed, 1)
                    if final_elapsed > 0
                    else 0.0
                )
                fps_placeholder.metric("Inference Speed", f"{final_fps} FPS")

                if enable_tracking and last_processed_snapshot is not None:
                    if last_processed_snapshot["is_zone_alert"]:
                        ids_str = ", ".join(
                            f"#{i}" for i in last_processed_snapshot["inside_ids"]
                        )
                        zone_status_placeholder.error(
                            f"🚨 **Restricted Zone: ACTIVE ALERT** (Person {ids_str} inside)"
                        )
                    else:
                        zone_status_placeholder.success(
                            "🟢 **Restricted Zone: CLEAR**"
                        )

                final_dets = (
                    last_processed_snapshot["detections"]
                    if last_processed_snapshot is not None
                    else []
                )
                if final_dets:
                    current_text = "**Current Frame Detections:**\n"
                    for d in final_dets:
                        tid_str = (
                            f" [ID #{d['track_id']}]"
                            if d.get("track_id") is not None
                            else ""
                        )
                        current_text += f"- {d['label'].capitalize()}{tid_str} ({d['confidence']:.2f})\n"
                    current_frame_placeholder.markdown(current_text)
                else:
                    current_frame_placeholder.markdown(
                        "_Current frame: No objects above threshold._"
                    )

                if cumulative_counts:
                    cum_text = "**Cumulative Detections Across Video:**\n"
                    for cls_name, total in cumulative_counts.items():
                        cum_text += (
                            f"- **{cls_name.capitalize()}**: {total} total\n"
                        )
                    cumulative_placeholder.markdown(cum_text)
                else:
                    cumulative_placeholder.markdown(
                        f"_No objects detected above threshold (conf ≥ {conf_threshold:.2f})._"
                    )

                if recent_alerts:
                    alert_banner_placeholder.warning(
                        "**Latest Security Alerts:**\n"
                        + "\n".join(f"- {msg}" for msg in recent_alerts[-3:])
                    )

                # Render final video frame if it was skipped by UI throttling
                if (
                    last_processed_snapshot is not None
                    and not last_processed_snapshot["was_rendered"]
                ):
                    final_rgb = render_keyframe_preview(
                        frame_bgr=last_processed_snapshot["frame_bgr"],
                        detections=last_processed_snapshot["detections"],
                        polygon=polygon,
                        is_zone_alert=last_processed_snapshot["is_zone_alert"],
                        enable_tracking=enable_tracking,
                        yolo_result=last_processed_snapshot["yolo_result"],
                        coord_width=width,
                        coord_height=height,
                    )
                    if final_rgb is not None:
                        video_placeholder.image(
                            final_rgb,
                            channels="RGB",
                            use_container_width=True,
                        )

                # Render peak-detection keyframe once on demand so we preserve all
                # object labels, tracking IDs, and restricted-area annotations without
                # needing per-frame rendering/copying just to capture the best frame.
                if best_keyframe_snapshot is not None:
                    best_annotated_frame = render_keyframe_preview(
                        frame_bgr=best_keyframe_snapshot["frame_bgr"],
                        detections=best_keyframe_snapshot["detections"],
                        polygon=polygon,
                        is_zone_alert=best_keyframe_snapshot["is_zone_alert"],
                        enable_tracking=enable_tracking,
                        yolo_result=best_keyframe_snapshot["yolo_result"],
                        coord_width=width,
                        coord_height=height,
                    )

                # Save best frame and stats to session state so they persist
                if best_annotated_frame is not None:
                    st.session_state["best_frame"] = best_annotated_frame
                    video_placeholder.image(
                        best_annotated_frame,
                        caption="📸 Keyframe with Detections & Monitored Area (Saved for review)",
                        channels="RGB",
                        use_container_width=True,
                    )

                event_log_data = (
                    zone_tracker.event_log
                    if (enable_tracking and zone_tracker is not None)
                    else []
                )
                loitering_log_data = (
                    zone_tracker.loitering_log
                    if (enable_tracking and zone_tracker is not None)
                    else []
                )
                combined_log_data = (
                    zone_tracker.get_combined_event_log()
                    if (enable_tracking and zone_tracker is not None)
                    else []
                )
                st.session_state["event_log"] = event_log_data
                st.session_state["loitering_log"] = loitering_log_data
                st.session_state["combined_event_log"] = combined_log_data

                unique_entrants_val = (
                    zone_tracker.unique_entrants_count
                    if (enable_tracking and zone_tracker is not None)
                    else 0
                )
                unique_loitering_val = (
                    zone_tracker.unique_loitering_count
                    if (enable_tracking and zone_tracker is not None)
                    else 0
                )
                unique_people_val = len(seen_person_ids)

                st.session_state["summary_stats"] = {
                    "processed_count": processed_count,
                    "frames_with_detections": frames_with_detections,
                    "cumulative_counts": cumulative_counts,
                    "max_confidence": max_confidence_observed,
                    "black_frames_count": black_frames_count,
                    "total_entries": len(event_log_data),
                    "total_loitering_alerts": len(loitering_log_data),
                    "unique_entrants": unique_entrants_val,
                    "unique_loitering_count": unique_loitering_val,
                    "unique_people_count": unique_people_val,
                    "tracking_enabled": enable_tracking,
                }

                status_text.success(
                    f"✅ Video processing complete! Analyzed {processed_count} frames."
                )

            # Display final summary cards & Event Log if processing has completed
            summary = st.session_state.get("summary_stats")
            if summary is not None:
                st.write("---")
                st.write("### 📋 Detection & Monitoring Summary")

                total_detected = sum(summary["cumulative_counts"].values())

                if summary.get("tracking_enabled"):
                    sc1, sc2, sc3, sc4, sc5, sc6 = st.columns(6)
                    sc1.metric(
                        "Frames Analyzed", f"{summary['processed_count']} frames"
                    )
                    sc2.metric(
                        "Total Sightings",
                        f"{total_detected}",
                        help="Cumulative bounding-box sightings across all processed frames.",
                    )
                    sc3.metric(
                        "Unique People Tracked",
                        f"{summary.get('unique_people_count', 0)}",
                        help="Count of distinct persistent person tracking IDs observed across video.",
                    )
                    sc4.metric(
                        "Unique Zone Entrants",
                        f"{summary.get('unique_entrants', 0)}",
                        help="Unique individuals confirmed entering the restricted zone.",
                    )
                    sc5.metric(
                        "Total Entry Alerts",
                        f"{summary.get('total_entries', 0)}",
                        help="Total outside-to-inside boundary crossing events logged.",
                    )
                    sc6.metric(
                        "Loitering Alerts",
                        f"{summary.get('total_loitering_alerts', 0)}",
                        help="Count of continuous loitering stays exceeding the configured threshold.",
                    )
                else:
                    sc1, sc2, sc3, sc4 = st.columns(4)
                    sc1.metric(
                        "Frames Analyzed", f"{summary['processed_count']} frames"
                    )
                    sc2.metric(
                        "Frames with Detections",
                        f"{summary['frames_with_detections']}",
                    )
                    sc3.metric("Total Objects Detected", f"{total_detected}")
                    sc4.metric(
                        "Peak Confidence", f"{summary['max_confidence']:.2f}"
                    )

                if total_detected > 0:
                    st.success(
                        f"🎯 **Detected Object Breakdown:** "
                        + ", ".join(
                            f"{k.capitalize()}: {v}"
                            for k, v in summary["cumulative_counts"].items()
                        )
                    )

                # Milestone 2 & 3: Restricted Area & Loitering Event Log Table + Export
                event_log = st.session_state.get("event_log", [])
                combined_events = (
                    st.session_state.get("combined_event_log")
                    if st.session_state.get("combined_event_log") is not None
                    else event_log
                )
                if summary.get("tracking_enabled"):
                    st.write("### 🚨 Restricted-Area & Loitering Event Log")
                    if combined_events:
                        st.info(
                            f"The log below records restricted-area entry and loitering events. "
                            f"**{summary.get('unique_entrants', 0)} unique person(s)** triggered "
                            f"**{summary.get('total_entries', len(event_log))} entry event(s)** and "
                            f"**{summary.get('total_loitering_alerts', 0)} loitering alert(s)**."
                        )
                        df_events = pd.DataFrame(combined_events)
                        dwell_col = [
                            f"{d:.1f}s" if pd.notna(d) and d != "" else "-"
                            for d in df_events.get("dwell_sec", [""] * len(df_events))
                        ]
                        display_df = pd.DataFrame(
                            {
                                "Timestamp": df_events["timestamp"],
                                "Video Frame": df_events["frame"],
                                "Person Track ID": [
                                    f"Person #{tid}"
                                    for tid in df_events["track_id"]
                                ],
                                "Detection Confidence": [
                                    f"{c:.2f}" for c in df_events["confidence"]
                                ],
                                "Event Type": df_events["event_type"],
                                "Dwell Duration": dwell_col,
                                "Event Details": df_events["message"],
                            }
                        )
                        st.dataframe(display_df, use_container_width=True)

                        # Event Export (CSV & JSON)
                        video_stem = Path(
                            st.session_state.get("current_video_name") or "event_log"
                        ).stem
                        export_metadata = {
                            "video_name": st.session_state.get("current_video_name"),
                            "zone_preset": zone_preset_name,
                            "processed_frames": summary["processed_count"],
                            "unique_people_tracked": summary.get("unique_people_count", 0),
                            "unique_zone_entrants": summary.get("unique_entrants", 0),
                            "total_entry_alerts": summary.get("total_entries", 0),
                            "total_loitering_alerts": summary.get("total_loitering_alerts", 0),
                            "loitering_time_seconds": loitering_sec,
                        }
                        csv_payload = export_event_log_csv(combined_events)
                        json_payload = export_event_log_json(
                            combined_events, metadata=export_metadata
                        )

                        dl_col1, dl_col2, _ = st.columns([1, 1, 3])
                        dl_col1.download_button(
                            label="⬇️ Export CSV",
                            data=csv_payload,
                            file_name=f"{video_stem}_events.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )
                        dl_col2.download_button(
                            label="⬇️ Export JSON",
                            data=json_payload,
                            file_name=f"{video_stem}_events.json",
                            mime="application/json",
                            use_container_width=True,
                        )
                    else:
                        st.success(
                            "✅ **No restricted-area or loitering events detected.** No tracked person crossed the monitored polygon boundary."
                        )

                with st.expander("🔍 Detailed Stream Diagnostics", expanded=False):
                    st.json(
                        {
                            "total_frames_in_file": props["total_frames"],
                            "processed_frames": summary["processed_count"],
                            "black_frames_count": summary["black_frames_count"],
                            "sample_brightness": props["sample_brightness"],
                            "configured_confidence_threshold": conf_threshold,
                            "configured_iou_threshold": cfg_iou_thresh,
                            "target_width": cfg_target_width,
                            "target_height": cfg_target_height,
                            "loitering_time_seconds": loitering_sec,
                            "frame_skip": frame_skip,
                            "tracking_enabled": enable_tracking,
                            "zone_preset": zone_preset_name,
                            "device": detector.device,
                            "model": model_path,
                        }
                    )
