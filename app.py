"""
app.py - Streamlit Dashboard for the AI-Driven Crime & Suspicious Activity Detection System

Capabilities:
- Video Ingestion & Real-Time Object Detection using YOLOv8.
- Multi-Object Person Tracking using ByteTrack.
- Restricted-Area Boundary Monitoring & Loitering Detection.
- Event Log Filtering and RFC-4180 CSV / Strict JSON Export.

Ethical & Technical Disclaimer:
- Pre-trained YOLOv8 identifies standard objects (people, bags, vehicles, items).
- Person tracking assigns persistent IDs across frames using ByteTrack.
- Restricted-area and loitering monitoring are automated spatial/temporal heuristics.
  Entering or lingering in a monitored zone is NOT evidence or proof of criminal intent or guilt.
"""

from pathlib import Path
import time
from typing import Dict, List, Optional
import cv2
import pandas as pd
import streamlit as st

from src.detector import ActivityDetector
from src.utils import (
    MAX_ALERT_SNAPSHOTS,
    RestrictedAreaTracker,
    append_alert_snapshot,
    build_snapshots_zip,
    can_store_alert_snapshot,
    compute_keyframe_priority,
    draw_person_tracking_overlays,
    draw_restricted_polygon,
    export_event_log_csv,
    export_event_log_json,
    filter_event_records,
    get_default_polygon_preset,
    get_video_properties,
    jpeg_bytes_to_png_bytes,
    load_config,
    parse_custom_polygon,
    render_keyframe_preview,
    resize_frame_aspect,
    resolve_device,
    resolve_tracker_config,
    sanitize_download_stem,
    scale_detections,
    scale_polygon,
    select_eligible_alert_snapshots,
    should_render_ui_frame,
    sync_uploaded_video_session,
    validate_model_path,
)


def _format_current_detections_md(detections: List[Dict]) -> str:
    if not detections:
        return "_Current frame: No objects above threshold._"
    lines = ["**Current Frame Detections:**"]
    for d in detections:
        tid_str = f" [ID #{d['track_id']}]" if d.get("track_id") is not None else ""
        dwell_str = (
            f" · {d['dwell_sec']:.1f}s"
            if d.get("is_inside_restricted") and d.get("dwell_sec") is not None
            else ""
        )
        loiter_tag = " [LOITERING]" if d.get("is_loitering") else ""
        lines.append(
            f"- {d['label'].capitalize()}{tid_str} ({d['confidence']:.2f}){dwell_str}{loiter_tag}"
        )
    return "\n".join(lines)


def _format_cumulative_counts_md(
    cumulative_counts: Dict[str, int], conf_threshold: float, is_final: bool = False
) -> str:
    if cumulative_counts:
        lines = ["**Cumulative Detections Across Video:**"]
        for cls_name, total in cumulative_counts.items():
            lines.append(f"- **{cls_name.capitalize()}**: {total} total")
        return "\n".join(lines)
    if is_final:
        return f"_No objects detected above threshold (conf ≥ {conf_threshold:.2f})._"
    return f"_Searching for objects (conf ≥ {conf_threshold:.2f})..._"


def _render_zone_status(
    placeholder,
    is_zone_alert: bool,
    inside_ids: List[int],
    active_loitering_ids: Optional[List[int]] = None,
) -> None:
    if is_zone_alert:
        ids_str = ", ".join(f"#{i}" for i in inside_ids)
        loiter_ids = sorted(active_loitering_ids or [])
        loiter_suffix = (
            f" | Loitering: {', '.join(f'#{i}' for i in loiter_ids)}"
            if loiter_ids
            else ""
        )
        placeholder.error(
            f"🚨 **Restricted Zone: ACTIVE ALERT** (Person {ids_str} inside{loiter_suffix})"
        )
    else:
        placeholder.success("🟢 **Restricted Zone: CLEAR**")


def _render_alert_banner(placeholder, recent_alerts: List[str]) -> None:
    if recent_alerts:
        placeholder.warning(
            "**Latest Security Alerts:**\n"
            + "\n".join(f"- {msg}" for msg in recent_alerts[-3:])
        )


def _keyframe_caption(reason: str) -> str:
    return f"📸 Keyframe ({reason}) — Saved for review"

# -----------------------------------------------------------------------------
# 1. Page Configuration & Layout
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Crime & Suspicious Activity Detection System",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ AI-Based Crime & Suspicious Activity Detection System")
st.subheader("Real-Time Object Detection, Person Tracking, Restricted-Area & Loitering Monitoring")

# Ethical & Project Status Banner
st.warning(
    "⚠️ **Important Note:** This dashboard combines **YOLOv8 Object Detection**, "
    "**ByteTrack Person Tracking**, **Restricted-Area Boundary Monitoring**, and "
    "**Loitering Detection**. "
    "**Entering or lingering in a monitored zone is a spatial/temporal security event and does not prove criminal intent or guilt.**"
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
cfg_monitored_classes = list(suspicious_cfg.get("monitored_classes") or [])
cfg_filter_monitored = bool(suspicious_cfg.get("filter_to_monitored_classes", False))

tracking_cfg = config_data.get("tracking", {})
cfg_tracker_config = resolve_tracker_config(
    tracking_cfg.get("tracker_type", "configs/bytetrack.yaml")
)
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
st.sidebar.header("🎯 Tracking, Zone & Loitering")

# Toggle for tracking and restricted-area features
enable_tracking = st.sidebar.checkbox(
    "Enable Person Tracking & Restricted Area",
    value=True,
    help="Assigns persistent IDs to people via ByteTrack and monitors polygon boundary entries.",
)

zone_preset_name = "center"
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
            help=(
                "Raw video frames to preserve inside status during brief occlusions "
                "(e.g. 20 frames ≈ 0.8s at 25 FPS). Automatically spans at least one "
                "frame_skip interval."
            ),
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
# 3. Model Initialization (Cached Read-Only Base + Isolated Per-Session Clone)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading YOLOv8 Model Weights...")
def get_cached_detector(
    weights_path: str, device: str = "cpu", tracker_conf: float = 0.10
) -> ActivityDetector:
    """Loads and caches the read-only base YOLOv8 detector by resource settings only."""
    detector = ActivityDetector(
        model_path=weights_path,
        device=device,
        tracker_conf_thresh=tracker_conf,
    )
    detector.load_model()
    return detector


is_model_valid, validated_model_path, model_validation_error = validate_model_path(
    model_path, allowed_dir=default_model_dir
)
if not is_model_valid or validated_model_path is None:
    st.error(f"❌ Invalid model path: {model_validation_error}")
    st.stop()

base_detector = get_cached_detector(
    str(validated_model_path), cfg_device, cfg_tracker_conf
)

if base_detector.model is None:
    detail = f" ({base_detector.load_error})" if base_detector.load_error else ""
    st.error(
        f"❌ YOLOv8 model could not be loaded{detail}. Please ensure `models/yolov8n.pt` exists."
    )
    st.stop()

session_detector_key = (str(validated_model_path), cfg_device, float(cfg_tracker_conf))
if (
    st.session_state.get("session_detector") is None
    or st.session_state.get("session_detector_key") != session_detector_key
):
    st.session_state["session_detector"] = base_detector.clone_for_session()
    st.session_state["session_detector_key"] = session_detector_key

detector = st.session_state["session_detector"]
detector.conf_thresh = conf_threshold
detector.iou_thresh = cfg_iou_thresh
detector.tracker_conf_thresh = cfg_tracker_conf
detector.tracker_config = cfg_tracker_config
detector.monitored_classes = (
    [str(c).strip().lower() for c in cfg_monitored_classes if str(c).strip()]
    if cfg_monitored_classes
    else None
)
detector.filter_to_monitored_classes = cfg_filter_monitored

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
                poly_ok, parsed_poly, poly_err = parse_custom_polygon(
                    custom_polygon_str, width, height
                )
                if poly_ok and parsed_poly is not None:
                    polygon = parsed_poly
                else:
                    st.warning(
                        f"⚠️ Invalid custom polygon ({poly_err}). Falling back to Center preset."
                    )
                    zone_preset_name = "center"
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

            # Preview polygon on cached initial frame (decoded once per uploaded video)
            if enable_tracking:
                with st.expander(
                    "🗺️ Preview Monitored Restricted Area on First Frame",
                    expanded=False,
                ):
                    current_sig = st.session_state.get("current_video_sig")
                    if (
                        st.session_state.get("preview_first_frame") is None
                        or st.session_state.get("preview_video_sig") != current_sig
                    ):
                        cap_preview = cv2.VideoCapture(temp_video_path)
                        ret_prev, frame_prev = False, None
                        if cap_preview.isOpened():
                            try:
                                ret_prev, frame_prev = cap_preview.read()
                            finally:
                                cap_preview.release()
                        else:
                            cap_preview.release()
                        st.session_state["preview_first_frame"] = (
                            frame_prev if (ret_prev and frame_prev is not None) else None
                        )
                        st.session_state["preview_video_sig"] = current_sig

                    cached_first_frame = st.session_state.get("preview_first_frame")
                    if cached_first_frame is not None:
                        preview_vis = draw_restricted_polygon(
                            cached_first_frame, polygon, is_alert=False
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

            def _on_start_click() -> None:
                st.session_state["is_processing"] = True
                st.session_state["stop_requested"] = False
                st.session_state["processing_status"] = None

            def _on_stop_click() -> None:
                st.session_state["stop_requested"] = True
                st.session_state["is_processing"] = False
                st.session_state["processing_status"] = "stopped"

            start_col, stop_col = st.columns([1, 5])
            start_btn = start_col.button(
                "▶️ Start Detection",
                type="primary",
                use_container_width=True,
                on_click=_on_start_click,
            )
            stop_btn = stop_col.button(
                "⏹️ Stop",
                type="secondary",
                use_container_width=False,
                on_click=_on_stop_click,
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

            run_processing = bool(
                st.session_state.get("is_processing", False)
                and not st.session_state.get("stop_requested", False)
            )

            if st.session_state.get("processing_status") == "stopped":
                status_text.warning(
                    "⏹️ Video processing stopped by user. Partial results collected before stopping are shown below."
                )

            # If previous results exist and user hasn't started a new run, display keyframe
            if (
                not run_processing
                and st.session_state.get("best_frame") is not None
            ):
                video_placeholder.image(
                    st.session_state["best_frame"],
                    caption=st.session_state.get(
                        "best_frame_caption",
                        "📸 Keyframe with Detections & Monitored Area (Saved for review)",
                    ),
                    channels="RGB",
                    use_container_width=True,
                )

            if run_processing:
                # Reset tracker so IDs start fresh from 1
                detector.reset_tracker()
                zone_tracker = (
                    RestrictedAreaTracker(
                        polygon,
                        lost_frame_grace_period=grace_period,
                        entry_cooldown_seconds=cooldown_sec,
                        hysteresis_margin_px=hysteresis_px,
                        loitering_time_seconds=loitering_sec,
                        frame_skip=frame_skip,
                    )
                    if enable_tracking
                    else None
                )

                # Snapshot actual run configuration so summary, exports, and diagnostics
                # always reflect the parameters used for this run even if sliders change later.
                run_config = {
                    "model": validated_model_path.name,
                    "device": detector.device,
                    "confidence_threshold": conf_threshold,
                    "iou_threshold": cfg_iou_thresh,
                    "tracker_config": cfg_tracker_config,
                    "tracker_conf_thresh": cfg_tracker_conf,
                    "monitored_classes": list(cfg_monitored_classes),
                    "filter_to_monitored_classes": cfg_filter_monitored,
                    "target_width": cfg_target_width,
                    "target_height": cfg_target_height,
                    "frame_skip": frame_skip,
                    "tracking_enabled": enable_tracking,
                    "zone_preset": zone_preset_name,
                    "grace_period_frames": grace_period,
                    "entry_cooldown_seconds": cooldown_sec,
                    "hysteresis_margin_px": hysteresis_px,
                    "loitering_time_seconds": loitering_sec,
                    "video_name": st.session_state.get("current_video_name"),
                    "video_fps": props["fps"],
                    "video_resolution": f"{width}x{height}",
                    "total_frames_in_file": props["total_frames"],
                    "sample_brightness": props["sample_brightness"],
                }

                # Clear stale results before beginning a new run
                st.session_state["best_frame"] = None
                st.session_state["best_frame_caption"] = None
                st.session_state["alert_snapshots"] = []
                st.session_state["event_log"] = []
                st.session_state["loitering_log"] = []
                st.session_state["combined_event_log"] = []
                st.session_state["summary_stats"] = None

                cap = cv2.VideoCapture(temp_video_path)
                if not cap.isOpened():
                    cap.release()
                    st.session_state["is_processing"] = False
                    st.session_state["stop_requested"] = False
                    st.session_state["processing_status"] = "error"
                    status_text.error(
                        "❌ Unable to open video stream for processing. Please re-upload the video and try again."
                    )
                else:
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
                    best_keyframe_score = (-1, -1, -1, -1.0)
                    last_processed_snapshot = None
                    alert_snapshots: List[Dict] = []
                    recent_alerts: List[str] = []
                    last_ui_update = 0.0
                    last_zone_state = None
                    stopped_by_user = False

                    start_time = time.time()
                    status_text.info(
                        "🔄 Processing video frames with tracking engine..."
                    )

                    try:
                        while cap.isOpened():
                            if st.session_state.get("stop_requested", False):
                                stopped_by_user = True
                                break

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
                                frame_alert_events = list(new_alerts) + list(new_loitering)
                                for a in new_alerts:
                                    recent_alerts.append(a["message"])
                                for la in new_loitering:
                                    recent_alerts.append(la["message"])

                                # Capture JPEG-compressed snapshots for eligible alert events,
                                # simulating sequential capacity/eviction so higher-priority
                                # LOITERING events consume limited eviction slots cleanly.
                                eligible_snapshot_events = select_eligible_alert_snapshots(
                                    alert_snapshots,
                                    frame_alert_events,
                                    max_snapshots=MAX_ALERT_SNAPSHOTS,
                                    prioritize_loitering=True,
                                )
                                if eligible_snapshot_events:
                                    alert_rgb = render_keyframe_preview(
                                        frame_bgr=infer_frame,
                                        detections=detections,
                                        polygon=polygon,
                                        is_zone_alert=is_zone_alert,
                                        enable_tracking=True,
                                        yolo_result=detector.last_filtered_result,
                                        coord_width=width,
                                        coord_height=height,
                                    )
                                    if alert_rgb is not None:
                                        for ev in eligible_snapshot_events:
                                            if not can_store_alert_snapshot(
                                                alert_snapshots,
                                                ev,
                                                max_snapshots=MAX_ALERT_SNAPSHOTS,
                                                prioritize_loitering=True,
                                            ):
                                                continue
                                            append_alert_snapshot(
                                                alert_snapshots,
                                                ev,
                                                alert_rgb,
                                                max_snapshots=MAX_ALERT_SNAPSHOTS,
                                                prioritize_loitering=True,
                                            )

                            # Render overlay & video preview only when UI refresh interval is met
                            if should_render_ui:
                                if enable_tracking and zone_tracker is not None:
                                    annotated_bgr = draw_restricted_polygon(
                                        annotated_bgr, draw_poly, is_alert=is_zone_alert
                                    )

                                    bc_scale_x = frame_w / float(width) if width > 0 else 1.0
                                    bc_scale_y = frame_h / float(height) if height > 0 else 1.0
                                    draw_person_tracking_overlays(
                                        annotated_bgr,
                                        detections,
                                        scale_x=bc_scale_x,
                                        scale_y=bc_scale_y,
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

                                candidate_score = compute_keyframe_priority(
                                    detections,
                                    is_zone_alert=is_zone_alert,
                                    active_loitering_ids=active_loitering_ids,
                                )
                                if candidate_score > best_keyframe_score:
                                    best_keyframe_score = candidate_score
                                    if candidate_score[0] == 1:
                                        kf_reason = "Loitering Alert"
                                    elif candidate_score[1] == 1:
                                        kf_reason = "Restricted-Area Alert"
                                    else:
                                        kf_reason = "Peak Detections"
                                    best_keyframe_snapshot = {
                                        "frame_bgr": infer_frame.copy(),
                                        "detections": [dict(d) for d in detections],
                                        "is_zone_alert": is_zone_alert,
                                        "reason": kf_reason,
                                        "yolo_result": detector.last_filtered_result,
                                    }

                            last_processed_snapshot = {
                                "frame_bgr": infer_frame,
                                "detections": detections,
                                "is_zone_alert": is_zone_alert,
                                "inside_ids": inside_ids,
                                "active_loitering_ids": active_loitering_ids,
                                "yolo_result": detector.last_filtered_result,
                                "was_rendered": should_render_ui,
                            }

                            # Throttled periodic progress, FPS, partial state snapshot, and text summaries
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

                                current_frame_placeholder.markdown(
                                    _format_current_detections_md(detections)
                                )
                                cumulative_placeholder.markdown(
                                    _format_cumulative_counts_md(
                                        cumulative_counts, conf_threshold, is_final=False
                                    )
                                )

                                # Save partial results so clicking Stop mid-run preserves progress
                                partial_events = (
                                    list(zone_tracker.event_log)
                                    if (enable_tracking and zone_tracker is not None)
                                    else []
                                )
                                partial_loitering = (
                                    list(zone_tracker.loitering_log)
                                    if (enable_tracking and zone_tracker is not None)
                                    else []
                                )
                                partial_combined = (
                                    zone_tracker.get_combined_event_log()
                                    if (enable_tracking and zone_tracker is not None)
                                    else []
                                )
                                st.session_state["event_log"] = partial_events
                                st.session_state["loitering_log"] = partial_loitering
                                st.session_state["combined_event_log"] = partial_combined
                                st.session_state["alert_snapshots"] = list(alert_snapshots)
                                st.session_state["summary_stats"] = {
                                    "processed_count": processed_count,
                                    "frames_with_detections": frames_with_detections,
                                    "cumulative_counts": dict(cumulative_counts),
                                    "max_confidence": max_confidence_observed,
                                    "black_frames_count": black_frames_count,
                                    "total_entries": len(partial_events),
                                    "total_loitering_alerts": len(partial_loitering),
                                    "unique_entrants": (
                                        zone_tracker.unique_entrants_count
                                        if (enable_tracking and zone_tracker is not None)
                                        else 0
                                    ),
                                    "unique_loitering_count": (
                                        zone_tracker.unique_loitering_count
                                        if (enable_tracking and zone_tracker is not None)
                                        else 0
                                    ),
                                    "unique_people_count": len(seen_person_ids),
                                    "tracking_enabled": enable_tracking,
                                    "run_config": dict(run_config),
                                }
                                st.session_state["best_frame"] = annotated_rgb

                            # Event-driven Zone status pill (only update when state changes)
                            if enable_tracking:
                                zone_state = (
                                    is_zone_alert,
                                    tuple(inside_ids),
                                    tuple(active_loitering_ids),
                                )
                                if zone_state != last_zone_state:
                                    last_zone_state = zone_state
                                    _render_zone_status(
                                        zone_status_placeholder,
                                        is_zone_alert,
                                        inside_ids,
                                        active_loitering_ids,
                                    )

                            # Event-driven Live Alert Feed (only update when new alerts arrive)
                            if (new_alerts or new_loitering) and recent_alerts:
                                _render_alert_banner(
                                    alert_banner_placeholder, recent_alerts
                                )
                    finally:
                        cap.release()

                    # Final UI flush after video processing completes or stops
                    final_progress = (
                        min(frame_count / total_frames, 1.0)
                        if (stopped_by_user and total_frames > 0)
                        else 1.0
                    )
                    progress_bar.progress(final_progress)
                    final_elapsed = time.time() - start_time
                    final_fps = (
                        round(processed_count / final_elapsed, 1)
                        if final_elapsed > 0
                        else 0.0
                    )
                    fps_placeholder.metric("Inference Speed", f"{final_fps} FPS")

                    if enable_tracking and last_processed_snapshot is not None:
                        _render_zone_status(
                            zone_status_placeholder,
                            last_processed_snapshot["is_zone_alert"],
                            last_processed_snapshot["inside_ids"],
                            last_processed_snapshot.get("active_loitering_ids", []),
                        )

                    final_dets = (
                        last_processed_snapshot["detections"]
                        if last_processed_snapshot is not None
                        else []
                    )
                    current_frame_placeholder.markdown(
                        _format_current_detections_md(final_dets)
                    )
                    cumulative_placeholder.markdown(
                        _format_cumulative_counts_md(
                            cumulative_counts, conf_threshold, is_final=True
                        )
                    )
                    _render_alert_banner(alert_banner_placeholder, recent_alerts)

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
                        kf_caption = _keyframe_caption(
                            best_keyframe_snapshot.get("reason", "Peak Detections")
                        )
                        st.session_state["best_frame"] = best_annotated_frame
                        st.session_state["best_frame_caption"] = kf_caption
                        video_placeholder.image(
                            best_annotated_frame,
                            caption=kf_caption,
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
                    st.session_state["alert_snapshots"] = list(alert_snapshots)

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
                        "run_config": dict(run_config),
                    }

                    st.session_state["is_processing"] = False
                    st.session_state["stop_requested"] = False
                    if stopped_by_user:
                        st.session_state["processing_status"] = "stopped"
                        status_text.warning(
                            f"⏹️ Video processing stopped by user after {processed_count} frames."
                        )
                    else:
                        st.session_state["processing_status"] = "completed"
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

                # Restricted Area & Loitering Event Log Table + Filters + Export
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

                        # Interactive Event-Log Filters
                        available_types = sorted(
                            {str(ev.get("event_type", "")) for ev in combined_events if ev.get("event_type")}
                        )
                        available_tids = sorted(
                            {ev.get("track_id") for ev in combined_events if ev.get("track_id") is not None}
                        )
                        fc1, fc2, fc3 = st.columns([2, 2, 1.5])
                        selected_types = fc1.multiselect(
                            "Filter by Event Type",
                            options=available_types,
                            default=available_types,
                        )
                        selected_tids = fc2.multiselect(
                            "Filter by Person Track ID",
                            options=available_tids,
                            format_func=lambda tid: f"Person #{tid}",
                        )
                        min_event_conf = fc3.slider(
                            "Min Event Confidence",
                            min_value=0.0,
                            max_value=1.0,
                            value=0.0,
                            step=0.05,
                        )

                        filtered_events = filter_event_records(
                            combined_events,
                            event_types=selected_types,
                            track_ids=selected_tids if selected_tids else None,
                            min_confidence=min_event_conf,
                        )
                        st.caption(
                            f"Showing {len(filtered_events)} of {len(combined_events)} recorded event(s)."
                        )

                        if filtered_events:
                            df_events = pd.DataFrame(filtered_events)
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
                        else:
                            st.info("No events match the selected filters.")

                        # Event Export (CSV & JSON) using snapshotted run configuration
                        run_cfg = summary.get("run_config") or {}
                        video_stem = sanitize_download_stem(
                            run_cfg.get("video_name")
                            or st.session_state.get("current_video_name"),
                            default="event_log",
                        )
                        export_metadata = {
                            "video_name": run_cfg.get("video_name"),
                            "video_resolution": run_cfg.get("video_resolution"),
                            "video_fps": run_cfg.get("video_fps"),
                            "model": run_cfg.get("model"),
                            "device": run_cfg.get("device"),
                            "tracker_config": run_cfg.get("tracker_config"),
                            "confidence_threshold": run_cfg.get("confidence_threshold"),
                            "iou_threshold": run_cfg.get("iou_threshold"),
                            "frame_skip": run_cfg.get("frame_skip"),
                            "zone_preset": run_cfg.get("zone_preset", zone_preset_name),
                            "grace_period_frames": run_cfg.get("grace_period_frames"),
                            "entry_cooldown_seconds": run_cfg.get("entry_cooldown_seconds"),
                            "hysteresis_margin_px": run_cfg.get("hysteresis_margin_px"),
                            "monitored_classes": run_cfg.get("monitored_classes"),
                            "filter_to_monitored_classes": run_cfg.get("filter_to_monitored_classes"),
                            "processed_frames": summary["processed_count"],
                            "unique_people_tracked": summary.get("unique_people_count", 0),
                            "unique_zone_entrants": summary.get("unique_entrants", 0),
                            "total_entry_alerts": summary.get("total_entries", 0),
                            "total_loitering_alerts": summary.get("total_loitering_alerts", 0),
                            "loitering_time_seconds": run_cfg.get(
                                "loitering_time_seconds", loitering_sec
                            ),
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

                    # Alert Snapshot Downloads (individual PNG + combined ZIP)
                    stored_snapshots = st.session_state.get("alert_snapshots") or []
                    with st.expander(
                        f"📸 Alert Snapshots ({len(stored_snapshots)} / {MAX_ALERT_SNAPSHOTS})",
                        expanded=False,
                    ):
                        if stored_snapshots:
                            if len(stored_snapshots) >= MAX_ALERT_SNAPSHOTS:
                                st.caption(
                                    f"Snapshot storage cap reached ({MAX_ALERT_SNAPSHOTS} max to limit memory usage)."
                                )
                            zip_payload = build_snapshots_zip(stored_snapshots)
                            snap_stem = sanitize_download_stem(
                                (summary.get("run_config") or {}).get("video_name")
                                or st.session_state.get("current_video_name"),
                                default="alert_snapshots",
                            )
                            if zip_payload is not None:
                                st.download_button(
                                    label="⬇️ Download All Snapshots (ZIP)",
                                    data=zip_payload,
                                    file_name=f"{snap_stem}_alert_snapshots.zip",
                                    mime="application/zip",
                                    key="download_all_snapshots_zip",
                                )

                            snap_cols = st.columns(2)
                            for idx, snap in enumerate(stored_snapshots):
                                col = snap_cols[idx % 2]
                                with col:
                                    jpeg_bytes = snap.get("jpeg_bytes")
                                    tid_label = (
                                        f" | Person #{snap['track_id']}"
                                        if snap.get("track_id") is not None
                                        else ""
                                    )
                                    caption = (
                                        f"{snap.get('event_type', 'ALERT')} · "
                                        f"{snap.get('timestamp', '00:00')}{tid_label}"
                                    )
                                    if jpeg_bytes:
                                        st.image(
                                            jpeg_bytes,
                                            caption=caption,
                                            use_container_width=True,
                                        )
                                    png_bytes = jpeg_bytes_to_png_bytes(jpeg_bytes)
                                    if png_bytes is not None:
                                        st.download_button(
                                            label=f"⬇️ Download PNG ({snap.get('filename', f'snapshot_{idx + 1}.png')})",
                                            data=png_bytes,
                                            file_name=snap.get("filename", f"snapshot_{idx + 1}.png"),
                                            mime="image/png",
                                            key=f"download_snapshot_png_{idx}",
                                            use_container_width=True,
                                        )
                                    else:
                                        st.caption("⚠️ Snapshot image unavailable.")
                        else:
                            st.info("No alert snapshots were captured for this run.")

                with st.expander("🔍 Detailed Stream Diagnostics", expanded=False):
                    run_cfg = summary.get("run_config") or {}
                    st.json(
                        {
                            "total_frames_in_file": run_cfg.get(
                                "total_frames_in_file", props["total_frames"]
                            ),
                            "processed_frames": summary["processed_count"],
                            "black_frames_count": summary["black_frames_count"],
                            "sample_brightness": run_cfg.get(
                                "sample_brightness", props["sample_brightness"]
                            ),
                            "configured_confidence_threshold": run_cfg.get(
                                "confidence_threshold", conf_threshold
                            ),
                            "configured_iou_threshold": run_cfg.get(
                                "iou_threshold", cfg_iou_thresh
                            ),
                            "tracker_config": run_cfg.get(
                                "tracker_config", cfg_tracker_config
                            ),
                            "monitored_classes": run_cfg.get(
                                "monitored_classes", cfg_monitored_classes
                            ),
                            "filter_to_monitored_classes": run_cfg.get(
                                "filter_to_monitored_classes", cfg_filter_monitored
                            ),
                            "target_width": run_cfg.get("target_width", cfg_target_width),
                            "target_height": run_cfg.get(
                                "target_height", cfg_target_height
                            ),
                            "loitering_time_seconds": run_cfg.get(
                                "loitering_time_seconds", loitering_sec
                            ),
                            "grace_period_frames": run_cfg.get(
                                "grace_period_frames", grace_period
                            ),
                            "entry_cooldown_seconds": run_cfg.get(
                                "entry_cooldown_seconds", cooldown_sec
                            ),
                            "hysteresis_margin_px": run_cfg.get(
                                "hysteresis_margin_px", hysteresis_px
                            ),
                            "frame_skip": run_cfg.get("frame_skip", frame_skip),
                            "tracking_enabled": run_cfg.get(
                                "tracking_enabled", enable_tracking
                            ),
                            "zone_preset": run_cfg.get("zone_preset", zone_preset_name),
                            "device": run_cfg.get("device", detector.device),
                            "model": run_cfg.get("model", validated_model_path.name),
                        }
                    )
