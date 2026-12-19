"""
utils.py - Project Utilities & Helper Functions for Milestone 1 & 2

Contains helper routines for:
- YAML configuration loading
- Streamlit uploaded video storage and cleanup
- Video stream validation and brightness/black-frame diagnostics
- Bottom-center ground-contact point calculation for bounding boxes
- Point-in-polygon boundary testing using native OpenCV pointPolygonTest
- Semi-transparent restricted polygon overlay rendering
- RestrictedAreaTracker state machine for outside-to-inside entry transition
  detection and repeated-frame duplicate alert suppression
"""

import atexit
import csv
import io
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import zlib
import cv2
import numpy as np
import yaml

_TRACKED_TEMP_FILES: set = set()


def resolve_device(requested_device: str = "cpu") -> str:
    """
    Resolves computing device ('cpu' or 'cuda'), falling back safely to 'cpu'
    when CUDA acceleration is requested on a host without an available GPU.
    """
    req = str(requested_device or "cpu").strip().lower()
    if req == "cuda":
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"
    return req if req in {"cpu", "mps"} else "cpu"


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """
    Reads project settings from a YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary containing configuration parameters.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_uploaded_video(uploaded_file) -> Optional[str]:
    """
    Saves a Streamlit UploadedFile to a temporary file on disk so OpenCV can open it.

    Args:
        uploaded_file: Streamlit UploadedFile object.

    Returns:
        Absolute path to the temporary video file, or None if saving fails.
    """
    if uploaded_file is None:
        return None

    try:
        suffix = Path(uploaded_file.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(uploaded_file.getbuffer())
            _TRACKED_TEMP_FILES.add(temp_file.name)
            return temp_file.name
    except Exception as e:
        print(f"[ERROR] Failed to save uploaded video file: {e}")
        return None


def get_uploaded_file_signature(uploaded_file) -> Optional[Tuple[Any, ...]]:
    """
    Produces a unique signature for an uploaded file so two different uploads
    sharing the same filename are treated as distinct files.
    """
    if uploaded_file is None:
        return None

    name = getattr(uploaded_file, "name", None)
    file_id = getattr(uploaded_file, "file_id", None)
    size = getattr(uploaded_file, "size", None)
    if file_id is not None:
        return (file_id, name, size)

    try:
        buf = bytes(uploaded_file.getbuffer())
        return (None, name, len(buf), zlib.crc32(buf))
    except Exception:
        return (None, name, size)


def get_video_properties(
    video_path: str,
) -> Tuple[bool, Dict[str, Any], Optional[str]]:
    """
    Validates a video file using OpenCV and retrieves its metadata including
    frame brightness diagnostics to detect blank/black video streams.

    Args:
        video_path: Path to the video file on disk.

    Returns:
        tuple: (is_valid, properties_dict, error_message)
            - is_valid: True if video can be opened and decoded.
            - properties_dict: Dictionary with keys 'fps', 'total_frames', 'width', 'height',
                               'duration_sec', 'sample_brightness', 'is_black'.
            - error_message: None if valid, or a descriptive error message.
    """
    if not os.path.exists(video_path):
        return False, {}, f"Video file not found: {video_path}"

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return (
            False,
            {},
            "Could not open video file. The file format may be unsupported or corrupted.",
        )

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Test reading the first frame to confirm it decodes properly
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None or frame.size == 0:
        return (
            False,
            {},
            "Video stream opened, but unable to decode any video frames. Check video codec.",
        )

    duration_sec = round(total_frames / fps, 1) if fps > 0 else 0.0

    # Calculate average brightness of sample frame (0.0 to 255.0)
    sample_brightness = float(np.mean(frame))
    is_black = bool(frame.max() == 0)

    properties = {
        "fps": round(fps, 1),
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "duration_sec": duration_sec,
        "sample_brightness": round(sample_brightness, 2),
        "is_black": is_black,
    }
    return True, properties, None


def cleanup_temp_file(file_path: Optional[str]) -> bool:
    """
    Safely removes a temporary file from disk.

    Args:
        file_path: Path to the file to delete.

    Returns:
        True if the file was removed or no longer exists, False on removal error.
    """
    if not file_path:
        return True

    _TRACKED_TEMP_FILES.discard(file_path)
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
            return True
        except Exception as e:
            print(f"[WARN] Unable to remove temporary file {file_path}: {e}")
            return False
    return True


def cleanup_all_tracked_temp_files() -> int:
    """
    Removes all registered temporary video files still present on disk.
    Registered with atexit for process-shutdown cleanup.
    """
    removed = 0
    for path in list(_TRACKED_TEMP_FILES):
        if os.path.exists(path):
            if cleanup_temp_file(path):
                removed += 1
        else:
            _TRACKED_TEMP_FILES.discard(path)
    return removed


atexit.register(cleanup_all_tracked_temp_files)


def sync_uploaded_video_session(
    session_state: Any, uploaded_file: Any
) -> Optional[str]:
    """
    Synchronizes an uploaded video with session_state and cleans up replaced
    or cleared temporary files without deleting active files on normal reruns.
    """
    if uploaded_file is None:
        old_path = session_state.get("saved_video_path")
        if old_path:
            cleanup_temp_file(old_path)
        for key in (
            "current_video_name",
            "current_video_sig",
            "saved_video_path",
            "best_frame",
            "summary_stats",
            "event_log",
            "loitering_log",
        ):
            session_state.pop(key, None)
        return None

    upload_sig = get_uploaded_file_signature(uploaded_file)
    if session_state.get("current_video_sig") != upload_sig:
        old_path = session_state.get("saved_video_path")
        if old_path:
            cleanup_temp_file(old_path)
        session_state["current_video_name"] = getattr(uploaded_file, "name", None)
        session_state["current_video_sig"] = upload_sig
        session_state["saved_video_path"] = save_uploaded_video(uploaded_file)
        session_state["best_frame"] = None
        session_state["summary_stats"] = None
        session_state["event_log"] = []
        session_state["loitering_log"] = []

    return session_state.get("saved_video_path")


# =============================================================================
# Milestone 2: Geometry & Restricted-Area Tracking Functions
# =============================================================================

def get_bottom_center(box: list) -> Tuple[float, float]:
    """
    Calculates the bottom-center coordinate of a bounding box [x1, y1, x2, y2].

    In video surveillance, a person's bottom-center point corresponds to where
    their feet contact the ground plane. Testing this point against a boundary
    polygon provides an accurate, industry-standard measure of spatial presence.

    Args:
        box: List or tuple of [x1, y1, x2, y2] pixel coordinates.

    Returns:
        tuple: (cx, y2) representing bottom-center.
    """
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, float(y2))


def is_point_in_polygon(
    point: Tuple[float, float], polygon: np.ndarray
) -> bool:
    """
    Determines if a 2D point is inside or on the boundary of a polygon using OpenCV.

    Args:
        point: (x, y) coordinate.
        polygon: NumPy array or list of (x, y) vertices.

    Returns:
        True if point is strictly inside or on the boundary, False otherwise.
    """
    poly_pts = np.array(polygon, dtype=np.int32)
    if len(poly_pts.shape) == 2:
        poly_pts = poly_pts.reshape((-1, 1, 2))
    # cv2.pointPolygonTest: returns positive (inside), zero (on edge), negative (outside)
    dist = cv2.pointPolygonTest(
        poly_pts, (float(point[0]), float(point[1])), False
    )
    return dist >= 0


def get_point_polygon_distance(
    point: Tuple[float, float], polygon: np.ndarray
) -> float:
    """
    Calculates signed Euclidean distance in pixels from a point to the polygon boundary.

    Args:
        point: (x, y) coordinate.
        polygon: NumPy array or list of (x, y) vertices.

    Returns:
        float: Positive distance if point is inside polygon,
               Negative distance if point is outside polygon,
               Zero if point lies exactly on the boundary.
    """
    poly_pts = np.array(polygon, dtype=np.int32)
    if len(poly_pts.shape) == 2:
        poly_pts = poly_pts.reshape((-1, 1, 2))
    return float(
        cv2.pointPolygonTest(
            poly_pts, (float(point[0]), float(point[1])), True
        )
    )


def compute_resize_dimensions(
    orig_width: int,
    orig_height: int,
    target_width: Optional[int] = None,
    target_height: Optional[int] = None,
) -> Tuple[int, int, float, float]:
    """
    Computes aspect-ratio-preserving target dimensions and scale factors.

    Only downscales when the frame exceeds the requested bounds. If no target
    bounds are provided or the frame already fits, returns original dimensions
    with (1.0, 1.0) scale factors.

    Returns:
        tuple: (new_width, new_height, scale_x, scale_y) where
               scale_x = new_width / orig_width and scale_y = new_height / orig_height.
    """
    if orig_width <= 0 or orig_height <= 0:
        return orig_width, orig_height, 1.0, 1.0

    scale_candidates = []
    if target_width is not None and target_width > 0 and orig_width > target_width:
        scale_candidates.append(target_width / float(orig_width))
    if target_height is not None and target_height > 0 and orig_height > target_height:
        scale_candidates.append(target_height / float(orig_height))

    if not scale_candidates:
        return orig_width, orig_height, 1.0, 1.0

    scale = min(scale_candidates)
    new_width = max(1, int(round(orig_width * scale)))
    new_height = max(1, int(round(orig_height * scale)))
    return (
        new_width,
        new_height,
        new_width / float(orig_width),
        new_height / float(orig_height),
    )


def resize_frame_aspect(
    frame: np.ndarray,
    target_width: Optional[int] = None,
    target_height: Optional[int] = None,
) -> Tuple[np.ndarray, float, float]:
    """
    Resizes a BGR frame while preserving aspect ratio when it exceeds target bounds.

    Returns:
        tuple: (resized_frame, scale_x, scale_y)
    """
    if frame is None or getattr(frame, "size", 0) == 0:
        return frame, 1.0, 1.0

    orig_height, orig_width = frame.shape[:2]
    new_width, new_height, scale_x, scale_y = compute_resize_dimensions(
        orig_width, orig_height, target_width, target_height
    )
    if new_width == orig_width and new_height == orig_height:
        return frame, 1.0, 1.0

    resized = cv2.resize(
        frame, (new_width, new_height), interpolation=cv2.INTER_AREA
    )
    return resized, scale_x, scale_y


def scale_polygon(
    polygon: np.ndarray, scale_x: float, scale_y: float
) -> np.ndarray:
    """
    Scales polygon vertex coordinates by (scale_x, scale_y) into a target frame space.
    """
    poly_arr = np.array(polygon, dtype=np.float64)
    if poly_arr.size == 0 or (scale_x == 1.0 and scale_y == 1.0):
        return np.array(polygon, dtype=np.int32)

    scaled = poly_arr.copy()
    scaled[..., 0] = np.round(scaled[..., 0] * scale_x)
    scaled[..., 1] = np.round(scaled[..., 1] * scale_y)
    return scaled.astype(np.int32)


def scale_hysteresis_margin(
    margin_px: float, scale_x: float, scale_y: float
) -> float:
    """
    Scales pixel hysteresis margin uniformly so spatial threshold remains consistent
    across coordinate resolutions.
    """
    if margin_px <= 0.0 or (scale_x == 1.0 and scale_y == 1.0):
        return max(0.0, float(margin_px))
    return float(margin_px) * min(float(scale_x), float(scale_y))


def scale_detections(
    detections: List[Dict[str, Any]], scale_x: float, scale_y: float
) -> List[Dict[str, Any]]:
    """
    Returns shallow-copied detections with bounding boxes (and bottom_center if present)
    scaled by (scale_x, scale_y). Useful for mapping resized-frame detections back to
    original-resolution coordinates via (1 / scale_x, 1 / scale_y).
    """
    if not detections or (scale_x == 1.0 and scale_y == 1.0):
        return detections

    scaled_list: List[Dict[str, Any]] = []
    for det in detections:
        det_copy = dict(det)
        box = det.get("box")
        if box is not None and len(box) == 4:
            x1, y1, x2, y2 = box
            det_copy["box"] = [
                round(x1 * scale_x, 1),
                round(y1 * scale_y, 1),
                round(x2 * scale_x, 1),
                round(y2 * scale_y, 1),
            ]
        bc = det.get("bottom_center")
        if bc is not None and len(bc) == 2:
            det_copy["bottom_center"] = [
                round(bc[0] * scale_x, 1),
                round(bc[1] * scale_y, 1),
            ]
        scaled_list.append(det_copy)
    return scaled_list



def draw_restricted_polygon(
    frame: np.ndarray,
    polygon: np.ndarray,
    is_alert: bool = False,
    alpha: float = 0.22,
) -> np.ndarray:
    """
    Renders a semi-transparent colored overlay and perimeter boundary on the frame.

    Args:
        frame: OpenCV BGR image frame.
        polygon: NumPy array or list of (x, y) vertices.
        is_alert: If True, renders in warning red; otherwise calm amber/cyan.
        alpha: Transparency level (0.0 transparent, 1.0 fully opaque).

    Returns:
        Annotated BGR frame.
    """
    if frame is None or len(polygon) < 3:
        return frame

    overlay = frame.copy()
    poly_pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))

    # Alert mode: Red tones. Normal monitoring mode: Amber/Gold tones.
    fill_color = (0, 0, 200) if is_alert else (200, 160, 0)
    border_color = (0, 0, 255) if is_alert else (255, 200, 0)

    # Fill polygon on overlay and blend with original
    cv2.fillPoly(overlay, [poly_pts], fill_color)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    # Draw solid perimeter border
    cv2.polylines(
        frame, [poly_pts], isClosed=True, color=border_color, thickness=2
    )

    # Draw zone label above the first vertex
    label = "RESTRICTED AREA [ACTIVE ALERT]" if is_alert else "RESTRICTED AREA"
    first_pt = poly_pts[0][0]
    label_x = max(int(first_pt[0]), 10)
    label_y = max(int(first_pt[1]) - 8, 22)

    cv2.putText(
        frame,
        label,
        (label_x, label_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        border_color,
        2,
        cv2.LINE_AA,
    )
    return frame


def draw_detections(
    frame: np.ndarray,
    detections: List[Dict[str, Any]],
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> np.ndarray:
    """
    Renders bounding boxes, object labels, tracking IDs, and confidence scores
    onto a copy of the given BGR frame.
    """
    if frame is None:
        return frame

    annotated = frame.copy()
    for d in detections:
        box = d.get("box")
        if box is None or len(box) != 4:
            continue
        x1 = int(round(box[0] * scale_x))
        y1 = int(round(box[1] * scale_y))
        x2 = int(round(box[2] * scale_x))
        y2 = int(round(box[3] * scale_y))

        label = str(d.get("label", "object"))
        conf = float(d.get("confidence", 0.0))
        track_id = d.get("track_id")
        is_inside = bool(d.get("is_inside_restricted", False))

        box_color = (0, 0, 255) if is_inside else (255, 140, 0)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)

        tid_prefix = f"id:{track_id} " if track_id is not None else ""
        caption = f"{tid_prefix}{label} {conf:.2f}"
        text_y = max(y1 - 6, 16)
        cv2.putText(
            annotated,
            caption,
            (max(x1, 2), text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            box_color,
            2,
            cv2.LINE_AA,
        )
    return annotated


def render_keyframe_preview(
    frame_bgr: np.ndarray,
    detections: List[Dict[str, Any]],
    polygon: Optional[np.ndarray] = None,
    is_zone_alert: bool = False,
    enable_tracking: bool = False,
    yolo_result: Any = None,
    coord_width: Optional[int] = None,
    coord_height: Optional[int] = None,
) -> Optional[np.ndarray]:
    """
    Renders the peak-detection keyframe on demand into an RGB image with object labels,
    tracking IDs, restricted-area polygon overlay, and ground-contact markers.
    """
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return None

    frame_h, frame_w = frame_bgr.shape[:2]
    scale_x = (
        frame_w / float(coord_width)
        if (coord_width is not None and coord_width > 0)
        else 1.0
    )
    scale_y = (
        frame_h / float(coord_height)
        if (coord_height is not None and coord_height > 0)
        else 1.0
    )

    if yolo_result is not None and hasattr(yolo_result, "plot"):
        yolo_result.orig_img = frame_bgr.copy()
        annotated_bgr = yolo_result.plot()
    else:
        annotated_bgr = draw_detections(
            frame_bgr, detections, scale_x=scale_x, scale_y=scale_y
        )

    if enable_tracking and polygon is not None and len(polygon) >= 3:
        draw_poly = (
            scale_polygon(polygon, scale_x, scale_y)
            if (scale_x != 1.0 or scale_y != 1.0)
            else polygon
        )
        annotated_bgr = draw_restricted_polygon(
            annotated_bgr, draw_poly, is_alert=is_zone_alert
        )
        for d in detections:
            if d.get("label") == "person" and "bottom_center" in d:
                bc = d["bottom_center"]
                pt_x = int(round(bc[0] * scale_x))
                pt_y = int(round(bc[1] * scale_y))
                pt_color = (
                    (0, 0, 255)
                    if d.get("is_inside_restricted")
                    else (0, 255, 0)
                )
                cv2.circle(annotated_bgr, (pt_x, pt_y), 5, pt_color, -1)

    return cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)


def should_render_ui_frame(
    processed_count: int,
    now: float,
    last_ui_update: float,
    refresh_interval_sec: float,
) -> bool:
    """
    Determines whether the Streamlit live preview and periodic dashboard widgets
    should be rendered for the current processed frame.

    Always returns True for the first processed frame (processed_count == 1)
    so the initial frame is immediately visible, or when refresh_interval_sec <= 0.
    """
    if processed_count <= 1:
        return True
    if refresh_interval_sec <= 0.0:
        return True
    return (now - last_ui_update) >= refresh_interval_sec


def get_default_polygon_preset(
    preset_name: str, width: int, height: int
) -> np.ndarray:
    """
    Generates standard restricted-area polygon coordinates scaled to the video dimensions.

    Args:
        preset_name: Name of preset ('center', 'right', 'left', 'bottom').
        width: Video frame width in pixels.
        height: Video frame height in pixels.

    Returns:
        NumPy array of shape (N, 2) containing integer pixel coordinates.
    """
    preset = preset_name.lower().strip()
    if preset == "right":
        # Right entrance / corridor
        coords = [
            (int(width * 0.65), int(height * 0.20)),
            (int(width * 0.95), int(height * 0.20)),
            (int(width * 0.95), int(height * 0.90)),
            (int(width * 0.65), int(height * 0.90)),
        ]
    elif preset == "left":
        # Left boundary / doorway
        coords = [
            (int(width * 0.05), int(height * 0.20)),
            (int(width * 0.35), int(height * 0.20)),
            (int(width * 0.35), int(height * 0.90)),
            (int(width * 0.05), int(height * 0.90)),
        ]
    elif preset == "bottom":
        # Bottom perimeter / foreground walkway
        coords = [
            (int(width * 0.10), int(height * 0.60)),
            (int(width * 0.90), int(height * 0.60)),
            (int(width * 0.90), int(height * 0.95)),
            (int(width * 0.10), int(height * 0.95)),
        ]
    else:
        # Default: Center Restricted Zone (trapezoid simulating perspective corridor)
        coords = [
            (int(width * 0.25), int(height * 0.30)),
            (int(width * 0.75), int(height * 0.30)),
            (int(width * 0.85), int(height * 0.85)),
            (int(width * 0.15), int(height * 0.85)),
        ]
    return np.array(coords, dtype=np.int32)


class RestrictedAreaTracker:
    """
    State machine for tracking individuals relative to a restricted polygon zone.

    Phase 1 Enhancements:
    - Spatial Hysteresis: Uses hysteresis_margin_px around the boundary to eliminate
      edge chattering and false inside/outside flickering.
    - Temporal Grace Period: Retains tracked individuals in an 'inside' state for up to
      lost_frame_grace_period frames when temporarily occluded or missed by the detector.
    - Alert Cooldown: Suppresses duplicate alert triggers for the same tracking identity
      within entry_cooldown_seconds while permitting legitimate re-entries after departure.
    - Unique Entrant Tracking: Separates unique confirmed people entering the zone from
      raw boundary crossing events.
    - Backward Compatibility: Maintains inside_track_ids, event_log, and identical update() signature.
    """

    def __init__(
        self,
        polygon: np.ndarray,
        lost_frame_grace_period: int = 20,
        entry_cooldown_seconds: float = 10.0,
        hysteresis_margin_px: float = 10.0,
        loitering_time_seconds: Optional[float] = None,
    ):
        """
        Args:
            polygon: NumPy array or list of (x, y) vertices.
            lost_frame_grace_period: Number of frames to preserve inside state during temporary occlusions.
            entry_cooldown_seconds: Minimum seconds before the same track ID can trigger another entry alert.
            hysteresis_margin_px: Pixel buffer around boundary to prevent edge oscillation.
            loitering_time_seconds: Optional continuous stay duration (seconds) before raising
                a LOITERING alert. Disabled when None or <= 0.
        """
        self.polygon = np.array(polygon, dtype=np.int32)
        self.lost_frame_grace_period = max(1, int(lost_frame_grace_period))
        self.entry_cooldown_seconds = max(0.0, float(entry_cooldown_seconds))
        self.hysteresis_margin_px = max(0.0, float(hysteresis_margin_px))
        self.loitering_time_seconds: Optional[float] = (
            float(loitering_time_seconds)
            if (loitering_time_seconds is not None and float(loitering_time_seconds) > 0)
            else None
        )

        # Persistent state tracking:
        # track_id -> bool (is currently considered inside the restricted zone)
        self.is_inside: Dict[int, bool] = {}
        # track_id -> int (frame index when this track was last observed in detections)
        self.last_seen_frame: Dict[int, int] = {}
        # track_id -> float (video timestamp in seconds when last alert was triggered)
        self.last_alert_time: Dict[int, float] = {}
        # Set of unique track IDs that have triggered restricted entry
        self.unique_entered_ids: set = set()
        # Set of all person track IDs seen by this tracker
        self.seen_track_ids: set = set()

        # Milestone 3: Loitering tracking state
        self.entry_time_sec: Dict[int, float] = {}
        self.current_dwell_sec: Dict[int, float] = {}
        self.active_loitering_ids: set = set()
        self.loitered_current_stay: set = set()
        self.unique_loitering_ids: set = set()
        self.loitering_log: List[Dict[str, Any]] = []
        self.new_loitering_alerts: List[Dict[str, Any]] = []

        # Backward compatibility attribute (set of track IDs currently inside)
        self.inside_track_ids: set = set()
        # Full chronological restricted-entry event history
        self.event_log: List[Dict[str, Any]] = []

    def set_polygon(self, polygon: np.ndarray) -> None:
        """Updates the restricted polygon and resets active tracking state."""
        self.polygon = np.array(polygon, dtype=np.int32)
        self.reset()

    def _clear_stay_state(self, track_id: int) -> None:
        """Clears per-visit loitering timer and stay flags when a person leaves."""
        self.entry_time_sec.pop(track_id, None)
        self.current_dwell_sec.pop(track_id, None)
        self.active_loitering_ids.discard(track_id)
        self.loitered_current_stay.discard(track_id)

    @property
    def unique_entrants_count(self) -> int:
        """Returns the number of unique confirmed individuals who entered the restricted zone."""
        return len(self.unique_entered_ids)

    @property
    def total_entries_count(self) -> int:
        """Returns the total number of entry events recorded in the event log."""
        return len(self.event_log)

    @property
    def unique_people_count(self) -> int:
        """Returns the number of distinct person tracking IDs seen."""
        return len(self.seen_track_ids)

    @property
    def unique_loitering_count(self) -> int:
        """Returns the number of unique individuals who triggered a loitering alert."""
        return len(self.unique_loitering_ids)

    @property
    def total_loitering_alerts_count(self) -> int:
        """Returns the total number of loitering events recorded."""
        return len(self.loitering_log)

    def get_combined_event_log(self) -> List[Dict[str, Any]]:
        """Returns chronological combined RESTRICTED_ENTRY and LOITERING events."""
        combined = list(self.event_log) + list(self.loitering_log)
        combined.sort(
            key=lambda ev: (
                int(ev.get("frame", 0)),
                0 if ev.get("event_type") == "RESTRICTED_ENTRY" else 1,
            )
        )
        return combined

    def update(
        self,
        detections: List[Dict[str, Any]],
        frame_idx: int = 0,
        fps: float = 25.0,
    ) -> Tuple[List[Dict[str, Any]], bool, List[int]]:
        """
        Updates tracking state with the current frame's detections.

        Args:
            detections: List of detection dicts (with 'box', 'confidence', 'label', 'track_id').
            frame_idx: Current frame index in the video stream.
            fps: Video frames per second.

        Returns:
            tuple: (new_alerts_this_frame, is_any_person_inside, current_inside_ids)
                - new_alerts_this_frame: Alerts triggered in this specific frame.
                - is_any_person_inside: True if one or more people are currently in the zone.
                - current_inside_ids: List of track IDs currently inside the zone.
        """
        raw_time_sec = (frame_idx / fps) if fps > 0 else 0.0
        time_sec = round(raw_time_sec, 1)
        minutes = int(time_sec // 60)
        seconds = int(time_sec % 60)
        timestamp_str = f"{minutes:02d}:{seconds:02d}"

        detected_person_tids = set()
        new_alerts = []
        self.new_loitering_alerts = []

        for d in detections:
            # We strictly evaluate people for restricted boundary events
            if d.get("label") != "person":
                d["is_inside_restricted"] = False
                continue

            box = d.get("box")
            if box is None:
                continue

            # Calculate feet / ground contact point
            bottom_center = get_bottom_center(box)
            d["bottom_center"] = [
                round(bottom_center[0], 1),
                round(bottom_center[1], 1),
            ]

            # Calculate signed distance to polygon boundary (positive=inside, negative=outside)
            dist = get_point_polygon_distance(bottom_center, self.polygon)

            track_id = d.get("track_id")
            conf = d.get("confidence", 0.0)

            # Unconfirmed tracks (no track_id assigned yet by tracker)
            if track_id is None:
                d["is_inside_restricted"] = (dist >= 0)
                continue

            # Confirmed track with persistent ID
            detected_person_tids.add(track_id)
            self.seen_track_ids.add(track_id)
            self.last_seen_frame[track_id] = frame_idx

            was_inside = self.is_inside.get(track_id, False)

            # Spatial Hysteresis Logic:
            # - Clearly inside: dist >= +hysteresis_margin_px
            # - Clearly outside: dist <= -hysteresis_margin_px
            # - In transition band: retain previous state to prevent boundary chattering
            if dist >= self.hysteresis_margin_px:
                is_inside_now = True
            elif dist <= -self.hysteresis_margin_px:
                is_inside_now = False
            else:
                if track_id in self.is_inside:
                    is_inside_now = was_inside
                else:
                    is_inside_now = (dist >= 0)

            d["is_inside_restricted"] = is_inside_now

            # Transition from OUTSIDE to INSIDE -> Potential ENTRY EVENT
            if is_inside_now:
                if not was_inside or track_id not in self.entry_time_sec:
                    self.entry_time_sec[track_id] = raw_time_sec

                if not was_inside:
                    # Check alert cooldown to prevent duplicate alerts for the same track
                    last_alert = self.last_alert_time.get(track_id, -999999.0)
                    if (time_sec - last_alert) >= self.entry_cooldown_seconds:
                        alert = {
                            "frame": frame_idx,
                            "time_sec": time_sec,
                            "timestamp": timestamp_str,
                            "track_id": track_id,
                            "confidence": conf,
                            "event_type": "RESTRICTED_ENTRY",
                            "message": (
                                f"Person #{track_id} entered Restricted Area at {timestamp_str} "
                                f"(confidence: {conf:.2f})"
                            ),
                        }
                        new_alerts.append(alert)
                        self.event_log.append(alert)
                        self.last_alert_time[track_id] = time_sec
                        self.unique_entered_ids.add(track_id)

                # Milestone 3: Loitering dwell timer (preserved across brief occlusions)
                dwell_sec = max(0.0, raw_time_sec - self.entry_time_sec[track_id])
                self.current_dwell_sec[track_id] = dwell_sec
                d["dwell_sec"] = round(dwell_sec, 1)

                if (
                    self.loitering_time_seconds is not None
                    and dwell_sec >= self.loitering_time_seconds
                ):
                    self.active_loitering_ids.add(track_id)
                    self.unique_loitering_ids.add(track_id)
                    d["is_loitering"] = True
                    if track_id not in self.loitered_current_stay:
                        dwell_rounded = round(dwell_sec, 1)
                        loiter_alert = {
                            "frame": frame_idx,
                            "time_sec": time_sec,
                            "timestamp": timestamp_str,
                            "track_id": track_id,
                            "confidence": conf,
                            "dwell_sec": dwell_rounded,
                            "event_type": "LOITERING",
                            "message": (
                                f"Person #{track_id} loitering in Restricted Area for "
                                f"{dwell_rounded:.1f}s at {timestamp_str} (confidence: {conf:.2f})"
                            ),
                        }
                        self.loitering_log.append(loiter_alert)
                        self.new_loitering_alerts.append(loiter_alert)
                        self.loitered_current_stay.add(track_id)
                else:
                    d["is_loitering"] = False

                self.is_inside[track_id] = True
            else:
                d["is_loitering"] = False
                self.is_inside[track_id] = False
                self._clear_stay_state(track_id)

        # Temporal Grace Period:
        # Preserve 'inside' status & loitering timer for tracks not detected in this frame
        # as long as the elapsed missing frames <= lost_frame_grace_period
        for tid, inside in list(self.is_inside.items()):
            if inside and tid not in detected_person_tids:
                frames_missing = frame_idx - self.last_seen_frame.get(tid, frame_idx)
                if frames_missing > self.lost_frame_grace_period:
                    # Grace period expired; person has departed or remained occluded too long
                    self.is_inside[tid] = False
                    self._clear_stay_state(tid)
                elif tid in self.entry_time_sec:
                    self.current_dwell_sec[tid] = max(
                        0.0, raw_time_sec - self.entry_time_sec[tid]
                    )

        # Gather active inside track IDs
        active_inside_ids = [tid for tid, inside in self.is_inside.items() if inside]
        self.inside_track_ids = set(active_inside_ids)

        is_any_inside = len(active_inside_ids) > 0
        return new_alerts, is_any_inside, sorted(active_inside_ids)

    def reset(self) -> None:
        """Clears active tracking state, temporal buffers, loitering timers, and logs."""
        self.is_inside.clear()
        self.last_seen_frame.clear()
        self.last_alert_time.clear()
        self.unique_entered_ids.clear()
        self.seen_track_ids.clear()
        self.entry_time_sec.clear()
        self.current_dwell_sec.clear()
        self.active_loitering_ids.clear()
        self.loitered_current_stay.clear()
        self.unique_loitering_ids.clear()
        self.loitering_log.clear()
        self.new_loitering_alerts.clear()
        self.inside_track_ids.clear()
        self.event_log.clear()


def export_event_log_csv(events: List[Dict[str, Any]]) -> str:
    """
    Serializes restricted-area and loitering event dictionaries to an RFC-4180 CSV string.
    """
    fieldnames = [
        "event_type",
        "track_id",
        "timestamp",
        "frame",
        "time_sec",
        "confidence",
        "dwell_sec",
        "message",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for ev in events:
        writer.writerow(
            {
                "event_type": ev.get("event_type", ""),
                "track_id": ev.get("track_id", ""),
                "timestamp": ev.get("timestamp", ""),
                "frame": ev.get("frame", ""),
                "time_sec": ev.get("time_sec", ""),
                "confidence": ev.get("confidence", ""),
                "dwell_sec": ev.get("dwell_sec", ""),
                "message": ev.get("message", ""),
            }
        )
    return buf.getvalue()


def export_event_log_json(
    events: List[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Serializes restricted-area and loitering event records and optional metadata to JSON.
    """
    payload = {
        "metadata": metadata or {},
        "total_events": len(events),
        "events": events,
    }
    return json.dumps(payload, indent=2)
