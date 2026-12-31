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
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import zipfile
import zlib
import cv2
import numpy as np
import yaml

_TRACKED_TEMP_FILES: set = set()
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def sanitize_fps(
    raw_fps: Any,
    default_fps: float = 25.0,
    min_fps: float = 1.0,
    max_fps: float = 240.0,
) -> float:
    """
    Validates a video FPS value, falling back to default_fps for None, NaN,
    infinite, zero, negative, or implausible container timebases.
    """
    try:
        fps = float(raw_fps)
    except (TypeError, ValueError):
        return float(default_fps)

    if not math.isfinite(fps) or fps < min_fps or fps > max_fps:
        return float(default_fps)
    return fps


def validate_model_path(
    model_path: str,
    allowed_dir: str = "models",
    allowed_extensions: Tuple[str, ...] = (".pt",),
) -> Tuple[bool, Optional[Path], Optional[str]]:
    """
    Validates that model_path refers to an existing regular file with an
    approved extension located inside allowed_dir (preventing path traversal,
    arbitrary directory creation, remote auto-downloads, and untrusted loads).
    """
    if not isinstance(model_path, str):
        return False, None, "Model path must be a string."

    cleaned = model_path.strip()
    if not cleaned or "\x00" in cleaned:
        return False, None, "Model path is empty or contains invalid characters."

    if "://" in cleaned:
        return False, None, "Remote model URLs are not permitted. Use a local file in `models/`."

    base_dir = Path(allowed_dir)
    if not base_dir.is_absolute():
        base_dir = _PROJECT_ROOT / base_dir
    allowed_root = base_dir.resolve()

    raw_path = Path(cleaned)
    if raw_path.is_absolute():
        candidate = raw_path.resolve()
    else:
        candidate = (_PROJECT_ROOT / raw_path).resolve()

    try:
        candidate.relative_to(allowed_root)
    except ValueError:
        return (
            False,
            None,
            f"Model path must stay inside the approved directory: {allowed_root}",
        )

    allowed_exts = {ext.lower() for ext in allowed_extensions}
    if candidate.suffix.lower() not in allowed_exts:
        return (
            False,
            None,
            f"Unsupported model file extension '{candidate.suffix}'. Allowed: {sorted(allowed_exts)}",
        )

    if not candidate.exists() or not candidate.is_file():
        return (
            False,
            None,
            f"Approved model file not found: {candidate}",
        )

    return True, candidate, None


def resolve_device(requested_device: str = "cpu") -> str:
    """
    Resolves computing device ('cpu', 'cuda', or 'mps'), falling back safely
    to 'cpu' when the requested hardware accelerator is unavailable.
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
    if req == "mps":
        try:
            import torch

            mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
            if mps_backend is not None and mps_backend.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"
    return "cpu"


def resolve_tracker_config(tracker_type: Optional[str] = "configs/bytetrack.yaml") -> str:
    """
    Resolves a tracker YAML configuration path against the project root.
    Falls back to 'bytetrack.yaml' if no valid local file exists.
    """
    candidate_str = str(tracker_type or "").strip()
    if not candidate_str:
        return "bytetrack.yaml"

    candidate = Path(candidate_str)
    if candidate.is_absolute():
        if candidate.is_file():
            return str(candidate.resolve())
        return "bytetrack.yaml"

    project_candidate = (_PROJECT_ROOT / candidate).resolve()
    try:
        project_candidate.relative_to(_PROJECT_ROOT.resolve())
    except ValueError:
        return "bytetrack.yaml"

    if project_candidate.is_file():
        return str(project_candidate)
    return candidate_str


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

    try:
        total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = sanitize_fps(cap.get(cv2.CAP_PROP_FPS), default_fps=25.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Test reading the first frame to confirm it decodes properly
        ret, frame = cap.read()
    finally:
        cap.release()

    if not ret or frame is None or frame.size == 0:
        return (
            False,
            {},
            "Video stream opened, but unable to decode any video frames. Check video codec.",
        )

    raw_duration = (total_frames / fps) if fps > 0 else 0.0
    duration_sec = round(raw_duration, 1) if math.isfinite(raw_duration) else 0.0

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
            "best_frame_caption",
            "preview_first_frame",
            "preview_video_sig",
            "alert_snapshots",
            "summary_stats",
            "event_log",
            "loitering_log",
            "combined_event_log",
            "is_processing",
            "stop_requested",
            "processing_status",
        ):
            session_state.pop(key, None)
        return None

    upload_sig = get_uploaded_file_signature(uploaded_file)
    if session_state.get("current_video_sig") != upload_sig:
        old_path = session_state.get("saved_video_path")
        if old_path:
            cleanup_temp_file(old_path)
        saved_path = save_uploaded_video(uploaded_file)
        session_state["current_video_name"] = getattr(uploaded_file, "name", None)
        session_state["saved_video_path"] = saved_path
        if saved_path is not None:
            session_state["current_video_sig"] = upload_sig
        else:
            session_state.pop("current_video_sig", None)
        session_state["best_frame"] = None
        session_state["best_frame_caption"] = None
        session_state["preview_first_frame"] = None
        session_state["preview_video_sig"] = None
        session_state["alert_snapshots"] = []
        session_state["summary_stats"] = None
        session_state["event_log"] = []
        session_state["loitering_log"] = []
        session_state["combined_event_log"] = []
        session_state["is_processing"] = False
        session_state["stop_requested"] = False
        session_state["processing_status"] = None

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


def _normalize_polygon(polygon: Any) -> np.ndarray:
    """
    Validates and normalizes a polygon array into shape (N, 1, 2) with dtype int32.
    Raises ValueError if fewer than 3 valid finite 2D vertices are provided.
    """
    try:
        poly_arr = np.asarray(polygon, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Polygon vertices must be numeric 2D coordinates.") from exc

    if poly_arr.ndim == 3 and poly_arr.shape[1] == 1 and poly_arr.shape[2] == 2:
        pts_2d = poly_arr.reshape((-1, 2))
    elif poly_arr.ndim == 2 and poly_arr.shape[1] == 2:
        pts_2d = poly_arr
    else:
        raise ValueError("Polygon must have shape (N, 2) or (N, 1, 2).")

    if pts_2d.shape[0] < 3:
        raise ValueError("Polygon must contain at least 3 vertices.")

    if not np.all(np.isfinite(pts_2d)):
        raise ValueError("Polygon coordinates must be finite numbers.")

    return pts_2d.astype(np.int32).reshape((-1, 1, 2))


def parse_custom_polygon(
    polygon_str: str,
    width: int,
    height: int,
    max_vertices: int = 100,
) -> Tuple[bool, Optional[np.ndarray], Optional[str]]:
    """
    Strictly parses and validates a JSON string of normalized polygon vertices
    [[x1, y1], [x2, y2], ...] with coordinates in [0.0, 1.0], converting them
    into pixel coordinates for a (width x height) frame.
    """
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        return False, None, "Frame dimensions must be positive integers."

    if not isinstance(polygon_str, str) or not polygon_str.strip():
        return False, None, "Custom polygon input is empty."

    try:
        parsed = json.loads(polygon_str)
    except json.JSONDecodeError as exc:
        return False, None, f"Invalid JSON syntax ({exc.msg})."

    if not isinstance(parsed, list):
        return False, None, "Polygon must be a JSON list of [x, y] coordinate pairs."

    if len(parsed) < 3:
        return False, None, f"Polygon must have at least 3 vertices (got {len(parsed)})."

    if len(parsed) > max_vertices:
        return False, None, f"Polygon has too many vertices ({len(parsed)} > {max_vertices})."

    pixel_coords: List[List[int]] = []
    for idx, vertex in enumerate(parsed):
        if not isinstance(vertex, (list, tuple)) or len(vertex) != 2:
            return False, None, f"Vertex #{idx + 1} must be a [x, y] pair."
        vx, vy = vertex
        if (
            isinstance(vx, bool)
            or isinstance(vy, bool)
            or not isinstance(vx, (int, float))
            or not isinstance(vy, (int, float))
        ):
            return False, None, f"Vertex #{idx + 1} coordinates must be numeric."
        fx, fy = float(vx), float(vy)
        if not (math.isfinite(fx) and math.isfinite(fy)):
            return False, None, f"Vertex #{idx + 1} contains non-finite coordinates."
        if not (0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0):
            return False, None, f"Vertex #{idx + 1} coordinates must be between 0.0 and 1.0."
        pixel_coords.append([int(round(fx * width)), int(round(fy * height))])

    polygon = np.array(pixel_coords, dtype=np.int32)
    area = abs(float(cv2.contourArea(polygon.reshape((-1, 1, 2)))))
    if area <= 0.0:
        return False, None, "Polygon vertices are collinear or enclose zero area."

    return True, polygon, None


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
    try:
        poly_pts = _normalize_polygon(polygon)
    except ValueError:
        return False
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
               Zero if point lies exactly on the boundary,
               -inf if polygon is degenerate (< 3 valid vertices).
    """
    try:
        poly_pts = _normalize_polygon(polygon)
    except ValueError:
        return -math.inf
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



def _draw_label_pill(
    frame: np.ndarray,
    text: str,
    anchor_x: int,
    anchor_y: int,
    bg_color: Tuple[int, int, int],
    text_color: Tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.52,
    thickness: int = 1,
    pad: int = 4,
) -> None:
    """
    Draws text inside a high-contrast filled pill rectangle clamped within frame bounds.
    """
    if frame is None or not text:
        return
    frame_h, frame_w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pill_w = text_w + pad * 2
    pill_h = text_h + baseline + pad * 2

    x1 = max(0, min(int(anchor_x), max(0, frame_w - pill_w)))
    y2 = max(pill_h, min(int(anchor_y), max(pill_h, frame_h)))
    y1 = max(0, y2 - pill_h)
    x2 = min(frame_w, x1 + pill_w)

    cv2.rectangle(frame, (x1, y1), (x2, y2), bg_color, -1)
    cv2.putText(
        frame,
        text,
        (x1 + pad, y2 - baseline - pad),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def draw_restricted_polygon(
    frame: np.ndarray,
    polygon: np.ndarray,
    is_alert: bool = False,
    alpha: float = 0.22,
) -> np.ndarray:
    """
    Renders a semi-transparent colored overlay, perimeter boundary, and
    high-contrast clamped label pill on a copy of the frame.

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

    annotated = frame.copy()
    overlay = annotated.copy()
    poly_pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))

    # Alert mode: Red tones. Normal monitoring mode: Amber/Gold tones.
    fill_color = (0, 0, 200) if is_alert else (200, 160, 0)
    border_color = (0, 0, 255) if is_alert else (255, 200, 0)
    label_bg = (0, 0, 190) if is_alert else (140, 100, 0)

    # Fill polygon on overlay and blend cleanly
    cv2.fillPoly(overlay, [poly_pts], fill_color)
    cv2.addWeighted(overlay, alpha, annotated, 1 - alpha, 0, annotated)

    # Draw solid perimeter border
    cv2.polylines(
        annotated, [poly_pts], isClosed=True, color=border_color, thickness=2
    )

    # Draw high-contrast clamped label pill near top-left polygon vertex
    label = "RESTRICTED AREA [ACTIVE ALERT]" if is_alert else "RESTRICTED AREA"
    first_pt = poly_pts[0][0]
    _draw_label_pill(
        annotated,
        label,
        anchor_x=int(first_pt[0]),
        anchor_y=int(first_pt[1]) - 6,
        bg_color=label_bg,
        text_color=(255, 255, 255),
        font_scale=0.50,
        thickness=1,
        pad=4,
    )
    return annotated


def draw_person_tracking_overlays(
    frame: np.ndarray,
    detections: List[Dict[str, Any]],
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> np.ndarray:
    """
    Draws ground-contact markers, dwell-time pills, and loitering badges for
    tracked person detections onto the provided BGR frame.
    """
    if frame is None:
        return frame

    for d in detections:
        if d.get("label") != "person":
            continue

        is_inside = bool(d.get("is_inside_restricted", False))
        is_loitering = bool(d.get("is_loitering", False))
        dwell_sec = d.get("dwell_sec")

        if "bottom_center" in d:
            bc = d["bottom_center"]
            pt_x = int(round(bc[0] * scale_x))
            pt_y = int(round(bc[1] * scale_y))
            if is_loitering:
                pt_color = (255, 0, 255)
            elif is_inside:
                pt_color = (0, 0, 255)
            else:
                pt_color = (0, 255, 0)
            cv2.circle(frame, (pt_x, pt_y), 5, pt_color, -1)

            if is_inside and dwell_sec is not None:
                try:
                    dwell_val = max(0.0, float(dwell_sec))
                except (TypeError, ValueError):
                    dwell_val = None
                if dwell_val is not None:
                    box = d.get("box")
                    if box is not None and len(box) == 4:
                        anchor_x = int(round(box[0] * scale_x))
                        anchor_y = int(round(box[3] * scale_y)) - 8
                    else:
                        anchor_x = pt_x - 32
                        anchor_y = pt_y - 10

                    if is_loitering:
                        badge_text = f"LOITERING {dwell_val:.1f}s"
                        badge_bg = (0, 0, 210)
                    else:
                        badge_text = f"DWELL {dwell_val:.1f}s"
                        badge_bg = (140, 80, 0)

                    _draw_label_pill(
                        frame,
                        badge_text,
                        anchor_x=anchor_x,
                        anchor_y=anchor_y,
                        bg_color=badge_bg,
                        text_color=(255, 255, 255),
                        font_scale=0.45,
                        thickness=1,
                        pad=3,
                    )
    return frame


def compute_keyframe_priority(
    detections: List[Dict[str, Any]],
    is_zone_alert: bool = False,
    active_loitering_ids: Optional[List[int]] = None,
) -> Tuple[int, int, int, float]:
    """
    Ranks candidate keyframes so security-relevant events (loitering alerts,
    restricted-area entries) take priority over crowded non-alert frames.
    """
    has_loitering = 1 if (
        (active_loitering_ids and len(active_loitering_ids) > 0)
        or any(bool(d.get("is_loitering", False)) for d in detections)
    ) else 0
    has_alert = 1 if is_zone_alert else 0
    det_count = len(detections)
    max_conf = max((float(d.get("confidence", 0.0)) for d in detections), default=0.0)
    return (has_loitering, has_alert, det_count, max_conf)


def filter_event_records(
    events: List[Dict[str, Any]],
    event_types: Optional[List[str]] = None,
    track_ids: Optional[List[int]] = None,
    min_confidence: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    Filters combined event-log dictionaries by event type, track ID, and minimum
    detection confidence while preserving chronological order.
    """
    allowed_types = set(event_types) if event_types is not None else None
    allowed_tids = set(track_ids) if track_ids else None
    min_conf = float(min_confidence or 0.0)

    filtered: List[Dict[str, Any]] = []
    for ev in events:
        if allowed_types is not None and ev.get("event_type") not in allowed_types:
            continue
        if allowed_tids is not None and ev.get("track_id") not in allowed_tids:
            continue
        if float(ev.get("confidence", 0.0)) < min_conf:
            continue
        filtered.append(ev)
    return filtered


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
        draw_person_tracking_overlays(
            annotated_bgr, detections, scale_x=scale_x, scale_y=scale_y
        )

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
        frame_skip: int = 1,
        state_retention_frames: Optional[int] = None,
    ):
        """
        Args:
            polygon: NumPy array or list of (x, y) vertices (minimum 3 vertices).
            lost_frame_grace_period: Number of raw video frames to preserve inside state during temporary occlusions.
            entry_cooldown_seconds: Minimum seconds before the same track ID can trigger another entry alert.
            hysteresis_margin_px: Pixel buffer around boundary to prevent edge oscillation.
            loitering_time_seconds: Optional continuous stay duration (seconds) before raising
                a LOITERING alert. Disabled when None or <= 0.
            frame_skip: Step size in raw video frames between processed frames. Ensures grace
                period always spans at least one processed frame interval when frame_skip > 1.
            state_retention_frames: Maximum inactive raw frames before expired track entries are
                pruned from active lookup dicts to keep memory/per-frame iteration bounded.
        """
        self._poly_pts = _normalize_polygon(polygon)
        self.polygon = self._poly_pts.reshape((-1, 2))
        self.lost_frame_grace_period = max(1, int(lost_frame_grace_period))
        self.frame_skip = max(1, int(frame_skip))
        self.entry_cooldown_seconds = max(0.0, float(entry_cooldown_seconds))
        self.hysteresis_margin_px = max(0.0, float(hysteresis_margin_px))
        self.loitering_time_seconds: Optional[float] = (
            float(loitering_time_seconds)
            if (loitering_time_seconds is not None and float(loitering_time_seconds) > 0)
            else None
        )
        default_retention = max(1500, self.effective_grace_period * 10)
        self.state_retention_frames = (
            max(self.effective_grace_period, int(state_retention_frames))
            if state_retention_frames is not None
            else default_retention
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
        """Validates and updates the restricted polygon, resetting active tracking state."""
        self._poly_pts = _normalize_polygon(polygon)
        self.polygon = self._poly_pts.reshape((-1, 2))
        self.reset()

    def prune_inactive_tracks(
        self, current_frame_idx: int, current_time_sec: float
    ) -> int:
        """
        Prunes departed, expired track entries from active per-frame dicts
        (is_inside, last_seen_frame, last_alert_time) so memory and per-frame
        loop cost remain bounded on long streams without losing unique counts.
        """
        pruned = 0
        for tid in list(self.is_inside.keys()):
            if self.is_inside.get(tid, False):
                continue
            last_seen = self.last_seen_frame.get(tid, current_frame_idx)
            if (current_frame_idx - last_seen) > self.state_retention_frames:
                self.is_inside.pop(tid, None)
                self.last_seen_frame.pop(tid, None)
                self._clear_stay_state(tid)
                pruned += 1

        for tid in list(self.last_alert_time.keys()):
            if self.is_inside.get(tid, False):
                continue
            last_alert = self.last_alert_time[tid]
            if (current_time_sec - last_alert) > self.entry_cooldown_seconds:
                self.last_alert_time.pop(tid, None)
                pruned += 1

        return pruned

    def _clear_stay_state(self, track_id: int) -> None:
        """Clears per-visit loitering timer and stay flags when a person leaves."""
        self.entry_time_sec.pop(track_id, None)
        self.current_dwell_sec.pop(track_id, None)
        self.active_loitering_ids.discard(track_id)
        self.loitered_current_stay.discard(track_id)

    @property
    def effective_grace_period(self) -> int:
        """Returns the effective grace period in raw video frames (at least one frame_skip)."""
        return max(self.lost_frame_grace_period, self.frame_skip)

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
        safe_fps = sanitize_fps(fps, default_fps=25.0)
        raw_time_sec = (frame_idx / safe_fps) if safe_fps > 0 else 0.0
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

            # Calculate signed distance using pre-normalized polygon (positive=inside)
            dist = float(
                cv2.pointPolygonTest(
                    self._poly_pts,
                    (float(bottom_center[0]), float(bottom_center[1])),
                    True,
                )
            )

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
        # as long as the elapsed missing raw frames <= effective_grace_period
        # (max of lost_frame_grace_period and frame_skip so frame skipping never drops
        # a track after a single missed processed frame).
        grace_limit = self.effective_grace_period
        for tid, inside in list(self.is_inside.items()):
            if inside and tid not in detected_person_tids:
                frames_missing = frame_idx - self.last_seen_frame.get(tid, frame_idx)
                if frames_missing > grace_limit:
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

        # Periodically prune departed inactive tracks to keep state dicts bounded
        self.prune_inactive_tracks(frame_idx, time_sec)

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


_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_csv_cell(value: Any) -> Any:
    """
    Neutralizes potential spreadsheet formula injection (CWE-1236) on string
    values while leaving numeric types untouched.
    """
    if isinstance(value, str) and value:
        stripped = value.lstrip(" ")
        if value[0] in _CSV_FORMULA_PREFIXES or (
            stripped and stripped[0] in _CSV_FORMULA_PREFIXES
        ):
            return "'" + value
    return value


def sanitize_download_stem(
    filename: Optional[str], default: str = "event_log", max_length: int = 80
) -> str:
    """
    Produces a safe filename stem from a user-supplied upload filename for
    browser download headers.
    """
    raw_stem = Path(filename or "").stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_stem).strip("._-")
    if not cleaned:
        return default
    return cleaned[:max_length]


def _sanitize_for_json(value: Any) -> Any:
    """
    Recursively converts NumPy scalars/arrays, Paths, and non-finite floats
    into strict RFC-8259 JSON-serializable Python values.
    """
    if isinstance(value, dict):
        return {str(k): _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_sanitize_for_json(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _sanitize_for_json(value.tolist())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def export_event_log_csv(events: List[Dict[str, Any]]) -> str:
    """
    Serializes restricted-area and loitering event dictionaries to an RFC-4180 CSV string
    with spreadsheet formula-injection neutralization (CWE-1236).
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
                "event_type": sanitize_csv_cell(ev.get("event_type", "")),
                "track_id": sanitize_csv_cell(ev.get("track_id", "")),
                "timestamp": sanitize_csv_cell(ev.get("timestamp", "")),
                "frame": sanitize_csv_cell(ev.get("frame", "")),
                "time_sec": sanitize_csv_cell(ev.get("time_sec", "")),
                "confidence": sanitize_csv_cell(ev.get("confidence", "")),
                "dwell_sec": sanitize_csv_cell(ev.get("dwell_sec", "")),
                "message": sanitize_csv_cell(ev.get("message", "")),
            }
        )
    return buf.getvalue()


MAX_ALERT_SNAPSHOTS = 10
ALERT_SNAPSHOT_PRIORITY: Dict[str, int] = {
    "LOITERING": 2,
    "RESTRICTED_ENTRY": 1,
}


def get_alert_snapshot_priority(event: Optional[Dict[str, Any]]) -> int:
    """
    Returns numeric snapshot-retention priority for an alert event dict.
    LOITERING (2) > RESTRICTED_ENTRY (1) > other/unknown (0).
    """
    if not isinstance(event, dict):
        return 0
    event_type = str(event.get("event_type", "")).strip().upper()
    return ALERT_SNAPSHOT_PRIORITY.get(event_type, 0)


def _snapshot_dedup_key(event: Dict[str, Any]) -> Tuple[str, Any, Any, str]:
    """Builds a deduplication key for an alert snapshot event."""
    return (
        str(event.get("event_type", "ALERT")).strip().upper(),
        event.get("frame"),
        event.get("track_id"),
        str(event.get("timestamp", "00:00")),
    )


def _is_duplicate_snapshot(
    snapshots: List[Dict[str, Any]],
    event: Dict[str, Any],
) -> bool:
    """Checks whether an identical alert snapshot event is already stored."""
    if event.get("frame") is None or event.get("track_id") is None:
        return False
    target_key = _snapshot_dedup_key(event)
    for snap in snapshots:
        if isinstance(snap, dict) and _snapshot_dedup_key(snap) == target_key:
            return True
    return False


def _next_snapshot_index(snapshots: List[Dict[str, Any]]) -> int:
    """
    Returns a monotonically increasing 1-based filename index so post-eviction
    snapshots keep unique, non-colliding filenames.
    """
    max_index = len(snapshots)
    for snap in snapshots:
        if not isinstance(snap, dict):
            continue
        fname = str(snap.get("filename", ""))
        prefix = fname.split("_", 1)[0]
        if prefix.isdigit():
            max_index = max(max_index, int(prefix))
    return max_index + 1


def _find_eviction_candidate_index(
    snapshots: List[Dict[str, Any]],
    incoming_priority: int,
) -> Optional[int]:
    """
    Finds the oldest stored snapshot whose priority is strictly lower than
    incoming_priority. Returns None if no lower-priority snapshot exists.
    """
    lowest_idx: Optional[int] = None
    lowest_priority: Optional[int] = None
    for idx, snap in enumerate(snapshots):
        snap_priority = get_alert_snapshot_priority(snap)
        if snap_priority >= incoming_priority:
            continue
        if lowest_priority is None or snap_priority < lowest_priority:
            lowest_priority = snap_priority
            lowest_idx = idx
    return lowest_idx


def can_store_alert_snapshot(
    snapshots: List[Dict[str, Any]],
    event: Optional[Dict[str, Any]],
    max_snapshots: int = MAX_ALERT_SNAPSHOTS,
    prioritize_loitering: bool = False,
) -> bool:
    """
    Reports whether append_alert_snapshot would store `event` given current
    `snapshots` capacity and priority retention rules (excluding frame encoding).
    """
    if not isinstance(snapshots, list) or not isinstance(event, dict):
        return False
    cap = max(0, int(max_snapshots))
    if cap <= 0:
        return False
    if prioritize_loitering and _is_duplicate_snapshot(snapshots, event):
        return False
    if len(snapshots) < cap:
        return True
    if not prioritize_loitering:
        return False
    incoming_priority = get_alert_snapshot_priority(event)
    return _find_eviction_candidate_index(snapshots, incoming_priority) is not None


def select_eligible_alert_snapshots(
    snapshots: List[Dict[str, Any]],
    events: Optional[List[Dict[str, Any]]],
    max_snapshots: int = MAX_ALERT_SNAPSHOTS,
    prioritize_loitering: bool = False,
) -> List[Dict[str, Any]]:
    """
    Selects the ordered subset of `events` that can actually be retained in
    `snapshots`, simulating sequential slot usage and priority evictions so
    events displaced after earlier items consume capacity/eviction slots do not
    trigger unnecessary JPEG encoding attempts.
    """
    if not isinstance(snapshots, list) or not events:
        return []
    cap = max(0, int(max_snapshots))
    if cap <= 0:
        return []

    dict_events = [ev for ev in events if isinstance(ev, dict)]
    ordered_events = (
        sorted(dict_events, key=get_alert_snapshot_priority, reverse=True)
        if prioritize_loitering
        else dict_events
    )

    simulated = [
        {
            "event_type": s.get("event_type"),
            "frame": s.get("frame"),
            "track_id": s.get("track_id"),
            "timestamp": s.get("timestamp"),
        }
        if isinstance(s, dict)
        else {}
        for s in snapshots
    ]
    selected: List[Dict[str, Any]] = []
    for ev in ordered_events:
        if not can_store_alert_snapshot(
            simulated,
            ev,
            max_snapshots=cap,
            prioritize_loitering=prioritize_loitering,
        ):
            continue
        if len(simulated) >= cap:
            evict_idx = _find_eviction_candidate_index(
                simulated, get_alert_snapshot_priority(ev)
            )
            if evict_idx is None:
                continue
            simulated.pop(evict_idx)
        simulated.append(
            {
                "event_type": ev.get("event_type", "ALERT"),
                "frame": ev.get("frame"),
                "track_id": ev.get("track_id"),
                "timestamp": ev.get("timestamp", "00:00"),
            }
        )
        selected.append(ev)
    return selected


def build_snapshot_filename(
    event: Optional[Dict[str, Any]],
    index: Optional[int] = None,
    ext: str = "png",
) -> str:
    """
    Constructs a sanitized, descriptive snapshot filename containing alert type,
    timestamp, and tracking ID whenever available.
    """
    ev = event if isinstance(event, dict) else {}
    raw_type = str(ev.get("event_type") or "alert").strip().lower()
    safe_type = re.sub(r"[^a-z0-9_]+", "_", raw_type).strip("_") or "alert"

    raw_ts = str(ev.get("timestamp") or "00-00").strip().replace(":", "-")
    safe_ts = re.sub(r"[^0-9-]+", "", raw_ts).strip("-") or "00-00"

    tid = ev.get("track_id")
    tid_part = f"_id{re.sub(r'[^A-Za-z0-9]+', '', str(tid))}" if tid is not None else ""

    prefix = f"{int(index):02d}_" if (index is not None and int(index) > 0) else ""
    safe_ext = re.sub(r"[^a-z0-9]+", "", str(ext or "png").lower()) or "png"
    return f"{prefix}{safe_type}_{safe_ts}{tid_part}.{safe_ext}"


def encode_frame_jpeg(
    frame_rgb: Optional[np.ndarray],
    quality: int = 85,
) -> Optional[bytes]:
    """
    Compresses an RGB (or grayscale) NumPy image frame into JPEG bytes for
    memory-efficient session storage. Returns None for missing/invalid frames.
    """
    if (
        frame_rgb is None
        or not isinstance(frame_rgb, np.ndarray)
        or frame_rgb.size == 0
        or frame_rgb.ndim not in (2, 3)
    ):
        return None

    try:
        img = frame_rgb
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        if img.ndim == 3:
            if img.shape[2] == 3:
                bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            elif img.shape[2] == 4:
                bgr = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
            else:
                return None
        else:
            bgr = img

        q = max(1, min(100, int(quality)))
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok or buf is None:
            return None
        return buf.tobytes()
    except Exception:
        return None


def jpeg_bytes_to_png_bytes(jpeg_bytes: Optional[bytes]) -> Optional[bytes]:
    """
    Decodes stored JPEG bytes and converts them to PNG bytes for download.
    Returns None cleanly for missing, empty, or corrupted inputs.
    """
    if not jpeg_bytes or not isinstance(jpeg_bytes, (bytes, bytearray)):
        return None
    try:
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        if arr.size == 0:
            return None
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return None
        ok, png_buf = cv2.imencode(".png", bgr)
        if not ok or png_buf is None:
            return None
        return png_buf.tobytes()
    except Exception:
        return None


def append_alert_snapshot(
    snapshots: List[Dict[str, Any]],
    event: Dict[str, Any],
    frame_rgb: Optional[np.ndarray],
    max_snapshots: int = MAX_ALERT_SNAPSHOTS,
    jpeg_quality: int = 85,
    prioritize_loitering: bool = False,
) -> bool:
    """
    Stores a JPEG-compressed snapshot associated with an actual alert event,
    enforcing the maximum snapshot cap (default 10) to bound session memory.
    When prioritize_loitering is True and the buffer is full, an incoming
    higher-priority event (e.g., LOITERING) evicts the oldest lowest-priority
    snapshot (e.g., RESTRICTED_ENTRY) only after JPEG encoding succeeds.
    """
    if not isinstance(snapshots, list) or not isinstance(event, dict):
        return False
    cap = max(0, int(max_snapshots))
    if cap <= 0:
        return False
    if not can_store_alert_snapshot(
        snapshots,
        event,
        max_snapshots=cap,
        prioritize_loitering=prioritize_loitering,
    ):
        return False

    evict_idx: Optional[int] = None
    if len(snapshots) >= cap:
        evict_idx = _find_eviction_candidate_index(
            snapshots, get_alert_snapshot_priority(event)
        )
        if evict_idx is None:
            return False

    jpeg_data = encode_frame_jpeg(frame_rgb, quality=jpeg_quality)
    if jpeg_data is None:
        return False

    snap_index = _next_snapshot_index(snapshots)
    if evict_idx is not None:
        snapshots.pop(evict_idx)

    snapshots.append(
        {
            "event_type": event.get("event_type", "ALERT"),
            "timestamp": event.get("timestamp", "00:00"),
            "frame": event.get("frame", 0),
            "track_id": event.get("track_id"),
            "confidence": event.get("confidence", 0.0),
            "dwell_sec": event.get("dwell_sec"),
            "message": event.get("message", ""),
            "jpeg_bytes": jpeg_data,
            "filename": build_snapshot_filename(event, index=snap_index, ext="png"),
        }
    )
    return True


def build_snapshots_zip(
    snapshots: Optional[List[Dict[str, Any]]],
) -> Optional[bytes]:
    """
    Packages valid stored alert snapshots as PNG images inside an in-memory ZIP
    archive. Returns None if empty or no valid snapshots can be encoded.
    """
    if not snapshots:
        return None

    buf = io.BytesIO()
    used_names: set = set()
    written = 0

    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, snap in enumerate(snapshots, start=1):
            if not isinstance(snap, dict):
                continue
            png_data = jpeg_bytes_to_png_bytes(snap.get("jpeg_bytes"))
            if png_data is None:
                continue

            base_name = snap.get("filename") or build_snapshot_filename(
                snap, index=idx, ext="png"
            )
            if not base_name.lower().endswith(".png"):
                base_name = f"{Path(base_name).stem}.png"
            # Avoid duplicate archive member names
            arc_name = base_name
            suffix_num = 1
            while arc_name in used_names:
                stem = Path(base_name).stem
                arc_name = f"{stem}_{suffix_num}.png"
                suffix_num += 1
            used_names.add(arc_name)
            zf.writestr(arc_name, png_data)
            written += 1

    if written == 0:
        return None
    return buf.getvalue()


def export_event_log_json(
    events: List[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Serializes restricted-area and loitering event records and optional metadata
    to strict RFC-8259 JSON (handling NumPy scalars and non-finite floats safely).
    """
    payload = _sanitize_for_json(
        {
            "metadata": metadata or {},
            "total_events": len(events),
            "events": events,
        }
    )
    return json.dumps(payload, indent=2, allow_nan=False)
