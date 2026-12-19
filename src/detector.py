"""
detector.py - YOLOv8 Object Detection & Multi-Object Tracking Module

This module wraps the Ultralytics YOLOv8 engine for:
1. Object detection on video frames (Milestone 1).
2. Multi-object tracking with ByteTrack (Milestone 2) to assign persistent
   tracking IDs to detected individuals across consecutive frames.

Ethical & Technical Scope:
- Detections and tracking IDs identify standard objects and track trajectories.
- Tracking and boundary entry do NOT determine criminal intent or guilt.
- Restricted-area monitoring is an automated spatial heuristic, not a crime verdict.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from ultralytics import YOLO


class ActivityDetector:
    """Wrapper for YOLOv8 model loading, inference, and ByteTrack tracking."""

    def __init__(
        self,
        model_path: str = "models/yolov8n.pt",
        conf_thresh: float = 0.25,
        device: str = "cpu",
        tracker_conf_thresh: float = 0.10,
        iou_thresh: float = 0.45,
    ):
        """
        Initializes the detector with model configuration.

        Args:
            model_path: Path to the YOLOv8 .pt weights file.
            conf_thresh: Minimum confidence score (0.0 to 1.0) to register a detection.
            device: Computing device ('cpu' or 'cuda').
            tracker_conf_thresh: Low-confidence floor passed to ByteTrack so occluded
                tracks can be associated without leaking unapproved boxes to outputs.
            iou_thresh: IoU threshold for Non-Maximum Suppression.
        """
        self.model_path = model_path
        self.conf_thresh = conf_thresh
        self.device = device
        self.tracker_conf_thresh = max(0.01, min(1.0, float(tracker_conf_thresh)))
        self.iou_thresh = max(0.05, min(1.0, float(iou_thresh)))
        self.model: Optional[YOLO] = None
        self.class_names: Dict[int, str] = {}
        self.last_filtered_result: Any = None

    def load_model(self) -> Tuple[bool, str]:
        """
        Loads the YOLOv8 model weights into memory.

        Returns:
            tuple: (success: bool, message: str)
        """
        try:
            model_file = Path(self.model_path)
            model_file.parent.mkdir(parents=True, exist_ok=True)

            self.model = YOLO(str(model_file))
            self.class_names = (
                self.model.names if hasattr(self.model, "names") else {}
            )
            return True, f"Model successfully loaded from {self.model_path}"
        except Exception as e:
            self.model = None
            return False, f"Failed to load YOLOv8 model: {str(e)}"

    def reset_tracker(self) -> None:
        """
        Resets the internal ByteTrack tracker state so that tracking IDs restart
        cleanly from 1 when starting a new video stream.
        """
        if self.model is not None:
            try:
                if (
                    hasattr(self.model, "predictor")
                    and self.model.predictor is not None
                ):
                    self.model.predictor.trackers = []
            except Exception:
                pass

    def detect_frame(
        self, frame, enable_tracking: bool = False, render: bool = True
    ) -> Tuple[Any, List[Dict[str, Any]], Dict[str, int]]:
        """
        Processes a single video frame with either standard detection (Milestone 1)
        or ByteTrack multi-object tracking (Milestone 2).

        Args:
            frame: A NumPy ndarray representing a BGR image frame.
            enable_tracking: If True, executes ByteTrack tracking to assign IDs.
                            If False, executes standard YOLOv8 detection.
            render: If True, draws bounding boxes/labels onto the returned frame via
                result.plot(). If False, skips plotting to avoid unnecessary per-frame
                rendering overhead and returns the unannotated input frame.

        Returns:
            tuple: (annotated_frame, detections_list, class_counts_dict)
                - annotated_frame: Frame with visual bounding boxes and labels drawn
                  (or input frame if render=False).
                - detections_list: List of dicts with 'box', 'confidence', 'class_id',
                                   'label', and 'track_id'.
                - class_counts_dict: Frequency count of each detected class in this frame.
        """
        if self.model is None:
            raise RuntimeError(
                "Model is not loaded. Call load_model() before detect_frame()."
            )

        detections: List[Dict[str, Any]] = []
        class_counts: Dict[str, int] = {}
        self.last_filtered_result = None

        if frame is None or getattr(frame, "size", 0) == 0:
            return frame, detections, class_counts

        # Execute tracking or standard detection based on mode
        if enable_tracking:
            # Feed low-confidence candidates to ByteTrack so second-stage association
            # can preserve track continuity during partial occlusions.
            tracker_conf = min(float(self.conf_thresh), self.tracker_conf_thresh)
            results = self.model.track(
                source=frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=tracker_conf,
                iou=self.iou_thresh,
                device=self.device,
                verbose=False,
            )
        else:
            results = self.model.predict(
                source=frame,
                conf=self.conf_thresh,
                iou=self.iou_thresh,
                device=self.device,
                verbose=False,
            )

        if not results:
            return frame, detections, class_counts

        result = results[0]

        # Filter out unapproved low-confidence detections (< self.conf_thresh) before
        # rendering or returning detections/counts/alerts.
        boxes = result.boxes
        if enable_tracking and boxes is not None and len(boxes) > 0:
            conf_mask = boxes.conf >= self.conf_thresh
            if not bool(conf_mask.all().item()):
                result = result[conf_mask]
                boxes = result.boxes

        self.last_filtered_result = result

        # Render visual bounding boxes only when requested
        annotated_frame = result.plot() if render else frame
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                xyxy = box.xyxy[0].tolist()
                conf = float(box.conf[0].item())
                cls_id = int(box.cls[0].item())
                label = self.class_names.get(cls_id, f"class_{cls_id}")

                # Safely extract tracking ID if present
                track_id: Optional[int] = None
                if box.id is not None:
                    try:
                        track_id = int(box.id[0].item())
                    except Exception:
                        track_id = None

                detections.append(
                    {
                        "box": [round(coord, 1) for coord in xyxy],
                        "confidence": round(conf, 2),
                        "class_id": cls_id,
                        "label": label,
                        "track_id": track_id,
                    }
                )
                class_counts[label] = class_counts.get(label, 0) + 1

        return annotated_frame, detections, class_counts
