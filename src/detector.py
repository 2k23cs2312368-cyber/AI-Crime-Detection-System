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

import copy
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class ActivityDetector:
    """Wrapper for YOLOv8 model loading, inference, and ByteTrack tracking."""

    def __init__(
        self,
        model_path: str = "models/yolov8n.pt",
        conf_thresh: float = 0.25,
        device: str = "cpu",
        tracker_conf_thresh: float = 0.10,
        iou_thresh: float = 0.45,
        tracker_config: str = "bytetrack.yaml",
        monitored_classes: Optional[List[str]] = None,
        filter_to_monitored_classes: bool = False,
    ):
        """
        Initializes the detector with model configuration.

        Args:
            model_path: Path to the YOLOv8 .pt weights file.
            conf_thresh: Minimum confidence score (0.0 to 1.0) to register a detection.
            device: Computing device ('cpu', 'cuda', or 'mps').
            tracker_conf_thresh: Low-confidence floor passed to ByteTrack so occluded
                tracks can be associated without leaking unapproved boxes to outputs.
            iou_thresh: IoU threshold for Non-Maximum Suppression.
            tracker_config: Path or Ultralytics name for the tracker YAML config.
            monitored_classes: Optional list of class names from config.yaml.
            filter_to_monitored_classes: When True and monitored_classes is non-empty,
                restricts inference outputs to those class IDs.
        """
        self.model_path = model_path
        self.conf_thresh = conf_thresh
        self.device = device
        self.tracker_conf_thresh = max(0.01, min(1.0, float(tracker_conf_thresh)))
        self.iou_thresh = max(0.05, min(1.0, float(iou_thresh)))
        self.tracker_config = str(tracker_config or "bytetrack.yaml").strip() or "bytetrack.yaml"
        self.monitored_classes: Optional[List[str]] = (
            [str(c).strip().lower() for c in monitored_classes if str(c).strip()]
            if monitored_classes
            else None
        )
        self.filter_to_monitored_classes = bool(filter_to_monitored_classes)
        self.model: Optional[YOLO] = None
        self.class_names: Dict[int, str] = {}
        self.last_filtered_result: Any = None
        self.load_error: Optional[str] = None

    def load_model(self, allowed_dir: str = "models") -> Tuple[bool, str]:
        """
        Loads the YOLOv8 model weights into memory after validating that the
        requested path resolves inside the approved model directory.

        Args:
            allowed_dir: Directory containing approved model weights.

        Returns:
            tuple: (success: bool, message: str)
        """
        from src.utils import validate_model_path

        is_valid, validated_path, error_msg = validate_model_path(
            self.model_path, allowed_dir=allowed_dir
        )
        if not is_valid or validated_path is None:
            self.model = None
            self.load_error = error_msg or "Invalid model path."
            return False, f"Failed to load YOLOv8 model: {self.load_error}"

        try:
            self.model = YOLO(str(validated_path))
            # Fuse Conv+BN layers once on the base model so shared weights stay
            # read-only when cloned across concurrent sessions.
            if hasattr(self.model, "fuse"):
                try:
                    self.model.fuse()
                except Exception as fuse_err:
                    logger.warning("Skipping model.fuse() during load: %s", fuse_err)
            self.class_names = (
                dict(self.model.names) if hasattr(self.model, "names") else {}
            )
            self.load_error = None
            return True, f"Model successfully loaded from {validated_path}"
        except Exception as e:
            self.model = None
            self.load_error = str(e)
            return False, f"Failed to load YOLOv8 model: {str(e)}"

    def clone_for_session(self) -> "ActivityDetector":
        """
        Creates an isolated per-session ActivityDetector that shares read-only
        loaded weights while owning independent mutable configuration, tracker
        state, predictor instances, and last_filtered_result.
        """
        cloned = ActivityDetector(
            model_path=self.model_path,
            conf_thresh=self.conf_thresh,
            device=self.device,
            tracker_conf_thresh=self.tracker_conf_thresh,
            iou_thresh=self.iou_thresh,
            tracker_config=self.tracker_config,
            monitored_classes=list(self.monitored_classes) if self.monitored_classes else None,
            filter_to_monitored_classes=self.filter_to_monitored_classes,
        )
        cloned.class_names = dict(self.class_names)
        cloned.last_filtered_result = None
        cloned.load_error = self.load_error

        if self.model is not None:
            if isinstance(self.model, YOLO):
                model_copy = copy.copy(self.model)
                model_copy.predictor = None
                if hasattr(self.model, "overrides") and isinstance(
                    self.model.overrides, dict
                ):
                    model_copy.overrides = dict(self.model.overrides)
                try:
                    from ultralytics.utils import callbacks as ul_callbacks

                    model_copy.callbacks = ul_callbacks.get_default_callbacks()
                except Exception as cb_err:
                    logger.warning(
                        "Failed to clone default Ultralytics callbacks: %s", cb_err
                    )
                cloned.model = model_copy
            else:
                cloned.model = self.model

        return cloned

    def reset_tracker(self) -> None:
        """
        Resets the internal ByteTrack tracker state so that tracking IDs restart
        cleanly from 1 when starting a new video stream.
        """
        self.last_filtered_result = None
        if self.model is None:
            return

        predictor = getattr(self.model, "predictor", None)
        if predictor is None:
            return

        needs_global_reset = False
        try:
            trackers = getattr(predictor, "trackers", None) or []
            for tracker in trackers:
                if hasattr(tracker, "reset") and callable(tracker.reset):
                    tracker.reset()
                elif hasattr(tracker, "reset_id") and callable(tracker.reset_id):
                    tracker.reset_id()
                else:
                    needs_global_reset = True

            predictor.trackers = []
            if hasattr(predictor, "vid_path"):
                predictor.vid_path = []

            # Fallback only for older Ultralytics versions lacking per-tracker IDs.
            if needs_global_reset:
                try:
                    from ultralytics.trackers.basetrack import BaseTrack

                    BaseTrack.reset_id()
                except Exception as bt_err:
                    logger.warning(
                        "Unable to reset BaseTrack global ID counter: %s", bt_err
                    )
        except Exception as err:
            logger.warning("Failed to reset tracker state cleanly: %s", err)

    def _resolve_monitored_class_ids(self) -> Optional[List[int]]:
        """Maps configured monitored_classes names to model class IDs when filtering is enabled."""
        if not self.filter_to_monitored_classes or not self.monitored_classes:
            return None
        allowed = set(self.monitored_classes)
        class_ids = [
            int(cid)
            for cid, name in self.class_names.items()
            if str(name).strip().lower() in allowed
        ]
        return class_ids if class_ids else None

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
        class_ids = self._resolve_monitored_class_ids()
        common_kwargs: Dict[str, Any] = {
            "source": frame,
            "iou": self.iou_thresh,
            "device": self.device,
            "verbose": False,
        }
        if class_ids is not None:
            common_kwargs["classes"] = class_ids

        if enable_tracking:
            # Feed low-confidence candidates to ByteTrack so second-stage association
            # can preserve track continuity during partial occlusions.
            tracker_conf = min(float(self.conf_thresh), self.tracker_conf_thresh)
            results = self.model.track(
                persist=True,
                tracker=self.tracker_config,
                conf=tracker_conf,
                **common_kwargs,
            )
        else:
            results = self.model.predict(
                conf=self.conf_thresh,
                **common_kwargs,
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
