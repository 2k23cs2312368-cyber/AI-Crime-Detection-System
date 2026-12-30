"""
test_milestone3.py - Validation tests for incremental improvement phases and Milestone 3.
"""

import ast
import csv
import io
import json
import os
import sys
from pathlib import Path
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import streamlit as st
import torch
from ultralytics.engine.results import Results

from src.detector import ActivityDetector
from src.utils import (
    RestrictedAreaTracker,
    cleanup_all_tracked_temp_files,
    cleanup_temp_file,
    export_event_log_csv,
    export_event_log_json,
    get_default_polygon_preset,
    get_uploaded_file_signature,
    load_config,
    resize_frame_aspect,
    resolve_device,
    save_uploaded_video,
    scale_detections,
    sync_uploaded_video_session,
)


class _DummyUpload:
    """Mimics Streamlit UploadedFile for unit testing temp-file lifecycle."""

    def __init__(self, name: str, data: bytes, file_id=None):
        self.name = name
        self._data = data
        self.size = len(data)
        if file_id is not None:
            self.file_id = file_id

    def getbuffer(self):
        return memoryview(self._data)


class TestTempVideoCleanup(unittest.TestCase):
    def test_replace_same_filename_and_clear_cleans_up_temp_files(self):
        session = {}
        up1 = _DummyUpload("cctv.mp4", b"video-bytes-one")
        path1 = sync_uploaded_video_session(session, up1)
        self.assertIsNotNone(path1)
        self.assertTrue(os.path.exists(path1))

        # Re-running with identical upload must NOT delete active temp file
        path1_rerun = sync_uploaded_video_session(session, up1)
        self.assertEqual(path1_rerun, path1)
        self.assertTrue(os.path.exists(path1))

        # Different content with the SAME filename must replace & delete path1
        up2 = _DummyUpload("cctv.mp4", b"video-bytes-two-different")
        self.assertNotEqual(
            get_uploaded_file_signature(up1),
            get_uploaded_file_signature(up2),
        )
        path2 = sync_uploaded_video_session(session, up2)
        self.assertIsNotNone(path2)
        self.assertNotEqual(path2, path1)
        self.assertFalse(os.path.exists(path1))
        self.assertTrue(os.path.exists(path2))

        # Same-name + same-bytes but distinct Streamlit file_id must also replace
        up3 = _DummyUpload("cctv.mp4", b"video-bytes-two-different", file_id="upload-id-3")
        path3 = sync_uploaded_video_session(session, up3)
        self.assertNotEqual(path3, path2)
        self.assertFalse(os.path.exists(path2))
        self.assertTrue(os.path.exists(path3))

        # Clearing uploader (None) removes path3 and clears session state
        res_none = sync_uploaded_video_session(session, None)
        self.assertIsNone(res_none)
        self.assertFalse(os.path.exists(path3))
        self.assertNotIn("saved_video_path", session)

    def test_cleanup_all_tracked_temp_files(self):
        up = _DummyUpload("sample.mp4", b"dummy-content")
        path = save_uploaded_video(up)
        self.assertTrue(os.path.exists(path))
        removed = cleanup_all_tracked_temp_files()
        self.assertGreaterEqual(removed, 1)
        self.assertFalse(os.path.exists(path))
        self.assertTrue(cleanup_temp_file(path))


class TestYOLOCacheOptimization(unittest.TestCase):
    def test_get_cached_detector_excludes_conf_from_cache_key(self):
        """Verify app.py's get_cached_detector signature does not include conf."""
        app_src = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(app_src)
        fn_node = next(
            (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_cached_detector"),
            None,
        )
        self.assertIsNotNone(fn_node)
        arg_names = [a.arg for a in fn_node.args.args]
        self.assertEqual(arg_names, ["weights_path", "device", "tracker_conf"])
        self.assertNotIn("conf", arg_names)
        self.assertNotIn("conf_thresh", arg_names)

    def test_changing_conf_threshold_does_not_reload_weights(self):
        """Changing runtime confidence threshold reuses cached detector without reloading."""
        load_calls = 0

        @st.cache_resource
        def cached_loader(weights_path: str, device: str, tracker_conf: float):
            nonlocal load_calls
            load_calls += 1
            det = ActivityDetector(
                model_path=weights_path, device=device, tracker_conf_thresh=tracker_conf
            )
            det.model = object()  # simulate loaded weights without disk I/O
            return det

        cached_loader.clear()
        d1 = cached_loader("models/yolov8n.pt", resolve_device("cpu"), 0.10)
        d1.conf_thresh = 0.25

        # Simulated slider drag to 0.50 -> same resource key, zero extra load calls
        d2 = cached_loader("models/yolov8n.pt", resolve_device("cpu"), 0.10)
        d2.conf_thresh = 0.50

        self.assertIs(d1, d2)
        self.assertEqual(load_calls, 1)
        self.assertEqual(d2.conf_thresh, 0.50)

        # Changing weights path triggers a new load
        d3 = cached_loader("models/yolov8s.pt", resolve_device("cpu"), 0.10)
        self.assertIsNot(d3, d1)
        self.assertEqual(load_calls, 2)
        cached_loader.clear()


class TestBlackFrameOptimization(unittest.TestCase):
    def test_black_frame_check_occurs_after_frame_skip(self):
        """Verify black-frame check appears after frame_skip gate & processed_count increment via AST."""
        app_src = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(app_src)

        while_nodes = [
            node for node in ast.walk(tree) if isinstance(node, ast.While)
        ]
        self.assertTrue(while_nodes, "Expected main frame processing while loop in app.py")

        body_stmts = while_nodes[0].body
        skip_idx = None
        processed_idx = None
        black_idx = None

        for idx, stmt in enumerate(body_stmts):
            src_seg = ast.unparse(stmt)
            if (
                isinstance(stmt, ast.If)
                and "frame_count % frame_skip != 0" in src_seg
                and any(isinstance(s, ast.Continue) for s in stmt.body)
            ):
                skip_idx = idx
            elif isinstance(stmt, ast.AugAssign) and "processed_count += 1" in src_seg:
                processed_idx = idx
            elif isinstance(stmt, ast.If) and "frame.max() == 0" in src_seg:
                black_idx = idx

        self.assertIsNotNone(skip_idx, "frame_skip continue gate not found in while loop")
        self.assertIsNotNone(processed_idx, "processed_count += 1 not found in while loop")
        self.assertIsNotNone(black_idx, "frame.max() == 0 check not found in while loop")
        self.assertGreater(processed_idx, skip_idx)
        self.assertGreater(black_idx, processed_idx)


class _StubModel:
    def __init__(self, boxes_tensor: torch.Tensor):
        self.boxes_tensor = boxes_tensor
        self.names = {0: "person"}
        self.last_kwargs = None

    def track(self, **kwargs):
        self.last_kwargs = kwargs
        return [Results(orig_img=kwargs["source"], path="", names=self.names, boxes=self.boxes_tensor)]


class TestMilestone3ConfigAndResize(unittest.TestCase):
    def test_config_fields_and_iou_passthrough(self):
        cfg = load_config(str(PROJECT_ROOT / "configs" / "config.yaml"))
        self.assertIn("system", cfg)
        self.assertIn("video", cfg)
        self.assertIn("suspicious_rules", cfg)
        self.assertEqual(cfg["system"]["iou_threshold"], 0.45)
        self.assertEqual(cfg["system"]["confidence_threshold"], 0.45)
        self.assertEqual(cfg["video"]["target_width"], 640)
        self.assertEqual(cfg["video"]["target_height"], 480)
        self.assertEqual(cfg["suspicious_rules"]["loitering_time_seconds"], 15)

        det = ActivityDetector(
            conf_thresh=cfg["system"]["confidence_threshold"],
            device=resolve_device(cfg["system"]["device"]),
            iou_thresh=cfg["system"]["iou_threshold"],
        )
        boxes = torch.tensor([[100.0, 50.0, 150.0, 200.0, 1.0, 0.85, 0.0]], dtype=torch.float32)
        stub = _StubModel(boxes)
        det.model = stub
        det.class_names = stub.names

        hd_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        resized, _, _ = resize_frame_aspect(
            hd_frame,
            target_width=cfg["video"]["target_width"],
            target_height=cfg["video"]["target_height"],
        )
        self.assertEqual(resized.shape[:2], (360, 640))

        _, detections, _ = det.detect_frame(resized, enable_tracking=True, render=False)
        self.assertEqual(stub.last_kwargs["iou"], 0.45)
        scaled = scale_detections(detections, 1920 / 640.0, 1080 / 360.0)
        self.assertEqual(scaled[0]["box"], [300.0, 150.0, 450.0, 600.0])


class TestLoiteringDetection(unittest.TestCase):
    def test_loitering_threshold_grace_period_dedup_and_reset(self):
        poly = get_default_polygon_preset("center", 640, 480)
        tracker = RestrictedAreaTracker(
            polygon=poly,
            lost_frame_grace_period=20,
            entry_cooldown_seconds=10.0,
            hysteresis_margin_px=10.0,
            loitering_time_seconds=15.0,
        )
        fps = 25.0
        det_inside = [{
            "label": "person",
            "box": [280.0, 150.0, 340.0, 300.0],
            "confidence": 0.90,
            "track_id": 11,
        }]
        det_outside = [{
            "label": "person",
            "box": [20.0, 20.0, 60.0, 80.0],
            "confidence": 0.90,
            "track_id": 11,
        }]

        # t=0.0s (frame 0): enters restricted zone
        alerts, _, _ = tracker.update(det_inside, frame_idx=0, fps=fps)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(tracker.total_entries_count, 1)
        self.assertEqual(tracker.total_loitering_alerts_count, 0)

        # t=5.0s (frame 125): brief occlusion of 10 frames (<= 20 grace period) must preserve timer
        tracker.update(det_inside, frame_idx=125, fps=fps)
        for missing_f in range(127, 136, 2):
            tracker.update([], frame_idx=missing_f, fps=fps)
        self.assertIn(11, tracker.entry_time_sec)
        self.assertEqual(tracker.entry_time_sec[11], 0.0)

        # t=14.0s (frame 350): below 15s threshold -> no loitering yet
        tracker.update(det_inside, frame_idx=350, fps=fps)
        self.assertEqual(tracker.total_loitering_alerts_count, 0)
        self.assertEqual(tracker.new_loitering_alerts, [])

        # t=15.0s (frame 375): reaches 15.0s -> 1 loitering alert generated
        tracker.update(det_inside, frame_idx=375, fps=fps)
        self.assertEqual(tracker.total_loitering_alerts_count, 1)
        self.assertEqual(len(tracker.new_loitering_alerts), 1)
        self.assertEqual(tracker.loitering_log[0]["event_type"], "LOITERING")
        self.assertEqual(tracker.loitering_log[0]["track_id"], 11)
        self.assertEqual(tracker.loitering_log[0]["dwell_sec"], 15.0)
        # Entry log / count must NOT be polluted by loitering events
        self.assertEqual(tracker.total_entries_count, 1)

        # t=20.0s (frame 500): still inside continuously -> NO duplicate loitering alert
        tracker.update(det_inside, frame_idx=500, fps=fps)
        self.assertEqual(tracker.total_loitering_alerts_count, 1)
        self.assertEqual(tracker.new_loitering_alerts, [])

        # t=22.0s (frame 550): exits zone -> stay state resets cleanly
        tracker.update(det_outside, frame_idx=550, fps=fps)
        self.assertNotIn(11, tracker.entry_time_sec)
        self.assertNotIn(11, tracker.active_loitering_ids)
        self.assertNotIn(11, tracker.loitered_current_stay)

        # t=35.0s (frame 875): re-enters after cooldown; stays 15s until t=50.0s (frame 1250) -> 2nd loitering event
        tracker.update(det_inside, frame_idx=875, fps=fps)
        self.assertEqual(tracker.total_entries_count, 2)
        tracker.update(det_inside, frame_idx=1250, fps=fps)
        self.assertEqual(tracker.total_loitering_alerts_count, 2)
        self.assertEqual(tracker.unique_loitering_count, 1)

        # Grace period expiration also resets loitering timer
        for f in range(1252, 1280, 2):
            tracker.update([], frame_idx=f, fps=fps)
        self.assertNotIn(11, tracker.entry_time_sec)
        self.assertNotIn(11, tracker.active_loitering_ids)


class TestEventExport(unittest.TestCase):
    def test_csv_and_json_export_roundtrip(self):
        poly = get_default_polygon_preset("center", 640, 480)
        tracker = RestrictedAreaTracker(poly, loitering_time_seconds=15.0)
        det = [{
            "label": "person",
            "box": [280.0, 150.0, 340.0, 300.0],
            "confidence": 0.88,
            "track_id": 4,
        }]
        tracker.update(det, frame_idx=0, fps=25.0)
        tracker.update(det, frame_idx=375, fps=25.0)

        combined = tracker.get_combined_event_log()
        self.assertEqual(len(combined), 2)
        self.assertEqual(combined[0]["event_type"], "RESTRICTED_ENTRY")
        self.assertEqual(combined[1]["event_type"], "LOITERING")

        csv_text = export_event_log_csv(combined)
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["event_type"], "RESTRICTED_ENTRY")
        self.assertEqual(rows[0]["track_id"], "4")
        self.assertEqual(rows[0]["frame"], "0")
        self.assertEqual(rows[1]["event_type"], "LOITERING")
        self.assertEqual(rows[1]["frame"], "375")
        self.assertEqual(rows[1]["dwell_sec"], "15.0")

        json_text = export_event_log_json(combined, metadata={"video_name": "crowd.mp4"})
        parsed = json.loads(json_text)
        self.assertEqual(parsed["metadata"]["video_name"], "crowd.mp4")
        self.assertEqual(parsed["total_events"], 2)
        self.assertEqual(parsed["events"][0]["event_type"], "RESTRICTED_ENTRY")
        self.assertEqual(parsed["events"][1]["event_type"], "LOITERING")


if __name__ == "__main__":
    unittest.main()
