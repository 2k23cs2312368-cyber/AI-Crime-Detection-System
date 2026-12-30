"""
test_phase2a.py - Targeted unit tests for Phase 2A (P0 Critical Fixes).

Covers:
1. Multi-session-safe detector cloning (isolated thresholds, predictor, callbacks, results).
2. Stop button state callbacks, cap.isOpened() checks, and try...finally cap.release() cleanup.
3. frame_skip vs lost_frame_grace_period logic.
4. validate_model_path() and ActivityDetector.load_model() restrictions.
5. sanitize_fps() and NaN/infinite/invalid FPS handling in video properties & tracker.
6. sync_uploaded_video_session() clearing combined_event_log and retrying after failed save.
7. reset_tracker() restarting ByteTrack IDs cleanly (per-tracker and legacy fallback).
"""

import ast
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from ultralytics import YOLO
from ultralytics.trackers.basetrack import BaseTrack

from src.detector import ActivityDetector
from src.utils import (
    RestrictedAreaTracker,
    get_default_polygon_preset,
    get_video_properties,
    sanitize_fps,
    sync_uploaded_video_session,
    validate_model_path,
)


class _DummyUpload:
    def __init__(self, name: str, data: bytes, file_id=None):
        self.name = name
        self._data = data
        self.size = len(data)
        if file_id is not None:
            self.file_id = file_id

    def getbuffer(self):
        return memoryview(self._data)


class TestModelPathValidation(unittest.TestCase):
    def test_rejects_traversal_remote_wrong_ext_and_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = Path(tmpdir) / "models"
            models_dir.mkdir()
            valid_file = models_dir / "yolov8n.pt"
            valid_file.write_bytes(b"placeholder")
            outside_file = Path(tmpdir) / "outside.pt"
            outside_file.write_bytes(b"outside")
            bad_ext_file = models_dir / "model.pkl"
            bad_ext_file.write_bytes(b"pickle")

            # Valid local model inside approved dir
            ok, resolved, err = validate_model_path(
                str(valid_file), allowed_dir=str(models_dir)
            )
            self.assertTrue(ok, err)
            self.assertEqual(resolved, valid_file.resolve())
            self.assertIsNone(err)

            # Path traversal outside allowed dir
            ok, _, _ = validate_model_path(
                str(models_dir / ".." / "outside.pt"), allowed_dir=str(models_dir)
            )
            self.assertFalse(ok)

            # Arbitrary outside absolute path
            ok, _, _ = validate_model_path(
                str(outside_file), allowed_dir=str(models_dir)
            )
            self.assertFalse(ok)

            # Remote URL
            ok, _, _ = validate_model_path(
                "https://example.com/yolov8n.pt", allowed_dir=str(models_dir)
            )
            self.assertFalse(ok)

            # Disallowed extension
            ok, _, _ = validate_model_path(
                str(bad_ext_file), allowed_dir=str(models_dir)
            )
            self.assertFalse(ok)

            # Empty / null byte / missing file
            for bad_input in ["", "   ", "models/evil\x00.pt", str(models_dir / "missing.pt")]:
                ok, _, _ = validate_model_path(bad_input, allowed_dir=str(models_dir))
                self.assertFalse(ok, f"Expected rejection for {bad_input!r}")

    def test_load_model_rejects_unapproved_path_without_creating_dirs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            unauthorized_dir = Path(tmpdir) / "should_not_exist"
            det = ActivityDetector(model_path=str(unauthorized_dir / "evil.pt"))
            ok, msg = det.load_model(allowed_dir=str(Path(tmpdir) / "models"))
            self.assertFalse(ok)
            self.assertIsNone(det.model)
            self.assertIsNotNone(det.load_error)
            self.assertIn("Failed to load", msg)
            self.assertFalse(unauthorized_dir.exists())


class TestMultiSessionDetectorCaching(unittest.TestCase):
    def test_clone_for_session_isolates_mutable_fields_and_yolo_wrapper(self):
        base = ActivityDetector(
            model_path="models/yolov8n.pt",
            conf_thresh=0.45,
            device="cpu",
            tracker_conf_thresh=0.10,
            iou_thresh=0.45,
        )
        fake_yolo = YOLO.__new__(YOLO)
        fake_yolo.predictor = object()
        fake_yolo.overrides = {"task": "detect"}
        fake_yolo.callbacks = {"on_predict_start": []}
        fake_yolo.model = object()
        base.model = fake_yolo
        base.class_names = {0: "person"}
        base.last_filtered_result = "stale"

        s1 = base.clone_for_session()
        s2 = base.clone_for_session()

        self.assertIsNot(s1, s2)
        self.assertIsNot(s1, base)
        self.assertIsNot(s1.model, s2.model)
        self.assertIsNot(s1.model, base.model)
        self.assertIs(s1.model.model, base.model.model)
        self.assertIsNone(s1.model.predictor)
        self.assertIsNone(s2.model.predictor)
        self.assertIsNot(s1.model.overrides, s2.model.overrides)
        self.assertIsNot(s1.model.callbacks, s2.model.callbacks)
        self.assertIsNone(s1.last_filtered_result)

        # Mutating one session does not affect the other or the base detector
        s1.conf_thresh = 0.75
        s1.last_filtered_result = "session1_frame"
        s1.model.predictor = "predictor_1"
        self.assertEqual(s2.conf_thresh, 0.45)
        self.assertIsNone(s2.last_filtered_result)
        self.assertIsNone(s2.model.predictor)
        self.assertEqual(base.conf_thresh, 0.45)


class TestResetTracker(unittest.TestCase):
    def test_reset_tracker_calls_per_tracker_reset_and_clears_predictor(self):
        det = ActivityDetector()
        mock_tracker = MagicMock()
        mock_tracker.reset = MagicMock()
        mock_predictor = MagicMock()
        mock_predictor.trackers = [mock_tracker]
        mock_predictor.vid_path = ["video1.mp4"]
        mock_model = MagicMock()
        mock_model.predictor = mock_predictor
        det.model = mock_model
        det.last_filtered_result = "old_result"

        det.reset_tracker()

        mock_tracker.reset.assert_called_once()
        self.assertEqual(mock_predictor.trackers, [])
        self.assertEqual(mock_predictor.vid_path, [])
        self.assertIsNone(det.last_filtered_result)

    def test_reset_tracker_legacy_fallback_resets_basetrack_count(self):
        det = ActivityDetector()

        class _LegacyTracker:
            pass

        mock_predictor = MagicMock()
        mock_predictor.trackers = [_LegacyTracker()]
        mock_model = MagicMock()
        mock_model.predictor = mock_predictor
        det.model = mock_model

        orig_count = BaseTrack._count
        try:
            BaseTrack._count = 42
            det.reset_tracker()
            self.assertEqual(BaseTrack._count, 0)
            self.assertEqual(mock_predictor.trackers, [])
        finally:
            BaseTrack._count = orig_count


class TestSanitizeFpsAndVideoProperties(unittest.TestCase):
    def test_sanitize_fps_handles_invalid_values(self):
        for bad in [None, float("nan"), float("inf"), float("-inf"), 0, -25.0, "abc", 90000.0, 0.2]:
            self.assertEqual(sanitize_fps(bad, default_fps=25.0), 25.0, f"Failed for {bad!r}")
        self.assertAlmostEqual(sanitize_fps(29.97), 29.97)
        self.assertAlmostEqual(sanitize_fps(30), 30.0)

    def test_get_video_properties_handles_nan_fps_and_releases_cap(self):
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
            video_path = tf.name
        try:
            fake_cap = MagicMock()
            fake_cap.isOpened.return_value = True
            fake_cap.get.side_effect = lambda prop: {
                7: -5,          # CAP_PROP_FRAME_COUNT
                5: float("nan"),  # CAP_PROP_FPS
                3: 640,         # CAP_PROP_FRAME_WIDTH
                4: 480,         # CAP_PROP_FRAME_HEIGHT
            }.get(prop, 0)
            fake_cap.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))

            with patch("src.utils.cv2.VideoCapture", return_value=fake_cap):
                is_valid, props, err = get_video_properties(video_path)

            self.assertTrue(is_valid, err)
            self.assertEqual(props["fps"], 25.0)
            self.assertEqual(props["total_frames"], 0)
            self.assertEqual(props["duration_sec"], 0.0)
            self.assertTrue(math.isfinite(props["duration_sec"]))
            fake_cap.release.assert_called_once()
        finally:
            Path(video_path).unlink(missing_ok=True)

    def test_tracker_update_handles_nan_and_inf_fps(self):
        poly = get_default_polygon_preset("center", 640, 480)
        tracker = RestrictedAreaTracker(poly)
        det = [{"label": "person", "box": [280.0, 150.0, 340.0, 300.0], "confidence": 0.9, "track_id": 1}]
        alerts, is_inside, inside_ids = tracker.update(det, frame_idx=25, fps=float("nan"))
        self.assertEqual(len(alerts), 1)
        self.assertTrue(is_inside)
        self.assertEqual(inside_ids, [1])
        self.assertEqual(alerts[0]["timestamp"], "00:01")


class TestFrameSkipGracePeriod(unittest.TestCase):
    def test_grace_period_respects_frame_skip_floor(self):
        poly = get_default_polygon_preset("center", 640, 480)
        tracker = RestrictedAreaTracker(
            poly,
            lost_frame_grace_period=3,
            entry_cooldown_seconds=5.0,
            hysteresis_margin_px=5.0,
            frame_skip=5,
        )
        self.assertEqual(tracker.effective_grace_period, 5)
        det_inside = [{"label": "person", "box": [280.0, 150.0, 340.0, 300.0], "confidence": 0.9, "track_id": 1}]

        # Frame 5: enters zone
        alerts, is_inside, _ = tracker.update(det_inside, frame_idx=5, fps=25.0)
        self.assertEqual(len(alerts), 1)
        self.assertTrue(is_inside)

        # Frame 10: 1 missed processed frame (5 raw frames) -> must NOT prematurely expire
        _, is_inside, inside_ids = tracker.update([], frame_idx=10, fps=25.0)
        self.assertTrue(is_inside)
        self.assertEqual(inside_ids, [1])

        # Frame 15: 2 missed processed frames (10 raw frames > 5) -> expires cleanly
        _, is_inside, inside_ids = tracker.update([], frame_idx=15, fps=25.0)
        self.assertFalse(is_inside)
        self.assertEqual(inside_ids, [])


class TestSessionSyncBugFixes(unittest.TestCase):
    def test_clears_combined_event_log_and_retries_after_failed_save(self):
        session = {
            "combined_event_log": [{"event_type": "LOITERING"}],
            "is_processing": True,
            "stop_requested": True,
            "processing_status": "stopped",
        }
        up = _DummyUpload("clip.mp4", b"data")

        # Simulate failed save returning None
        with patch("src.utils.save_uploaded_video", return_value=None):
            res = sync_uploaded_video_session(session, up)
        self.assertIsNone(res)
        self.assertNotIn("current_video_sig", session)
        self.assertEqual(session["combined_event_log"], [])
        self.assertFalse(session["is_processing"])
        self.assertFalse(session["stop_requested"])
        self.assertIsNone(session["processing_status"])

        # Subsequent rerun must retry saving instead of staying stuck
        saved_path = sync_uploaded_video_session(session, up)
        self.assertIsNotNone(saved_path)
        self.assertIn("current_video_sig", session)

        # Populate combined_event_log again and clear upload
        session["combined_event_log"] = [{"event_type": "RESTRICTED_ENTRY"}]
        res_clear = sync_uploaded_video_session(session, None)
        self.assertIsNone(res_clear)
        self.assertNotIn("combined_event_log", session)
        self.assertNotIn("is_processing", session)
        self.assertNotIn("stop_requested", session)
        self.assertNotIn("processing_status", session)


class TestAppPhase2AWiring(unittest.TestCase):
    def test_app_has_stop_callbacks_isopened_and_try_finally_cleanup(self):
        app_src = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(app_src)
        self.assertIsNotNone(tree)

        self.assertIn("def _on_start_click", app_src)
        self.assertIn("def _on_stop_click", app_src)
        self.assertIn("on_click=_on_stop_click", app_src)
        self.assertIn("stop_requested", app_src)
        self.assertIn("if not cap.isOpened():", app_src)
        self.assertIn("finally:\n                        cap.release()", app_src)
        self.assertIn("frame_skip=frame_skip", app_src)
        self.assertIn("validate_model_path(", app_src)
        self.assertIn("base_detector.clone_for_session()", app_src)


if __name__ == "__main__":
    unittest.main()
