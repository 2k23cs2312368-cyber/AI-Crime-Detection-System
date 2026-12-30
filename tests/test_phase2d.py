"""
test_phase2d.py - Phase 2D reliability, integration smoke, and Streamlit AppTest suite.

Covers:
1. ActivityDetector.load_model() edge cases (missing, invalid ext, traversal, corrupt, valid).
2. get_video_properties() with real synthetic videos, corrupt/missing files, unreadable frames,
   and invalid FPS values.
3. frame_skip x lost_frame_grace_period interaction matrix & loitering timer continuity.
4. Extended custom polygon validation edge cases.
5. One reproducible real YOLOv8n + ByteTrack smoke test (skipped cleanly if weights absent; no downloads).
6. Streamlit AppTest verification of initial load, branding, invalid model_path, and custom zone UI.
"""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from src.detector import ActivityDetector
from src.utils import (
    RestrictedAreaTracker,
    get_default_polygon_preset,
    get_video_properties,
    parse_custom_polygon,
    resolve_tracker_config,
)

MODEL_WEIGHTS_PATH = PROJECT_ROOT / "models" / "yolov8n.pt"


def _write_synthetic_video(
    path: Path, num_frames: int = 8, width: int = 160, height: int = 120, fps: float = 10.0, fill: int = 0
) -> bool:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        writer.release()
        return False
    try:
        frame = np.full((height, width, 3), fill, dtype=np.uint8)
        for idx in range(num_frames):
            f = frame.copy()
            if fill > 0:
                cv2.rectangle(f, (10 + idx * 4, 20), (40 + idx * 4, 80), (255, 255, 255), -1)
            writer.write(f)
    finally:
        writer.release()
    return path.exists() and path.stat().st_size > 0


class TestLoadModelComprehensive(unittest.TestCase):
    def test_missing_wrong_ext_and_corrupt_weights(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            models_dir = Path(tmpdir) / "models"
            models_dir.mkdir()

            # Missing weights
            det_missing = ActivityDetector(model_path=str(models_dir / "absent.pt"))
            ok, msg = det_missing.load_model(allowed_dir=str(models_dir))
            self.assertFalse(ok)
            self.assertIsNone(det_missing.model)
            self.assertIn("not found", msg.lower())

            # Wrong extension (.txt / .onnx)
            for bad_name in ("notes.txt", "model.onnx"):
                p = models_dir / bad_name
                p.write_bytes(b"data")
                det_ext = ActivityDetector(model_path=str(p))
                ok, _ = det_ext.load_model(allowed_dir=str(models_dir))
                self.assertFalse(ok)
                self.assertIsNone(det_ext.model)

            # Corrupt .pt file inside approved dir
            corrupt_pt = models_dir / "corrupt.pt"
            corrupt_pt.write_bytes(b"not a real pytorch checkpoint")
            det_corrupt = ActivityDetector(model_path=str(corrupt_pt))
            ok, msg = det_corrupt.load_model(allowed_dir=str(models_dir))
            self.assertFalse(ok)
            self.assertIsNone(det_corrupt.model)
            self.assertIsNotNone(det_corrupt.load_error)
            self.assertIn("Failed to load", msg)

    @unittest.skipUnless(MODEL_WEIGHTS_PATH.is_file(), "models/yolov8n.pt not present locally")
    def test_load_model_valid_local_weights(self):
        det = ActivityDetector(model_path=str(MODEL_WEIGHTS_PATH), device="cpu")
        ok, msg = det.load_model(allowed_dir=str(MODEL_WEIGHTS_PATH.parent))
        self.assertTrue(ok, msg)
        self.assertIsNotNone(det.model)
        self.assertIsNone(det.load_error)
        self.assertIn(0, det.class_names)


class TestGetVideoPropertiesComprehensive(unittest.TestCase):
    def test_missing_corrupt_and_unreadable_frame(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ok, props, err = get_video_properties(str(tmp / "does_not_exist.mp4"))
            self.assertFalse(ok)
            self.assertEqual(props, {})
            self.assertTrue(err)

            corrupt = tmp / "corrupt.mp4"
            corrupt.write_bytes(b"corrupt non-video bytes")
            ok, props, err = get_video_properties(str(corrupt))
            self.assertFalse(ok)
            self.assertEqual(props, {})
            self.assertTrue(err)

            # Valid file path, mocked unreadable first frame -> returns False and releases cap
            dummy = tmp / "unreadable.mp4"
            dummy.write_bytes(b"placeholder")
            fake_cap = MagicMock()
            fake_cap.isOpened.return_value = True
            fake_cap.get.side_effect = lambda prop: {7: 10, 5: 25.0, 3: 320, 4: 240}.get(prop, 0)
            fake_cap.read.return_value = (False, None)
            with patch("src.utils.cv2.VideoCapture", return_value=fake_cap):
                ok, props, err = get_video_properties(str(dummy))
            self.assertFalse(ok)
            self.assertEqual(props, {})
            self.assertIn("decode", err.lower())
            fake_cap.release.assert_called_once()

    def test_synthetic_black_and_bright_videos(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            black_path = tmp / "black.mp4"
            bright_path = tmp / "bright.mp4"

            if not _write_synthetic_video(black_path, fill=0):
                self.skipTest("OpenCV mp4v codec unavailable in this environment")
            if not _write_synthetic_video(bright_path, fill=120):
                self.skipTest("OpenCV mp4v codec unavailable in this environment")

            ok_b, props_b, err_b = get_video_properties(str(black_path))
            self.assertTrue(ok_b, err_b)
            self.assertEqual(props_b["width"], 160)
            self.assertEqual(props_b["height"], 120)
            self.assertTrue(props_b["is_black"])
            self.assertEqual(props_b["sample_brightness"], 0.0)

            ok_l, props_l, err_l = get_video_properties(str(bright_path))
            self.assertTrue(ok_l, err_l)
            self.assertFalse(props_l["is_black"])
            self.assertGreater(props_l["sample_brightness"], 50.0)
            self.assertGreaterEqual(props_l["total_frames"], 1)

    def test_invalid_fps_variants_fallback_cleanly(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dummy = Path(tmpdir) / "fps.mp4"
            dummy.write_bytes(b"placeholder")
            for bad_fps in (float("nan"), float("inf"), float("-inf"), 0.0, -30.0, 90000.0):
                fake_cap = MagicMock()
                fake_cap.isOpened.return_value = True
                fake_cap.get.side_effect = lambda prop, f=bad_fps: {
                    7: 50,
                    5: f,
                    3: 640,
                    4: 480,
                }.get(prop, 0)
                fake_cap.read.return_value = (True, np.full((480, 640, 3), 20, dtype=np.uint8))
                with patch("src.utils.cv2.VideoCapture", return_value=fake_cap):
                    ok, props, err = get_video_properties(str(dummy))
                self.assertTrue(ok, err)
                self.assertEqual(props["fps"], 25.0)
                self.assertEqual(props["duration_sec"], 2.0)
                fake_cap.release.assert_called_once()


class TestFrameSkipGracePeriodMatrix(unittest.TestCase):
    def test_grace_period_and_loitering_across_frame_skips(self):
        poly = get_default_polygon_preset("center", 640, 480)
        det_inside = [{"label": "person", "box": [280.0, 150.0, 340.0, 300.0], "confidence": 0.9, "track_id": 1}]

        cases = [
            (1, 5),
            (2, 5),
            (3, 2),
            (5, 3),
            (5, 20),
        ]
        for frame_skip, grace_period in cases:
            with self.subTest(frame_skip=frame_skip, grace_period=grace_period):
                tracker = RestrictedAreaTracker(
                    poly,
                    lost_frame_grace_period=grace_period,
                    entry_cooldown_seconds=10.0,
                    hysteresis_margin_px=5.0,
                    loitering_time_seconds=2.0,
                    frame_skip=frame_skip,
                )
                effective = max(grace_period, frame_skip)
                self.assertEqual(tracker.effective_grace_period, effective)

                # Enters on first processed frame
                alerts, is_inside, _ = tracker.update(det_inside, frame_idx=frame_skip, fps=25.0)
                self.assertEqual(len(alerts), 1)
                self.assertTrue(is_inside)

                # Single missed processed frame must always be preserved
                _, is_inside_one_miss, _ = tracker.update([], frame_idx=frame_skip * 2, fps=25.0)
                self.assertTrue(is_inside_one_miss)

                # Advance past effective grace period -> must expire and clear loitering timer
                expire_frame = frame_skip + effective + frame_skip
                _, is_inside_expired, _ = tracker.update([], frame_idx=expire_frame, fps=25.0)
                self.assertFalse(is_inside_expired)
                self.assertNotIn(1, tracker.entry_time_sec)


class TestCustomPolygonValidationExtended(unittest.TestCase):
    def test_boundary_max_vertices_and_dimension_checks(self):
        # Valid triangle touching exact normalized bounds [0.0, 1.0]
        ok, poly, err = parse_custom_polygon("[[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]]", 640, 480)
        self.assertTrue(ok, err)
        self.assertEqual(poly.shape, (3, 2))

        # Invalid frame dimensions
        for w, h in ((0, 480), (640, -10), (0, 0)):
            ok, _, _ = parse_custom_polygon("[[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]]", w, h)
            self.assertFalse(ok)

        # Exceeds max_vertices
        too_many = "[" + ", ".join(f"[{0.1 + (i % 5) * 0.1:.2f}, {0.1 + (i // 5) * 0.02:.2f}]" for i in range(105)) + "]"
        ok, _, err = parse_custom_polygon(too_many, 640, 480, max_vertices=100)
        self.assertFalse(ok)
        self.assertIn("too many", err.lower())

        # Collapsed duplicate vertices (zero area)
        ok, _, err = parse_custom_polygon("[[0.2, 0.2], [0.2, 0.2], [0.2, 0.2]]", 640, 480)
        self.assertFalse(ok)
        self.assertIn("zero area", err.lower())


class TestRealYOLOv8nByteTrackSmoke(unittest.TestCase):
    @unittest.skipUnless(MODEL_WEIGHTS_PATH.is_file(), "models/yolov8n.pt not present locally")
    def test_yolov8n_bytetrack_end_to_end_smoke(self):
        local_bt = resolve_tracker_config("configs/bytetrack.yaml")
        base_detector = ActivityDetector(
            model_path=str(MODEL_WEIGHTS_PATH),
            conf_thresh=0.25,
            device="cpu",
            tracker_conf_thresh=0.10,
            iou_thresh=0.45,
            tracker_config=local_bt,
        )
        ok, msg = base_detector.load_model(allowed_dir=str(MODEL_WEIGHTS_PATH.parent))
        self.assertTrue(ok, msg)

        session_a = base_detector.clone_for_session()
        session_b = base_detector.clone_for_session()

        # Deterministic synthetic frames (no external media or downloads)
        for step in range(3):
            frame = np.full((320, 320, 3), 40, dtype=np.uint8)
            cv2.rectangle(frame, (80 + step * 10, 60), (140 + step * 10, 260), (220, 220, 220), -1)
            annotated, detections, class_counts = session_a.detect_frame(
                frame, enable_tracking=True, render=False
            )
            self.assertIs(annotated, frame)
            self.assertIsInstance(detections, list)
            self.assertIsInstance(class_counts, dict)
            for det in detections:
                self.assertEqual(len(det["box"]), 4)
                self.assertGreaterEqual(det["confidence"], 0.25)
                self.assertIn("label", det)
                self.assertIn("track_id", det)

        # Base and sibling clone predictors must remain isolated
        self.assertIsNotNone(session_a.model.predictor)
        self.assertIsNone(session_b.model.predictor)
        self.assertIsNone(base_detector.model.predictor)

        # Tracker reset clears active trackers cleanly
        session_a.reset_tracker()
        self.assertEqual(session_a.model.predictor.trackers, [])
        self.assertIsNone(session_a.last_filtered_result)


class TestStreamlitAppTest(unittest.TestCase):
    def test_app_loads_validates_model_and_custom_polygon_ui(self):
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError as exc:
            self.skipTest(f"Streamlit AppTest unavailable: {exc}")

        if not MODEL_WEIGHTS_PATH.is_file():
            self.skipTest("models/yolov8n.pt not present locally for AppTest startup")

        app_path = str(PROJECT_ROOT / "app.py")
        at = AppTest.from_file(app_path, default_timeout=30)
        at.run()

        self.assertEqual(len(at.exception), 0, f"AppTest raised exception: {at.exception}")
        self.assertTrue(len(at.title) >= 1)
        self.assertIn("Crime", at.title[0].value)
        combined_text = " ".join(
            [t.value for t in at.title] + [s.value for s in at.subheader]
        )
        self.assertNotIn("Milestone 2", combined_text)

        # Verify sidebar controls render properly
        self.assertTrue(len(at.sidebar.text_input) >= 1)
        self.assertTrue(len(at.sidebar.slider) >= 1)
        self.assertTrue(len(at.sidebar.checkbox) >= 1)

        # Selecting Custom Polygon Coordinates reveals the JSON vertices text_area
        zone_select = next(
            sb for sb in at.sidebar.selectbox if "Restricted Area Zone Preset" in sb.label
        )
        zone_select.select("Custom Polygon Coordinates").run()
        self.assertEqual(len(at.exception), 0)
        self.assertTrue(
            any("Custom Normalized Vertices" in ta.label for ta in at.sidebar.text_area)
        )

        # Entering an unapproved traversal path triggers st.error and stops cleanly
        model_input = next(
            ti for ti in at.sidebar.text_input if "Model Weights Path" in ti.label
        )
        model_input.input("../unauthorized.pt").run()
        self.assertEqual(len(at.exception), 0)
        self.assertTrue(
            any("Invalid model path" in err.value for err in at.error),
            f"Expected invalid model path error, got: {[e.value for e in at.error]}",
        )


if __name__ == "__main__":
    unittest.main()
