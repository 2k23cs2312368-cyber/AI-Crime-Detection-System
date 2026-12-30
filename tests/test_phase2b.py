"""
test_phase2b.py - Targeted unit tests for Phase 2B (P1 Core Reliability & Configuration).

Covers:
1. Strict custom polygon validation & fallback label correction.
2. Local configs/bytetrack.yaml and tracker_type / monitored_classes wiring.
3. MPS device availability checks in resolve_device().
4. Polygon minimum-point validation & RestrictedAreaTracker state pruning.
5. Run-configuration snapshotting in app.py summary_stats / exports / diagnostics.
6. requirements.txt declaring pandas and upper bounds.
7. Hardened CSV (formula-injection neutralization) & JSON (NumPy/non-finite) exports.
"""

import csv
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from ultralytics.engine.results import Results
import yaml

from src.detector import ActivityDetector
from src.utils import (
    RestrictedAreaTracker,
    export_event_log_csv,
    export_event_log_json,
    get_default_polygon_preset,
    get_point_polygon_distance,
    is_point_in_polygon,
    load_config,
    parse_custom_polygon,
    resolve_device,
    resolve_tracker_config,
    sanitize_csv_cell,
    sanitize_download_stem,
)


class TestCustomPolygonValidation(unittest.TestCase):
    def test_valid_custom_polygon(self):
        ok, poly, err = parse_custom_polygon(
            "[[0.1, 0.2], [0.9, 0.2], [0.8, 0.8], [0.2, 0.8]]", 640, 480
        )
        self.assertTrue(ok, err)
        self.assertIsNone(err)
        self.assertEqual(poly.shape, (4, 2))
        self.assertEqual(poly.dtype, np.int32)
        self.assertEqual(poly[0].tolist(), [64, 96])

    def test_rejects_invalid_custom_polygons(self):
        invalid_inputs = [
            "",
            "{bad json",
            '{"not": "a list"}',
            "[[0.1, 0.1], [0.5, 0.5]]",  # < 3 vertices
            "[[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]]",  # collinear / zero area
            "[[0.1, 0.2, 0.3], [0.5, 0.2], [0.5, 0.8]]",  # 3D vertex
            "[[-0.1, 0.2], [0.5, 0.2], [0.5, 0.8]]",  # < 0.0
            "[[0.1, 0.2], [1.2, 0.2], [0.5, 0.8]]",  # > 1.0
            '[["0.1", 0.2], [0.5, 0.2], [0.5, 0.8]]',  # string coord
            "[[true, 0.2], [0.5, 0.2], [0.5, 0.8]]",  # bool coord
        ]
        for bad in invalid_inputs:
            ok, poly, err = parse_custom_polygon(bad, 640, 480)
            self.assertFalse(ok, f"Expected rejection for {bad!r}")
            self.assertIsNone(poly)
            self.assertTrue(err)

    def test_app_resets_zone_preset_name_on_custom_fallback(self):
        app_src = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn("parse_custom_polygon(", app_src)
        self.assertIn('zone_preset_name = "center"', app_src)


class TestTrackerConfigAndMonitoredClasses(unittest.TestCase):
    def test_local_bytetrack_yaml_exists_and_resolves(self):
        cfg = load_config(str(PROJECT_ROOT / "configs" / "config.yaml"))
        tracker_type = cfg["tracking"]["tracker_type"]
        self.assertEqual(tracker_type, "configs/bytetrack.yaml")

        resolved = resolve_tracker_config(tracker_type)
        tracker_path = Path(resolved)
        self.assertTrue(tracker_path.is_file())

        bt_cfg = yaml.safe_load(tracker_path.read_text(encoding="utf-8"))
        self.assertEqual(bt_cfg["tracker_type"], "bytetrack")
        for key in (
            "track_high_thresh",
            "track_low_thresh",
            "new_track_thresh",
            "track_buffer",
            "match_thresh",
            "fuse_score",
        ):
            self.assertIn(key, bt_cfg)

        self.assertIn("filter_to_monitored_classes", cfg["suspicious_rules"])
        self.assertFalse(cfg["suspicious_rules"]["filter_to_monitored_classes"])

    def test_detector_passes_tracker_config_and_optional_class_filter(self):
        class _CaptureModel:
            def __init__(self):
                self.names = {0: "person", 2: "car", 43: "knife"}
                self.last_kwargs = None

            def track(self, **kwargs):
                self.last_kwargs = kwargs
                boxes = torch.tensor(
                    [[10.0, 10.0, 50.0, 80.0, 1.0, 0.9, 0.0]], dtype=torch.float32
                )
                return [Results(orig_img=kwargs["source"], path="", names=self.names, boxes=boxes)]

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        local_bt = resolve_tracker_config("configs/bytetrack.yaml")

        det = ActivityDetector(
            conf_thresh=0.25,
            tracker_config=local_bt,
            monitored_classes=["person", "knife"],
            filter_to_monitored_classes=False,
        )
        model = _CaptureModel()
        det.model = model
        det.class_names = model.names
        det.detect_frame(frame, enable_tracking=True, render=False)
        self.assertEqual(model.last_kwargs["tracker"], local_bt)
        self.assertNotIn("classes", model.last_kwargs)

        det.filter_to_monitored_classes = True
        det.detect_frame(frame, enable_tracking=True, render=False)
        self.assertEqual(sorted(model.last_kwargs["classes"]), [0, 43])


class TestDeviceResolutionMPS(unittest.TestCase):
    def test_resolve_device_mps_checks_availability(self):
        fake_torch = MagicMock()
        fake_torch.backends.mps.is_available.return_value = False
        with patch.dict(sys.modules, {"torch": fake_torch}):
            self.assertEqual(resolve_device("mps"), "cpu")

        fake_torch.backends.mps.is_available.return_value = True
        with patch.dict(sys.modules, {"torch": fake_torch}):
            self.assertEqual(resolve_device("mps"), "mps")

        self.assertEqual(resolve_device("tpu"), "cpu")


class TestPolygonValidationAndStatePruning(unittest.TestCase):
    def test_degenerate_polygons_rejected_or_guarded(self):
        two_pts = np.array([[10, 10], [50, 50]], dtype=np.int32)
        self.assertFalse(is_point_in_polygon((20, 20), two_pts))
        self.assertTrue(np.isneginf(get_point_polygon_distance((20, 20), two_pts)))

        with self.assertRaises(ValueError):
            RestrictedAreaTracker(two_pts)

        valid_poly = get_default_polygon_preset("center", 640, 480)
        tracker = RestrictedAreaTracker(valid_poly)
        with self.assertRaises(ValueError):
            tracker.set_polygon(two_pts)

    def test_prune_inactive_tracks_bounds_dicts_and_keeps_unique_counts(self):
        poly = get_default_polygon_preset("center", 640, 480)
        tracker = RestrictedAreaTracker(
            poly,
            lost_frame_grace_period=5,
            entry_cooldown_seconds=10.0,
            state_retention_frames=20,
        )
        det_in_1 = [{"label": "person", "box": [280.0, 150.0, 340.0, 300.0], "confidence": 0.9, "track_id": 1}]
        det_out_1 = [{"label": "person", "box": [20.0, 20.0, 60.0, 80.0], "confidence": 0.9, "track_id": 1}]
        det_in_2 = [{"label": "person", "box": [280.0, 150.0, 340.0, 300.0], "confidence": 0.9, "track_id": 2}]

        # t=0s (frame 0): Person #1 enters, Person #2 enters
        tracker.update(det_in_1 + det_in_2, frame_idx=0, fps=25.0)
        # t=0.2s (frame 5): Person #1 leaves; Person #2 remains inside
        tracker.update(det_out_1 + det_in_2, frame_idx=5, fps=25.0)
        self.assertIn(1, tracker.is_inside)
        self.assertIn(1, tracker.last_alert_time)

        # t=12.0s (frame 300): Person #1 exceeded retention & cooldown; Person #2 still inside
        tracker.update(det_in_2, frame_idx=300, fps=25.0)
        self.assertNotIn(1, tracker.is_inside)
        self.assertNotIn(1, tracker.last_seen_frame)
        self.assertNotIn(1, tracker.last_alert_time)
        self.assertIn(2, tracker.is_inside)
        self.assertEqual(tracker.unique_entrants_count, 2)
        self.assertEqual(tracker.unique_people_count, 2)


class TestExportHardeningAndMetadata(unittest.TestCase):
    def test_csv_formula_injection_and_download_stem_sanitization(self):
        self.assertEqual(sanitize_csv_cell("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0")
        self.assertEqual(sanitize_csv_cell("+1+1"), "'+1+1")
        self.assertEqual(sanitize_csv_cell("-2+3"), "'-2+3")
        self.assertEqual(sanitize_csv_cell("@SUM(A1:A2)"), "'@SUM(A1:A2)")
        self.assertEqual(sanitize_csv_cell(" =1+1"), "' =1+1")
        self.assertEqual(sanitize_csv_cell(-12.5), -12.5)
        self.assertEqual(sanitize_csv_cell(42), 42)

        events = [
            {
                "event_type": "RESTRICTED_ENTRY",
                "track_id": 1,
                "timestamp": "00:01",
                "frame": 25,
                "time_sec": 1.0,
                "confidence": 0.91,
                "dwell_sec": "",
                "message": "=HYPERLINK(\"http://evil.example\")",
            }
        ]
        csv_text = export_event_log_csv(events)
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        self.assertTrue(rows[0]["message"].startswith("'="))

        self.assertEqual(sanitize_download_stem("../my clip:v1?.mp4"), "my_clip_v1")
        self.assertEqual(sanitize_download_stem("..."), "event_log")

    def test_json_export_handles_numpy_scalars_and_non_finite_floats(self):
        events = [
            {
                "event_type": "LOITERING",
                "track_id": np.int64(7),
                "frame": np.int32(375),
                "confidence": np.float32(0.88),
                "dwell_sec": float("nan"),
                "flagged": np.bool_(True),
            }
        ]
        json_text = export_event_log_json(
            events,
            metadata={"model_path": Path("models/yolov8n.pt"), "bad_num": float("inf")},
        )
        parsed = json.loads(json_text)
        self.assertEqual(parsed["events"][0]["track_id"], 7)
        self.assertEqual(parsed["events"][0]["frame"], 375)
        self.assertIsNone(parsed["events"][0]["dwell_sec"])
        self.assertTrue(parsed["events"][0]["flagged"])
        self.assertIsNone(parsed["metadata"]["bad_num"])
        self.assertIn("yolov8n.pt", parsed["metadata"]["model_path"])

    def test_requirements_declares_pandas_and_upper_bounds(self):
        req_lines = [
            line.split("#", 1)[0].strip()
            for line in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        ]
        specs = [line for line in req_lines if line]
        pkg_names = {s.split(">=")[0].split("==")[0].split("<")[0].strip().lower() for s in specs}
        self.assertIn("pandas", pkg_names)
        self.assertIn("lap", pkg_names)
        self.assertIn("torch", pkg_names)
        for spec in specs:
            self.assertIn("<", spec, f"Missing upper bound in requirements.txt: {spec}")

    def test_app_snapshots_run_config(self):
        app_src = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn("run_config = {", app_src)
        self.assertIn('"run_config": dict(run_config)', app_src)
        self.assertIn('summary.get("run_config")', app_src)
        self.assertIn("sanitize_download_stem(", app_src)


if __name__ == "__main__":
    unittest.main()
