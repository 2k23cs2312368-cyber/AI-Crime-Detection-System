"""
test_phase2.py - Validation tests for Phase 2 approved improvements

Covers:
1. Polygon, bounding-box, and hysteresis coordinate consistency (original vs resized frames)
"""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from ultralytics.engine.results import Results

from src.detector import ActivityDetector
from src.utils import (
    RestrictedAreaTracker,
    compute_resize_dimensions,
    get_default_polygon_preset,
    load_config,
    render_keyframe_preview,
    resize_frame_aspect,
    scale_detections,
    scale_hysteresis_margin,
    scale_polygon,
    should_render_ui_frame,
)


class TestCoordinateConsistency(unittest.TestCase):
    def test_original_resolution_consistency(self):
        """Original-resolution frames keep scale=(1.0, 1.0) and evaluate hysteresis accurately."""
        orig_w, orig_h = 1280, 720
        frame = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
        resized, sx, sy = resize_frame_aspect(frame, target_width=1920, target_height=1080)
        self.assertEqual((sx, sy), (1.0, 1.0))
        self.assertEqual(resized.shape, (orig_h, orig_w, 3))

        poly = get_default_polygon_preset("center", orig_w, orig_h)
        # Center preset on 1280x720: top y = int(720 * 0.30) = 216, x in [320, 960]
        tracker = RestrictedAreaTracker(
            polygon=poly,
            lost_frame_grace_period=10,
            entry_cooldown_seconds=5.0,
            hysteresis_margin_px=12.0,
        )

        # Frame 1: Clearly outside (x=640, y=150)
        det_outside = [{
            "label": "person",
            "box": [620.0, 80.0, 660.0, 150.0],
            "confidence": 0.90,
            "track_id": 1,
        }]
        alerts, is_inside, _ = tracker.update(det_outside, frame_idx=1, fps=25.0)
        self.assertEqual(len(alerts), 0)
        self.assertFalse(is_inside)

        # Frame 2: Hover 6px inside top edge (x=640, y=222): within 12px hysteresis band -> remains outside
        det_margin_outside = [{
            "label": "person",
            "box": [620.0, 150.0, 660.0, 222.0],
            "confidence": 0.90,
            "track_id": 1,
        }]
        alerts, is_inside, _ = tracker.update(det_margin_outside, frame_idx=2, fps=25.0)
        self.assertEqual(len(alerts), 0)
        self.assertFalse(is_inside)

        # Frame 3: Clear penetration (x=640, y=240 -> +24px inside >= 12px) -> triggers entry
        det_clear_inside = [{
            "label": "person",
            "box": [620.0, 160.0, 660.0, 240.0],
            "confidence": 0.90,
            "track_id": 1,
        }]
        alerts, is_inside, inside_ids = tracker.update(det_clear_inside, frame_idx=3, fps=25.0)
        self.assertEqual(len(alerts), 1)
        self.assertTrue(is_inside)
        self.assertEqual(inside_ids, [1])

    def test_resized_frame_scaled_polygon_and_margin_consistency(self):
        """Downscaling polygon & hysteresis margin to match resized frame yields identical state."""
        orig_w, orig_h = 1920, 1080
        frame = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
        resized, sx, sy = resize_frame_aspect(frame, target_width=640, target_height=480)
        self.assertEqual(resized.shape[:2], (360, 640))
        self.assertAlmostEqual(sx, 640 / 1920.0)
        self.assertAlmostEqual(sy, 360 / 1080.0)

        orig_poly = get_default_polygon_preset("center", orig_w, orig_h)
        orig_margin = 12.0  # 12px in 1080p

        scaled_poly = scale_polygon(orig_poly, sx, sy)
        scaled_margin = scale_hysteresis_margin(orig_margin, sx, sy)
        self.assertAlmostEqual(scaled_margin, 4.0)

        orig_tracker = RestrictedAreaTracker(
            orig_poly, lost_frame_grace_period=10, entry_cooldown_seconds=5.0, hysteresis_margin_px=orig_margin
        )
        resized_tracker = RestrictedAreaTracker(
            scaled_poly, lost_frame_grace_period=10, entry_cooldown_seconds=5.0, hysteresis_margin_px=scaled_margin
        )

        # Sequence of movements in original coordinates:
        # 1) Outside, 2) 6px inside top edge (y=324+6=330, within 12px margin),
        # 3) 24px inside (y=348, enters), 4) 6px outside top edge (y=318, hysteresis holds inside),
        # 5) 30px outside (y=294, exits)
        orig_boxes = [
            [900.0, 100.0, 960.0, 250.0],
            [900.0, 180.0, 960.0, 330.0],
            [900.0, 190.0, 960.0, 348.0],
            [900.0, 160.0, 960.0, 318.0],
            [900.0, 140.0, 960.0, 294.0],
        ]

        for idx, box in enumerate(orig_boxes, start=1):
            orig_det = [{"label": "person", "box": box, "confidence": 0.85, "track_id": 10}]
            resized_det = scale_detections(orig_det, sx, sy)

            o_alerts, o_inside, o_ids = orig_tracker.update(orig_det, frame_idx=idx, fps=25.0)
            r_alerts, r_inside, r_ids = resized_tracker.update(resized_det, frame_idx=idx, fps=25.0)

            self.assertEqual(len(o_alerts), len(r_alerts), f"Alert mismatch at step {idx}")
            self.assertEqual(o_inside, r_inside, f"Inside state mismatch at step {idx}")
            self.assertEqual(o_ids, r_ids, f"Inside IDs mismatch at step {idx}")

        self.assertEqual(orig_tracker.unique_entrants_count, 1)
        self.assertEqual(resized_tracker.unique_entrants_count, 1)

    def test_resized_detections_mapped_back_to_original_resolution(self):
        """Scaling detections from resized inference space back to original space matches original evaluation."""
        orig_w, orig_h = 1920, 1080
        new_w, new_h, sx, sy = compute_resize_dimensions(orig_w, orig_h, target_width=640, target_height=480)
        self.assertEqual((new_w, new_h), (640, 360))

        orig_poly = get_default_polygon_preset("center", orig_w, orig_h)
        tracker = RestrictedAreaTracker(
            orig_poly, lost_frame_grace_period=10, entry_cooldown_seconds=5.0, hysteresis_margin_px=12.0
        )

        # Detection produced in 640x360 space: bottom-center (320, 120) -> maps to (960, 360) in 1080p (inside center zone)
        resized_det = [{
            "label": "person",
            "box": [310.0, 60.0, 330.0, 120.0],
            "confidence": 0.88,
            "track_id": 3,
        }]
        mapped_det = scale_detections(resized_det, 1.0 / sx, 1.0 / sy)
        self.assertEqual(mapped_det[0]["box"], [930.0, 180.0, 990.0, 360.0])

        alerts, is_inside, inside_ids = tracker.update(mapped_det, frame_idx=1, fps=25.0)
        self.assertEqual(len(alerts), 1)
        self.assertTrue(is_inside)
        self.assertEqual(inside_ids, [3])


class _FakeTrackModel:
    """Minimal stub mimicking Ultralytics YOLO.track() with real Results/Boxes."""

    def __init__(self, boxes_tensor: torch.Tensor):
        self.boxes_tensor = boxes_tensor
        self.names = {0: "person", 24: "backpack"}
        self.last_track_kwargs = None

    def track(self, **kwargs):
        self.last_track_kwargs = kwargs
        orig_img = kwargs["source"]
        res = Results(orig_img=orig_img, path="", names=self.names, boxes=self.boxes_tensor)
        return [res]


class TestConfidenceFiltering(unittest.TestCase):
    def test_low_conf_passed_to_bytetrack_but_filtered_from_outputs(self):
        """ByteTrack receives tracker_conf_thresh=0.10 while < conf_thresh boxes are filtered out."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Boxes format with track_id: [x1, y1, x2, y2, track_id, conf, cls]
        boxes = torch.tensor(
            [
                [200.0, 100.0, 260.0, 300.0, 1.0, 0.82, 0.0],  # approved person
                [280.0, 120.0, 340.0, 300.0, 2.0, 0.16, 0.0],  # unapproved low-conf person
                [350.0, 180.0, 390.0, 250.0, 3.0, 0.21, 24.0], # unapproved low-conf backpack
            ],
            dtype=torch.float32,
        )
        detector = ActivityDetector(conf_thresh=0.25, tracker_conf_thresh=0.10)
        fake_model = _FakeTrackModel(boxes)
        detector.model = fake_model
        detector.class_names = fake_model.names

        annotated, detections, class_counts = detector.detect_frame(frame, enable_tracking=True)

        # Verify ByteTrack received low-confidence floor 0.10
        self.assertEqual(fake_model.last_track_kwargs["conf"], 0.10)
        self.assertEqual(fake_model.last_track_kwargs["tracker"], "bytetrack.yaml")
        self.assertTrue(fake_model.last_track_kwargs["persist"])

        # Only approved >= 0.25 detection remains
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0]["track_id"], 1)
        self.assertEqual(detections[0]["label"], "person")
        self.assertEqual(class_counts, {"person": 1})
        self.assertEqual(annotated.shape, frame.shape)

        # Verify unapproved low-conf person (#2 inside center polygon) does NOT trigger zone alerts
        poly = get_default_polygon_preset("center", 640, 480)
        zone_tracker = RestrictedAreaTracker(poly)
        alerts, is_inside, inside_ids = zone_tracker.update(detections, frame_idx=1, fps=25.0)
        self.assertEqual(len(alerts), 1)
        self.assertTrue(is_inside)
        self.assertEqual(inside_ids, [1])
        self.assertNotIn(2, zone_tracker.seen_track_ids)
        self.assertEqual(zone_tracker.unique_people_count, 1)

    def test_all_detections_below_threshold_returns_empty(self):
        """If every ByteTrack-associated box is below conf_thresh, outputs and counts stay empty."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        boxes = torch.tensor(
            [[280.0, 120.0, 340.0, 300.0, 5.0, 0.14, 0.0]],
            dtype=torch.float32,
        )
        detector = ActivityDetector(conf_thresh=0.30, tracker_conf_thresh=0.10)
        fake_model = _FakeTrackModel(boxes)
        detector.model = fake_model
        detector.class_names = fake_model.names

        annotated, detections, class_counts = detector.detect_frame(frame, enable_tracking=True)
        self.assertEqual(detections, [])
        self.assertEqual(class_counts, {})
        self.assertEqual(annotated.shape, frame.shape)


class TestPhase1Compatibility(unittest.TestCase):
    def test_restricted_area_tracker_defaults_and_schema(self):
        """Constructor defaults, update() tuple shape, and event_log schema remain unchanged."""
        poly = get_default_polygon_preset("center", 640, 480)
        tracker = RestrictedAreaTracker(poly)

        self.assertEqual(tracker.lost_frame_grace_period, 20)
        self.assertEqual(tracker.entry_cooldown_seconds, 10.0)
        self.assertEqual(tracker.hysteresis_margin_px, 10.0)

        dets = [{
            "label": "person",
            "box": [280.0, 150.0, 340.0, 300.0],
            "confidence": 0.91,
            "track_id": 4,
        }]
        result = tracker.update(dets, frame_idx=25, fps=25.0)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 3)
        alerts, is_inside, inside_ids = result
        self.assertEqual(len(alerts), 1)
        self.assertTrue(is_inside)
        self.assertEqual(inside_ids, [4])

        expected_keys = {
            "frame", "time_sec", "timestamp", "track_id",
            "confidence", "event_type", "message",
        }
        self.assertEqual(set(tracker.event_log[0].keys()), expected_keys)
        self.assertEqual(tracker.inside_track_ids, {4})


class TestKeyframePreview(unittest.TestCase):
    def test_render_false_skips_plot_and_keyframe_renders_on_demand(self):
        """render=False avoids per-frame plot() while peak frame renders labels, IDs & zone."""
        frame1 = np.zeros((480, 640, 3), dtype=np.uint8)
        frame2 = np.zeros((480, 640, 3), dtype=np.uint8)

        boxes_f1 = torch.tensor(
            [[200.0, 100.0, 260.0, 300.0, 1.0, 0.85, 0.0]],
            dtype=torch.float32,
        )
        boxes_f2 = torch.tensor(
            [
                [200.0, 100.0, 260.0, 300.0, 1.0, 0.88, 0.0],
                [350.0, 120.0, 410.0, 320.0, 2.0, 0.79, 0.0],
            ],
            dtype=torch.float32,
        )

        detector = ActivityDetector(conf_thresh=0.25, tracker_conf_thresh=0.10)
        poly = get_default_polygon_preset("center", 640, 480)
        zone_tracker = RestrictedAreaTracker(poly)

        # Simulate frame 1 (1 detection) & frame 2 (2 detections) with render=False
        plot_calls = 0
        orig_plot = Results.plot

        def counting_plot(self_res, *args, **kwargs):
            nonlocal plot_calls
            plot_calls += 1
            return orig_plot(self_res, *args, **kwargs)

        Results.plot = counting_plot
        try:
            best_snapshot = None
            max_dets = 0

            for idx, (frm, bx) in enumerate([(frame1, boxes_f1), (frame2, boxes_f2)], start=1):
                fake_model = _FakeTrackModel(bx)
                detector.model = fake_model
                detector.class_names = fake_model.names

                out_frame, dets, _ = detector.detect_frame(
                    frm, enable_tracking=True, render=False
                )
                self.assertIs(out_frame, frm)
                _, is_alert, _ = zone_tracker.update(dets, frame_idx=idx, fps=25.0)

                if len(dets) > max_dets:
                    max_dets = len(dets)
                    best_snapshot = {
                        "frame_bgr": frm.copy(),
                        "detections": [dict(d) for d in dets],
                        "is_zone_alert": is_alert,
                        "yolo_result": detector.last_filtered_result,
                    }

            # Zero plot() calls occurred during the loop!
            self.assertEqual(plot_calls, 0)
            self.assertEqual(max_dets, 2)

            # Render peak frame once at the end
            best_rgb = render_keyframe_preview(
                frame_bgr=best_snapshot["frame_bgr"],
                detections=best_snapshot["detections"],
                polygon=poly,
                is_zone_alert=best_snapshot["is_zone_alert"],
                enable_tracking=True,
                yolo_result=best_snapshot["yolo_result"],
                coord_width=640,
                coord_height=480,
            )
            self.assertEqual(plot_calls, 1)
            self.assertIsNotNone(best_rgb)
            self.assertEqual(best_rgb.shape, (480, 640, 3))
            # Image must contain drawn annotations (non-zero pixels)
            self.assertGreater(int(best_rgb.max()), 0)

            # Also verify OpenCV fallback path when yolo_result=None
            fallback_rgb = render_keyframe_preview(
                frame_bgr=best_snapshot["frame_bgr"],
                detections=best_snapshot["detections"],
                polygon=poly,
                is_zone_alert=best_snapshot["is_zone_alert"],
                enable_tracking=True,
                yolo_result=None,
                coord_width=640,
                coord_height=480,
            )
            self.assertIsNotNone(fallback_rgb)
            self.assertEqual(fallback_rgb.shape, (480, 640, 3))
            self.assertGreater(int(fallback_rgb.max()), 0)
        finally:
            Results.plot = orig_plot


class TestUIThrottlingAndFinalFlush(unittest.TestCase):
    def test_ui_refresh_config_default(self):
        """configs/config.yaml includes video.ui_refresh_interval_sec = 0.25."""
        cfg = load_config("configs/config.yaml")
        self.assertIn("video", cfg)
        self.assertEqual(cfg["video"]["ui_refresh_interval_sec"], 0.25)

    def test_should_render_ui_frame_first_and_interval(self):
        """First processed frame always renders; subsequent frames respect interval."""
        # First frame (processed_count == 1) always renders regardless of timestamps
        self.assertTrue(should_render_ui_frame(1, now=100.00, last_ui_update=100.00, refresh_interval_sec=0.25))
        # Within 0.25s -> throttled
        self.assertFalse(should_render_ui_frame(2, now=100.10, last_ui_update=100.00, refresh_interval_sec=0.25))
        self.assertFalse(should_render_ui_frame(3, now=100.24, last_ui_update=100.00, refresh_interval_sec=0.25))
        # At/after 0.25s -> renders
        self.assertTrue(should_render_ui_frame(4, now=100.25, last_ui_update=100.00, refresh_interval_sec=0.25))

    def test_throttled_loop_runs_detection_and_tracking_on_every_processed_frame(self):
        """Skipping UI rendering preserves identical detections, tracking, alerts, and final/best frames."""
        poly = get_default_polygon_preset("center", 640, 480)
        # 4 processed frames:
        # frame 1 (t=0.00): 1 person outside -> should_render_ui=True (first frame)
        # frame 2 (t=0.08): 2 people, #1 inside center zone -> should_render_ui=False (peak detections!)
        # frame 3 (t=0.16): 1 person, #1 inside -> should_render_ui=False
        # frame 4 (t=0.20): 1 person, #2 inside -> should_render_ui=False (final frame!)
        seq = [
            (0.00, torch.tensor([[50.0, 50.0, 90.0, 120.0, 1.0, 0.85, 0.0]], dtype=torch.float32)),
            (0.08, torch.tensor([
                [280.0, 150.0, 340.0, 300.0, 1.0, 0.90, 0.0],
                [50.0, 50.0, 90.0, 120.0, 2.0, 0.82, 0.0],
            ], dtype=torch.float32)),
            (0.16, torch.tensor([[285.0, 150.0, 345.0, 300.0, 1.0, 0.88, 0.0]], dtype=torch.float32)),
            (0.20, torch.tensor([[300.0, 160.0, 360.0, 310.0, 2.0, 0.91, 0.0]], dtype=torch.float32)),
        ]

        # Run once with UI throttling (interval=0.25) and once unthrottled (interval=0.0)
        results_by_mode = {}
        for mode_name, interval in [("throttled", 0.25), ("unthrottled", 0.0)]:
            detector = ActivityDetector(conf_thresh=0.25, tracker_conf_thresh=0.10)
            zone_tracker = RestrictedAreaTracker(poly)
            cumulative_counts = {}
            seen_person_ids = set()
            last_ui_update = 0.0
            rendered_indices = []
            best_snapshot = None
            last_snapshot = None
            max_dets = 0

            for processed_count, (ts, bx) in enumerate(seq, start=1):
                frm = np.zeros((480, 640, 3), dtype=np.uint8)
                fake_model = _FakeTrackModel(bx)
                detector.model = fake_model
                detector.class_names = fake_model.names

                should_render = should_render_ui_frame(processed_count, ts, last_ui_update, interval)
                if should_render:
                    last_ui_update = ts
                    rendered_indices.append(processed_count)

                _, dets, _ = detector.detect_frame(frm, enable_tracking=True, render=should_render)
                _, is_alert, inside_ids = zone_tracker.update(dets, frame_idx=processed_count * 2, fps=25.0)

                for d in dets:
                    lbl = d["label"]
                    cumulative_counts[lbl] = cumulative_counts.get(lbl, 0) + 1
                    if lbl == "person" and d.get("track_id") is not None:
                        seen_person_ids.add(d["track_id"])

                if len(dets) > max_dets:
                    max_dets = len(dets)
                    best_snapshot = {
                        "frame_bgr": frm.copy(),
                        "detections": [dict(d) for d in dets],
                        "is_zone_alert": is_alert,
                        "yolo_result": detector.last_filtered_result,
                    }

                last_snapshot = {
                    "frame_bgr": frm,
                    "detections": dets,
                    "is_zone_alert": is_alert,
                    "inside_ids": inside_ids,
                    "yolo_result": detector.last_filtered_result,
                    "was_rendered": should_render,
                }

            results_by_mode[mode_name] = {
                "rendered_indices": rendered_indices,
                "cumulative_counts": cumulative_counts,
                "seen_person_ids": seen_person_ids,
                "unique_entrants": zone_tracker.unique_entrants_count,
                "total_entries": zone_tracker.total_entries_count,
                "event_log": zone_tracker.event_log,
                "max_dets": max_dets,
                "best_snapshot": best_snapshot,
                "last_snapshot": last_snapshot,
            }

        t_res = results_by_mode["throttled"]
        u_res = results_by_mode["unthrottled"]

        # First frame (1) was rendered; frames 2, 3, 4 were UI-skipped during loop
        self.assertEqual(t_res["rendered_indices"], [1])
        self.assertEqual(u_res["rendered_indices"], [1, 2, 3, 4])

        # Detection, tracking, and RestrictedAreaTracker outputs are 100% identical
        self.assertEqual(t_res["cumulative_counts"], {"person": 5})
        self.assertEqual(t_res["cumulative_counts"], u_res["cumulative_counts"])
        self.assertEqual(t_res["seen_person_ids"], {1, 2})
        self.assertEqual(t_res["seen_person_ids"], u_res["seen_person_ids"])
        self.assertEqual(t_res["unique_entrants"], 2)
        self.assertEqual(t_res["total_entries"], 2)
        self.assertEqual(t_res["event_log"], u_res["event_log"])
        self.assertEqual(t_res["max_dets"], 2)

        # Final frame (4) was UI-skipped -> post-loop flush renders it cleanly
        self.assertFalse(t_res["last_snapshot"]["was_rendered"])
        final_rgb = render_keyframe_preview(
            frame_bgr=t_res["last_snapshot"]["frame_bgr"],
            detections=t_res["last_snapshot"]["detections"],
            polygon=poly,
            is_zone_alert=t_res["last_snapshot"]["is_zone_alert"],
            enable_tracking=True,
            yolo_result=t_res["last_snapshot"]["yolo_result"],
            coord_width=640,
            coord_height=480,
        )
        self.assertIsNotNone(final_rgb)
        self.assertGreater(int(final_rgb.max()), 0)

        # Peak frame (2) was UI-skipped -> best_annotated_frame still renders cleanly
        best_rgb = render_keyframe_preview(
            frame_bgr=t_res["best_snapshot"]["frame_bgr"],
            detections=t_res["best_snapshot"]["detections"],
            polygon=poly,
            is_zone_alert=t_res["best_snapshot"]["is_zone_alert"],
            enable_tracking=True,
            yolo_result=t_res["best_snapshot"]["yolo_result"],
            coord_width=640,
            coord_height=480,
        )
        self.assertIsNotNone(best_rgb)
        self.assertGreater(int(best_rgb.max()), 0)


if __name__ == "__main__":
    unittest.main()
