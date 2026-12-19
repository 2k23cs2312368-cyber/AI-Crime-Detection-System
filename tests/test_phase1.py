"""
test_phase1.py - Validation tests for Phase 1 Tracking & Restricted Area Enhancements

Covers:
1. Temporal Grace Period (occlusion retention without duplicate alerts)
2. Alert Cooldown (suppression of rapid re-entries, allowance after cooldown)
3. Spatial Hysteresis (elimination of boundary chattering/flutter)
4. Unique Entrant vs Event Counting
5. Configuration Loading
"""

import sys
from pathlib import Path
import unittest

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from src.utils import (
    RestrictedAreaTracker,
    get_bottom_center,
    get_point_polygon_distance,
    load_config,
)


def create_sample_polygon():
    # Square polygon from (100, 100) to (300, 300)
    return np.array([[100, 100], [300, 100], [300, 300], [100, 300]], dtype=np.int32)


class TestPhase1Tracking(unittest.TestCase):
    def test_config_loading(self):
        """Verify configs/config.yaml contains tracking section and default parameters."""
        cfg = load_config("configs/config.yaml")
        self.assertIn("tracking", cfg, "tracking section missing from config.yaml")
        t_cfg = cfg["tracking"]
        self.assertEqual(t_cfg["lost_frame_grace_period"], 20)
        self.assertEqual(t_cfg["entry_cooldown_seconds"], 10.0)
        self.assertEqual(t_cfg["hysteresis_margin_px"], 10.0)

    def test_spatial_hysteresis(self):
        """Verify that points within the hysteresis margin do not chatter."""
        poly = create_sample_polygon()
        tracker = RestrictedAreaTracker(
            polygon=poly,
            lost_frame_grace_period=10,
            entry_cooldown_seconds=5.0,
            hysteresis_margin_px=10.0,
        )

        # 1. Person outside polygon (x=50, y=50, bottom_center=(50, 50))
        det_outside = [{
            "label": "person",
            "box": [40, 30, 60, 50],
            "confidence": 0.85,
            "track_id": 1,
        }]
        alerts, is_inside, inside_ids = tracker.update(det_outside, frame_idx=1, fps=25.0)
        self.assertEqual(len(alerts), 0)
        self.assertFalse(is_inside)
        self.assertNotIn(1, inside_ids)

        # 2. Person hovers just outside border: (x=100, y=95) -> dist approx -5px (within 10px margin)
        det_hover_outside = [{
            "label": "person",
            "box": [90, 75, 110, 95],
            "confidence": 0.85,
            "track_id": 1,
        }]
        alerts, is_inside, inside_ids = tracker.update(det_hover_outside, frame_idx=2, fps=25.0)
        self.assertEqual(len(alerts), 0, "Point within outside margin should not trigger entry")
        self.assertFalse(is_inside)

        # 3. Person penetrates clearly inside: (x=200, y=200) -> dist > 50px (>= 10px margin)
        det_inside = [{
            "label": "person",
            "box": [190, 160, 210, 200],
            "confidence": 0.90,
            "track_id": 1,
        }]
        alerts, is_inside, inside_ids = tracker.update(det_inside, frame_idx=3, fps=25.0)
        self.assertEqual(len(alerts), 1, "Clear penetration must trigger entry alert")
        self.assertTrue(is_inside)
        self.assertIn(1, inside_ids)

        # 4. Person moves close to boundary from INSIDE: (x=100, y=105) -> dist +5px (within margin)
        det_hover_inside = [{
            "label": "person",
            "box": [90, 85, 110, 105],
            "confidence": 0.88,
            "track_id": 1,
        }]
        alerts, is_inside, inside_ids = tracker.update(det_hover_inside, frame_idx=4, fps=25.0)
        self.assertEqual(len(alerts), 0)
        self.assertTrue(is_inside, "Person previously inside should remain inside when hovering near edge")

        # 5. Person steps just 4px outside boundary: (x=100, y=96) -> dist -4px (within margin)
        det_hover_just_outside = [{
            "label": "person",
            "box": [90, 76, 110, 96],
            "confidence": 0.88,
            "track_id": 1,
        }]
        alerts, is_inside, inside_ids = tracker.update(det_hover_just_outside, frame_idx=5, fps=25.0)
        self.assertEqual(len(alerts), 0)
        self.assertTrue(is_inside, "Hysteresis must prevent premature exit when only 4px outside")

        # 6. Person moves clearly outside: (x=50, y=50) -> dist < -10px
        alerts, is_inside, inside_ids = tracker.update(det_outside, frame_idx=6, fps=25.0)
        self.assertFalse(is_inside)
        self.assertNotIn(1, inside_ids)

    def test_temporal_grace_period(self):
        """Verify that occlusion/dropouts during lost_frame_grace_period do not re-trigger alerts."""
        poly = create_sample_polygon()
        tracker = RestrictedAreaTracker(
            polygon=poly,
            lost_frame_grace_period=5,
            entry_cooldown_seconds=1.0,
            hysteresis_margin_px=5.0,
        )

        det_inside = [{
            "label": "person",
            "box": [190, 150, 210, 200],
            "confidence": 0.90,
            "track_id": 5,
        }]

        # Frame 1: Person #5 enters zone
        alerts, is_inside, inside_ids = tracker.update(det_inside, frame_idx=1, fps=25.0)
        self.assertEqual(len(alerts), 1)
        self.assertIn(5, inside_ids)

        # Frames 2 to 4: Person #5 is completely occluded (no detection in frame)
        for f in range(2, 5):
            alerts, is_inside, inside_ids = tracker.update([], frame_idx=f, fps=25.0)
            self.assertEqual(len(alerts), 0)
            self.assertTrue(is_inside, f"Grace period should keep inside status active at frame {f}")
            self.assertIn(5, inside_ids)

        # Frame 5: Person #5 re-emerges and detected inside (missing 3 frames <= grace_period 5)
        alerts, is_inside, inside_ids = tracker.update(det_inside, frame_idx=5, fps=25.0)
        self.assertEqual(len(alerts), 0, "No duplicate alert should fire upon re-emergence within grace period!")
        self.assertIn(5, inside_ids)
        self.assertEqual(tracker.total_entries_count, 1)
        self.assertEqual(tracker.unique_entrants_count, 1)

        # Frames 6 to 15: Person disappears for 10 frames (> grace_period 5)
        for f in range(6, 16):
            tracker.update([], frame_idx=f, fps=25.0)

        # State must now be expired
        self.assertFalse(tracker.is_inside.get(5, False), "State must expire after grace period")

    def test_alert_cooldown_and_unique_counting(self):
        """Verify alert cooldown suppresses rapid re-entries, and unique counts are distinct."""
        poly = create_sample_polygon()
        tracker = RestrictedAreaTracker(
            polygon=poly,
            lost_frame_grace_period=2,
            entry_cooldown_seconds=10.0,
            hysteresis_margin_px=5.0,
        )

        det_inside = [{
            "label": "person",
            "box": [190, 150, 210, 200],
            "confidence": 0.90,
            "track_id": 7,
        }]
        det_outside = [{
            "label": "person",
            "box": [40, 30, 60, 50],
            "confidence": 0.90,
            "track_id": 7,
        }]

        # At t=0.0s (frame 0): Entry alert 1 fires
        alerts, _, _ = tracker.update(det_inside, frame_idx=0, fps=25.0)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(tracker.unique_entrants_count, 1)
        self.assertEqual(tracker.total_entries_count, 1)

        # At t=1.0s (frame 25): Person leaves zone
        tracker.update(det_outside, frame_idx=25, fps=25.0)

        # At t=3.0s (frame 75): Person re-enters within 10s cooldown
        alerts, is_inside, inside_ids = tracker.update(det_inside, frame_idx=75, fps=25.0)
        self.assertEqual(len(alerts), 0, "Alert within cooldown must be suppressed")
        self.assertTrue(is_inside)
        self.assertIn(7, inside_ids)
        self.assertEqual(tracker.total_entries_count, 1)
        self.assertEqual(tracker.unique_entrants_count, 1)

        # At t=4.0s (frame 100): Person leaves again
        tracker.update(det_outside, frame_idx=100, fps=25.0)

        # At t=15.0s (frame 375): Person re-enters AFTER 10s cooldown has passed
        alerts, is_inside, inside_ids = tracker.update(det_inside, frame_idx=375, fps=25.0)
        self.assertEqual(len(alerts), 1, "Alert after cooldown has expired must be logged")
        self.assertEqual(tracker.total_entries_count, 2, "Should record 2nd legitimate entry event")
        self.assertEqual(tracker.unique_entrants_count, 1, "Unique entrant count must remain 1 for track #7")


if __name__ == "__main__":
    unittest.main()
