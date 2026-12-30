"""
test_phase2c.py - Targeted unit tests for Phase 2C (P2 Dashboard & Visualization).

Covers:
1. Final-flush loiter_suffix fix & shared UI helper extraction.
2. Dwell timer & loitering badge overlays on frames/keyframes.
3. Non-mutating draw_restricted_polygon() with clamped readable label pill.
4. Alert-aware keyframe priority selection.
5. First-frame preview caching & cleanup via sync_uploaded_video_session().
6. Removal of outdated Milestone 2 branding & unused imports in app.py.
7. Event-log filtering helper (event_type, track_id, min_confidence).
8. README.md and .gitignore hygiene updates.
"""

import ast
from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.utils import (
    compute_keyframe_priority,
    draw_person_tracking_overlays,
    draw_restricted_polygon,
    filter_event_records,
    get_default_polygon_preset,
    render_keyframe_preview,
    sync_uploaded_video_session,
)


class TestOverlaysAndLabels(unittest.TestCase):
    def test_draw_restricted_polygon_non_mutating_and_right_edge_safe(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        right_poly = get_default_polygon_preset("right", 640, 480)
        # Put first vertex very close to right edge to stress clamping
        extreme_poly = np.array([[620, 40], [635, 40], [635, 200], [500, 200]], dtype=np.int32)

        out_normal = draw_restricted_polygon(frame, right_poly, is_alert=False)
        out_alert = draw_restricted_polygon(frame, extreme_poly, is_alert=True)

        # Input frame must never be mutated in place
        self.assertEqual(int(frame.max()), 0)
        self.assertEqual(out_normal.shape, frame.shape)
        self.assertEqual(out_alert.shape, frame.shape)
        self.assertGreater(int(out_normal.max()), 0)
        self.assertGreater(int(out_alert.max()), 0)

    def test_draw_person_tracking_overlays_dwell_and_loitering_badges(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        dets = [
            {
                "label": "person",
                "box": [100.0, 100.0, 160.0, 260.0],
                "bottom_center": [130.0, 260.0],
                "is_inside_restricted": True,
                "is_loitering": False,
                "dwell_sec": 6.4,
                "confidence": 0.9,
            },
            {
                "label": "person",
                "box": [300.0, 120.0, 360.0, 280.0],
                "bottom_center": [330.0, 280.0],
                "is_inside_restricted": True,
                "is_loitering": True,
                "dwell_sec": 18.2,
                "confidence": 0.88,
            },
            {
                "label": "person",
                "box": [500.0, 100.0, 540.0, 200.0],
                "bottom_center": [520.0, 200.0],
                "is_inside_restricted": False,
                "is_loitering": False,
                "confidence": 0.85,
            },
            {
                "label": "person",
                "bottom_center": [200.0, 350.0],
                "is_inside_restricted": True,
                "is_loitering": True,
                "dwell_sec": "bad_value",
                "confidence": 0.75,
            },
        ]
        out = draw_person_tracking_overlays(frame, dets)
        self.assertEqual(out.shape, frame.shape)
        # Dwell pill rendered above box 1 & loitering pill rendered above box 2
        self.assertGreater(int(out[220:265, 95:240].max()), 0)
        self.assertGreater(int(out[240:285, 295:460].max()), 0)
        # Outside person gets green dot
        self.assertEqual(tuple(int(c) for c in out[200, 520]), (0, 255, 0))

        # Keyframe preview includes person tracking overlays
        poly = get_default_polygon_preset("center", 640, 480)
        rgb = render_keyframe_preview(
            frame_bgr=np.zeros((480, 640, 3), dtype=np.uint8),
            detections=dets[:2],
            polygon=poly,
            is_zone_alert=True,
            enable_tracking=True,
            yolo_result=None,
            coord_width=640,
            coord_height=480,
        )
        self.assertIsNotNone(rgb)
        self.assertGreater(int(rgb.max()), 0)


class TestKeyframePriorityAndEventFilters(unittest.TestCase):
    def test_alert_aware_keyframe_priority(self):
        crowded_normal = [
            {"label": "person", "confidence": 0.95, "is_loitering": False}
            for _ in range(5)
        ]
        single_entry = [
            {"label": "person", "confidence": 0.70, "is_loitering": False}
        ]
        single_loiter = [
            {"label": "person", "confidence": 0.60, "is_loitering": True}
        ]

        p_normal = compute_keyframe_priority(crowded_normal, is_zone_alert=False)
        p_entry = compute_keyframe_priority(single_entry, is_zone_alert=True)
        p_loiter = compute_keyframe_priority(
            single_loiter, is_zone_alert=True, active_loitering_ids=[1]
        )

        self.assertGreater(p_entry, p_normal)
        self.assertGreater(p_loiter, p_entry)

    def test_filter_event_records(self):
        events = [
            {"event_type": "RESTRICTED_ENTRY", "track_id": 1, "confidence": 0.90, "frame": 10},
            {"event_type": "LOITERING", "track_id": 1, "confidence": 0.85, "frame": 385},
            {"event_type": "RESTRICTED_ENTRY", "track_id": 2, "confidence": 0.55, "frame": 420},
        ]

        self.assertEqual(len(filter_event_records(events)), 3)
        self.assertEqual(
            [e["frame"] for e in filter_event_records(events, event_types=["LOITERING"])],
            [385],
        )
        self.assertEqual(
            [e["frame"] for e in filter_event_records(events, track_ids=[2])],
            [420],
        )
        self.assertEqual(
            [e["frame"] for e in filter_event_records(events, min_confidence=0.86)],
            [10],
        )
        self.assertEqual(
            filter_event_records(events, event_types=[]),
            [],
        )


class TestAppPhase2CCleanupAndBranding(unittest.TestCase):
    def test_preview_cache_cleared_on_video_clear(self):
        session = {
            "preview_first_frame": np.zeros((10, 10, 3), dtype=np.uint8),
            "preview_video_sig": ("id-1", "a.mp4", 123),
            "best_frame_caption": "old caption",
        }
        sync_uploaded_video_session(session, None)
        self.assertNotIn("preview_first_frame", session)
        self.assertNotIn("preview_video_sig", session)
        self.assertNotIn("best_frame_caption", session)

    def test_app_branding_unused_imports_and_shared_helpers(self):
        app_src = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(app_src)

        # Outdated Milestone 2 branding removed
        self.assertNotIn("Milestone 2", app_src)

        # Unused imports removed
        imported_names = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported_names.add(alias.asname or alias.name)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    imported_names.add(alias.asname or alias.name)
        for unused in ("json", "np", "cleanup_temp_file", "save_uploaded_video"):
            self.assertNotIn(unused, imported_names, f"Unused import still present: {unused}")

        # Shared helpers, loiter_suffix preservation in final flush, preview cache & filters
        for snippet in (
            "def _render_zone_status(",
            "def _format_current_detections_md(",
            "def _format_cumulative_counts_md(",
            "def _render_alert_banner(",
            '"active_loitering_ids": active_loitering_ids',
            'last_processed_snapshot.get("active_loitering_ids", [])',
            "compute_keyframe_priority(",
            "draw_person_tracking_overlays(",
            "preview_first_frame",
            "filter_event_records(",
        ):
            self.assertIn(snippet, app_src)

    def test_readme_and_gitignore_updated(self):
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        for term in (
            "configs/bytetrack.yaml",
            "requirements-dev.txt",
            "streamlit run app.py",
            "pytest",
            "ByteTrack",
            "Loitering",
            "pandas",
        ):
            self.assertIn(term, readme)

        gitignore_lines = [
            line.strip()
            for line in (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(gitignore_lines.count("venv/"), 1)
        self.assertEqual(gitignore_lines.count(".venv/"), 1)
        self.assertIn(".github/modernize/", gitignore_lines)


if __name__ == "__main__":
    unittest.main()
