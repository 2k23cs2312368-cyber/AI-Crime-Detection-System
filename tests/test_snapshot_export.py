"""
test_snapshot_export.py - Targeted unit tests for Alert Snapshot Export (PNG & ZIP).

Covers:
1. Descriptive, sanitized snapshot filenames (alert type, timestamp, track ID).
2. JPEG-compressed storage & PNG conversion roundtrip.
3. Graceful handling of missing, empty, or corrupted frames/bytes.
4. Maximum 10-snapshot storage cap enforcement.
5. ZIP archive generation, empty collection handling, corrupt skipping & deduplication.
6. Session-state cleanup of alert_snapshots.
7. Integration ensuring snapshots correspond to actual RestrictedAreaTracker alert events.
"""

import io
from pathlib import Path
import sys
import unittest
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from src.utils import (
    MAX_ALERT_SNAPSHOTS,
    RestrictedAreaTracker,
    append_alert_snapshot,
    build_snapshot_filename,
    build_snapshots_zip,
    can_store_alert_snapshot,
    encode_frame_jpeg,
    get_alert_snapshot_priority,
    get_default_polygon_preset,
    jpeg_bytes_to_png_bytes,
    select_eligible_alert_snapshots,
    sync_uploaded_video_session,
)


def _make_sample_rgb(width: int = 160, height: int = 120, color=(40, 120, 220)) -> np.ndarray:
    img = np.full((height, width, 3), color, dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (80, 90), (255, 255, 255), -1)
    return img


class TestSnapshotFilenamesAndEncoding(unittest.TestCase):
    def test_build_snapshot_filename_includes_type_timestamp_and_id(self):
        ev = {"event_type": "RESTRICTED_ENTRY", "timestamp": "01:23", "track_id": 7}
        self.assertEqual(
            build_snapshot_filename(ev, index=1, ext="png"),
            "01_restricted_entry_01-23_id7.png",
        )

        # Missing track_id omits _id suffix cleanly
        ev_no_id = {"event_type": "LOITERING", "timestamp": "00:45", "track_id": None}
        self.assertEqual(
            build_snapshot_filename(ev_no_id, index=2, ext="png"),
            "02_loitering_00-45.png",
        )

        # Unsafe characters sanitized
        ev_bad = {"event_type": "../weird:type!", "timestamp": "bad ts", "track_id": "3/4"}
        fname = build_snapshot_filename(ev_bad)
        self.assertNotIn("/", fname)
        self.assertNotIn("..", fname)
        self.assertTrue(fname.endswith(".png"))

    def test_jpeg_compression_and_png_conversion_roundtrip(self):
        rgb = _make_sample_rgb()
        jpeg_bytes = encode_frame_jpeg(rgb, quality=85)
        self.assertIsInstance(jpeg_bytes, bytes)
        self.assertTrue(jpeg_bytes.startswith(b"\xff\xd8"))
        # JPEG-compressed bytes should be substantially smaller than raw RGB array
        self.assertLess(len(jpeg_bytes), rgb.nbytes)

        png_bytes = jpeg_bytes_to_png_bytes(jpeg_bytes)
        self.assertIsInstance(png_bytes, bytes)
        self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))

        decoded = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.shape, rgb.shape)

    def test_invalid_frames_and_corrupt_bytes_return_none(self):
        for bad_frame in (
            None,
            "not_an_array",
            np.array([], dtype=np.uint8),
            np.zeros((10, 10, 2), dtype=np.uint8),  # unsupported channel count
            np.zeros((10,), dtype=np.uint8),        # 1D array
        ):
            self.assertIsNone(encode_frame_jpeg(bad_frame))

        for bad_bytes in (None, b"", b"not-a-jpeg"):
            self.assertIsNone(jpeg_bytes_to_png_bytes(bad_bytes))


class TestSnapshotStorageLimitsAndZip(unittest.TestCase):
    def test_storage_limit_caps_at_ten_snapshots(self):
        self.assertEqual(MAX_ALERT_SNAPSHOTS, 10)
        snapshots = []
        rgb = _make_sample_rgb()

        # Invalid frame does not consume a snapshot slot
        self.assertFalse(
            append_alert_snapshot(
                snapshots,
                {"event_type": "RESTRICTED_ENTRY", "timestamp": "00:00", "track_id": 1},
                None,
            )
        )
        self.assertEqual(len(snapshots), 0)

        for i in range(1, 16):
            ev = {
                "event_type": "RESTRICTED_ENTRY" if i % 2 else "LOITERING",
                "timestamp": f"00:{i:02d}",
                "track_id": i,
                "frame": i * 25,
                "confidence": 0.9,
            }
            added = append_alert_snapshot(snapshots, ev, rgb)
            if i <= MAX_ALERT_SNAPSHOTS:
                self.assertTrue(added, f"Expected snapshot #{i} to be added")
            else:
                self.assertFalse(added, f"Snapshot #{i} must be rejected past cap")

        self.assertEqual(len(snapshots), MAX_ALERT_SNAPSHOTS)
        # Ensure compressed JPEG bytes are stored (not raw ndarray)
        for snap in snapshots:
            self.assertIsInstance(snap["jpeg_bytes"], bytes)
            self.assertTrue(snap["jpeg_bytes"].startswith(b"\xff\xd8"))

    def test_build_snapshots_zip_empty_corrupt_and_valid(self):
        self.assertIsNone(build_snapshots_zip(None))
        self.assertIsNone(build_snapshots_zip([]))
        self.assertIsNone(build_snapshots_zip([{"jpeg_bytes": b"corrupt", "filename": "bad.png"}]))

        rgb1 = _make_sample_rgb(color=(200, 30, 30))
        rgb2 = _make_sample_rgb(color=(30, 180, 30))
        snaps = [
            {
                "event_type": "RESTRICTED_ENTRY",
                "timestamp": "00:02",
                "track_id": 1,
                "jpeg_bytes": encode_frame_jpeg(rgb1),
                "filename": "dup.png",
            },
            {
                "event_type": "LOITERING",
                "timestamp": "00:17",
                "track_id": 1,
                "jpeg_bytes": b"broken-entry",
                "filename": "skipped.png",
            },
            {
                "event_type": "LOITERING",
                "timestamp": "00:17",
                "track_id": 2,
                "jpeg_bytes": encode_frame_jpeg(rgb2),
                "filename": "dup.png",
            },
        ]

        zip_bytes = build_snapshots_zip(snaps)
        self.assertIsInstance(zip_bytes, bytes)

        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            names = zf.namelist()
            self.assertEqual(len(names), 2)
            self.assertEqual(len(set(names)), 2)  # deduplicated
            for name in names:
                data = zf.read(name)
                self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))


class TestSnapshotAlertCorrespondenceAndSession(unittest.TestCase):
    def test_snapshots_only_captured_for_actual_alert_events(self):
        poly = get_default_polygon_preset("center", 640, 480)
        tracker = RestrictedAreaTracker(poly, loitering_time_seconds=15.0)
        snapshots = []
        rgb = _make_sample_rgb()

        det_outside = [{"label": "person", "box": [20.0, 20.0, 60.0, 80.0], "confidence": 0.9, "track_id": 4}]
        det_inside = [{"label": "person", "box": [280.0, 150.0, 340.0, 300.0], "confidence": 0.9, "track_id": 4}]

        for frame_idx, dets in [
            (0, det_outside),   # no alert
            (25, det_inside),   # RESTRICTED_ENTRY
            (100, det_inside),  # still inside, no new alert
            (400, det_inside),  # LOITERING (15.0s elapsed since frame 25)
            (500, det_inside),  # still loitering, no duplicate alert
        ]:
            new_alerts, _, _ = tracker.update(dets, frame_idx=frame_idx, fps=25.0)
            for ev in list(new_alerts) + list(tracker.new_loitering_alerts):
                append_alert_snapshot(snapshots, ev, rgb)

        self.assertEqual(len(snapshots), 2)
        self.assertEqual(snapshots[0]["event_type"], "RESTRICTED_ENTRY")
        self.assertEqual(snapshots[0]["track_id"], 4)
        self.assertIn("restricted_entry", snapshots[0]["filename"])
        self.assertEqual(snapshots[1]["event_type"], "LOITERING")
        self.assertEqual(snapshots[1]["track_id"], 4)
        self.assertIn("loitering", snapshots[1]["filename"])

    def test_session_cleanup_clears_alert_snapshots(self):
        session = {"alert_snapshots": [{"filename": "01_loitering_00-15_id1.png"}]}
        sync_uploaded_video_session(session, None)
        self.assertNotIn("alert_snapshots", session)

    def test_app_wires_snapshot_export_ui_without_readme_edits(self):
        app_src = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        for token in (
            "MAX_ALERT_SNAPSHOTS",
            "append_alert_snapshot(",
            "build_snapshots_zip(",
            "jpeg_bytes_to_png_bytes(",
            "Download All Snapshots (ZIP)",
            "download_snapshot_png_",
        ):
            self.assertIn(token, app_src)

    def test_app_wires_loitering_priority_snapshot_retention(self):
        app_src = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        for token in (
            "select_eligible_alert_snapshots(",
            "can_store_alert_snapshot(",
            "prioritize_loitering=True",
        ):
            self.assertIn(token, app_src)

    def test_multi_event_batch_pre_filtering_avoids_extra_jpeg_encoding(self):
        from unittest.mock import patch
        import src.utils as utils_mod

        rgb = np.full((24, 24, 3), 150, dtype=np.uint8)
        snapshots = []
        for i in range(1, MAX_ALERT_SNAPSHOTS):
            append_alert_snapshot(
                snapshots,
                {
                    "event_type": "LOITERING",
                    "timestamp": f"00:{i:02d}",
                    "frame": i * 10,
                    "track_id": i,
                    "dwell_sec": 15.0,
                },
                rgb,
                prioritize_loitering=True,
            )
        append_alert_snapshot(
            snapshots,
            {
                "event_type": "RESTRICTED_ENTRY",
                "timestamp": "00:10",
                "frame": 100,
                "track_id": 10,
            },
            rgb,
            prioritize_loitering=True,
        )

        # Only 1 eviction slot (track_id=10) remains; L_12 must consume it and exclude R_11, L_13, and dup
        batch = [
            {"event_type": "RESTRICTED_ENTRY", "timestamp": "00:25", "frame": 250, "track_id": 11},
            {"event_type": "LOITERING", "timestamp": "00:25", "frame": 250, "track_id": 12, "dwell_sec": 16.0},
            {"event_type": "LOITERING", "timestamp": "00:25", "frame": 250, "track_id": 13, "dwell_sec": 17.0},
            {"event_type": "LOITERING", "timestamp": "00:25", "frame": 250, "track_id": 12, "dwell_sec": 16.0},
        ]
        eligible = select_eligible_alert_snapshots(
            snapshots, batch, max_snapshots=MAX_ALERT_SNAPSHOTS, prioritize_loitering=True
        )
        self.assertEqual(len(eligible), 1)
        self.assertEqual(eligible[0]["track_id"], 12)
        # Pre-filtering must not mutate the input buffer
        self.assertEqual(len(snapshots), MAX_ALERT_SNAPSHOTS)
        self.assertIn(10, [s["track_id"] for s in snapshots])

        with patch.object(
            utils_mod, "encode_frame_jpeg", wraps=utils_mod.encode_frame_jpeg
        ) as mock_encode:
            for ev in eligible:
                if can_store_alert_snapshot(
                    snapshots, ev, max_snapshots=MAX_ALERT_SNAPSHOTS, prioritize_loitering=True
                ):
                    append_alert_snapshot(
                        snapshots,
                        ev,
                        rgb,
                        max_snapshots=MAX_ALERT_SNAPSHOTS,
                        prioritize_loitering=True,
                    )
            self.assertEqual(mock_encode.call_count, 1)

        stored_ids = [s["track_id"] for s in snapshots]
        self.assertEqual(len(stored_ids), MAX_ALERT_SNAPSHOTS)
        self.assertNotIn(10, stored_ids)
        self.assertNotIn(11, stored_ids)
        self.assertNotIn(13, stored_ids)
        self.assertIn(12, stored_ids)

    def test_loitering_evicts_oldest_restricted_entry_when_full(self):
        snapshots = []
        rgb = np.full((32, 32, 3), 120, dtype=np.uint8)
        for i in range(1, MAX_ALERT_SNAPSHOTS + 1):
            ev = {
                "event_type": "RESTRICTED_ENTRY",
                "timestamp": f"00:{i:02d}",
                "frame": i * 10,
                "track_id": i,
                "confidence": 0.85,
            }
            self.assertTrue(
                append_alert_snapshot(snapshots, ev, rgb, prioritize_loitering=True)
            )

        loitering_ev = {
            "event_type": "LOITERING",
            "timestamp": "00:30",
            "frame": 300,
            "track_id": 99,
            "dwell_sec": 15.0,
            "confidence": 0.92,
        }
        self.assertTrue(
            can_store_alert_snapshot(snapshots, loitering_ev, prioritize_loitering=True)
        )
        self.assertTrue(
            append_alert_snapshot(snapshots, loitering_ev, rgb, prioritize_loitering=True)
        )
        self.assertEqual(len(snapshots), MAX_ALERT_SNAPSHOTS)
        stored_types = [s["event_type"] for s in snapshots]
        stored_ids = [s["track_id"] for s in snapshots]
        self.assertEqual(stored_types.count("LOITERING"), 1)
        self.assertEqual(stored_types.count("RESTRICTED_ENTRY"), MAX_ALERT_SNAPSHOTS - 1)
        self.assertNotIn(1, stored_ids)
        self.assertIn(2, stored_ids)
        self.assertIn(99, stored_ids)
        self.assertTrue(snapshots[-1]["filename"].startswith("11_loitering_"))

    def test_full_loitering_buffer_rejects_extra_alerts_without_eviction(self):
        snapshots = []
        rgb = np.full((24, 24, 3), 90, dtype=np.uint8)
        for i in range(1, MAX_ALERT_SNAPSHOTS + 1):
            ev = {
                "event_type": "LOITERING",
                "timestamp": f"01:{i:02d}",
                "frame": i * 20,
                "track_id": i,
                "dwell_sec": 16.0,
            }
            self.assertTrue(
                append_alert_snapshot(snapshots, ev, rgb, prioritize_loitering=True)
            )

        extra_restricted = {
            "event_type": "RESTRICTED_ENTRY",
            "timestamp": "02:00",
            "frame": 900,
            "track_id": 50,
        }
        extra_loitering = {
            "event_type": "LOITERING",
            "timestamp": "02:05",
            "frame": 950,
            "track_id": 51,
            "dwell_sec": 18.0,
        }
        self.assertFalse(
            can_store_alert_snapshot(snapshots, extra_restricted, prioritize_loitering=True)
        )
        self.assertFalse(
            append_alert_snapshot(snapshots, extra_restricted, rgb, prioritize_loitering=True)
        )
        self.assertFalse(
            can_store_alert_snapshot(snapshots, extra_loitering, prioritize_loitering=True)
        )
        self.assertFalse(
            append_alert_snapshot(snapshots, extra_loitering, rgb, prioritize_loitering=True)
        )
        self.assertEqual([s["track_id"] for s in snapshots], list(range(1, MAX_ALERT_SNAPSHOTS + 1)))

    def test_invalid_frame_never_evicts_existing_snapshot(self):
        snapshots = []
        rgb = np.full((24, 24, 3), 60, dtype=np.uint8)
        for i in range(1, MAX_ALERT_SNAPSHOTS + 1):
            ev = {
                "event_type": "RESTRICTED_ENTRY",
                "timestamp": f"00:{i:02d}",
                "frame": i,
                "track_id": i,
            }
            self.assertTrue(
                append_alert_snapshot(snapshots, ev, rgb, prioritize_loitering=True)
            )

        loitering_ev = {
            "event_type": "LOITERING",
            "timestamp": "00:50",
            "frame": 500,
            "track_id": 77,
            "dwell_sec": 20.0,
        }
        self.assertFalse(
            append_alert_snapshot(snapshots, loitering_ev, None, prioritize_loitering=True)
        )
        self.assertFalse(
            append_alert_snapshot(
                snapshots,
                loitering_ev,
                np.zeros((0, 0, 3), dtype=np.uint8),
                prioritize_loitering=True,
            )
        )
        self.assertEqual(len(snapshots), MAX_ALERT_SNAPSHOTS)
        self.assertEqual(snapshots[0]["track_id"], 1)
        self.assertTrue(all(s["event_type"] == "RESTRICTED_ENTRY" for s in snapshots))

    def test_mixed_frame_events_prioritize_loitering_over_restricted(self):
        snapshots = []
        rgb = np.full((24, 24, 3), 140, dtype=np.uint8)
        for i in range(1, MAX_ALERT_SNAPSHOTS):
            append_alert_snapshot(
                snapshots,
                {
                    "event_type": "RESTRICTED_ENTRY",
                    "timestamp": f"00:{i:02d}",
                    "frame": i,
                    "track_id": i,
                },
                rgb,
                prioritize_loitering=True,
            )

        frame_events = [
            {"event_type": "RESTRICTED_ENTRY", "timestamp": "00:20", "frame": 200, "track_id": 10},
            {"event_type": "LOITERING", "timestamp": "00:20", "frame": 200, "track_id": 11, "dwell_sec": 15.0},
            {"event_type": "LOITERING", "timestamp": "00:20", "frame": 200, "track_id": 12, "dwell_sec": 16.0},
        ]
        ordered = sorted(frame_events, key=get_alert_snapshot_priority, reverse=True)
        for ev in ordered:
            append_alert_snapshot(snapshots, ev, rgb, prioritize_loitering=True)

        self.assertEqual(len(snapshots), MAX_ALERT_SNAPSHOTS)
        loitering_ids = [s["track_id"] for s in snapshots if s["event_type"] == "LOITERING"]
        self.assertEqual(loitering_ids, [11, 12])
        self.assertNotIn(10, [s["track_id"] for s in snapshots])
        self.assertNotIn(1, [s["track_id"] for s in snapshots])

    def test_duplicate_alerts_empty_and_zero_cap_edge_cases(self):
        rgb = np.full((24, 24, 3), 100, dtype=np.uint8)
        snapshots = []
        ev = {
            "event_type": "LOITERING",
            "timestamp": "00:15",
            "frame": 150,
            "track_id": 5,
            "dwell_sec": 15.2,
        }
        self.assertTrue(append_alert_snapshot(snapshots, ev, rgb, prioritize_loitering=True))
        self.assertFalse(can_store_alert_snapshot(snapshots, ev, prioritize_loitering=True))
        self.assertFalse(append_alert_snapshot(snapshots, ev, rgb, prioritize_loitering=True))
        self.assertEqual(len(snapshots), 1)

        # Same track_id on a different frame or different alert type is allowed
        ev_later = dict(ev, frame=300, timestamp="00:30")
        ev_entry = dict(ev, event_type="RESTRICTED_ENTRY")
        self.assertTrue(append_alert_snapshot(snapshots, ev_later, rgb, prioritize_loitering=True))
        self.assertTrue(append_alert_snapshot(snapshots, ev_entry, rgb, prioritize_loitering=True))
        self.assertEqual(len(snapshots), 3)

        # Zero cap and invalid container/event handling
        empty_snaps = []
        self.assertFalse(
            append_alert_snapshot(empty_snaps, ev, rgb, max_snapshots=0, prioritize_loitering=True)
        )
        self.assertFalse(append_alert_snapshot(None, ev, rgb, prioritize_loitering=True))
        self.assertFalse(append_alert_snapshot(empty_snaps, None, rgb, prioritize_loitering=True))
        self.assertEqual(empty_snaps, [])

    def test_prioritize_loitering_false_preserves_backward_compatibility(self):
        snapshots = []
        rgb = np.full((24, 24, 3), 80, dtype=np.uint8)
        for i in range(1, MAX_ALERT_SNAPSHOTS + 1):
            self.assertTrue(
                append_alert_snapshot(
                    snapshots,
                    {"event_type": "RESTRICTED_ENTRY", "frame": i, "track_id": i},
                    rgb,
                )
            )
        loitering_ev = {
            "event_type": "LOITERING",
            "frame": 999,
            "track_id": 99,
            "dwell_sec": 25.0,
        }
        self.assertFalse(append_alert_snapshot(snapshots, loitering_ev, rgb))
        self.assertEqual(len(snapshots), MAX_ALERT_SNAPSHOTS)
        self.assertTrue(all(s["event_type"] == "RESTRICTED_ENTRY" for s in snapshots))

    def test_post_eviction_zip_export_has_unique_valid_pngs(self):
        import io
        import zipfile

        snapshots = []
        rgb = np.full((24, 24, 3), 180, dtype=np.uint8)
        for i in range(1, MAX_ALERT_SNAPSHOTS + 1):
            append_alert_snapshot(
                snapshots,
                {"event_type": "RESTRICTED_ENTRY", "timestamp": f"00:{i:02d}", "frame": i, "track_id": i},
                rgb,
                prioritize_loitering=True,
            )
        for j in (101, 102):
            append_alert_snapshot(
                snapshots,
                {
                    "event_type": "LOITERING",
                    "timestamp": f"01:{j - 100:02d}",
                    "frame": j * 10,
                    "track_id": j,
                    "dwell_sec": 17.5,
                },
                rgb,
                prioritize_loitering=True,
            )

        zip_bytes = build_snapshots_zip(snapshots)
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            names = zf.namelist()
            self.assertEqual(len(names), MAX_ALERT_SNAPSHOTS)
            self.assertEqual(len(set(names)), MAX_ALERT_SNAPSHOTS)
            self.assertEqual(sum("loitering" in n for n in names), 2)
            for name in names:
                self.assertTrue(zf.read(name).startswith(b"\x89PNG\r\n\x1a\n"))

    def test_tracker_integration_retains_loitering_after_ten_entries(self):
        tracker = RestrictedAreaTracker(
            polygon=[(0, 0), (400, 0), (400, 400), (0, 400)],
            loitering_time_seconds=3.0,
        )
        fps = 1.0
        rgb = np.full((48, 48, 3), 210, dtype=np.uint8)
        snapshots = []

        # Frame 0: 10 distinct tracks enter simultaneously -> fills all 10 slots with RESTRICTED_ENTRY
        dets_f0 = [
            {
                "label": "person",
                "confidence": 0.9,
                "box": [20.0 + i * 30, 20.0, 40.0 + i * 30, 80.0],
                "track_id": i + 1,
            }
            for i in range(MAX_ALERT_SNAPSHOTS)
        ]
        new_alerts, _, _ = tracker.update(dets_f0, frame_idx=0, fps=fps)
        loiter_alerts = tracker.new_loitering_alerts
        self.assertEqual(len(new_alerts), MAX_ALERT_SNAPSHOTS)
        self.assertEqual(loiter_alerts, [])
        for ev in sorted(
            list(new_alerts) + list(loiter_alerts),
            key=get_alert_snapshot_priority,
            reverse=True,
        ):
            if can_store_alert_snapshot(snapshots, ev, prioritize_loitering=True):
                append_alert_snapshot(snapshots, ev, rgb, prioritize_loitering=True)
        self.assertEqual(len(snapshots), MAX_ALERT_SNAPSHOTS)

        # Track 1 continues dwelling at t=3.0s (frame 3) -> emits LOITERING
        loiter_det = [
            {"label": "person", "confidence": 0.9, "box": [20.0, 20.0, 40.0, 80.0], "track_id": 1}
        ]
        for f_idx in (1, 2, 3):
            new_alerts, _, _ = tracker.update(loiter_det, frame_idx=f_idx, fps=fps)
            loiter_alerts = tracker.new_loitering_alerts
            for ev in sorted(
                list(new_alerts) + list(loiter_alerts),
                key=get_alert_snapshot_priority,
                reverse=True,
            ):
                if can_store_alert_snapshot(snapshots, ev, prioritize_loitering=True):
                    append_alert_snapshot(snapshots, ev, rgb, prioritize_loitering=True)

        self.assertEqual(len(snapshots), MAX_ALERT_SNAPSHOTS)
        loitering_snaps = [s for s in snapshots if s["event_type"] == "LOITERING"]
        self.assertEqual(len(loitering_snaps), 1)
        self.assertEqual(loitering_snaps[0]["track_id"], 1)


if __name__ == "__main__":
    unittest.main()
