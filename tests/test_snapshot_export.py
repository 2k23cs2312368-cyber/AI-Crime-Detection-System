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
    encode_frame_jpeg,
    get_default_polygon_preset,
    jpeg_bytes_to_png_bytes,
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


if __name__ == "__main__":
    unittest.main()
