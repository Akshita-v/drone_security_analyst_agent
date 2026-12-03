import tempfile
import unittest
from pathlib import Path

from storage import DroneGuardStorage


class FrameIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.storage = DroneGuardStorage(
            Path(self.temp_dir.name) / "droneguard-test.db",
            wal_mode=False,
            batch_size=100,
        )
        self.addCleanup(self.storage.close)
        self.storage.create_session("session-a", "video.mp4", "telemetry.csv")

    def add_frame(
        self,
        frame_index: int,
        timestamp_sec: float,
        caption: str = "",
    ) -> None:
        self.storage.add_frame_record(
            session_id="session-a",
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            motion_score=1.0,
            has_motion=True,
            telemetry_match={"status": "MATCHED"},
            caption=caption,
        )

    def add_detection(
        self,
        frame_index: int,
        timestamp_sec: float,
        class_name: str,
        track_id: int,
    ) -> None:
        self.storage.add_detection_record(
            session_id="session-a",
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            track_id=track_id,
            class_name=class_name,
            confidence=0.9,
            bbox=(10.0, 10.0, 30.0, 30.0),
        )

    def test_activity_keeps_frames_without_detections(self) -> None:
        self.add_frame(0, 0.0)
        self.add_frame(1, 0.5)
        self.add_detection(1, 0.5, "person", 4)
        self.storage.flush()

        activity = self.storage.get_detection_activity("session-a")

        self.assertEqual(len(activity), 2)
        self.assertEqual(activity[0]["detection_count"], 0)
        self.assertIsNone(activity[0]["objects"])
        self.assertEqual(activity[1]["detection_count"], 1)
        self.assertIn("person Track 4", activity[1]["objects"])

    def test_detection_search_filters_by_class_and_time(self) -> None:
        self.add_frame(2, 2.0)
        self.add_frame(4, 4.0)
        self.add_frame(10, 10.0)
        self.add_detection(2, 2.0, "bicycle", 1)
        self.add_detection(4, 4.0, "person", 2)
        self.add_detection(10, 10.0, "truck", 3)
        self.storage.flush()

        matches = self.storage.search_detections(
            "session-a",
            class_name="BICYCLE",
            start_sec=2.0,
            end_sec=4.0,
        )

        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["frame_index"], 2)
        self.assertEqual(matches[0]["class_name"], "bicycle")

    def test_caption_search_filters_text_and_time(self) -> None:
        self.add_frame(2, 2.0, "a cyclist on a road")
        self.add_frame(10, 10.0, "a truck on a road")
        self.storage.flush()

        matches = self.storage.search_captions(
            "session-a",
            query="CYCLIST",
            start_sec=1.0,
            end_sec=3.0,
        )

        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["frame_index"], 2)
        self.assertEqual(matches[0]["caption"], "a cyclist on a road")

    def test_search_rejects_reversed_time_range(self) -> None:
        with self.assertRaisesRegex(ValueError, "Start time must be less"):
            self.storage.search_detections("session-a", start_sec=5.0, end_sec=1.0)
        with self.assertRaisesRegex(ValueError, "Start time must be less"):
            self.storage.search_captions("session-a", start_sec=5.0, end_sec=1.0)

    def test_latest_session_uses_row_order_without_created_at(self) -> None:
        columns = {
            row["name"]
            for row in self.storage.conn.execute("PRAGMA table_info(sessions)")
        }
        self.assertNotIn("created_at", columns)

        self.storage.create_session("session-b", "later.mp4", "later.csv")

        self.assertEqual(self.storage.get_latest_session_id(), "session-b")


if __name__ == "__main__":
    unittest.main()
