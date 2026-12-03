import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from main import export_session_csvs, print_session_output


class CliOutputTests(unittest.TestCase):
    def test_summary_lists_detection_track_and_real_alert_sections(self) -> None:
        result = {
            "session_id": "DG-test",
            "one_sentence_summary": "One person was detected.",
            "metrics": {
                "sampled_frames": 2,
                "unique_tracks": 1,
                "frame_images_dir": "outputs/frames/DG-test",
                "elapsed_sec": 1.2,
            },
            "detections": [{
                "timestamp_sec": 1.0,
                "frame_index": 30,
                "track_id": 4,
                "class_name": "person",
                "confidence": 0.9,
            }],
            "track_summaries": [{
                "first_seen_sec": 1.0,
                "last_seen_sec": 2.0,
                "track_id": 4,
                "class_name": "person",
                "detection_count": 2,
                "peak_confidence": 0.9,
                "first_frame_index": 30,
                "last_frame_index": 60,
            }],
            "events": [],
            "activity_log": ["[00:01.0] Frame 30: person Track 4; telemetry MATCHED"],
            "alert_summary": "No security-rule alerts triggered in the analyzed footage.",
            "annotated_video": "outputs/annotated/DG-test_annotated.mp4",
            "reports": {},
        }
        output = io.StringIO()
        with redirect_stdout(output):
            print_session_output(result)

        text = output.getvalue()
        self.assertIn("DRONEGUARD | SESSION ANALYSIS COMPLETE", text)
        self.assertIn("[DETECTION LOG]", text)
        self.assertIn("PERSON track=4 confidence=90%", text)
        self.assertIn("observations=2 peak_conf=90%", text)
        self.assertIn("[SECURITY ALERTS]", text)
        self.assertIn("No security-rule alerts triggered", text)
        self.assertIn("--search-object person --session-id DG-test", text)

    def test_csv_export_writes_frame_and_activity_logs_and_only_real_alerts(self) -> None:
        evidence = {
            "all_detections": [{
                "frame_index": 0,
                "timestamp_sec": 0.0,
                "track_id": 1,
                "class_name": "person",
                "confidence": 0.8,
            }],
            "frames": [{
                "frame_index": 0,
                "timestamp_sec": 0.0,
                "motion_score": 100.0,
                "has_motion": 1,
                "telemetry_json": {"battery": 90},
            }],
        }
        events = [
            {"event_id": "info-1", "severity": "INFO", "event_type": "person_detected"},
            {"event_id": "alert-1", "severity": "HIGH", "event_type": "restricted_zone_entry"},
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = export_session_csvs(
                Path(temp_dir),
                evidence,
                ["[00:00.0] Frame 0: person Track 1; telemetry MATCHED"],
                events,
            )

            self.assertEqual(len(paths), 5)
            for path in paths.values():
                self.assertTrue(Path(path).is_file())
            with Path(paths["alerts"]).open(encoding="utf-8-sig", newline="") as csv_file:
                alert_rows = list(csv.DictReader(csv_file))
            self.assertEqual(len(alert_rows), 1)
            self.assertEqual(alert_rows[0]["event_id"], "alert-1")

            with Path(paths["indexed_frames"]).open(encoding="utf-8-sig", newline="") as csv_file:
                frame_row = next(csv.DictReader(csv_file))
            self.assertIn('"class_name": "person"', frame_row["detections"])


if __name__ == "__main__":
    unittest.main()
