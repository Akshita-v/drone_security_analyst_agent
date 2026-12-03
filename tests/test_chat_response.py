import unittest

from analyst import _representative_detections
from server import _build_chat_response_sections


class ChatResponseTests(unittest.TestCase):
    def test_representative_detections_select_best_crop_per_track(self) -> None:
        detections = [
            {
                "class_name": "person",
                "track_id": 1,
                "confidence": 0.6,
                "timestamp_sec": 1.0,
                "x1": 0,
                "y1": 0,
                "x2": 20,
                "y2": 20,
            },
            {
                "class_name": "person",
                "track_id": 1,
                "confidence": 0.9,
                "timestamp_sec": 2.0,
                "x1": 0,
                "y1": 0,
                "x2": 20,
                "y2": 20,
            },
            {
                "class_name": "person",
                "track_id": 2,
                "confidence": 0.8,
                "timestamp_sec": 3.0,
                "x1": 0,
                "y1": 0,
                "x2": 20,
                "y2": 20,
            },
        ]

        selected = _representative_detections(detections)

        self.assertEqual(len(selected), 2)
        self.assertEqual({row["track_id"] for row in selected}, {1, 2})
        self.assertEqual(next(row for row in selected if row["track_id"] == 1)["confidence"], 0.9)
        self.assertEqual(len(_representative_detections(detections, max_tracks=1)), 1)

    def test_detection_answer_without_rule_event_has_no_alert_severity(self) -> None:
        sections = _build_chat_response_sections(
            "Two bicycle tracks were indexed.",
            [{"source": "detection", "frame_index": 15}],
            [],
            {},
        )

        self.assertEqual(sections["answer"], "Two bicycle tracks were indexed.")
        self.assertEqual(sections["evidence"][0]["source"], "detection")
        self.assertEqual(sections["severity"]["level"], "NONE")
        self.assertEqual(
            sections["severity"]["label"],
            "No rule-triggered alert is linked to this answer.",
        )

    def test_cited_alert_reports_its_highest_severity(self) -> None:
        event = {
            "event_id": "EVT-0007",
            "severity": "HIGH",
            "event_type": "restricted_zone_entry",
        }

        sections = _build_chat_response_sections(
            "A restricted-zone rule triggered.",
            [{"source": "security_event", "severity": "HIGH"}],
            ["EVT-0007"],
            {"EVT-0007": event},
        )

        self.assertEqual(sections["severity"]["level"], "HIGH")
        self.assertEqual(sections["severity"]["event_ids"], ["EVT-0007"])
        self.assertIn("highest severity is HIGH", sections["severity"]["label"])


if __name__ == "__main__":
    unittest.main()
