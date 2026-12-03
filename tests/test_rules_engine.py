import tempfile
import unittest
from pathlib import Path

import numpy as np

from rules_engine import RulesEngine
from vision_tracker import Detection, Track


class RulesEngineTests(unittest.TestCase):
    def test_restricted_zone_entry_saves_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            evidence_dir = Path(temp_dir)
            detection = Detection("person", 0, 0.9, (10.0, 10.0, 30.0, 30.0))
            track = Track(
                track_id=7,
                class_name="person",
                first_seen_sec=1.0,
                last_seen_sec=1.0,
                last_bbox=detection.bbox,
                observations=[{"center": detection.center}],
            )
            rules = RulesEngine(
                restricted_zone=[(0, 0), (95, 0), (95, 95), (0, 95)],
                main_gate_zone=[],
            )

            events = rules.evaluate(
                frame_index=3,
                timestamp_sec=1.0,
                frame_bgr=np.zeros((96, 96, 3), dtype=np.uint8),
                matched_pairs=[(detection, 7)],
                active_tracks={7: track},
                telemetry_match={"status": "MATCHED", "record": {"battery": 88}},
                evidence_dir=evidence_dir,
            )

            alert = next(event for event in events if event.event_type == "restricted_zone_entry")
            self.assertEqual(alert.severity, "HIGH")
            self.assertEqual(alert.track_id, 7)
            self.assertEqual(alert.telemetry_status, "MATCHED")
            self.assertIsNotNone(alert.evidence_path)
            self.assertTrue(Path(alert.evidence_path).is_file())


if __name__ == "__main__":
    unittest.main()
