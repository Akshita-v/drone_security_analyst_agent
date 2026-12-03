import json
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import server
from config import get_config
from fastapi.testclient import TestClient
from storage import DroneGuardStorage


class AnalysisCacheTests(unittest.TestCase):
    def _create_cache_fixture(self, temp_path: Path, sampled_frames: int = 8):
        video_path = temp_path / "input.mp4"
        telemetry_path = temp_path / "telemetry.csv"
        stored_video_path = temp_path / "stored_video.mp4"
        stored_telemetry_path = temp_path / "stored_telemetry.csv"
        annotated_path = temp_path / "annotated.mp4"
        html_path = temp_path / "report.html"
        markdown_path = temp_path / "report.md"
        json_path = temp_path / "report.json"
        for path, content in (
            (video_path, b"same video bytes"),
            (telemetry_path, b"same telemetry bytes"),
            (stored_video_path, b"same video bytes"),
            (stored_telemetry_path, b"same telemetry bytes"),
            (annotated_path, b"video"),
            (html_path, b"html"),
            (markdown_path, b"markdown"),
            (json_path, b"json"),
        ):
            path.write_bytes(content)

        run_cfg = get_config()
        metrics = {
            **server._reusable_session_settings(run_cfg),
            "video_metadata": {"duration_sec": 4.0},
            "sampled_frames": sampled_frames,
            "blip_caption_calls": 1,
            "annotated_video": str(annotated_path),
            "reports": {
                "html_report": str(html_path),
                "md_report": str(markdown_path),
                "json_report": str(json_path),
            },
        }
        db_path = temp_path / "droneguard.db"
        store = DroneGuardStorage(db_path)
        store.conn.execute(
            """
            INSERT INTO sessions (
                session_id, video_path, telemetry_path, status, summary_text, metrics_json
            ) VALUES (?, ?, ?, 'COMPLETED', ?, ?)
            """,
            (
                "DG-cached",
                str(stored_video_path),
                str(stored_telemetry_path),
                "Previously analyzed.",
                json.dumps(metrics),
            ),
        )
        store.conn.commit()
        store.close()
        return db_path, run_cfg, video_path, telemetry_path

    def test_exact_inputs_reuse_completed_result_with_sufficient_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            db_path, run_cfg, video_path, telemetry_path = self._create_cache_fixture(temp_path)

            def open_test_store() -> DroneGuardStorage:
                return DroneGuardStorage(db_path)

            with patch.object(server, "_open_store", open_test_store):
                result = server._find_reusable_session(video_path, telemetry_path, run_cfg)

            self.assertEqual(result, "DG-cached")

    def test_different_video_content_does_not_reuse_result(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            db_path, run_cfg, video_path, telemetry_path = self._create_cache_fixture(temp_path)
            video_path.write_bytes(b"DIFF video bytes")

            def open_test_store() -> DroneGuardStorage:
                return DroneGuardStorage(db_path)

            with patch.object(server, "_open_store", open_test_store):
                result = server._find_reusable_session(video_path, telemetry_path, run_cfg)

            self.assertIsNone(result)

    def test_result_with_insufficient_sampling_is_not_reused(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            db_path, run_cfg, video_path, telemetry_path = self._create_cache_fixture(
                temp_path,
                sampled_frames=2,
            )

            def open_test_store() -> DroneGuardStorage:
                return DroneGuardStorage(db_path)

            with patch.object(server, "_open_store", open_test_store):
                result = server._find_reusable_session(video_path, telemetry_path, run_cfg)

            self.assertIsNone(result)

    def test_api_returns_cached_session_flag_as_valid_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            db_path = temp_path / "test.db"

            def open_test_store() -> DroneGuardStorage:
                return DroneGuardStorage(db_path)

            with (
                patch.object(server, "_open_store", open_test_store),
                patch.object(server, "outputs_root", temp_path),
                patch.object(server, "_find_reusable_session", return_value="DG-cached"),
                TestClient(server.app) as client,
            ):
                response = client.post(
                    "/api/run",
                    files={
                        "video": ("video.mp4", io.BytesIO(b"video"), "video/mp4"),
                        "telemetry": ("telemetry.csv", io.BytesIO(b"telemetry"), "text/csv"),
                    },
                    data={"fps": "1", "fast": "true"},
                )

            self.assertEqual(response.status_code, 202)
            self.assertEqual(
                response.json(),
                {
                    "session_id": "DG-cached",
                    "status": "COMPLETED",
                    "status_url": "/api/runs/DG-cached",
                    "reused": True,
                },
            )


if __name__ == "__main__":
    unittest.main()
