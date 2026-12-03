from concurrent.futures import Future
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from config import AppConfig

import server
from storage import DroneGuardStorage


class PendingExecutor:
    def __init__(self) -> None:
        self.submissions: list[tuple[object, tuple[object, ...]]] = []

    def submit(self, function: object, *args: object) -> Future[dict[str, object]]:
        self.submissions.append((function, args))
        return Future()


class ServerJobTests(unittest.TestCase):
    def test_render_run_uses_memory_safe_profile_even_when_fast_is_off(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            executor = PendingExecutor()
            run_cfg = AppConfig()

            with (
                patch.dict(os.environ, {"PORT": "10000"}, clear=True),
                patch.object(server, "_run_executor", executor),
                patch.object(server, "_run_jobs", {}),
                patch.object(server, "get_config", return_value=run_cfg),
                patch.object(server, "outputs_root", temp_path),
            ):
                accepted = server.api_run(None, None, 2.2, False)

            queued_cfg = executor.submissions[0][1][0]
            self.assertEqual(accepted["profile"], "render-safe")
            self.assertEqual(queued_cfg.video.target_fps, 1.0)
            self.assertFalse(queued_cfg.caption.enabled)
            self.assertTrue(queued_cfg.video.fast_mode)
            self.assertEqual(queued_cfg.vision.imgsz, 640)

    def test_analysis_is_queued_and_status_is_pollable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            executor = PendingExecutor()

            def open_test_store() -> DroneGuardStorage:
                return DroneGuardStorage(temp_path / "test.db")

            with (
                patch.object(server, "_run_executor", executor),
                patch.object(server, "_run_jobs", {}),
                patch.object(server, "_open_store", open_test_store),
                patch.object(server, "outputs_root", temp_path),
            ):
                accepted = server.api_run(None, None, None, False)
                session_id = accepted["session_id"]

                self.assertEqual(accepted["status"], "RUNNING")
                self.assertEqual(len(executor.submissions), 1)
                self.assertEqual(server.get_run_status(session_id)["status"], "RUNNING")

                with self.assertRaises(HTTPException) as raised:
                    server.api_run(None, None, None, False)
                self.assertEqual(raised.exception.status_code, 409)


if __name__ == "__main__":
    unittest.main()
