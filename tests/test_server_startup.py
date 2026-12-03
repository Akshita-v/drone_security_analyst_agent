import io
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import server


class ServerStartupTests(unittest.TestCase):
    def test_render_port_uses_container_host_and_port(self) -> None:
        with patch.dict(os.environ, {"PORT": "10000"}, clear=True):
            self.assertEqual(
                server._resolve_server_address("127.0.0.1", 8000),
                ("0.0.0.0", 10000, False),
            )

    def test_existing_healthy_local_server_is_reused(self) -> None:
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(server, "_port_is_in_use", return_value=True),
            patch.object(server, "_healthy_droneguard_server", return_value=True),
            patch.object(server.uvicorn, "run") as run_server,
            redirect_stdout(io.StringIO()) as output,
        ):
            server.serve()

        run_server.assert_not_called()
        self.assertIn("already running at http://127.0.0.1:8000", output.getvalue())

    def test_unrelated_local_port_conflict_is_explained(self) -> None:
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(server, "_port_is_in_use", return_value=True),
            patch.object(server, "_healthy_droneguard_server", return_value=False),
        ):
            with self.assertRaisesRegex(RuntimeError, "Port 8000 is already in use"):
                server.serve()

    def test_dashboard_api_responses_use_safe_json_reader(self) -> None:
        html = server.home()
        self.assertIn("async function readJsonResponse(response, operation)", html)
        self.assertNotIn("await res.json()", html)
        self.assertNotIn("await response.json()", html)
        for operation in (
            "Loading saved sessions",
            "Loading session details",
            "Searching indexed detections",
            "Answering question",
        ):
            self.assertIn(operation, html)

    def test_web_server_import_does_not_load_ml_frameworks(self) -> None:
        import subprocess
        import sys

        code = (
            "import sys, server; "
            "assert not any(name in sys.modules for name in "
            "('torch', 'transformers', 'ultralytics'))"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=server.Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
