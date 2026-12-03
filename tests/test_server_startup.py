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


if __name__ == "__main__":
    unittest.main()
