import tempfile
import unittest
from pathlib import Path

from shared_core.cli_logging import write_log_line


class LoggingTests(unittest.TestCase):
    def test_log_creates_parent_and_normalizes_crlf(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nested" / "run.log"
            write_log_line("[2026-01-01 00:00:00] [INFO] [TEST] line\r\n", path=path, console=False)
            self.assertEqual(path.read_bytes().replace(b"\r\n", b"\n"), b"[2026-01-01 00:00:00] [INFO] [TEST] line\n")
