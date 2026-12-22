import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from algorithms.shared_core.runtime import log_beamforming_start
from shared_core.cli_logging import read_run_details, remember_run_details
from shared_core.depth_grid import format_grid, grid_coordinates_key, grid_metadata


class AlgorithmLoggingTests(unittest.TestCase):
    def test_grid_coordinates_distinguish_equal_summaries(self):
        x1 = np.array([0, 1, 2, 4]) / 1000
        x2 = np.array([0, 2, 3, 4]) / 1000
        z = np.array([1, 2]) / 1000
        self.assertEqual(format_grid(grid_metadata(x1, z)), format_grid(grid_metadata(x2, z)))
        self.assertNotEqual(grid_coordinates_key(x1, z), grid_coordinates_key(x2, z))
        self.assertEqual(grid_coordinates_key(x1, z), grid_coordinates_key(x1.copy(), z.copy()))

    def test_nested_signal_deduplication_and_independent_log(self):
        with tempfile.TemporaryDirectory() as tmp_path:
            args = SimpleNamespace(output_dir=str(tmp_path), h5_path="input.h5", h5_sample_idx=0)
            sample = SimpleNamespace(
                signal_domain="iq",
                angles=np.array([0.0]),
                n_elem=192,
                fc=5e6,
                fs=20e6,
                c=1540,
                pitch=0.00023,
                has_gt=True,
                x_grid=np.array([0.0, 0.001]),
                z_grid=np.array([0.001, 0.002]),
            )
            parameters = [("first", "a" * 80), ("second", "b" * 40)]

            def run(method, seen=None, nested=True, fields=parameters):
                env = {}
                if nested:
                    env = {"BEAMFORMING_SCENE_SUMMARY": "1", "BEAMFORMING_SEEN_DETAILS": json.dumps(seen or {})}
                output = io.StringIO()
                with patch.dict("os.environ", env, clear=True), contextlib.redirect_stdout(output):
                    log_beamforming_start(method, args, "cpu", sample, sample.angles, 0.0, None, fields)
                return output.getvalue()

            first = run("das", nested=False)
            first_log = Path(tmp_path) / "das" / "algorithm.log"
            details = read_run_details(first_log)
            self.assertIn("command", details)
            seen = {"signals": {}, "parameters": {}}
            remember_run_details(seen, "das", details)
            repeated = run("mv", seen, fields=[parameters[0], ("second", "changed")])
            sample.n_elem = 128
            changed = run("fdmas", seen)
            self.assertIn("[SIGNAL]", first)
            self.assertNotIn("[SIGNAL]", repeated)
            self.assertIn("[SIGNAL]", changed)
            self.assertIn("same_as=das | fields=first", repeated)
            self.assertIn("second=changed", repeated)
            self.assertNotIn("first=", repeated)
            log_text = (Path(tmp_path) / "mv" / "algorithm.log").read_text(encoding="utf-8")
            self.assertIn("[SIGNAL]", log_text)
            self.assertIn("[GRID]", log_text)
            self.assertIn("first=", log_text)
            self.assertIn("second=changed", log_text)

    def test_log_uses_effective_sound_speed(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(output_dir=directory, h5_path="input.h5", h5_sample_idx=0, c=1490.0)
            sample = SimpleNamespace(
                signal_domain="iq", angles=np.array([0.0]), n_elem=8, fc=5e6, fs=20e6,
                c=1540.0, pitch=0.0003, has_gt=False,
                x_grid=np.array([0.0, 0.001]), z_grid=np.array([0.001, 0.002]),
            )
            with contextlib.redirect_stdout(io.StringIO()):
                log_beamforming_start("mv", args, "cpu", sample, sample.angles, 0.0, None)
            text = (Path(directory) / "mv" / "algorithm.log").read_text(encoding="utf-8")
            self.assertIn("c=1490 m/s | wavelength=0.298 mm", text)
            args.c = None
            with contextlib.redirect_stdout(io.StringIO()):
                log_beamforming_start("mv", args, "cpu", sample, sample.angles, 0.0, None)
            text = (Path(directory) / "mv" / "algorithm.log").read_text(encoding="utf-8")
            self.assertIn("c=1540 m/s | wavelength=0.308 mm", text)

    def test_reads_only_the_current_attempt(self):
        with tempfile.TemporaryDirectory() as tmp_path:
            path = Path(tmp_path) / "algorithm.log"
            prefix = "[2026-12-02 10:00:00] [INFO] "
            path.write_text(
                prefix + "[COMMAND] python -m algorithms.das\n"
                + prefix + "[SIGNAL] domain=iq\n"
                + "[2026-12-02 10:00:01] [SUCCESS] [BEAMFORMING] elapsed=0.1s\n",
                encoding="utf-8",
            )
            self.assertTrue(read_run_details(path)["completed"])
            offset = path.stat().st_size
            with path.open("a", encoding="utf-8") as stream:
                stream.write(prefix + "[COMMAND] python -m algorithms.das --signal_domain rf\n")
            current = read_run_details(path, offset)
            self.assertNotIn("signal", current)
            self.assertNotIn("completed", read_run_details(path))
