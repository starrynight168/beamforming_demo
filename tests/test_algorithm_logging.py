import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from algorithms.shared_core.common import log_beamforming_start


class AlgorithmLoggingTests(unittest.TestCase):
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

            def run(previous=None):
                env = {"BEAMFORMING_SCENE_SUMMARY": "1"}
                if previous is not None:
                    env["BEAMFORMING_PREVIOUS_SIGNAL"] = previous
                output = io.StringIO()
                with patch.dict("os.environ", env, clear=True), contextlib.redirect_stdout(output):
                    log_beamforming_start("das", args, "cpu", sample, sample.angles, 0.0, None, parameters)
                return output.getvalue()

            first = run()
            recorded = (Path(tmp_path) / "das" / "algorithm.log").read_text(encoding="utf-8")
            signal = next(line.split("[SIGNAL] ", 1)[1] for line in recorded.splitlines() if "[SIGNAL] " in line)
            repeated = run(signal)
            changed = run(signal.replace("C=192", "C=128"))
            self.assertIn("[SIGNAL]", first)
            self.assertNotIn("[SIGNAL]", repeated)
            self.assertIn("[SIGNAL]", changed)
            self.assertEqual(repeated.count("[PARAMETERS]"), 2)
            log_text = (Path(tmp_path) / "das" / "algorithm.log").read_text(encoding="utf-8")
            self.assertEqual(log_text.count("[SIGNAL]"), 3)
            self.assertIn("[GRID]", log_text)
            self.assertIn("first=", log_text)
            self.assertIn("second=", log_text)
