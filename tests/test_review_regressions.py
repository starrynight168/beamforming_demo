import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms import cmsaw
from run_one import build_algorithm_cmd, parameter_to_cli_args


class ReviewRegressionTests(unittest.TestCase):
    def test_explicit_common_option_overrides_algorithm_config(self):
        args = SimpleNamespace(python_exe="python", extra_algorithm_args=[],
                               common_cli_overrides={"cf_threshold": 0.4})
        config = {"algorithm_params": {"das": {"cf_threshold": 0.12}}}
        cmd = build_algorithm_cmd(args, config, {"h5_path": "data/simulation.h5", "sample_idx": 0},
                                  "das", Path("results"))
        self.assertEqual([cmd[i + 1] for i, value in enumerate(cmd) if value == "--cf_threshold"],
                         ["0.12", "0.12", "0.4"])

    def test_fdmas_rejects_unsupported_arat(self):
        from algorithms.fdmas import FDMASBeamformerIQ

        with self.assertRaisesRegex(ValueError, "ARAT aperture"):
            FDMASBeamformerIQ(None, None, 1, 1, 1, 1, 1, None, None,
                              options=SimpleNamespace(aperture_mode="arat"))

    def test_algorithm_boolean_false_omits_unsupported_negative_switch(self):
        from algorithms.esbmv import build_parser as build_esbmv_parser
        from algorithms.mv import build_parser

        parser = build_parser()
        esbmv_parser = build_esbmv_parser()
        self.assertEqual(parameter_to_cli_args(esbmv_parser, "force_gpu_eigh", False), [])
        self.assertEqual(parameter_to_cli_args(parser, "fbss", False), ["--no_fbss"])
        self.assertEqual(parameter_to_cli_args(esbmv_parser, "force_gpu_eigh", True), ["--force_gpu_eigh"])

    def test_cmsaw_resamples_iq_auxiliary_arrays_to_native_depth(self):
        z_grid = np.array([0.0, 1.0, 2.0], dtype=np.float32)
        compute_z = np.linspace(0.0, 2.0, 5, dtype=np.float32)
        sample = SimpleNamespace(c=1540.0, fc=5e6, fs=20e6, pitch=0.0003, n_elem=3,
                                 z_grid=z_grid, x_grid=np.arange(3, dtype=np.float32))
        input_data = SimpleNamespace(sample=sample, selected_angles=np.array([0.0]),
                                     i_data=np.zeros((1, 3, 3)), q_data=np.zeros((1, 3, 3)),
                                     t0=np.zeros(1))
        args = SimpleNamespace(
            h5_path="unused.h5", h5_sample_idx=0, select_angles="all", signal_domain="iq",
            c=None, dynamic_aperture=False, fbss=False, mv_axis="rx", f_number=1.5,
            mv_dl=0.01, subarray_ratio=0.5, temporal_win=1, window="rect", interp="linear",
            lmax_ratio=0.5, min_subarray_len=2, delta_max=1.0, gamma=1.0,
            clip_percentile=100.0, tgc=False, tgc_alpha=0.5, dr=60.0, output_dir="unused",
        )
        beamformer = SimpleNamespace(last_weight=torch.ones((5, 3)),
                                     last_lengths=torch.ones((1, 5, 3), dtype=torch.int64))
        saved = {}

        def save_algorithm_result(*values, **kwargs):
            saved.update(kwargs["extra_arrays"])
            return Path(tempfile.gettempdir()) / "cmsaw-review"

        with (
            patch.object(cmsaw, "build_parser", return_value=SimpleNamespace(parse_args=lambda _argv: args)),
            patch("algorithms.shared_core.runtime.resolve_device", return_value="cpu"),
            patch("algorithms.shared_core.runtime.resolve_project_path", side_effect=lambda path, _root: Path(path)),
            patch.object(cmsaw, "validate_cmsaw_params"),
            patch("algorithms.shared_core.runtime.prepare_beamforming_input", return_value=input_data),
            patch("algorithms.shared_core.runtime.algorithm_depth_grid", return_value=compute_z),
            patch("algorithms.shared_core.runtime.log_beamforming_start"),
            patch("algorithms.shared_core.runtime.build_beamformer", return_value=beamformer),
            patch("algorithms.shared_core.runtime.run_beamformer", return_value=(None, None, 0.0)),
            patch("algorithms.shared_core.runtime.beamformed_image", return_value=(
                np.ones((3, 3)), np.array([[0.0, -1.0, -2.0]] * 3),
            )),
            patch("algorithms.shared_core.runtime.save_algorithm_result", side_effect=save_algorithm_result),
            patch("algorithms.shared_core.runtime.log"),
        ):
            cmsaw.main([])

        self.assertEqual(saved["weight"].shape, (3, 3))
        self.assertEqual(saved["subarray_length"].shape, (1, 3, 3))


if __name__ == "__main__":
    unittest.main()
