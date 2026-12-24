import unittest
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from tools.code.compare_apertures import comparison_pairs, options_for, reconstruct


class ApertureComparisonTests(unittest.TestCase):
    def test_registered_algorithm_uses_declared_modes(self):
        from algorithms.shared_core import registry

        with patch.object(registry, "algorithm_metadata", return_value={"supported_aperture_modes": ("discrete",)}):
            self.assertEqual(comparison_pairs(["das"], ["geometry"]), [])
        with patch.object(registry, "algorithm_metadata", return_value={"supported_aperture_modes": ("discrete", "geometry")}):
            self.assertIn(("das", "geometry"), comparison_pairs(["das"], ["geometry"]))
        _, opts = options_for("das", "discrete", self.args)
        self.assertEqual(opts.aperture_mode, "discrete")

    def setUp(self):
        rng = np.random.default_rng(15)
        i, q = rng.normal(size=(2, 1, 256, 8)).astype(np.float32)
        self.data = SimpleNamespace(
            sample=SimpleNamespace(z_grid=np.array([.001, .002], np.float32),
                                   x_grid=np.array([-.001, 0., .001], np.float32),
                                   n_elem=8, pitch=.0003, c=1540., fc=5e6, fs=20e6,
                                   angles=np.array([0.], np.float32)),
            i_data=i, q_data=q, selected_angles=np.array([0.], np.float32), t0=np.array([0.], np.float32))
        self.args = SimpleNamespace(f_number=1.5, cf_threshold=.12, arat_normalization="nominal")
        self.device = torch.device("cpu")

    def test_configured_algorithms_use_registered_modes_and_parameters(self):
        self.assertEqual(
            comparison_pairs(["das", "fdmas"], ["discrete", "arat"]),
            [("das", "discrete"), ("das", "arat"), ("fdmas", "discrete")],
        )
        self.args.experiment_config = {
            "algorithm_params": {"mv": {"mv_dl": 0.2}},
            "aperture_comparison": {"algorithm_params": {"mv": {"mv_dl": 0.3}}},
        }
        _, opts = options_for("mv", "discrete", self.args)
        self.assertEqual(opts.mv_dl, 0.3)
        module, opts = options_for("das", "arat", self.args)
        image, counts, _ = reconstruct("das", "arat", self.data, module, opts, self.device)
        self.assertEqual(image.shape, counts.shape)

    def test_point_target_entry_reads_algorithm_selection_from_config(self):
        from tools.code import generate_point_target_images

        config = {"point_target_images": {"algorithms": ["fdmas"]}}
        stderr = StringIO()
        with patch.object(generate_point_target_images, "common_load_config", return_value=config), redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as error:
                generate_point_target_images.main(["--aperture-mode", "arat"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("algorithm fdmas does not support aperture-mode", stderr.getvalue())

    def test_all_pairs_and_alias(self):
        for algorithm in ("das", "mv"):
            for mode in ("discrete", "geometry", "arat"):
                with self.subTest(algorithm=algorithm, mode=mode):
                    module, opts = options_for(algorithm, mode, self.args)
                    image, counts, _ = reconstruct(algorithm, mode, self.data, module, opts, self.device)
                    self.assertEqual(image.shape, (2, 3))
                    self.assertTrue(np.isfinite(image).all())
                    self.assertTrue(np.all((counts >= 0) & (counts <= 8)))

    def test_reject_unsupported_arat(self):
        module, opts = options_for("mv", "arat", self.args)
        opts.mv_axis = "joint"
        with self.assertRaisesRegex(ValueError, "mv_axis|receive-axis"):
            reconstruct("mv", "arat", self.data, module, opts, self.device)
