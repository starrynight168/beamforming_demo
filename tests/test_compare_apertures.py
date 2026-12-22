import unittest
from types import SimpleNamespace

import numpy as np
import torch

from algorithms.arat_das import ARATDASBeamformerIQ
from algorithms.shared_core.runtime import build_beamformer
from tools.code.compare_apertures import options_for, reconstruct


class ApertureComparisonTests(unittest.TestCase):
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

    def test_all_pairs_and_alias(self):
        for algorithm in ("das", "mv"):
            for mode in ("discrete", "geometry", "arat"):
                with self.subTest(algorithm=algorithm, mode=mode):
                    module, opts = options_for(algorithm, mode, self.args)
                    image, counts, _ = reconstruct(algorithm, mode, self.data, module, opts, self.device)
                    self.assertEqual(image.shape, (2, 3))
                    self.assertTrue(np.isfinite(image).all())
                    self.assertTrue(np.all((counts >= 0) & (counts <= 8)))
                    if (algorithm, mode) == ("das", "arat"):
                        s = self.data.sample
                        alias = build_beamformer(ARATDASBeamformerIQ, s.z_grid, s.x_grid, 8, s.pitch,
                                                 s.c, s.fc, s.fs, self.data.t0, s.angles, opts, self.device)
                        i, q = alias(self.data.i_data, self.data.q_data, self.data.selected_angles,
                                     self.data.t0, s.fs)
                        np.testing.assert_allclose(image, i + 1j * q, atol=1e-6)

    def test_reject_unsupported_arat(self):
        module, opts = options_for("mv", "arat", self.args)
        opts.mv_axis = "joint"
        with self.assertRaisesRegex(ValueError, "receive-axis"):
            reconstruct("mv", "arat", self.data, module, opts, self.device)
