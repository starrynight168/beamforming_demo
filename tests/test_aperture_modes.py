import unittest
from types import SimpleNamespace

import numpy as np
import torch

from algorithms.shared_core.runtime import build_beamformer
from algorithms.shared_core.registry import find_beamformer_class
from algorithms.shared_core.geometric import coherence_tensors, pixel_mv
from algorithms.shared_core.registry import import_traditional_algorithm
from shared_core.geometry import geometric_aperture


class ApertureModeTests(unittest.TestCase):
    def setUp(self):
        self.z = np.array([.001, .0016, .0024], np.float32)
        self.x = np.array([-.00105, 0, .00105], np.float32)
        self.angles = np.array([0.], np.float32)
        rng = np.random.default_rng(12)
        self.i, self.q = rng.normal(size=(2, 1, 256, 8)).astype(np.float32)

    def test_geometry_limits(self):
        counts, starts, _ = geometric_aperture(self.x, self.z, .0003, 8, 1.5)
        positions = (np.arange(8) - 3.5) * .0003
        expected = abs(self.x[None, :, None] - positions) <= self.z[:, None, None] / 3
        np.testing.assert_array_equal(counts, expected.sum(axis=-1))
        for row, col in np.ndindex(counts.shape):
            if counts[row, col]:
                np.testing.assert_array_equal(np.flatnonzero(expected[row, col]),
                                              np.arange(starts[row, col], starts[row, col] + counts[row, col]))

    def test_geometry_at_array_edges(self):
        end = 127 * .0003 / 2
        counts, starts, edge = geometric_aperture([-end, 0, end, .1], [.02], .0003, 128, 1.5)
        np.testing.assert_array_equal(counts[0], [23, 44, 23, 0])
        np.testing.assert_array_equal(starts[0, :3], [0, 42, 105])
        np.testing.assert_array_equal(edge[0], [True, False, True, True])

    def test_traditional_modes(self):
        for name in ("das", "fdmas", "mv", "ccmv", "esbmv", "gcfmv", "cmsaw"):
            module = import_traditional_algorithm(name)
            cls = find_beamformer_class(module, name)
            for mode in ("discrete", "geometry"):
                with self.subTest(name=name, mode=mode):
                    opts = module.build_parser().parse_args([])
                    opts.signal_domain = "iq"
                    opts.aperture_mode = mode
                    opts.dynamic_aperture = True
                    opts.f_number = 1.5
                    opts.window = "rect"
                    bf = build_beamformer(cls, self.z, self.x, 8, .0003, 1540., 5e6, 20e6,
                                          np.array([0.], np.float32), self.angles, opts, torch.device("cpu"))
                    i, q = bf(self.i, self.q, self.angles, np.array([0.], np.float32), 20e6)
                    self.assertEqual(i.shape, (3, 3))
                    self.assertTrue(np.isfinite(i).all() and np.isfinite(q).all())

    def test_geometric_mv_matches_pixel_reference(self):
        module = import_traditional_algorithm("mv")
        opts = module.build_parser().parse_args([])
        opts.signal_domain, opts.aperture_mode = "iq", "geometry"
        opts.dynamic_aperture, opts.f_number, opts.window = True, 1.5, "rect"
        opts.temporal_win, opts.subarray_ratio, opts.mv_dl, opts.fbss = 3, .5, .01, True
        opts.mv_axis, opts.interp = "rx", "cubic"
        cls = find_beamformer_class(module, "mv")
        bf = build_beamformer(cls, self.z, self.x, 8, .0003, 1540., 5e6, 20e6,
                              np.array([0.], np.float32), self.angles, opts, torch.device("cpu"))
        i, q = bf(self.i, self.q, self.angles, np.array([0.], np.float32), 20e6)
        data = SimpleNamespace(sample=SimpleNamespace(z_grid=self.z, x_grid=self.x, n_elem=8,
                               pitch=.0003, c=1540., fc=5e6, fs=20e6), i_data=self.i,
                               q_data=self.q, selected_angles=self.angles, t0=np.array([0.], np.float32))
        counts, starts, _ = geometric_aperture(self.x, self.z, .0003, 8, 1.5)
        reference, _ = pixel_mv(data, counts, opts, torch.device("cpu"), coherence_tensors(data, "cpu"), starts)
        np.testing.assert_allclose(i + 1j * q, reference, atol=2e-5, rtol=2e-4)

    def test_geometric_mv_transmit_and_joint(self):
        module = import_traditional_algorithm("mv")
        cls = find_beamformer_class(module, "mv")
        angles = np.array([-.05, .05], np.float32)
        i_data = np.repeat(self.i, 2, axis=0)
        q_data = np.repeat(self.q, 2, axis=0)
        for axis in ("tx", "joint"):
            with self.subTest(axis=axis):
                opts = module.build_parser().parse_args([])
                opts.signal_domain, opts.aperture_mode, opts.mv_axis = "iq", "geometry", axis
                opts.dynamic_aperture, opts.f_number, opts.window = True, 1.5, "rect"
                opts.temporal_win, opts.subarray_ratio, opts.mv_dl = 3, .5, .01
                bf = build_beamformer(cls, self.z, self.x, 8, .0003, 1540., 5e6, 20e6,
                                      np.zeros(2, np.float32), angles, opts, torch.device("cpu"))
                i, q = bf(i_data, q_data, angles, np.zeros(2, np.float32), 20e6)
                self.assertTrue(np.isfinite(i).all() and np.isfinite(q).all())


if __name__ == "__main__":
    unittest.main()
