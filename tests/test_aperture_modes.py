import unittest
from types import SimpleNamespace

import numpy as np
import torch

from algorithms.shared_core.runtime import build_beamformer
from algorithms.shared_core.runtime import method_parameter_defaults
from algorithms.shared_core.registry import available_aperture_modes, validate_algorithm_options
from algorithms.shared_core.registry import find_beamformer_class
from algorithms.shared_core.geometric import coherence_tensors, pixel_mv
from algorithms.shared_core.registry import import_traditional_algorithm
from shared_core.geometry import geometric_aperture
from shared_core.geometry import aperture_channel_count


class ApertureModeTests(unittest.TestCase):
    def test_mode_constraints_and_parameter_discovery(self):
        self.assertEqual(method_parameter_defaults("mv")["mv_axis"], "rx")
        self.assertNotIn("h5_path", method_parameter_defaults("mv"))
        options = {"aperture_mode": "arat", "signal_domain": "iq", "window": "rect", "mv_axis": "rx"}
        validate_algorithm_options("mv", options)
        for key, value in (("signal_domain", "rf"), ("window", "hann"), ("mv_axis", "tx")):
            invalid = {**options, key: value}
            self.assertNotIn("arat", available_aperture_modes("mv", invalid))
            with self.assertRaisesRegex(ValueError, key):
                validate_algorithm_options("mv", invalid)
        with self.assertRaises(ValueError):
            validate_algorithm_options("fdmas", options)

    def test_arat_receive_mv_variants(self):
        for name in ("mv", "ccmv", "esbmv", "gcfmv"):
            with self.subTest(name=name):
                module = import_traditional_algorithm(name)
                opts = module.build_parser().parse_args([])
                opts.signal_domain, opts.aperture_mode = "iq", "arat"
                opts.dynamic_aperture, opts.window, opts.temporal_win = True, "rect", 1
                bf = build_beamformer(find_beamformer_class(module, name), self.z, self.x, 8,
                                      .0003, 1540., 5e6, 20e6, np.zeros(1), self.angles, opts, torch.device("cpu"))
                i, q = bf(self.i, self.q, self.angles, np.zeros(1), 20e6)
                self.assertEqual(i.shape, (3, 3))
                self.assertTrue(np.isfinite(i).all() and np.isfinite(q).all())

    def test_arat_explicit_das_strategy_supports_subclasses(self):
        from algorithms.das import DASBeamformerIQ

        class NewDASBeamformerIQ(DASBeamformerIQ):
            arat_strategy = "das"

        opts = import_traditional_algorithm("das").build_parser().parse_args([])
        opts.aperture_mode = "arat"
        outputs = []
        for cls in (DASBeamformerIQ, NewDASBeamformerIQ):
            bf = build_beamformer(cls, self.z, self.x, 8, .0003, 1540., 5e6, 20e6,
                                  np.zeros(1), self.angles, opts, "cpu", method_name="das")
            outputs.append(bf(self.i, self.q, self.angles, np.zeros(1), 20e6))
        for actual, expected in zip(outputs[1], outputs[0]):
            np.testing.assert_allclose(actual, expected)

    def test_arat_mv_normalization(self):
        module = import_traditional_algorithm("mv")
        opts = module.build_parser().parse_args([])
        opts.signal_domain, opts.aperture_mode = "iq", "arat"
        opts.dynamic_aperture, opts.window, opts.temporal_win = True, "rect", 1
        outputs = {}
        for mode in ("active", "nominal", "sum"):
            opts.arat_normalization = mode
            bf = build_beamformer(module.RowDynamicMVBeamformerIQ, self.z, self.x, 8, .0003,
                                  1540., 5e6, 20e6, np.zeros(1), self.angles, opts, torch.device("cpu"))
            i, q = bf(self.i, self.q, self.angles, np.zeros(1), 20e6)
            outputs[mode] = i + 1j * q
        counts = bf.last_aperture_counts[0]
        nominal = np.clip(aperture_channel_count(self.z.astype(np.float64), opts.f_number, .0003), 1, 8)[:, None]
        np.testing.assert_allclose(outputs["nominal"], outputs["active"] * counts / nominal, rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(outputs["sum"], outputs["active"] * counts, rtol=2e-5, atol=2e-5)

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

    def test_single_source_of_truth_specs_and_consumers(self):
        from algorithms.shared_core.registry import (
            SUPPORTED_ALGORITHMS,
            default_algorithm_labels,
            supported_aperture_modes,
        )
        from algorithms.shared_core.runtime import parameter_specs
        from evaluation.plot_metrics import get_color, is_reference_method
        from tools.code.run_ablation import _param_choices, available_params

        self.assertIn("mv_axis", {name for _, name, _, _ in available_params({}, "mv")})

        self.assertEqual(supported_aperture_modes("fdmas"), ("discrete", "geometry"))
        self.assertEqual(supported_aperture_modes("cmsaw"), ("discrete", "geometry"))
        self.assertEqual(parameter_specs("fdmas")["aperture_mode"]["choices"], ("discrete", "geometry"))
        self.assertIn("cf_threshold", parameter_specs("das"))

        for alg in SUPPORTED_ALGORITHMS:
            label = default_algorithm_labels()[alg]
            self.assertTrue(is_reference_method(label))
            self.assertTrue(get_color(label).startswith("#"))

        self.assertEqual(_param_choices("aperture_mode", "fdmas"), ("discrete", "geometry"))
        self.assertEqual(_param_choices("aperture_mode", "das"), ("discrete", "geometry", "arat"))
        das_param_names = {name for _, name, _, _ in available_params({"params": {"aperture_mode": "discrete"}}, "das")}
        self.assertIn("aperture_mode", das_param_names)
        self.assertNotIn("cf_threshold", das_param_names)
        das_arat_names = {name for _, name, _, _ in available_params({"params": {"aperture_mode": "arat"}}, "das")}
        self.assertTrue({"cf_threshold", "arat_normalization"} <= das_arat_names)

    def test_p1_ablation_override_and_point_target_merge(self):
        from algorithms.cmsaw import CMSAWBeamformerIQ
        from algorithms.shared_core.runtime import resolve_beamformer_parameters
        from evaluation.plot_metrics import get_color, is_reference_method, paginate_methods
        from tools.code.run_ablation import _param_choices
        from tools.shared.ablation import build_config

        # 1. Global ablation clears conflicting algorithm_params override so the ablated value takes effect.
        resolved = resolve_beamformer_parameters(
            "das", {"aperture_mode": "arat", "signal_domain": "iq"}, {"cf_threshold": 0.25},
        )
        self.assertEqual(resolved["aperture_mode"], "arat")
        self.assertEqual(resolved["cf_threshold"], 0.25)

        base = {
            "algorithms": ["das"],
            "params": {"aperture_mode": "arat", "cf_threshold": 0.12},
            "algorithm_params": {"das": {"cf_threshold": 0.12, "arat_normalization": "nominal"}},
        }
        ablated = build_config(base, "data/simulation.h5", 0, "das", "global", "cf_threshold", 0.9, "s0")
        self.assertEqual(ablated["params"]["cf_threshold"], 0.9)
        self.assertNotIn("cf_threshold", ablated["algorithm_params"]["das"])
        self.assertEqual(ablated["algorithm_params"]["das"]["arat_normalization"], "nominal")

        # 2. CMSAW direct init rejects arat.
        with self.assertRaises(ValueError):
            CMSAWBeamformerIQ(
                self.z, self.x, 8, .0003, 1540., 5e6, 20e6, np.zeros(1), self.angles,
                options=type("O", (), {"signal_domain": "iq", "aperture_mode": "arat", "dynamic_aperture": True})(),
            )

        # 3. plot_metrics normalizes underscores and paginates >8 methods.
        self.assertTrue(is_reference_method("CC_MV"))
        self.assertEqual(get_color("CC_MV"), get_color("CC-MV"))
        pages = paginate_methods(["GT", "DAS", "MV", "CC-MV", "ESBMV", "GCF-MV", "CMSAW", "F-DMAS", "EXTRA_1", "EXTRA_2"])
        self.assertGreater(len(pages), 1)

        # 4. run_ablation filters arat when non-IQ.
        self.assertEqual(_param_choices("aperture_mode", "das", {"params": {"signal_domain": "rf"}}), ("discrete", "geometry"))

        # 5. Unified public interface: algorithm_spec, algorithm_choices, validate_parameter_value.
        from algorithms.shared_core.registry import algorithm_choices, algorithm_spec, list_algorithms
        from algorithms.shared_core.runtime import is_integer_param, validate_parameter_value

        self.assertEqual(tuple(algorithm_choices()), list_algorithms())
        self.assertEqual(algorithm_spec("das")["supported_aperture_modes"], ("discrete", "geometry", "arat"))
        self.assertTrue(is_integer_param("mv", "temporal_win"))
        self.assertEqual(validate_parameter_value("das", "cf_threshold", "0.25"), 0.25)
        with self.assertRaises(ValueError):
            validate_parameter_value("das", "cf_threshold", "1.5")


if __name__ == "__main__":
    unittest.main()
