import argparse
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms.shared_core.beamforming import joint_spatial_covariance

import h5py
import numpy as np
import torch

from shared_core.h5_metadata import write_h5_schema
from algorithms import ccmv, cmsaw, das, esbmv, fdmas, gcfmv, mv, template_algorithm
from algorithms.shared_core import beamforming
from algorithms.shared_core.inputs import (
    BeamformingInput as common_BeamformingInput,
    PackedSample as common_PackedSample,
    _H5_SAMPLE_CACHE as common__H5_SAMPLE_CACHE,
    _load_cached_sample as common__load_cached_sample,
)
from shared_core.depth_grid import adaptive_rf_depth_subdivisions as common_adaptive_rf_depth_subdivisions
from shared_core.images import beamformed_envelope as common_beamformed_envelope
from shared_core.depth_grid import beamforming_depth_grid as common_beamforming_depth_grid
from algorithms.shared_core.runtime import build_beamformer as common_build_beamformer
from algorithms.shared_core.inputs import (
    load_from_h5 as common_load_from_h5,
    prepare_beamforming_input as common_prepare_beamforming_input,
)
from shared_core.depth_grid import (
    resample_depth as common_resample_depth,
    subdivide_depth_grid as common_subdivide_depth_grid,
)
from algorithms.shared_core.beamforming import (
    aperture_start_indices,
    generalized_coherence_factor,
    mv_row_output,
)
from algorithms.shared_core.mv_math import normalized_mv_weights, spatial_temporal_covariance
from algorithms.shared_core.runtime import WINDOW_CHOICES
from shared_core.images import envelope_to_db
from algorithms.shared_core.runtime import merge_common_params
from algorithms.shared_core.beamforming import generalized_coherence_factor_2d


class BeamformerRegressionTests(unittest.TestCase):
    def test_normalization_diagnostic_uses_beamformer_aperture(self):
        from types import SimpleNamespace
        from tools.code.compare_input_normalization import _sample_vectors

        sample = SimpleNamespace(
            x_grid=np.array([0.75 * 0.0003]), z_grid=np.array([0.0004]),
            n_elem=8, pitch=0.0003, c=1540, fc=5e6, fs=1e6,
            angles=np.array([0.0]), t0_vec=np.array([0.0]), signal_domain="rf",
            i_data=np.zeros((1, 100, 8)), q_data=np.zeros((1, 100, 8)),
        )
        _, _, mask = _sample_vectors(sample, 1, 0, 1.0, "cpu")
        self.assertEqual(mask[0, 0].nonzero().flatten().tolist(), [4, 5])
        _, _, mask = _sample_vectors(sample, 1, 0, 0.01, "cpu")
        self.assertEqual(int(mask.sum()), 8)

    modules = (das, mv, ccmv, esbmv, gcfmv, fdmas, cmsaw)

    def options(self, module, **changes):
        options = module.build_parser().parse_args([])
        options.dynamic_aperture = False
        options.tgc = False
        options.interp = "linear"
        options.window = "rect"
        vars(options).update(changes)
        return options

    def beamformer(self, module, options, z=(1.0,), x=(0.0,), channels=8, **changes):
        cls = (module.DASBeamformerIQ if module is das else
               module.FDMASBeamformerIQ if module is fdmas else
               module.CMSAWBeamformerIQ if module is cmsaw else
               module.RowDynamicCCMVBeamformerIQ if module is ccmv else
               module.RowDynamicMVBeamformerIQ)
        parameters = dict(options=options, device=getattr(self, "device", "cpu"))
        if module in (mv, ccmv, esbmv, gcfmv, cmsaw):
            parameters.update(temporal_win=1, subarray_ratio=0.5, mv_dl=0.0)
        parameters.update(changes)
        return cls(np.array(z), np.array(x), channels, 1.0, 1.0, 0.0, 1.0,
                   np.zeros(1), np.zeros(1), **parameters)

    def test_constructors_work_without_global_cli_args(self):
        for module in self.modules:
            with self.subTest(module=module.METHOD_NAME), patch.object(module, "args", None, create=True):
                self.beamformer(module, None)

    def test_ccmv_reuses_mv_parameters_and_dynamic_geometry(self):
        self.assertIs(ccmv.RowDynamicCCMVBeamformerIQ.__call__, mv.RowDynamicMVBeamformerIQ.__call__)
        expected = vars(mv.build_parser().parse_args([])).copy()
        actual = vars(ccmv.build_parser().parse_args([])).copy()
        self.assertEqual(expected.pop("mv_dl"), 0.0)
        self.assertEqual(actual.pop("mv_dl"), 0.1)
        self.assertEqual(actual, expected)
        geometry = (np.array([0.002, 0.012, 0.03]), np.array([-0.001, 0.0, 0.001]),
                    128, 0.0003, 1540.0, 5e6, 20e6, np.zeros(1), np.zeros(1))
        parameters = {"mv_dl": 0.1, **{name: actual[name] for name in ("fbss", "subarray_ratio", "temporal_win")}}
        baseline = mv.RowDynamicMVBeamformerIQ(*geometry, options=mv.build_parser().parse_args([]), **parameters)
        cross = ccmv.RowDynamicCCMVBeamformerIQ(*geometry, options=ccmv.build_parser().parse_args([]), **parameters)
        sizes = []
        for left, right in zip(baseline.row_cache, cross.row_cache):
            sizes.append(right["aperture_size"])
            for name in ("aperture_size", "subarray_size", "subarray_count"):
                self.assertEqual(left[name], right[name])
            torch.testing.assert_close(left["ch_idx_t"], right["ch_idx_t"])
        self.assertGreater(len(set(sizes)), 1)

    def test_config_rejects_unsupported_default_choices(self):
        for name in ("window", "interp"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                merge_common_params({"params": {name: "unsupported"}})

    def test_dynamic_geometry_das_uses_geometric_channel_mask(self):
        geometry = self.beamformer(
            das,
            self.options(das, aperture_mode="geometry", dynamic_aperture=True),
            z=(2.0,),
            x=(-3.5,),
        )
        discrete = self.beamformer(
            das,
            self.options(das, aperture_mode="discrete", dynamic_aperture=True),
            z=(2.0,),
            x=(-3.5,),
        )
        self.assertEqual(torch.where(geometry.window[0, 0] != 0)[0].tolist(), [0])
        self.assertEqual(torch.where(discrete.window[0, 0] != 0)[0].tolist(), [0, 1])

    def test_coherent_signal_gain_is_preserved_with_each_window(self):
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        signal = np.ones((1, 16, 8), dtype=np.float32)
        for device in devices:
            with patch.object(self, "device", device, create=True):
                for module in self.modules:
                    for window in WINDOW_CHOICES:
                        with self.subTest(device=device, module=module.METHOD_NAME, window=window):
                            bf = self.beamformer(module, self.options(module, window=window))
                            i, q = bf(signal, np.zeros_like(signal), np.zeros(1), np.zeros(1), 1.0)
                            np.testing.assert_allclose(i, 1.0, atol=2e-4)
                            np.testing.assert_allclose(q, 0.0, atol=1e-6)

    def test_mv_methods_preserve_remaining_valid_channels_at_sample_boundary(self):
        signal = np.ones((1, 3, 3), dtype=np.float32)
        for module in (mv, esbmv, gcfmv):
            with self.subTest(module=module.METHOD_NAME):
                options = self.options(module)
                if module is gcfmv:
                    options.gcf_power = 0.0
                bf = self.beamformer(module, options, z=(1.0, 2.0), x=(1.0,),
                                     channels=3, subarray_ratio=1.0)
                i, q = bf(signal, np.zeros_like(signal), np.zeros(1), np.zeros(1), 1.0)
                np.testing.assert_allclose(i[:, 0], [1.0, 0.0], atol=1e-6)
                np.testing.assert_allclose(q, 0.0, atol=1e-6)

    def test_input_angle_channel_shape_and_sampling_frequency_are_checked(self):
        signal = np.ones((1, 16, 8), dtype=np.float32)
        for module in self.modules:
            bf = self.beamformer(module, self.options(module))
            for angles, samples, frequency in (([0.0, 1.0], signal, 1.0),
                                                ([0.0], signal[..., :4], 1.0),
                                                ([0.0], signal, 2.0)):
                with self.subTest(module=module.METHOD_NAME), self.assertRaises(ValueError):
                    bf(samples, np.zeros_like(samples), np.array(angles), np.zeros(1), frequency)

    def test_mv_fallback_keeps_valid_channels_at_zero_taper_weights(self):
        data = torch.tensor([[[3 + 2j], [0], [0]]], dtype=torch.complex64)
        valid = torch.tensor([[[1.0], [0.0], [0.0]]])
        row = dict(window=None, aperture_window=torch.tensor([0.0, 1.0, 0.0]),
                   ch_idx_t=torch.arange(3).view(1, 3, 1))
        subarrays = data.unfold(1, 3, 1).permute(0, 3, 1, 2)
        weights = torch.full((1, 3, 1), 1 / 3, dtype=torch.complex64)
        output = mv_row_output(weights, subarrays, data, valid, row)
        torch.testing.assert_close(output.squeeze(), torch.tensor(3 + 2j))

    def test_mv_solver_is_scale_invariant_and_regularizes_rank_deficiency(self):
        steering = torch.ones((1, 2, 1), dtype=torch.complex64)
        covariance = torch.diag(torch.tensor([2.0, 1.0], dtype=torch.complex64))[None]
        for scale in (1e-30, 1.0, 1e30):
            weights = normalized_mv_weights(covariance * scale, steering)
            torch.testing.assert_close(weights.real.squeeze(), torch.tensor([1 / 3, 2 / 3]))
        steering = torch.ones((2, 8, 1), dtype=torch.complex64)
        covariance = torch.ones((2, 8, 8), dtype=torch.complex64)
        covariance[1].zero_()
        weights = normalized_mv_weights(covariance, steering)
        self.assertTrue(torch.isfinite(weights).all())
        torch.testing.assert_close(weights[0].sum(), torch.tensor(1.0 + 0j))
        torch.testing.assert_close(weights[1], torch.zeros_like(weights[1]))

    def test_weighted_covariance_is_normalized_and_preserves_snapshot_data(self):
        data = torch.tensor([[[1, 2], [3, 4], [2, 1], [5, 3]]], dtype=torch.complex64)
        spatial_weights = torch.tensor([0.0, 1.0, 0.5])
        for scale in (1e-20, 1.0, 1e20):
            sub, actual = spatial_temporal_covariance(
                data * scale, 2, 2, False, spatial_weights=spatial_weights, normalize=True,
            )
            torch.testing.assert_close(sub / scale, data.unfold(1, 2, 1).permute(0, 3, 1, 2))
            snapshots = (data / 5).unfold(1, 2, 1).permute(0, 3, 1, 2).reshape(1, 2, -1)
            weights = spatial_weights.repeat_interleave(2)
            expected = (snapshots * weights) @ snapshots.mH / weights.sum()
            torch.testing.assert_close(actual, expected)

    def test_esbmv_projection_keeps_attenuation_and_relative_threshold(self):
        covariance = torch.diag(torch.tensor([10.0, 1.0], dtype=torch.complex64))[None]
        weights = torch.tensor([[[1 / 11], [10 / 11]]], dtype=torch.complex64)
        expected = torch.tensor([[[1 / 11], [0.0]]], dtype=torch.complex64)
        for scale in (1e-20, 1.0, 1e20):
            torch.testing.assert_close(esbmv.project_signal_subspace(covariance * scale, weights, 0, 0.5), expected)
        torch.testing.assert_close(esbmv.project_signal_subspace(covariance, weights, 1, 0.0), expected)
        torch.testing.assert_close(esbmv.project_signal_subspace(covariance, weights, 2, 0.0), weights)

    def test_gcf_uses_full_aperture_and_includes_even_length_nyquist_bin(self):
        self.assertEqual(gcfmv.build_parser().parse_args([]).gcf_power, 1.0)
        data = torch.tensor([[1, -1]], dtype=torch.complex64)
        torch.testing.assert_close(generalized_coherence_factor(data, 0), torch.zeros(1))
        torch.testing.assert_close(generalized_coherence_factor(data, 1), torch.ones(1))
        for scale in (1e-20, 1.0, 1e20):
            coherent = torch.full((1, 8), scale, dtype=torch.complex64)
            torch.testing.assert_close(generalized_coherence_factor(coherent, 0), torch.ones(1))
        channels = np.array([1, 2, 0, 1, 3, 1, 0, 2], dtype=np.float32)
        signal = np.broadcast_to(channels, (1, 16, 8)).copy()
        baseline = self.beamformer(mv, self.options(mv))
        weighted = self.beamformer(gcfmv, self.options(gcfmv, gcf_low_bins=0, gcf_power=1.0))
        i_mv, _ = baseline(signal, np.zeros_like(signal), np.zeros(1), np.zeros(1), 1.0)
        i_gcf, _ = weighted(signal, np.zeros_like(signal), np.zeros(1), np.zeros(1), 1.0)
        expected = channels.sum() ** 2 / (8 * np.sum(channels ** 2))
        np.testing.assert_allclose(i_gcf, i_mv * expected, atol=1e-6)

    def test_2d_gcf_uses_the_centered_tx_rx_frequency_rectangle(self):
        coherent = torch.ones((2, 4, 8), dtype=torch.complex64)
        torch.testing.assert_close(generalized_coherence_factor_2d(coherent, 0, 0), torch.ones(2))
        alternating = torch.tensor([[1, -1], [-1, 1]], dtype=torch.complex64)
        torch.testing.assert_close(
            generalized_coherence_factor_2d(alternating[None], 0, 0), torch.zeros(1),
        )
        factors = generalized_coherence_factor_2d(torch.randn(3, 5, 7, dtype=torch.complex64), 1, 2)
        self.assertTrue(torch.isfinite(factors).all())
        self.assertTrue(((factors >= 0) & (factors <= 1)).all())

    def test_joint_mv_applies_receive_and_transmit_weights(self):
        values = np.array([[1, 2, 4, 8], [3, 5, 7, 11], [13, 17, 19, 23]], dtype=np.float32)
        signal = np.broadcast_to(values[:, None], (3, 16, 4)).copy()
        angles = np.array([-0.1, 0.0, 0.1], dtype=np.float32)
        rx = torch.tensor([[[0.2], [0.8]]], dtype=torch.complex64)
        tx = torch.tensor([[[0.3], [0.7]]], dtype=torch.complex64)
        with patch.object(self, "device", torch.device("cpu"), create=True):
            bf = self.beamformer(gcfmv, self.options(gcfmv, mv_axis="joint", gcf_power=0.0), channels=4)
            with patch.object(mv, "normalized_mv_weights", side_effect=(rx, tx)):
                i, q = bf(signal, np.zeros_like(signal), angles, np.zeros(3), 1.0)
            baseline = self.beamformer(mv, self.options(mv, mv_axis="joint"), channels=4)
            with patch.object(mv, "normalized_mv_weights", side_effect=(rx, tx)):
                i_mv, q_mv = baseline(signal, np.zeros_like(signal), angles, np.zeros(3), 1.0)
        rx_values = 0.2 * values[:, :-1] + 0.8 * values[:, 1:]
        expected = (0.3 * rx_values[:-1] + 0.7 * rx_values[1:]).mean()
        np.testing.assert_allclose(i, expected, rtol=1e-6)
        np.testing.assert_allclose(q, 0.0, atol=1e-6)
        np.testing.assert_allclose(i, i_mv, rtol=1e-6)
        np.testing.assert_allclose(q, q_mv, atol=1e-6)

    def test_discrete_apertures_center_even_windows_on_pixels(self):
        x_grid = (-0.25, 0.0, 0.25)
        for module in self.modules:
            if module is cmsaw:
                continue
            with self.subTest(module=module.METHOD_NAME):
                options = self.options(module, dynamic_aperture=True, f_number=1.0)
                with patch.object(self, "device", torch.device("cpu"), create=True):
                    beamformer = self.beamformer(
                        module, options, z=(1.0,), x=x_grid, channels=4
                    )
                for pixel in range(len(x_grid)):
                    if module in (das, fdmas):
                        channels = torch.where(beamformer.window[0, pixel] > 0)[0]
                    else:
                        channels = beamformer.row_cache[0]["ch_idx_t"][pixel, :, 0]
                    self.assertEqual(channels.cpu().tolist(), [1, 2])

        data = torch.tensor(
            [[[[1, 2, 3, 4], [2, 4, 1, 3], [3, 1, 4, 2]]]],
            dtype=torch.complex64,
        )
        starts = []
        with patch.object(
            beamforming,
            "aperture_start_indices",
            side_effect=lambda x, n, k, pitch: starts.append(
                aperture_start_indices(x, n, k, pitch)
            ) or starts[-1],
        ):
            weights = cmsaw.cmsaw_weight_from_delayed_data(
                data,
                np.array([1.0]),
                np.array(x_grid),
                1.0,
                1.0,
                True,
                "rect",
                0.5,
                2,
                1.0,
                0.4,
                90.0,
            )
        self.assertEqual(starts[0].cpu().tolist(), [1, 1, 1])
        self.assertTrue(torch.isfinite(weights).all())

    def test_rx_gcf_compounds_independent_angles_without_switching_method(self):
        rng = np.random.default_rng(71)
        signal = (rng.normal(size=(3, 16, 8)) + 1j * rng.normal(size=(3, 16, 8))).astype(np.complex64)
        angles = np.array([-0.17, 0.0, 0.11], dtype=np.float32)
        bf = self.beamformer(gcfmv, self.options(gcfmv))
        combined = bf(signal.real, signal.imag, angles, np.zeros(3), 1.0)
        separate = [bf(signal[i:i+1].real, signal[i:i+1].imag, angles[i:i+1], np.zeros(1), 1.0)
                    for i in range(3)]
        for actual, expected in zip(combined, np.mean(separate, axis=0)):
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

    def test_tx_mv_uses_receive_das_then_transmit_subarray_average(self):
        values = np.array([[1, 2, 4, 8], [3, 5, 7, 11], [13, 17, 19, 23]], dtype=np.float32)
        signal = np.broadcast_to(values[:, None], (3, 16, 4)).copy()
        angles = np.array([-0.1, 0.0, 0.1], dtype=np.float32)
        tx = torch.tensor([[[0.3], [0.7]]], dtype=torch.complex64)
        with patch.object(self, "device", torch.device("cpu"), create=True):
            for window in ("rect", "hann"):
                for power in (0.0, 1.0):
                    bf = self.beamformer(gcfmv, self.options(gcfmv, mv_axis="tx", window=window,
                        gcf_power=power, gcf_tx_low_bins=0), channels=4)
                    with patch.object(mv, "normalized_mv_weights", return_value=tx) as solve:
                        i, q = bf(signal, np.zeros_like(signal), angles, np.zeros(3), 1.0)
                    self.assertEqual(solve.call_count, 1)
                    rx_window = bf.row_cache[0]["aperture_window"]
                    aperture = np.ones(4) if rx_window is None else rx_window.numpy()
                    received = (values * aperture).sum(-1) / aperture.sum()
                    outputs = 0.3 * received[:-1] + 0.7 * received[1:]
                    gcf = outputs.sum() ** 2 / (2 * np.sum(outputs ** 2))
                    np.testing.assert_allclose(i, outputs.mean() * gcf ** power, rtol=1e-6)
                    np.testing.assert_allclose(q, 0.0, atol=1e-6)

    def test_tx_and_joint_reject_single_angle_instead_of_changing_method(self):
        signal = np.ones((1, 16, 8), dtype=np.float32)
        for axis in ("tx", "joint"):
            bf = self.beamformer(gcfmv, self.options(gcfmv, mv_axis=axis))
            with self.assertRaisesRegex(ValueError, "at least two"):
                bf(signal, np.zeros_like(signal), np.zeros(1), np.zeros(1), 1.0)

    def test_mv_variants_share_all_paths_and_preserve_coherent_signal(self):
        signal = np.ones((3, 64, 8), dtype=np.float32)
        angles = np.array([-0.1, 0.0, 0.1], dtype=np.float32)
        for module in (mv, ccmv, esbmv, gcfmv, cmsaw):
            for axis in ("rx", "tx", "joint"):
                with self.subTest(algorithm=module.METHOD_NAME, axis=axis):
                    bf = self.beamformer(module, self.options(module, mv_axis=axis), mv_dl=0.1)
                    engine = bf.mv_bf if module is cmsaw else bf
                    self.assertIs(type(engine).__call__, mv.RowDynamicMVBeamformerIQ.__call__)
                    i, q = bf(signal, np.zeros_like(signal), angles, np.zeros(3), 1.0)
                    np.testing.assert_allclose(i, 1, atol=3e-4)
                    np.testing.assert_allclose(q, 0.0, atol=1e-6)

    def test_esbmv_projects_weights_on_both_axes_in_joint_mode(self):
        signal = np.ones((3, 64, 8), dtype=np.float32)
        angles = np.array([-0.1, 0.0, 0.1], dtype=np.float32)
        bf = self.beamformer(esbmv, self.options(esbmv, mv_axis="joint"), mv_dl=0.1)
        with patch.object(esbmv, "project_signal_subspace", wraps=esbmv.project_signal_subspace) as project:
            bf(signal, np.zeros_like(signal), angles, np.zeros(3), 1.0)
        self.assertEqual([call.args[0].shape[-1] for call in project.call_args_list], [4, 2])

    def test_joint_mv_is_independent_of_column_block_size(self):
        rng = np.random.default_rng(37)
        signal = (rng.normal(size=(3, 16, 8)) + 1j * rng.normal(size=(3, 16, 8))).astype(np.complex64)
        angles = np.array([-0.1, 0.0, 0.1], dtype=np.float32)
        with patch.object(self, "device", torch.device("cpu"), create=True):
            bf = self.beamformer(gcfmv, self.options(gcfmv, mv_axis="joint"), x=np.linspace(-0.3, 0.3, 40),
                                 temporal_win=3)
            with patch.object(mv, "_JOINT_SNAPSHOT_TARGET_BYTES", 1):
                blocked = bf(signal.real, signal.imag, angles, np.zeros(3), 1.0)
            whole = bf(signal.real, signal.imag, angles, np.zeros(3), 1.0)
        for actual, expected in zip(blocked, whole):
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

    def test_joint_covariance_matches_valid_weighted_snapshots(self):
        generator = torch.Generator().manual_seed(47)
        data = torch.randn((2, 3, 4, 3), generator=generator, dtype=torch.complex64)
        valid = torch.ones_like(data, dtype=torch.bool)
        valid[0, 0, 0, 0] = False
        valid[1, 2, 3, 2] = False
        data = data * valid
        scaled = data / data.abs().amax(dim=(1, 2, 3), keepdim=True)
        for axis, weights in ((1, torch.tensor([0.25, 1.0])),
                              (2, torch.tensor([1.0, 0.2, 0.7]))):
            expected = torch.zeros((2, 2, 2), dtype=torch.complex64)
            totals = torch.zeros(2)
            for pixel in range(2):
                for start, weight in enumerate(weights):
                    for outer in range(data.shape[3 - axis]):
                        for time in range(3):
                            index = (pixel, slice(start, start + 2), outer, time) if axis == 1 else (pixel, outer, slice(start, start + 2), time)
                            if valid[index].all():
                                vector = scaled[index]
                                expected[pixel] += weight * vector[:, None] * vector.conj()[None, :]
                                totals[pixel] += weight
            expected /= totals[:, None, None]
            for fbss in (False, True):
                actual = joint_spatial_covariance(data, valid, axis, 2, fbss, weights)
                target = 0.5 * (expected + expected.conj().flip(-1, -2)) if fbss else expected
                torch.testing.assert_close(actual, target)

    def test_cmsaw_sparse_signal_survives_percentile_clipping(self):
        data = torch.zeros((1, 4, 20, 8), dtype=torch.complex64)
        data[0, 1, 10] = 1.0
        for scale in (1e-20, 1.0, 1e20):
            weights = cmsaw.cmsaw_weight_from_delayed_data(
                data * scale, np.arange(1, 5), np.linspace(-2, 2, 20), 1.0, 1.5,
                False, "rect", 0.5, 2, 1.0, 0.5, 90.0,
            )
            self.assertTrue(torch.isfinite(weights).all())
            self.assertGreater(weights[1, 10].item(), 0.0)
            self.assertEqual(torch.count_nonzero(weights).item(), 1)

    def test_cmsaw_retains_phase_cancellation_in_covariance_statistics(self):
        data = torch.ones((1, 1, 2, 8), dtype=torch.complex64)
        data[0, 0, 1] = torch.tensor([1, 1j, -1, -1j] * 2)
        weight = cmsaw.cmsaw_weight_from_delayed_data(
            data, [1.0], [-1.0, 1.0], 1.0, 1.5,
            False, "rect", 0.5, 4, 1.0, 1.0, 100.0,
        )
        self.assertGreater(weight[0, 0].item(), 1.5 * weight[0, 1].item())

    def test_cmsaw_reuses_geometry_and_apertures_across_angles(self):
        z = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        x = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
        angles = np.array([-0.12, 0.16], dtype=np.float32)
        starts = np.array([0.0, 0.5], dtype=np.float32)
        rng = np.random.default_rng(42)
        i_data, q_data = rng.standard_normal((2, 2, 20, 8), dtype=np.float32)
        for dynamic in (False, True):
            with self.subTest(dynamic=dynamic):
                options = self.options(cmsaw, dynamic_aperture=dynamic, window="hann")
                engine = cmsaw.CMSAWBeamformerIQ(
                    z, x, 8, 1.0, 1.0, 0.31, 1.0, starts, angles,
                    temporal_win=1, options=options, device="cpu",
                )
                sample = dict(I=i_data, Q=q_data, t0=starts, z=z, x=x, angles=angles,
                              fs=1.0, c=1.0, fc=0.31, pitch=1.0, signal_domain="iq")
                delayed = cmsaw.delayed_iq(sample, np.arange(len(angles)), "linear", "cpu")
                expected_weight, expected_lengths = cmsaw.cmsaw_weight_from_delayed_data(
                    delayed, z, x, 1.0, options.f_number, dynamic, "hann", 0.5, 2,
                    1.0, 1.0, 100.0, return_lengths=True,
                )

                with (patch.object(cmsaw, "_delay_geometry", wraps=cmsaw._delay_geometry) as geometry,
                      patch.object(cmsaw, "_aperture_rows", wraps=cmsaw._aperture_rows) as aperture):
                    engine(i_data, q_data, angles, starts, 1.0)
                geometry.assert_called_once()
                aperture.assert_called_once()
                torch.testing.assert_close(engine.last_weight, expected_weight)
                torch.testing.assert_close(engine.last_lengths, expected_lengths)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for deferred solve checks")
    def test_cuda_mv_checks_solve_failures_once_per_image(self):
        options = self.options(mv)
        engine = self.beamformer(mv, options, z=(1.0, 2.0, 3.0), device="cuda")
        i_data = np.ones((2, 20, 8), dtype=np.float32)
        q_data = np.zeros_like(i_data)
        angles = np.array([-0.1, 0.1], dtype=np.float32)
        t_starts = np.zeros(2, dtype=np.float32)
        solve_ex = torch.linalg.solve_ex
        solve_calls = []

        def solve_first_row_fails(*args, **kwargs):
            solution, info = solve_ex(*args, **kwargs)
            if not solve_calls:
                info.fill_(1)
            solve_calls.append(kwargs["check_errors"])
            return solution, info

        with patch.object(torch.linalg, "solve_ex", side_effect=solve_first_row_fails):
            with self.assertRaises(torch.linalg.LinAlgError):
                engine(i_data, q_data, angles, t_starts, 1.0)
        self.assertEqual(solve_calls, [False] * (len(engine._row_batches) * 2))

        gpu_i, gpu_q = engine(i_data, q_data, angles, t_starts, 1.0)
        cpu_engine = self.beamformer(mv, options, z=(1.0, 2.0, 3.0), device="cpu")
        cpu_i, cpu_q = cpu_engine(i_data, q_data, angles, t_starts, 1.0)
        np.testing.assert_allclose(gpu_i, cpu_i, atol=1e-6)
        np.testing.assert_allclose(gpu_q, cpu_q, atol=1e-6)

    def test_fdmas_pair_formula_preserves_amplitude_and_doubles_phase(self):
        phase = 0.7
        for scale in (1e-20, 1.0, 1e20):
            z = torch.full((1, 4), scale * np.exp(1j * phase), dtype=torch.complex64)
            weights = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
            output = fdmas.FDMASBeamformerIQ._complex_fdmas(z.real, z.imag, weights)
            torch.testing.assert_close(output / scale, torch.tensor([np.exp(2j * phase)], dtype=torch.complex64))
        zero = torch.zeros((1, 1))
        torch.testing.assert_close(fdmas.FDMASBeamformerIQ._complex_fdmas(zero, zero, torch.ones_like(zero)), zero.to(torch.complex64).squeeze(-1))

    def test_fdmas_rf_filter_selects_second_harmonic_and_checks_sampling_rate(self):
        fs, fc, count = 40e6, 5e6, 1024
        z = 0.005 + np.arange(count, dtype=np.float32) * 1540.0 / (2 * fs)
        options = self.options(fdmas, signal_domain="rf")
        bf = fdmas.FDMASBeamformerIQ(
            z, np.array([0.0]), 4, 0.0003, 1540.0, fc, fs,
            np.zeros(1), np.zeros(1), options=options,
        )
        t = np.arange(count) / fs
        signal = np.cos(2 * np.pi * 2 * fc * t) + np.cos(2 * np.pi * 0.5 * fc * t)
        filtered = bf._filter_rf_output(signal[:, None])[128:-128, 0]
        time = t[128:-128]
        passband_amplitude = abs(2 * np.mean(filtered * np.exp(-2j * np.pi * 2 * fc * time)))
        stopband_amplitude = abs(2 * np.mean(filtered * np.exp(-2j * np.pi * 0.5 * fc * time)))
        self.assertGreater(passband_amplitude, 0.8)
        self.assertLess(stopband_amplitude, passband_amplitude * 0.05)
        with self.assertRaisesRegex(ValueError, "Nyquist"):
            fdmas.design_rf_fdmas_filter(fc, 20e6)
        with self.assertRaisesRegex(ValueError, "2fc"):
            fdmas.FDMASBeamformerIQ(
                z, np.array([0.0]), 4, 0.0003, 1540.0, fc, 10e6,
                np.zeros(1), np.zeros(1), options=options,
            )
        z[1] = (z[0] + z[1]) / 2
        with self.assertRaisesRegex(ValueError, "uniformly spaced"):
            fdmas.FDMASBeamformerIQ(
                z, np.array([0.0]), 4, 0.0003, 1540.0, fc, fs,
                np.zeros(1), np.zeros(1), options=options,
            )

    def test_fdmas_rf_depth_grid_preserves_native_rows_and_extends_at_same_step(self):
        c, fc, fs = 1540.0, 5e6, 20e6
        pad_rows = 2 * 3 * (fdmas.RF_FILTER_TAPS - 1)
        for native_step, subdivisions in ((.00025, 10), (.00002, 1)):
            with self.subTest(native_step=native_step):
                native = np.array([.01, .01 + native_step, .01 + 2 * native_step], dtype=np.float32)
                grid = fdmas.fdmas_depth_grid(native, c, fc, fs, "rf")
                np.testing.assert_array_equal(grid[:-pad_rows:subdivisions], native)
                np.testing.assert_allclose(np.diff(grid), native_step / subdivisions, rtol=1e-4)
                self.assertGreaterEqual(c / (2 * np.diff(grid).max()), 6 * fc)
        with self.assertRaisesRegex(ValueError, "uniformly spaced"):
            fdmas.fdmas_depth_grid(np.array([.01, .011, .013]), c, fc, fs, "rf")

    def test_fdmas_rf_4fc_input_generates_second_harmonic_on_dense_grid(self):
        fc, c = 1e6, 1540.0
        z = fdmas.fdmas_depth_grid(np.array([0.01, 0.08]), c, fc, 4*fc, "rf")
        processing_fs = c / (2*np.diff(z).mean())
        self.assertGreater(processing_fs, 5*fc)
        # At four samples per cycle, cubic interpolation attenuates the carrier before multiplication.
        for interp, error_limit in (("cubic", 0.12), ("sinc", 0.02)):
            with self.subTest(interp=interp):
                outputs = []
                for input_fs in (4*fc, 16*fc):
                    t = np.arange(int(0.0002*input_fs))/input_fs
                    carrier = np.cos(2*np.pi*fc*t + 0.37).astype(np.float32)
                    channels = np.repeat(carrier[None, :, None], 2, axis=2)
                    bf = fdmas.FDMASBeamformerIQ(
                        z, np.array([0.0]), 2, 1e-9, c, fc, input_fs,
                        np.zeros(1), np.zeros(1),
                        options=self.options(fdmas, signal_domain="rf", interp=interp),
                    )
                    real, imag = bf(channels, np.zeros_like(channels), np.zeros(1), np.zeros(1), input_fs)
                    self.assertTrue(np.isfinite(real).all())
                    np.testing.assert_array_equal(imag, np.zeros_like(imag))
                    output = real[128:-256, 0]
                    spectrum = np.abs(np.fft.rfft(output - output.mean()))
                    frequencies = np.fft.rfftfreq(len(output), 1/processing_fs)
                    self.assertLess(abs(frequencies[spectrum.argmax()] - 2*fc), processing_fs/len(output))
                    self.assertGreater(np.std(output), 0.1)
                    self.assertLess(abs(output.mean()), 0.05*np.std(output))
                    outputs.append(output)
                self.assertGreater(np.corrcoef(outputs)[0, 1], 0.995)
                self.assertLess(np.linalg.norm(outputs[0]-outputs[1])/np.linalg.norm(outputs[1]), error_limit)

    def test_fdmas_preserves_pairs_with_imbalanced_weights(self):
        signal = torch.tensor([[1.0, 4.0]])
        for weights in ([[1.0, 1e-8]], [[1e-8, 1.0]]):
            actual = fdmas.FDMASBeamformerIQ._complex_fdmas(
                signal, torch.zeros_like(signal), torch.tensor(weights),
            )
            torch.testing.assert_close(actual, torch.tensor([2 + 0j]))
        actual = fdmas.FDMASBeamformerIQ._complex_fdmas(
            signal, torch.zeros_like(signal), torch.tensor([[1.0, 0.0]]),
        )
        torch.testing.assert_close(actual, torch.zeros(1, dtype=torch.complex64))

    def test_fdmas_compounds_two_angles_with_second_harmonic_tx_phase(self):
        z, x, fs, fc = 1.3, 0.4, 10.0, 1.0
        angles = np.array([-0.2, 0.2], dtype=np.float32)
        elements = np.arange(4) - 1.5
        rx = np.sqrt((x - elements) ** 2 + z ** 2)
        tx = z * np.cos(angles) + x * np.sin(angles)
        iq = np.exp(-2j * np.pi * fc * (tx[:, None] + rx[None]))
        iq = np.broadcast_to(iq[:, None, :], (2, 60, 4)).copy().astype(np.complex64)
        bf = fdmas.FDMASBeamformerIQ(np.array([z]), np.array([x]), 4, 1.0, 1.0, fc, fs,
                                      np.zeros(2), angles, options=self.options(fdmas))
        i, q = bf(iq.real, iq.imag, angles, np.zeros(2), fs)
        np.testing.assert_allclose(i, 1.0, atol=2e-5)
        np.testing.assert_allclose(q, 0.0, atol=2e-5)

    def test_envelope_db_handles_extreme_scale_and_large_tgc_without_overflow(self):
        values = np.array([[1.0, 0.1], [0.5, 0.05]], dtype=np.float32)
        reference = envelope_to_db(values, np.zeros_like(values), [0.0, 1.0], 5e6, False, 0.5)
        for scale in (1e-30, 1e30):
            actual = envelope_to_db(values * scale, np.zeros_like(values), [0.0, 1.0], 5e6, False, 0.5)
            np.testing.assert_allclose(actual, reference, atol=1e-5)
        actual = envelope_to_db(values, np.zeros_like(values), [0.0, 1.0], 5e6, True, 10.0)
        self.assertTrue(np.isfinite(actual).all())
        self.assertEqual(actual.max(), 0.0)
        values[1, 0] = 0.0
        actual = envelope_to_db(values, np.zeros_like(values), [0.0, 1.0], 5e6, True, 10.0)
        self.assertEqual(actual[1, 0], -240.0)
        self.assertEqual(actual[1, 1], 0.0)

    def test_ccmv_honors_its_device_independently_of_mv(self):
        with patch("torch.cuda.is_available", side_effect=AssertionError("explicit device must not probe CUDA")):
            bf = self.beamformer(ccmv, self.options(ccmv))
            signal = np.ones((1, 16, 8), dtype=np.float32)
            i, q = bf(signal, np.zeros_like(signal), np.zeros(1), np.zeros(1), 1.0)
        np.testing.assert_allclose(i, 1.0, atol=2e-4)
        np.testing.assert_allclose(q, 0.0, atol=1e-6)

    def test_template_requires_an_explicit_algorithm_implementation(self):
        with self.assertRaises(NotImplementedError):
            template_algorithm.TemplateBeamformerIQ(
                None, None, 0, 0.0, 0.0, 0.0, 0.0, None, None, options=argparse.Namespace(),
            )

    def test_rf_mv_cli_uses_overridden_sound_speed_for_depth_grid_and_metadata(self):
        z = np.arange(1.0, 6.0, dtype=np.float32)
        x = np.arange(-1.0, 2.0, dtype=np.float32)
        angles = np.zeros(1, dtype=np.float32)
        i_data = np.random.default_rng(42).standard_normal((1, 32, 8), dtype=np.float32)
        q_data = np.zeros_like(i_data)
        sample = common_PackedSample(1.0, 0.1, 1.0, 1.0, 8, angles, angles, z, x,
                                     i_data, q_data, None, False, "rf")
        input_data = common_BeamformingInput(sample, np.arange(1), angles, i_data, q_data,
                                              angles, (-1000.0, 1000.0, 5000.0, 1000.0))
        speed = 1.25
        expected = common_beamforming_depth_grid(z, "rf")
        self.assertEqual(len(expected), 2 * len(z) - 1)

        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            h5_path = root / "input.h5"
            h5_path.touch()
            argv = ["--h5_path", str(h5_path), "--output_dir", directory, "--signal_domain", "rf",
                    "--c", str(speed), "--temporal_win", "1", "--no_tgc"]
            for module in (mv, ccmv, esbmv, gcfmv, cmsaw):
                with (self.subTest(module=module.METHOD_NAME),
                      patch("algorithms.shared_core.runtime.prepare_beamforming_input", return_value=input_data),
                      patch("algorithms.shared_core.runtime.resolve_device", return_value=torch.device("cpu")),
                      patch("algorithms.shared_core.runtime.build_beamformer", wraps=common_build_beamformer) as build,
                      patch("algorithms.shared_core.runtime.save_figure")):
                    module.main(argv)
                    np.testing.assert_array_equal(build.call_args.args[1], expected)
                    self.assertEqual(build.call_args.args[5], speed)
                    params = json.loads((root / module.METHOD_NAME / "params.json").read_text(encoding="utf-8"))
                    self.assertEqual(params["c"], speed)
                    self.assertEqual(params["beamforming_depth_rows"], len(expected))

    def test_each_physical_algorithm_reconstructs_and_saves_a_small_h5_scene(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "scene.h5"
            c, fc, fs, pitch = 1540.0, 3e6, 20e6, 0.0003
            angles = np.array([-0.1, 0.0, 0.1], dtype=np.float32)
            channels = (np.arange(8) - 3.5) * pitch
            tof = (0.003 * np.cos(angles[:, None]) + np.sqrt(channels[None] ** 2 + 0.003 ** 2)) / c
            pulse = np.exp(-0.5 * ((np.arange(160)[None, :, None] - tof[:, None] * fs) / 3.0) ** 2)
            iq = (pulse * np.exp(-2j * np.pi * fc * tof[:, None])).astype(np.complex64)
            with h5py.File(source, "w") as handle:
                write_h5_schema(handle)
                for key, value in {
                    "iq_i": iq.real[None], "iq_q": iq.imag[None],
                    "linear_scale_ref": [1.0],
                    "iq_angles": angles, "iq_t0": np.zeros((1, 3)),
                    "iq_length": [160], "c": c, "fc": fc,
                    "iq_fs": fs,
                    "pitch": pitch, "num_channels": 8,
                    "z_grid": np.linspace(0.002, 0.004, 5),
                    "x_grid": np.linspace(-0.0006, 0.0006, 5),
                }.items():
                    handle[key] = value
                handle["config_yaml"] = (
                    "generation:\n"
                    "  storage:\n"
                    "    inputs:\n"
                    "      iq:\n"
                    "        dtype: float32\n"
                    "        normalization: rms\n"
                    "  ground_truth: {}\n"
                    "  reference_targets: {}\n"
                )
            for module in self.modules:
                method = module.METHOD_NAME
                command = [sys.executable, "-m", f"algorithms.{method}",
                           "--h5_path", str(source), "--output_dir", str(root),
                           "--select_angles", "all", "--no_tgc", "--no_dynamic_aperture",
                           "--window", "hann", "--interp", "linear"]
                if module in (mv, ccmv, esbmv, gcfmv, cmsaw):
                    command += ["--subarray_ratio", "0.5", "--temporal_win", "3"]
                with self.subTest(method=method):
                    result = subprocess.run(command, cwd=Path(__file__).resolve().parents[1],
                                            capture_output=True, text=True, timeout=120)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    image = np.load(root / method / f"{method}.npy")
                    self.assertEqual(image.shape, (5, 5))
                    self.assertTrue(np.isfinite(image).all())
                    self.assertAlmostEqual(float(image.max()), 0.0, places=3)
                    self.assertGreater(float(np.ptp(image)), 1e-3)
                    self.assertTrue((root / method / f"{method}.png").is_file())
                    params = json.loads((root / method / "params.json").read_text(encoding="utf-8"))
                    self.assertIn("cache_signature", params)
                    if module is cmsaw:
                        from algorithms.shared_core.runtime import validate_cached_outputs
                        validate_cached_outputs(root / method / f"{method}.npy", source)
                    if module is gcfmv:
                        self.assertEqual(params["beamforming_mode"], "1D_RX")

            command = [sys.executable, "-m", "algorithms.gcfmv",
                       "--h5_path", str(source), "--output_dir", str(root),
                       "--select_angles", "1", "--no_tgc", "--no_dynamic_aperture"]
            result = subprocess.run(command, cwd=Path(__file__).resolve().parents[1],
                                    capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            params = json.loads((root / "gcfmv" / "params.json").read_text(encoding="utf-8"))
            self.assertEqual(params["beamforming_mode"], "1D_RX")
            for axis, mode in (("tx", "1D_TX"), ("joint", "2D_JTR")):
                command[command.index("--select_angles") + 1] = "all"
                result = subprocess.run(command + ["--mv_axis", axis],
                    cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                params = json.loads((root / "gcfmv" / "params.json").read_text(encoding="utf-8"))
                self.assertEqual(params["mv_axis"], axis)
                self.assertEqual(params["beamforming_mode"], mode)

    def test_build_beamformer_prefers_explicit_geometry_over_options(self):
        options = cmsaw.build_parser().parse_args(["--c", "1540", "--temporal_win", "1", "--no_tgc"])
        bf = common_build_beamformer(
            cmsaw.CMSAWBeamformerIQ,
            np.array([0.01, 0.02], dtype=np.float32),
            np.array([0.0], dtype=np.float32),
            4,
            0.0003,
            1480.0,
            5e6,
            20e6,
            np.zeros(1, dtype=np.float32),
            np.zeros(1, dtype=np.float32),
            options,
            device="cpu",
        )
        self.assertEqual(bf.c, 1480.0)
        self.assertAlmostEqual(bf.mv_bf.fs / bf.mv_bf.sc, 1480.0, places=3)

    def test_single_row_identity_depth_grid_succeeds_in_envelope_to_db(self):
        real = np.ones((1, 4), dtype=np.float32)
        imag = np.zeros_like(real)
        z = np.array([0.01], dtype=np.float32)
        db = envelope_to_db(real, imag, z, 5e6, False, 0.5)
        self.assertEqual(db.shape, (1, 4))
        self.assertTrue(np.isfinite(db).all())

    def test_identity_depth_grid_rejects_nonincreasing_source(self):
        for grid in ([0.02, 0.01], [0.01, 0.01]):
            with self.subTest(grid=grid), self.assertRaisesRegex(ValueError, "strictly increasing"):
                common_resample_depth(np.ones((2, 1)), grid, grid)

    def test_rf_envelope_uses_uniform_depth_for_hilbert(self):
        native_z = np.array([0, .4, .9, 2, 2.25, 2.8, 3.4, 4], dtype=np.float32) * .001
        uniform_z = np.linspace(native_z[0], native_z[-1], native_z.size, dtype=np.float32)
        real = np.cos(2 * np.pi * 520 * native_z)[:, None]
        uniform_real = np.interp(uniform_z, native_z, real[:, 0]).astype(np.float32)[:, None]
        actual = common_beamformed_envelope(real, np.zeros_like(real), native_z, native_z, 5e6, False, .5, "rf")
        expected = common_beamformed_envelope(
            uniform_real, np.zeros_like(uniform_real), uniform_z, native_z, 5e6, False, .5, "rf",
        )
        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_rf_imaging_grid_meets_sampling_rate_and_keeps_native_rows(self):
        native = np.arange(6, dtype=np.float32) * .00025
        c, fs = 1540., 20e6
        fixed = common_beamforming_depth_grid(native, "rf")
        np.testing.assert_array_equal(fixed[::2], native)
        self.assertEqual(len(fixed), 2 * len(native) - 1)
        subdivisions = common_adaptive_rf_depth_subdivisions(native, c, fs)
        dense = common_subdivide_depth_grid(native, subdivisions)
        self.assertEqual(subdivisions, 7)
        np.testing.assert_array_equal(dense[::subdivisions], native)
        self.assertGreaterEqual(c / (2 * np.diff(dense).max()), fs)

    def test_joint_mv_falls_back_when_taper_zeros_all_valid_samples(self):
        values = torch.tensor([[[2., 100., 4.]], [[9., 8., 7.]]], dtype=torch.complex64)
        valid = torch.tensor([[[True, False, True]], [[False, False, False]]])
        result = mv.RowDynamicMVBeamformerIQ.combine_subarrays(
            None, values, valid=valid, rx_weights=torch.tensor([0., 1., 0.])
        )
        torch.testing.assert_close(result, torch.tensor([3., 0.], dtype=torch.complex64))

    def test_cmsaw_handles_single_channel_aperture_and_out_of_range_pixels(self):
        z = np.array([0.0002, 0.01], dtype=np.float32)
        x = np.linspace(-0.0005, 0.0005, 4, dtype=np.float32)
        rng = np.random.default_rng(13)
        data = torch.from_numpy(
            (rng.normal(size=(1, 2, 4, 8)) + 1j * rng.normal(size=(1, 2, 4, 8))).astype(np.complex64)
        )
        for delta_max in (0.5, 1.0):
            weights = cmsaw.cmsaw_weight_from_delayed_data(
                data, z, x, 0.0003, 1.5, True, "rect", 0.5, 2, delta_max, 1.0, 100.0
            )
            np.testing.assert_allclose(weights[0].numpy(), np.ones(4, dtype=np.float32), rtol=1e-6)

        uniform = torch.full((1, 2, 4, 8), 2.0 + 0.0j, dtype=torch.complex64)
        noisy = uniform + torch.tensor(rng.normal(scale=0.1, size=(1, 2, 4, 8)), dtype=torch.float32)
        _, base_lengths = cmsaw.cmsaw_weight_from_delayed_data(
            noisy, z, x, 0.0003, 0.5, True, "rect", 0.5, 2, 1.0, 1.0, 100.0, return_lengths=True
        )
        masked = noisy.clone()
        masked[0, 0, 0, :] = 0.0
        valid_mask = torch.ones_like(masked, dtype=torch.bool)
        valid_mask[0, 0, 0, :] = False
        weights_masked, lengths_masked = cmsaw.cmsaw_weight_from_delayed_data(
            masked, z, x, 0.0003, 0.5, True, "rect", 0.5, 2, 1.0, 1.0, 100.0,
            return_lengths=True, valid_mask=valid_mask,
        )
        self.assertEqual(float(weights_masked[0, 0]), 0.0)
        torch.testing.assert_close(lengths_masked[0, 1:], base_lengths[0, 1:])

        equal_amp = torch.full((1, 1, 2, 4), 1.0 + 0.0j, dtype=torch.complex64)
        equal_weights = cmsaw.cmsaw_weight_from_delayed_data(
            equal_amp, np.array([0.01]), np.array([-0.0001, 0.0001]),
            0.0003, 0.5, False, "rect", 0.5, 2, 0.5, 1.0, 100.0,
        )
        self.assertTrue(torch.all(equal_weights > 0))

    def test_cmsaw_single_channel_row_does_not_change_deeper_weights(self):
        deep = torch.tensor(
            [[
                [.1, .2, .3, .4, .5, .6, .7, .8],
                [.97, 1., .97, 1., .97, 1., .97, 1.],
                [.1, .3, .4, .6, .8, .9, .9, .9],
            ]],
            dtype=torch.complex64,
        )
        mixed = torch.cat((torch.ones_like(deep), deep))
        z = np.array([0.0002, 0.01], dtype=np.float32)
        x = np.linspace(-0.0005, 0.0005, 3, dtype=np.float32)
        for percentile in (50.0, 100.0):
            with self.subTest(percentile=percentile):
                args = (x, 0.0003, 1.5, True, "rect", 0.5, 2, 0.8, 1.0, percentile)
                expected, expected_lengths = cmsaw.cmsaw_weight_from_delayed_data(
                    deep, z[1:], *args, return_lengths=True
                )
                actual, actual_lengths = cmsaw.cmsaw_weight_from_delayed_data(
                    mixed, z, *args, return_lengths=True
                )
                self.assertEqual(expected_lengths.tolist(), [[[2, 4, 2]]])
                torch.testing.assert_close(actual_lengths[:, 1:], expected_lengths)
                torch.testing.assert_close(actual[1:], expected)
                torch.testing.assert_close(actual[0], torch.ones(3))

    def test_cmsaw_zero_weight_window_endpoints_do_not_affect_adaptation(self):
        data = torch.tensor(
            [[[[1, 0, 0, 0, 0, 0, 0, 1], [1, 1, 1, 1, 1, 1, 1, 1], [.1, .2, .3, .4, .5, .6, .7, .8]]]],
            dtype=torch.complex64,
        )
        mask = torch.ones_like(data, dtype=torch.bool)
        mask[0, 0, 0, :] = False
        args = (data, np.array([0.01]), np.linspace(-0.001, 0.001, 3), 0.0003, 0.5, False, "hann", 0.5, 2, 0.8, 1.0, 100.0)
        expected, expected_lengths = cmsaw.cmsaw_weight_from_delayed_data(
            *args, return_lengths=True, valid_mask=mask,
        )
        mask[0, 0, 0, [0, -1]] = True
        weights, lengths = cmsaw.cmsaw_weight_from_delayed_data(
            *args, return_lengths=True, valid_mask=mask,
        )
        torch.testing.assert_close(weights, expected)
        torch.testing.assert_close(lengths, expected_lengths)

    def test_tx_mv_skips_rx_batch_construction_and_cmsaw_keeps_per_row_full_aperture_weights(self):
        options = self.options(mv, mv_axis="tx")
        bf = self.beamformer(mv, options, z=(1.0, 2.0, 3.0), device="cpu")
        self.assertEqual(bf._row_batches, ())

        z = np.array([0.01, 0.02], dtype=np.float32)
        x = np.linspace(-0.0005, 0.0005, 3, dtype=np.float32)
        data = torch.arange(1, 2 * 3 * 4 + 1, dtype=torch.float32).reshape(1, 2, 3, 4).to(torch.complex64)
        ch = torch.arange(4).unsqueeze(0).expand(3, 4)
        rows_full = [
            (4, None, torch.tensor([1.0, 1.0, 1.0, 1.0])),
            (4, None, torch.tensor([[0.2, 0.8, 0.8, 0.2]]).expand(3, 4)),
        ]
        rows_gathered = [
            (4, ch, torch.tensor([[1.0, 1.0, 1.0, 1.0]])),
            (4, ch, torch.tensor([[0.2, 0.8, 0.8, 0.2]])),
        ]
        actual = cmsaw.cmsaw_weight_from_delayed_data(
            data, z, x, 0.0003, 0.5, False, "rect", 0.5, 2, 0.8, 1.0, 100.0, aperture_rows=rows_full
        )
        expected = cmsaw.cmsaw_weight_from_delayed_data(
            data, z, x, 0.0003, 0.5, False, "rect", 0.5, 2, 0.8, 1.0, 100.0, aperture_rows=rows_gathered
        )
        torch.testing.assert_close(actual, expected)

    def test_h5_cache_validates_sample_idx_type_and_run_all_parses_no_individual_images(self):
        import run_all

        with patch("sys.argv", ["run_all.py", "--no-individual-images"]):
            parsed = run_all.parse_args()
        self.assertTrue(parsed.no_individual_images)
        self.assertEqual(parsed.extra_algorithm_args, [])

        with tempfile.TemporaryDirectory() as directory:
            h5_path = Path(directory) / "sample.h5"
            h5_path.write_bytes(b"placeholder")
            stat = h5_path.stat()
            cache_key = (str(h5_path.resolve()), 0, "iq", False, stat.st_mtime_ns, stat.st_size, stat.st_ino)
            sentinel = object()
            with patch.dict(common__H5_SAMPLE_CACHE, {cache_key: sentinel}, clear=True):
                self.assertIs(common__load_cached_sample(h5_path, 0, signal_domain="iq", load_gt=False), sentinel)
                for bad_idx in (False, 0.9, -1):
                    with self.subTest(bad_idx=bad_idx), self.assertRaises((TypeError, IndexError)):
                        common_load_from_h5(h5_path, bad_idx, signal_domain="iq", load_gt=False)

    def test_h5_cache_does_not_share_writable_sample_arrays(self):
        angles = np.array([0.0], dtype=np.float32)
        grid = np.array([0.001, 0.002], dtype=np.float32)
        frame = np.ones((1, 2, 2), dtype=np.float32)
        frame.setflags(write=False)
        cached = common_PackedSample(
            1540., 5e6, 20e6, 0.0003, 2, angles, angles, grid, grid,
            frame, frame, None, False,
        )
        with patch("algorithms.shared_core.inputs._load_cached_sample", return_value=cached):
            sample = common_load_from_h5("unused.h5")
            sample.i_data[:] = 3
            sample.z_grid[:] = 0
            prepared = common_prepare_beamforming_input("unused.h5", 0, "all")
            self.assertFalse(prepared.sample.i_data.flags.writeable)
            self.assertTrue(prepared.sample.z_grid.flags.writeable)
            prepared.i_data[:] = 5
            np.testing.assert_array_equal(common_load_from_h5("unused.h5").i_data, 1)
            np.testing.assert_array_equal(prepared.sample.z_grid, grid)


if __name__ == "__main__":
    unittest.main()
