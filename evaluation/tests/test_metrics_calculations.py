from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.metrics import (
    contrast_roi_metrics,
    normalize_db_panels,
    point_target_profile_metrics,
    profile_sidelobe_metrics,
)


class MetricCalculationTests(unittest.TestCase):
    def test_normalize_db_panels_preserves_relative_shape(self):
        panels = np.array([[[-5., -15.]], [[2., -8.]], [[0., -10.]]])
        expected = np.array([[[0., -10.]], [[0., -10.]], [[0., -10.]]])
        np.testing.assert_array_equal(normalize_db_panels(panels), expected)
        self.assertEqual(panels[0, 0, 0], -5.)

    def test_cyst_residual_is_inverse_of_contrast_ratio(self):
        axis = np.arange(-8.0, 8.5, 0.5)
        distance = np.hypot(axis[None, :], axis[:, None])
        db_image = np.full((axis.size, axis.size), -20.0)
        db_image[distance <= 1.5] = -40.0
        db_image[(distance >= 2.5) & (distance <= 4.0)] = -10.0

        result = contrast_roi_metrics(
            db_image,
            axis,
            axis,
            {"x_mm": 0.0, "z_mm": 0.0, "diameter_mm": 4.0},
            lateral_resolution_mm=0.5,
        )

        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["CR_dB"] + result["cyst_residual_dB"], 0.0)

    def test_sidelobes_use_first_nulls_of_sinc(self):
        x = np.linspace(-8, 8, 16001)
        amplitude = np.maximum(np.abs(np.sinc(x)), 1e-12)
        pslr, islr = profile_sidelobe_metrics(20 * np.log10(amplitude))
        main = np.abs(x) <= 1
        expected_pslr = 20 * np.log10(amplitude[~main].max() / amplitude[main].max())
        expected_islr = 10 * np.log10(np.sum(amplitude[~main] ** 2) / np.sum(amplitude[main] ** 2))
        self.assertAlmostEqual(pslr, expected_pslr, places=3)
        self.assertAlmostEqual(islr, expected_islr, places=3)

    def test_sidelobes_without_two_minima_are_unmeasurable(self):
        self.assertTrue(all(np.isnan(value) for value in profile_sidelobe_metrics([-9, -4, 0, -4, -9])))

    def test_point_target_sidelobes_require_two_minima(self):
        x = np.linspace(-0.002, 0.002, 2001)
        gaussian = np.exp(-0.5 * (x / 0.0002) ** 2)
        one_sided_x = np.linspace(-0.0009, 0.004, 4901)
        one_sided = np.abs(np.sinc(one_sided_x / 0.001))
        for coordinates, profile in ((x, gaussian), (one_sided_x, one_sided)):
            with self.subTest(coordinates=coordinates[[0, -1]]):
                fwhm, pslr, islr, offset = point_target_profile_metrics(
                    profile, coordinates, 0, 0.0041, 0.0001
                )
                self.assertTrue(np.isfinite(fwhm))
                self.assertTrue(np.isnan(pslr) and np.isnan(islr))
                self.assertAlmostEqual(offset, 0.0)

    def test_point_target_sidelobes_with_two_minima(self):
        coordinates = np.linspace(-0.004, 0.004, 8001)
        profile = np.abs(np.sinc(coordinates / 0.001))
        fwhm, pslr, islr, offset = point_target_profile_metrics(
            profile, coordinates, 0, 0.004, 0.0001
        )
        self.assertTrue(np.isfinite(fwhm) and np.isfinite(islr))
        self.assertAlmostEqual(pslr, -13.26, places=2)
        self.assertAlmostEqual(offset, 0.0)


if __name__ == "__main__":
    unittest.main()
