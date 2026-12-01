from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.metrics import contrast_roi_metrics, normalize_db_panels, profile_sidelobe_metrics
from shared_core.images import envelope_from_db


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

    def test_sidelobe_metrics_keep_profile_ratio_definitions(self):
        profile = np.array([-20.0, -15.0, -5.0, 0.0, -5.0, -15.0, -20.0])
        main = envelope_from_db(profile[2:5])
        side = envelope_from_db(profile[[0, 1, 5, 6]])

        pslr, islr = profile_sidelobe_metrics(profile)

        expected_pslr = 20.0 * math.log10((float(side.max()) + 1e-12) / (float(main.max()) + 1e-12))
        expected_islr = 10.0 * math.log10(
            (float(np.sum(side**2)) + 1e-24) / (float(np.sum(main**2)) + 1e-24)
        )
        self.assertAlmostEqual(pslr, expected_pslr)
        self.assertAlmostEqual(islr, expected_islr)


if __name__ == "__main__":
    unittest.main()
