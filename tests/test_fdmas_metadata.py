import unittest
from unittest.mock import patch

from algorithms.shared_core.registry import (
    algorithm_depth_has_subdivisions,
    algorithm_depth_sampling_mode,
    algorithm_metadata,
)
from shared_core.depth_grid import depth_sampling_metadata


class FdmasMetadataTests(unittest.TestCase):
    def test_fdmas_declares_rf_depth_grid_metadata(self):
        metadata = algorithm_metadata("fdmas")
        self.assertEqual(metadata["rf_depth_grid_hook"], "fdmas_depth_grid")
        self.assertEqual(metadata["rf_depth_sampling"], "fdmas_filter")
        self.assertFalse(metadata["rf_signal_native_grid"])
        self.assertEqual(algorithm_depth_sampling_mode("fdmas", "rf", {}), "fdmas_filter")

    def test_sampling_metadata_uses_declared_grid_properties(self):
        image = [0, 1, 2]
        computed = [0, 0.5, 1, 1.5, 2]
        self.assertEqual(depth_sampling_metadata(image, computed, "auto")["subdivisions"], 2)
        self.assertIsNone(depth_sampling_metadata(image, computed, "custom", has_subdivisions=False)["subdivisions"])
        self.assertFalse(algorithm_depth_has_subdivisions("fdmas", "rf", "fdmas_filter"))
        self.assertTrue(algorithm_depth_has_subdivisions("fdmas", "iq", 1))
        self.assertTrue(algorithm_depth_has_subdivisions("das", "rf", "auto"))
        with patch("algorithms.shared_core.registry.algorithm_metadata", return_value={"rf_depth_sampling": "custom", "rf_depth_has_subdivisions": False}):
            self.assertFalse(algorithm_depth_has_subdivisions("example", "rf", "custom"))

    def test_ground_truth_reader_requires_explicit_rule(self):
        from shared_core.data import ground_truth_db

        with self.assertRaises(TypeError):
            ground_truth_db(None, 0)

    def test_fdmas_envelope_rule_is_strict(self):
        from algorithms.shared_core.registry import require_rf_envelope_method, rf_envelope_metadata

        valid = rf_envelope_metadata("fdmas")
        self.assertEqual(valid["depth_grid"], "fdmas_filter")
        require_rf_envelope_method({"rf_envelope_method": valid}, "fdmas")
        with self.assertRaises(ValueError):
            require_rf_envelope_method({"rf_envelope_method": rf_envelope_metadata("mv")}, "fdmas")
        with self.assertRaises(ValueError):
            require_rf_envelope_method({"rf_envelope_method": valid}, "mv")

    def test_standalone_evaluation_rejects_wrong_rf_grid(self):
        import tempfile
        from pathlib import Path

        import h5py
        import numpy as np
        import yaml

        from evaluation.evaluate import validate_comparison_reference
        from shared_core.h5_metadata import rf_envelope_metadata

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.h5"
            method = rf_envelope_metadata("fdmas", depth_grid="fdmas_filter")
            config = {"generation": {
                "ground_truth": {"algorithm": "fdmas", "signal_domain": "rf", "dynamic_range_db": 60},
                "reference_targets": {"domain_targets": {"rf": {"fdmas": {
                    "db": "/image", "rf_envelope_method": method,
                }}}},
            }}
            with h5py.File(path, "w") as handle:
                handle["h5_schema_version"] = 3
                handle["image"] = np.ones((1, 2, 2), dtype=np.float32)
                handle["config_yaml"] = yaml.safe_dump(config)
            panel = np.zeros((2, 2), dtype=np.float32)
            validate_comparison_reference(panel, path, 0, "rf")
            for invalid_method in (
                {**method, "depth_grid": "wrong_grid"},
                rf_envelope_metadata("fdmas"),
            ):
                config["generation"]["reference_targets"]["domain_targets"]["rf"]["fdmas"][
                    "rf_envelope_method"
                ] = invalid_method
                with h5py.File(path, "r+") as handle:
                    handle["config_yaml"][()] = yaml.safe_dump(config)
                with self.assertRaisesRegex(ValueError, "RF 包络缓存"):
                    validate_comparison_reference(panel, path, 0, "rf")
