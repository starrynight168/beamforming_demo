import unittest

from algorithms.shared_core.common import algorithm_depth_sampling_mode, algorithm_metadata


class FdmasMetadataTests(unittest.TestCase):
    def test_fdmas_declares_rf_depth_grid_metadata(self):
        metadata = algorithm_metadata("fdmas")
        self.assertEqual(metadata["rf_depth_grid_hook"], "fdmas_depth_grid")
        self.assertEqual(metadata["rf_depth_sampling"], "fdmas_filter")
        self.assertFalse(metadata["rf_signal_native_grid"])
        self.assertEqual(algorithm_depth_sampling_mode("fdmas", "rf", {}), "fdmas_filter")

    def test_ground_truth_reader_requires_explicit_rule(self):
        from shared_core.images import ground_truth_db

        with self.assertRaises(TypeError):
            ground_truth_db(None, 0)

    def test_fdmas_envelope_rule_is_strict(self):
        from algorithms.shared_core.envelope import require_rf_envelope_method, rf_envelope_metadata

        valid = rf_envelope_metadata("fdmas")
        self.assertEqual(valid["depth_grid"], "fdmas_filter")
        require_rf_envelope_method({"rf_envelope_method": valid}, "fdmas")
        with self.assertRaises(ValueError):
            require_rf_envelope_method({"rf_envelope_method": rf_envelope_metadata("mv")}, "fdmas")
        with self.assertRaises(ValueError):
            require_rf_envelope_method({"rf_envelope_method": valid}, "mv")
