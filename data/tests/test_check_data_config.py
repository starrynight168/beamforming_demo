import io
import unittest

import h5py

from data.check_data import run_checks


class DataConfigValidationTests(unittest.TestCase):
    def test_invalid_utf8_is_reported(self):
        with h5py.File(io.BytesIO(), "w") as handle:
            handle.create_dataset("config_yaml", data=b"dataset: patient_\xff42\n")
            _, problems = run_checks(handle)
            self.assertTrue(any("UTF-8" in problem for problem in problems))
