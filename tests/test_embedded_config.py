if __package__ in (None, ""):
    import sys as _project_sys
    from pathlib import Path as _project_Path

    _project_root = next(
        parent
        for parent in _project_Path(__file__).resolve().parents
        if (parent / "README.md").is_file()
    )
    _project_sys.path.insert(0, str(_project_root))

import io
import unittest

import h5py

from shared_core.h5_metadata import embedded_config


class EmbeddedConfigTests(unittest.TestCase):
    def test_valid_unicode_is_preserved(self):
        with h5py.File(io.BytesIO(), "w") as handle:
            handle.create_dataset("config_yaml", data="dataset: 患者\n")
            self.assertEqual(embedded_config(handle), {"dataset": "患者"})

    def test_invalid_utf8_is_rejected(self):
        with h5py.File(io.BytesIO(), "w") as handle:
            handle.create_dataset("config_yaml", data=b"dataset: patient_\xff42\n")
            with self.assertRaisesRegex(ValueError, "UTF-8"):
                embedded_config(handle)


if __name__ == "__main__":
    unittest.main()
