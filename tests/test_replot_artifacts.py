if __package__ in (None, ""):
    import sys as _project_sys
    from pathlib import Path as _project_Path

    _project_root = next(
        parent
        for parent in _project_Path(__file__).resolve().parents
        if (parent / "README.md").is_file()
    )
    _project_sys.path.insert(0, str(_project_root))

import tempfile
import unittest
from pathlib import Path

import numpy as np
import h5py
import json

from evaluation import replot_existing
from shared_core.h5_metadata import write_h5_schema
from shared_core.paths import PROJECT_ROOT, portable_path


class ReplotExistingTests(unittest.TestCase):
    def test_replot_comparison_rejects_mismatched_grid_before_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            h5_path = root / "source.h5"
            with h5py.File(h5_path, "w") as handle:
                write_h5_schema(handle)
                handle["x_grid"] = [0.0, 1.0, 2.0]
                handle["z_grid"] = [0.0, 1.0]
            metrics = root / "metrics"
            metrics.mkdir()
            (metrics / "evaluation_meta.json").write_text(
                json.dumps({"h5_path": str(h5_path), "comparison_npy": str(root / "comparison.npy"), "methods": ["DAS"]}),
                encoding="utf-8",
            )
            np.save(root / "comparison.npy", np.zeros((1, 2, 2)))
            output = root / "comparison.png"
            output.write_bytes(b"previous image")

            with self.assertRaisesRegex(ValueError, "坐标网格"):
                replot_existing.replot_comparison(root)
            self.assertEqual(output.read_bytes(), b"previous image")

    def test_portable_path_resolves_relative_and_absolute_paths(self):
        expected = PROJECT_ROOT / "results" / "x.json"
        self.assertEqual(portable_path(expected), expected)
        self.assertEqual(
            portable_path("results/x.json"), expected
        )


if __name__ == "__main__":
    unittest.main()
