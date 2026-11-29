from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import h5py
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.replot_existing import comparison_meta, replace_pages, replot_comparison
from shared_core.h5_schema import write_h5_schema


class ReplotExistingTests(unittest.TestCase):
    def test_replace_pages_accepts_equivalent_target_directories(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "nested").mkdir()
            pending = [(root / "new1", root / "page1"), (root / "new2", root / "nested" / ".." / "page2")]
            for source, _ in pending:
                source.write_text(source.name, encoding="utf-8")

            replace_pages(pending)

            self.assertEqual((root / "page1").read_text(encoding="utf-8"), "new1")
            self.assertEqual((root / "page2").read_text(encoding="utf-8"), "new2")

    def test_comparison_meta_reads_metrics_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            metrics = root / "metrics"
            metrics.mkdir()
            expected = {"h5_path": "data/sample.h5"}
            (metrics / "evaluation_meta.json").write_text(
                json.dumps(expected), encoding="utf-8"
            )

            self.assertEqual(comparison_meta(root), expected)

    def test_comparison_meta_ignores_top_level_legacy_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "evaluation_meta.json").write_text("{}", encoding="utf-8")

            self.assertIsNone(comparison_meta(root))

    def test_replot_comparison_uses_validated_h5_grids(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            metrics = root / "metrics"
            metrics.mkdir()
            h5_path = root / "sample.h5"
            with h5py.File(h5_path, "w") as handle:
                write_h5_schema(handle)
                handle.create_dataset("x_grid", data=[0.0, 0.001, 0.002])
                handle.create_dataset("z_grid", data=[0.01, 0.02])
            np.save(root / "comparison.npy", np.zeros((1, 2, 3)))
            (metrics / "evaluation_meta.json").write_text(
                json.dumps({"h5_path": str(h5_path), "methods": ["das"]}),
                encoding="utf-8",
            )
            save_comparison = Mock()
            fake_run_one = types.ModuleType("run_one")
            fake_run_one.save_comparison = save_comparison

            with patch.dict(sys.modules, {"run_one": fake_run_one}):
                self.assertTrue(replot_comparison(root))

            self.assertEqual(save_comparison.call_args.args[2], [0.0, 2.0, 20.0, 10.0])


if __name__ == "__main__":
    unittest.main()
