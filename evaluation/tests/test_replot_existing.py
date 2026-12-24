from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import h5py
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.replot_existing import comparison_meta, main, replot_comparison
from shared_core.io_utils import replace_pages
from shared_core.h5_metadata import write_h5_schema
from shared_core.io_utils import sha256_file


class ReplotExistingTests(unittest.TestCase):
    def test_replot_preserves_reference_title(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "metrics").mkdir()
            h5_path = root / "sample.h5"
            config = {"generation": {
                "ground_truth": {"algorithm": "reference"},
                "reference_targets": {"domain_targets": {
                    "iq": {"reference": {"kind": "image_reference", "source_domain": "iq"}},
                }},
            }}
            with h5py.File(h5_path, "w") as handle:
                write_h5_schema(handle)
                handle["x_grid"] = [0., .001]
                handle["z_grid"] = [.01, .02]
                handle["config_yaml"] = json.dumps(config)
            comparison = root / "comparison.npy"
            np.save(comparison, np.zeros((2, 2, 2)))
            (root / "metrics" / "evaluation_meta.json").write_text(json.dumps({
                "comparison_npy": str(comparison), "h5_path": str(h5_path),
                "methods": ["GT", "DAS"], "signal_domain": "iq",
            }), encoding="utf-8")
            with patch("evaluation.replot_existing.save_comparison") as save:
                self.assertTrue(replot_comparison(root))
            self.assertEqual(save.call_args.args[1], ["GT (IQ)", "DAS"])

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
            comparison = root / "comparison.npy"
            np.save(comparison, np.zeros((1, 2, 3)))
            metadata = metrics / "evaluation_meta.json"
            record = {
                "comparison_npy": str(comparison),
                "h5_path": str(h5_path),
                "methods": ["das"],
                "comparison_sha256": sha256_file(comparison),
            }
            metadata.write_text(json.dumps(record), encoding="utf-8")
            save_comparison = Mock()
            with patch("evaluation.replot_existing.save_comparison", save_comparison):
                self.assertTrue(replot_comparison(root))
                self.assertEqual(save_comparison.call_args.args[2], [0.0, 2.0, 20.0, 10.0])
                self.assertEqual(save_comparison.call_args.args[3], root / "comparison.png")

                alternate = root / "alternate.npy"
                np.save(alternate, np.ones((1, 2, 3)))
                record.update(comparison_npy=str(alternate), comparison_sha256=sha256_file(alternate))
                metadata.write_text(json.dumps(record), encoding="utf-8")
                for original_exists in (True, False):
                    with self.subTest(original_exists=original_exists):
                        if not original_exists:
                            comparison.unlink()
                        save_comparison.reset_mock()
                        self.assertEqual(main(["--root", str(root)]), 0)
                        save_comparison.assert_called_once()
                        np.testing.assert_array_equal(save_comparison.call_args.args[0], np.ones((1, 2, 3)))
                        self.assertEqual(save_comparison.call_args.args[3], root / "alternate.png")


if __name__ == "__main__":
    unittest.main()
