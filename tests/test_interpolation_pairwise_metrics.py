import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation.metrics import local_ssim
from shared_core.images import db_to_display, to_db
from tools.code.compare_interpolation import write_pairwise_metrics


class InterpolationPairwiseMetricsTests(unittest.TestCase):
    def test_ssim_uses_display_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = np.full((32, 32), 10 ** (-50 / 20))
            second = np.full((32, 32), 10 ** (-40 / 20))
            first[0, 0] = second[0, 0] = 1.0
            rows = []
            for interp, image in (("linear", first), ("cubic", second)):
                folder = root / interp
                folder.mkdir()
                np.save(folder / "das_envelope.npy", image)
                rows.append({"status": "ok", "scenario": "scene", "signal_domain": "iq",
                             "value": interp, "result_dir": str(folder)})
            path = write_pairwise_metrics(rows, root, "das", 60.0)
            with path.open(newline="", encoding="utf-8") as stream:
                result = next(csv.DictReader(stream))
            expected = local_ssim(db_to_display(to_db(first, reference=1, dr=60), 60),
                                  db_to_display(to_db(second, reference=1, dr=60), 60))
            self.assertAlmostEqual(float(result["ssim_db_shared"]), expected)
