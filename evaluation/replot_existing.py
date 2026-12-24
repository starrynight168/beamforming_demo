"""Replot stored comparison figures with the shared style.

The helper rebuilds supported figures without re-running an
evaluation.

Usage:
    python evaluation/replot_existing.py --root results
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import h5py

matplotlib.use("Agg")

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.context import comparison_meta, load_comparison, load_grids
from shared_core.cli_logging import log
from shared_core.figures import save_comparison
from shared_core.h5_metadata import embedded_config, target_label
from shared_core.paths import portable_path







def replot_comparison(directory: Path) -> bool:
    meta = comparison_meta(directory)
    if meta is None or not meta.get("comparison_npy"):
        return False
    array_path = portable_path(meta["comparison_npy"])
    h5_path = portable_path(meta.get("h5_path", ""))
    if not array_path.is_file() or not h5_path.is_file():
        return False
    methods = [str(name) for name in meta.get("methods", [])]
    images, _ = load_comparison(array_path, meta.get("comparison_sha256"))
    if not methods or images.ndim != 3 or images.shape[0] != len(methods):
        return False
    x_mm, z_mm = load_grids(h5_path)
    if images.shape[1:] != (z_mm.size, x_mm.size):
        raise ValueError(f"比较图尺寸或坐标网格无效: {array_path}, {h5_path}")
    extent = [float(x_mm[0]), float(x_mm[-1]), float(z_mm[-1]), float(z_mm[0])]
    titles = methods.copy()
    if "GT" in methods and meta.get("signal_domain"):
        with h5py.File(h5_path, "r") as handle:
            config = embedded_config(handle)
        algorithm = config["generation"]["ground_truth"]["algorithm"]
        titles[methods.index("GT")] = target_label(config, meta["signal_domain"], algorithm)
    save_comparison(
        [images[index] for index in range(len(methods))],
        titles,
        extent,
        directory / array_path.with_suffix(".png").name,
        float(meta.get("dr", 60.0)),
    )
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    root = args.root
    comparisons = skipped = 0
    for path in sorted(root.rglob("metrics/evaluation_meta.json")):
        if replot_comparison(path.parent.parent):
            comparisons += 1
        else:
            skipped += 1
    log(f"[PLOTS] comparisons={comparisons} | skipped={skipped}", "SUCCESS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
