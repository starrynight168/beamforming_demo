"""Replot stored comparison figures with the shared style.

The helper rebuilds supported figures without re-running an
evaluation.

Usage:
    python evaluation/replot_existing.py --root results
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.context import load_grids
from shared_core.cli_logging import log
from shared_core.file_sets import replace_files
from shared_core.paths import portable_path



def replace_pages(pending: list[tuple[Path, Path]]) -> None:
    """Install rendered pages through the shared rollback-safe file helper."""
    if not pending:
        return
    targets = [target for _, target in pending]
    parents = {Path(os.path.abspath(target.parent)) for target in targets}
    if len(parents) != 1:
        raise ValueError("all replacement pages must share one target directory")
    backup_root = parents.pop()
    replace_files(pending, targets, backup_root)



def comparison_meta(directory: Path) -> dict | None:
    candidate = directory / "metrics" / "evaluation_meta.json"
    if not candidate.is_file():
        return None
    return json.loads(candidate.read_text(encoding="utf-8"))


def replot_comparison(directory: Path) -> bool:
    array_path = directory / "comparison.npy"
    meta = comparison_meta(directory)
    if meta is None or not array_path.is_file():
        return False
    h5_path = portable_path(meta.get("h5_path", ""))
    if not h5_path.is_file():
        return False
    methods = [str(name) for name in meta.get("methods", [])]
    images = np.load(array_path)
    if not methods or images.ndim != 3 or images.shape[0] != len(methods):
        return False
    x_mm, z_mm = load_grids(h5_path)
    if images.shape[1:] != (z_mm.size, x_mm.size):
        raise ValueError(f"比较图尺寸或坐标网格无效: {array_path}, {h5_path}")
    extent = [float(x_mm[0]), float(x_mm[-1]), float(z_mm[-1]), float(z_mm[0])]
    titles = methods
    import run_one

    run_one.save_comparison(
        [images[index] for index in range(len(methods))],
        titles,
        extent,
        directory / "comparison.png",
        float(meta.get("dr", 60.0)),
    )
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    root = args.root
    comparisons = skipped = 0
    for path in sorted(root.rglob("comparison.npy")):
        if replot_comparison(path.parent):
            comparisons += 1
        else:
            skipped += 1
    log(f"[PLOTS] comparisons={comparisons} | skipped={skipped}", "SUCCESS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
