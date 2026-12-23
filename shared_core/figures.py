import math
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches
from matplotlib.gridspec import GridSpec

from shared_core.io_utils import replace_file_set
from shared_core.plot_style import (
    DIAGNOSTIC, FONT_SIZE, apply_style, draw_bmode,
    save_figure as save_styled_figure, style_axes,
)

MAX_COMPARISON_IMAGES_PER_PAGE = 8


def _to_2d(array):
    array = np.asarray(array)
    if array.ndim == 3:
        return array[0] if array.shape[0] == 1 else array[:, :, 0]
    if array.ndim != 2:
        raise ValueError(f"image must be 2D or compatible 3D, got {array.shape}")
    return array

def add_scale_bar(axis, extent_mm, fontsize=None):
    if fontsize is None:
        from shared_core.plot_style import FONT_SIZE

        fontsize = FONT_SIZE
    bar_length = 5.0
    bar_x = extent_mm[1] - bar_length - 2.0
    bar_y = extent_mm[2] - 2.0
    axis.add_patch(
        patches.Rectangle((bar_x, bar_y), bar_length, 0.5, color="white", zorder=5),
    )
    axis.text(
        bar_x + bar_length / 2,
        bar_y - 1.0,
        "5 mm",
        color="white",
        fontsize=fontsize,
        ha="center",
        va="bottom",
        fontweight="bold",
    )

def save_comparison_figure(
    image_db,
    gt_db,
    extent_mm,
    out_path,
    title_str,
    dr=60.0,
    method_name="Beamforming",
    gt_title="GT",
):
    image_db = _to_2d(image_db)
    gt_db = _to_2d(gt_db)

    apply_style(DIAGNOSTIC)
    fig = plt.figure(figsize=(10.0, 6.5))
    grid = GridSpec(1, 3, width_ratios=[1, 1, 0.05], figure=fig)

    gt_axis = fig.add_subplot(grid[0, 0])
    draw_bmode(gt_axis, gt_db, extent_mm, dr)
    gt_axis.set_title(gt_title, pad=6)
    gt_axis.set_xlabel("Lateral (mm)")
    gt_axis.set_ylabel("Depth (mm)")
    style_axes(gt_axis)

    image_axis = fig.add_subplot(grid[0, 1])
    image_handle = draw_bmode(image_axis, image_db, extent_mm, dr)
    image_axis.set_title(f"{method_name}\n{title_str}", pad=6)
    image_axis.set_xlabel("Lateral (mm)")
    image_axis.set_ylabel("Depth (mm)")
    style_axes(image_axis)
    add_scale_bar(image_axis, extent_mm)

    color_axis = fig.add_subplot(grid[0, 2])
    colorbar = fig.colorbar(image_handle, cax=color_axis, fraction=0.8)
    colorbar.set_label("Amplitude (dB)")
    fig.tight_layout()
    save_styled_figure(fig, out_path, profile=DIAGNOSTIC)

def save_figure(
    image_db,
    extent_mm,
    out_path,
    title_str,
    dr=60.0,
    method_name="Beamforming",
    *,
    figsize=(5.0, 6.5),
    title_pad=10,
    constrained_layout=False,
):
    apply_style(DIAGNOSTIC)
    fig, axis = plt.subplots(figsize=figsize, constrained_layout=constrained_layout)
    image_handle = draw_bmode(axis, image_db, extent_mm, dr)
    axis.set_xlabel("Lateral (mm)")
    axis.set_ylabel("Depth (mm)")
    title = title_str if method_name is None else f"{method_name}\n{title_str}"
    axis.set_title(title, pad=title_pad)
    style_axes(axis)
    colorbar = fig.colorbar(image_handle, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label("Amplitude (dB)")
    add_scale_bar(axis, extent_mm)
    if not constrained_layout:
        fig.tight_layout()
    save_styled_figure(fig, out_path, profile=DIAGNOSTIC)


def save_comparison(images, titles, extent_mm, output_path, dr):
    """Render comparison pages before replacing the previous page set."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".comparison-stage-", dir=output_path.parent
    ) as temporary:
        stage_root = Path(temporary)
        staged_output = stage_root / output_path.name
        _render_comparison_pages(
            images, titles, extent_mm, staged_output, dr
        )
        generated = tuple(
            path.relative_to(stage_root)
            for path in stage_root.glob(f"{output_path.stem}*{output_path.suffix}")
            if path.is_file()
        )
        managed = [Path(output_path.name)]
        managed.extend(
            Path(path.name)
            for path in output_path.parent.glob(
                f"{output_path.stem}_page*{output_path.suffix}"
            )
        )
        replace_file_set(stage_root, output_path.parent, generated, managed)


def _render_comparison_pages(images, titles, extent_mm, output_path, dr):
    """Render comparison pages into a staging directory."""
    apply_style(DIAGNOSTIC)
    n_images = len(images)
    max_images_per_page = MAX_COMPARISON_IMAGES_PER_PAGE
    if n_images > max_images_per_page:
        for page_idx, start in enumerate(
            range(0, n_images, max_images_per_page), start=1
        ):
            page_path = (
                output_path
                if page_idx == 1
                else output_path.with_name(
                    f"{output_path.stem}_page{page_idx}{output_path.suffix}"
                )
            )
            _render_comparison_pages(
                images[start : start + max_images_per_page],
                titles[start : start + max_images_per_page],
                extent_mm,
                page_path,
                dr,
            )
        return
    cols = 4 if n_images > 4 else min(2, n_images)
    rows = math.ceil(n_images / cols)
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(3.4 * cols, 3.8 * rows),
        squeeze=False,
        constrained_layout=True,
    )
    im = None
    for idx, (image, title) in enumerate(zip(images, titles, strict=True)):
        ax = axes[idx // cols][idx % cols]
        im = draw_bmode(ax, image, extent_mm, dr)
        ax.set_title(title, pad=6)
        ax.set_xlabel("Lateral (mm)")
        if idx % cols == 0:
            ax.set_ylabel("Depth (mm)")
        else:
            ax.set_yticklabels([])
        style_axes(ax)
        add_scale_bar(ax, extent_mm, fontsize=FONT_SIZE)

    for idx in range(n_images, rows * cols):
        axes[idx // cols][idx % cols].axis("off")

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    cbar.set_label("Amplitude (dB)")
    save_styled_figure(fig, output_path, profile=DIAGNOSTIC)


def save_single_image(image, title, extent_mm, output_path, dr):
    """Save single image."""
    save_figure(
        image,
        extent_mm,
        output_path,
        title,
        dr=dr,
        method_name=None,
        figsize=(4.0, 4.4),
        title_pad=6,
        constrained_layout=True,
    )


def save_individual_images(images, titles, image_names, extent_mm, output_dir, dr):
    """Render individual images before replacing the previous image set."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".individual-stage-", dir=output_dir.parent
    ) as temporary:
        stage_root = Path(temporary)
        staged_dir = stage_root / output_dir.name
        staged_dir.mkdir()
        for image, title, name in zip(images, titles, image_names, strict=True):
            save_single_image(image, title, extent_mm, staged_dir / f"{name}.png", dr)
        generated = tuple(
            path.relative_to(staged_dir) for path in staged_dir.glob("*.png")
        )
        managed = tuple(Path(path.name) for path in output_dir.glob("*.png"))
        replace_file_set(staged_dir, output_dir, generated, managed)
