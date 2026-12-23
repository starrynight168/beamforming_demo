import argparse
import itertools
import math
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from algorithms.shared_core.registry import (
    SUPPORTED_ALGORITHMS, algorithm_depth_has_subdivisions, algorithm_depth_sampling_mode,
    find_beamformer_class, import_traditional_algorithm, supported_signal_domains,
)
from algorithms.shared_core.runtime import add_common_arguments, build_beamformer, algorithm_compute_depth_grid, run_beamformer
from algorithms.shared_core.runtime import merge_common_params, resolve_beamformer_parameters
from shared_core.scene_config import load_config
from shared_core.images import beamformed_image_db
from shared_core.depth_grid import depth_sampling_metadata
from algorithms.shared_core.inputs import prepare_beamforming_input
from shared_core.validation import validate_db_output
from evaluation.context import read_sample_meta
from shared_core.cli_logging import log
from shared_core.depth_grid import format_depth_sampling, format_grid, grid_metadata
from shared_core.plot_style import (
    DIAGNOSTIC,
    PAPER,
    apply_style,
    draw_bmode,
    save_figure,
    style_axes,
)
from shared_core.cli_logging import emit
from shared_core.io_utils import write_csv
from shared_core.paths import resolved_project_path as resolve_path
from tools.shared.run_output import DEFAULT_OUTPUT_ROOT, prepare_output_tree, resolve_output_dir, write_json
from tools.shared.workflow_common import STANDARD_SCENE_IDS as SCENE_IDS, DEFAULT_SCENE, configured_scene, parse_float_list, parse_int_list
from shared_core.data import inspect_h5


DEFAULT_OUTPUT = DEFAULT_OUTPUT_ROOT / "rebeamform_invivo_grid"


def parse_args(argv=None) -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    pre_parser.add_argument("--algorithm", choices=SUPPORTED_ALGORITHMS)
    pre_args, _ = pre_parser.parse_known_args(argv)
    config_path = resolve_path(pre_args.config)
    config = load_config(config_path) if config_path.is_file() else {}
    common_params = merge_common_params(config)
    algorithm = pre_args.algorithm or (config.get("invivo_grid", {}) or {}).get("algorithm", "das")
    overrides = (config.get("algorithm_params", {}) or {}).get(algorithm, {}) or {}
    resolved = resolve_beamformer_parameters(algorithm, common_params, overrides)
    common_params.update({key: value for key, value in resolved.items() if key in common_params})
    parser = argparse.ArgumentParser(
        description="扫描波束形成的横向视野、深度范围和像素数。"
    )
    add_common_arguments(parser, params=common_params, kebab_case=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--algorithm", choices=SUPPORTED_ALGORITHMS, default=algorithm)
    parser.add_argument("--scene", choices=SCENE_IDS, default=DEFAULT_SCENE)
    parser.add_argument("--data", type=Path, help="显式指定 H5 时覆盖 config 场景。")
    parser.add_argument("--frame", type=int, help="H5 帧号，从 1 开始；默认使用 config 的 sample_idx。")
    parser.add_argument("--x-range-mm", type=float, nargs=2, metavar=("MIN", "MAX"))
    parser.add_argument("--z-range-mm", type=float, nargs=2, metavar=("MIN", "MAX"))
    parser.add_argument(
        "--widths-mm",
        type=parse_float_list,
        help="逗号分隔的横向视野宽度；与深度长度列表做组合扫描。",
    )
    parser.add_argument(
        "--depth-lengths-mm",
        type=parse_float_list,
        help="逗号分隔的深度长度；与横向宽度列表做组合扫描。",
    )
    parser.add_argument(
        "--x-center-mm", type=float, help="横向宽度的中心；默认使用原网格中心。"
    )
    parser.add_argument(
        "--depth-start-mm", type=float, help="深度长度的起点；默认使用原网格起点。"
    )
    parser.add_argument(
        "--width-pixels",
        type=parse_int_list,
        help="逗号分隔的横向像素数；省略时保持原横向采样间距。",
    )
    parser.add_argument(
        "--depth-pixels",
        type=parse_int_list,
        help="逗号分隔的深度像素数；省略时保持原深度采样间距。",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--row-block", type=int, default=None)
    args = parser.parse_args(argv)
    if args.signal_domain not in supported_signal_domains(algorithm):
        parser.error(f"{algorithm} 不支持 {args.signal_domain}")
    resolved.update({key: getattr(args, key) for key in common_params if hasattr(args, key)})
    if args.row_block is not None:
        if "row_block" not in resolved:
            parser.error(f"{algorithm} 不支持 row-block")
        resolved["row_block"] = args.row_block
    args.algorithm_options = SimpleNamespace(**resolved)
    return args








def make_grid(
    native_grid: np.ndarray, requested_range: list[float] | None, count: int | None
) -> np.ndarray:
    native_bounds = (float(native_grid[0]) * 1000.0, float(native_grid[-1]) * 1000.0)
    low_mm, high_mm = native_bounds if requested_range is None else requested_range
    if count is None and (low_mm, high_mm) == native_bounds:
        return native_grid
    if not np.isfinite((low_mm, high_mm)).all() or high_mm <= low_mm:
        raise ValueError("网格范围必须是有限值且 MAX 大于 MIN")
    if count is None:
        native_spacing_mm = float(np.median(np.diff(native_grid)) * 1000.0)
        count = int(round((high_mm - low_mm) / native_spacing_mm)) + 1
    if count < 2:
        raise ValueError("网格像素数至少为 2")
    return np.linspace(low_mm * 1e-3, high_mm * 1e-3, count, dtype=np.float32)


def make_ranges(
    x_grid: np.ndarray, z_grid: np.ndarray, args: argparse.Namespace
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    native_x = numpy_grid(x_grid).astype(np.float64) * 1000.0
    native_z = numpy_grid(z_grid).astype(np.float64) * 1000.0
    if args.x_range_mm is not None and args.widths_mm is not None:
        raise ValueError("--x-range-mm 与 --widths-mm 只能选一个")
    if args.z_range_mm is not None and args.depth_lengths_mm is not None:
        raise ValueError("--z-range-mm 与 --depth-lengths-mm 只能选一个")
    if args.x_range_mm is not None and args.x_center_mm is not None:
        raise ValueError("--x-center-mm 不能与 --x-range-mm 同时使用")
    if args.z_range_mm is not None and args.depth_start_mm is not None:
        raise ValueError("--depth-start-mm 不能与 --z-range-mm 同时使用")

    native_center = float((native_x[0] + native_x[-1]) / 2.0)
    native_width = float(native_x[-1] - native_x[0])
    x_center = native_center if args.x_center_mm is None else args.x_center_mm
    if args.x_range_mm is not None:
        x_ranges = [tuple(args.x_range_mm)]
    elif args.widths_mm is not None:
        if any(width <= 0 for width in args.widths_mm) or len(
            set(args.widths_mm)
        ) != len(args.widths_mm):
            raise ValueError("--widths-mm 必须是互不重复的正数")
        x_ranges = [
            (x_center - width / 2.0, x_center + width / 2.0) for width in args.widths_mm
        ]
    elif args.x_center_mm is not None:
        x_ranges = [(x_center - native_width / 2.0, x_center + native_width / 2.0)]
    else:
        x_ranges = [(float(native_x[0]), float(native_x[-1]))]

    native_depth = float(native_z[-1] - native_z[0])
    depth_start = (
        float(native_z[0]) if args.depth_start_mm is None else args.depth_start_mm
    )
    if args.z_range_mm is not None:
        z_ranges = [tuple(args.z_range_mm)]
    elif args.depth_lengths_mm is not None:
        if any(length <= 0 for length in args.depth_lengths_mm) or len(
            set(args.depth_lengths_mm)
        ) != len(args.depth_lengths_mm):
            raise ValueError("--depth-lengths-mm 必须是互不重复的正数")
        z_ranges = [
            (depth_start, depth_start + length) for length in args.depth_lengths_mm
        ]
    elif args.depth_start_mm is not None:
        z_ranges = [(depth_start, depth_start + native_depth)]
    else:
        z_ranges = [(float(native_z[0]), float(native_z[-1]))]
    return x_ranges, z_ranges


def ticks_with_limits(low: float, high: float, max_labels: int = 7) -> np.ndarray:
    span = high - low
    if not np.isfinite(span) or span <= 0:
        raise ValueError("刻度范围必须是有限正数")
    target_step = span / max(max_labels - 1, 2)
    exponent = math.floor(math.log10(target_step))
    scale = 10.0**exponent
    step = next(
        multiplier * scale
        for multiplier in (1, 2, 2.5, 5, 10)
        if multiplier * scale >= target_step
    )
    interior = np.arange(np.ceil(low / step) * step, high, step)
    edge_gap = step * 0.65
    interior = interior[(interior - low >= edge_gap) & (high - interior >= edge_gap)]
    return np.unique(np.round(np.r_[low, interior, high], 10))


def align_boundary_ticklabels(
    axis, x_range: tuple[float, float], z_range: tuple[float, float]
) -> None:
    for label, tick in zip(axis.get_xticklabels(), axis.get_xticks()):
        if np.isclose(tick, x_range[0]):
            label.set_ha("right")
        elif np.isclose(tick, x_range[1]):
            label.set_ha("left")
    for label, tick in zip(axis.get_yticklabels(), axis.get_yticks()):
        if np.isclose(tick, z_range[0]):
            label.set_va("bottom")
        elif np.isclose(tick, z_range[1]):
            label.set_va("top")


def number_token(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def plot_title(
    source_label: str,
    frame: int,
    x_range: tuple[float, float],
    z_range: tuple[float, float],
) -> str:
    return (
        f"{source_label} | Frame {frame}\n"
        f"Width: {x_range[0]:g} to {x_range[1]:g} mm; "
        f"Depth: {z_range[0]:g} to {z_range[1]:g} mm"
    )


def save_bmode(
    image: np.ndarray,
    x_range: tuple[float, float],
    z_range: tuple[float, float],
    source_label: str,
    frame: int,
    output_dir: Path,
    dr: float = 60.0,
) -> None:
    apply_style(PAPER)
    fig, axis = plt.subplots(figsize=(5.0, 4.0))
    extent = [x_range[0], x_range[1], z_range[1], z_range[0]]
    handle = draw_bmode(axis, image, extent, float(dr), interpolation="nearest")
    axis.set_xlim(x_range)
    axis.set_ylim(z_range[1], z_range[0])
    axis.set_xticks(ticks_with_limits(*x_range))
    axis.set_yticks(ticks_with_limits(*z_range))
    align_boundary_ticklabels(axis, x_range, z_range)
    axis.set_xlabel("Lateral (mm)")
    axis.set_ylabel("Depth (mm)")
    axis.set_title(plot_title(source_label, frame, x_range, z_range))
    style_axes(axis)
    ticks = tuple(np.linspace(-float(dr), 0.0, 4))
    colorbar = fig.colorbar(handle, ax=axis, ticks=ticks, pad=0.04)
    colorbar.set_label("dB")
    fig.tight_layout()
    save_figure(
        fig,
        output_dir / "bmode.png",
        profile=PAPER,
        dpi=600,
        formats=("png", "svg", "pdf"),
    )


def save_grid_comparison(
    results: list[dict],
    output_dir: Path,
    source_label: str,
    frame: int,
    dr: float = 60.0,
) -> None:
    apply_style(DIAGNOSTIC)
    cols = min(3, len(results))
    rows = math.ceil(len(results) / cols)
    fig, axes = plt.subplots(
        rows, cols, figsize=(3.3 * cols, 3.5 * rows), squeeze=False, constrained_layout=True
    )
    handle = None
    for axis, result in zip(axes.flat, results):
        x_range = result["x_range_mm"]
        z_range = result["z_range_mm"]
        handle = draw_bmode(
            axis,
            result["image"],
            [x_range[0], x_range[1], z_range[1], z_range[0]],
            float(dr),
            interpolation="nearest",
        )
        axis.set_xlim(x_range)
        axis.set_ylim(z_range[1], z_range[0])
        axis.set_xticks(ticks_with_limits(*x_range))
        axis.set_yticks(ticks_with_limits(*z_range))
        align_boundary_ticklabels(axis, x_range, z_range)
        axis.set_title(plot_title(source_label, frame, x_range, z_range))
        axis.set_xlabel("Lateral (mm)")
        if axis is axes.flat[0]:
            axis.set_ylabel("Depth (mm)")
        style_axes(axis)
    for axis in list(axes.flat)[len(results) :]:
        axis.set_visible(False)
    ticks = tuple(np.linspace(-float(dr), 0.0, 4))
    fig.colorbar(
        handle, ax=list(axes.flat), ticks=ticks, fraction=0.025, pad=0.025
    ).set_label("dB")
    save_figure(
        fig,
        output_dir / "grid_comparison.png",
        profile=DIAGNOSTIC,
        dpi=400,
    )


def numpy_grid(grid) -> np.ndarray:
    if isinstance(grid, torch.Tensor):
        grid = grid.detach().cpu().numpy()
    return np.asarray(grid, dtype=np.float32)


def run_algorithm(input_data, x_grid, z_grid, args, device):
    sample = input_data.sample
    c = sample.c
    options = args.algorithm_options
    module = import_traditional_algorithm(args.algorithm)
    compute_z = algorithm_compute_depth_grid(args.algorithm, z_grid, c, sample.fc, sample.fs, options, module)
    beamformer = build_beamformer(
        find_beamformer_class(module, args.algorithm), compute_z, x_grid, sample.n_elem, sample.pitch, c,
        sample.fc, sample.fs, input_data.t0, sample.angles, options, device,
        method_name=args.algorithm,
    )
    i_out, q_out, elapsed = run_beamformer(
        beamformer,
        input_data.i_data,
        input_data.q_data,
        input_data.selected_angles,
        input_data.t0,
        sample.fs,
        device,
    )
    image_db = beamformed_image_db(
        i_out,
        q_out,
        compute_z,
        z_grid,
        sample.fc,
        args.tgc,
        args.tgc_alpha,
        args.signal_domain,
    )
    mode = algorithm_depth_sampling_mode(args.algorithm, args.signal_domain, vars(options))
    sampling = depth_sampling_metadata(z_grid, compute_z, mode, has_subdivisions=algorithm_depth_has_subdivisions(
        args.algorithm, args.signal_domain, mode
    ))
    return validate_db_output(image_db, (len(z_grid), len(x_grid)), args.algorithm), elapsed, sampling


def algorithm_config(args):
    return {"algorithm": args.algorithm, **vars(args.algorithm_options)}


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.data is None:
        data_path, default_frame = configured_scene(args.config, args.scene)
        scene_id = args.scene
    else:
        data_path, default_frame = resolve_path(args.data), 1
        scene_id = None
    args.frame = args.frame if args.frame is not None else default_frame
    if args.frame < 1:
        raise ValueError("frame 必须为正整数")
    if not data_path.is_file():
        raise FileNotFoundError(f"H5 文件不存在：{data_path}")
    h5_info = inspect_h5(data_path)
    if args.frame > h5_info["n"]:
        raise IndexError(f"frame {args.frame} 超出 H5 样本数 {h5_info['n']}")
    sample_meta = read_sample_meta(data_path, args.frame - 1)
    phantom_source = sample_meta["phantom_source"]
    if not phantom_source:
        raise ValueError("所选 H5 样本缺少 phantom_source 元数据")
    source_label = {
        "in_vivo": "In-vivo",
        "simulation": "Simulation",
        "experiments": "Experiments",
    }.get(phantom_source, phantom_source.replace("_", " ").title())
    source_group = phantom_source if phantom_source in {"in_vivo", "simulation", "experiments"} else "other"
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求 CUDA，但当前环境没有可用 CUDA 设备")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )

    input_data = prepare_beamforming_input(
        data_path, args.frame - 1, args.select_angles, signal_domain=args.signal_domain, load_gt=False
    )
    native_x, native_z = input_data.sample.x_grid, input_data.sample.z_grid
    x_ranges, z_ranges = make_ranges(native_x, native_z, args)
    width_counts = args.width_pixels or [None]
    depth_counts = args.depth_pixels or [None]
    if len(set(width_counts)) != len(width_counts) or len(set(depth_counts)) != len(depth_counts):
        raise ValueError("像素数列表不能包含重复值")
    grids = list(itertools.product(x_ranges, z_ranges, width_counts, depth_counts))
    if len(grids) > 36:
        raise ValueError("一次最多重建 36 个网格组合")

    native_x = numpy_grid(native_x)
    native_z = numpy_grid(native_z)
    sample_tag = data_path.stem.replace("volunteer_", "v", 1)
    if args.output_dir is None:
        output_group = f"{source_group}_grid"
        run_parent = DEFAULT_OUTPUT / output_group / f"{sample_tag}_f{args.frame}"
        output_root = resolve_output_dir(
            "rebeamform_invivo_grid", run_parent / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )
    else:
        output_root = resolve_output_dir("rebeamform_invivo_grid", resolve_path(args.output_dir))
    planned = []
    used_dirs = set()
    for requested_x, requested_z, width_count, depth_count in grids:
        x_grid = make_grid(native_x, list(requested_x), width_count)
        z_grid = make_grid(native_z, list(requested_z), depth_count)
        x_range = tuple(round(float(x_grid[i]) * 1000, 4) for i in (0, -1))
        z_range = tuple(round(float(z_grid[i]) * 1000, 4) for i in (0, -1))
        width_mm = round(x_range[1] - x_range[0], 3)
        depth_mm = round(z_range[1] - z_range[0], 3)
        center_mm = round((x_range[0] + x_range[1]) / 2.0, 3)
        folder = (
            f"x{number_token(center_mm)}_w{number_token(width_mm)}"
            f"_z{number_token(z_range[0])}h{number_token(depth_mm)}_{len(x_grid)}x{len(z_grid)}"
        )
        output_dir = output_root / folder
        if output_dir in used_dirs or output_dir.exists():
            raise FileExistsError(f"网格输出目录冲突: {output_dir}")
        used_dirs.add(output_dir)
        planned.append((x_grid, z_grid, x_range, z_range, width_mm, depth_mm, output_dir))
    prepare_output_tree(output_root)
    emit(output_root, "prepare", f"[GRID SWEEP] algorithm={args.algorithm} | cases={len(grids)} | sample={sample_tag} | frame={args.frame}")
    write_json(
        output_root / "run_config.json",
        {
            "algorithm": args.algorithm,
            "data": str(data_path),
            "source_type": source_label,
            "phantom_mode": sample_meta["phantom_mode"],
            "phantom_source": phantom_source,
            "config_scene": scene_id,
            "frame": args.frame,
            "signal_domain": args.signal_domain,
            "speed_of_sound_m_s": input_data.sample.c,
            "device": str(device),
            "x_ranges_mm": x_ranges,
            "z_ranges_mm": z_ranges,
            "width_pixels": width_counts,
            "depth_pixels": depth_counts,
            "algorithm_parameters": algorithm_config(args),
        },
    )

    results = []
    for index, (x_grid, z_grid, x_range, z_range, width_mm, depth_mm, output_dir) in enumerate(planned, 1):
        grid = grid_metadata(x_grid, z_grid)
        x_mm = x_grid.astype(np.float64) * 1000.0
        z_mm = z_grid.astype(np.float64) * 1000.0
        image_db, elapsed, sampling = run_algorithm(input_data, x_grid, z_grid, args, device)
        output_dir.mkdir()
        figure_dir, data_dir = output_dir / "figures", output_dir / "data"
        figure_dir.mkdir(parents=True, exist_ok=True)
        data_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            data_dir / "reconstruction.npz",
            bmode_db=image_db,
            x_grid_mm=x_mm.astype(np.float32),
            z_grid_mm=z_mm.astype(np.float32),
        )
        run_config = algorithm_config(args) | {
            "data": str(data_path),
            "source_type": source_label,
            "frame": args.frame,
            "speed_of_sound_m_s": input_data.sample.c,
            "device": str(device),
            "x_range_mm": list(x_range),
            "z_range_mm": list(z_range),
            "width_pixels": int(len(x_grid)),
            "depth_pixels": int(len(z_grid)),
            "beamforming_depth_rows": sampling["beamforming_depth_rows"],
            "depth_sampling": sampling,
            "grid": grid,
            "dx_mm": round(float(np.diff(x_mm).mean()), 6),
            "dz_mm": round(float(np.diff(z_mm).mean()), 6),
            "beamforming_seconds": elapsed,
        }
        write_json(output_dir / "run_config.json", run_config)
        save_bmode(image_db, x_range, z_range, source_label, args.frame, figure_dir, dr=args.dr)
        log(
            f"[GRID SWEEP] case={index}/{len(grids)} | domain={args.signal_domain} | interpolation={args.interp} "
            f"| {format_grid(grid)} | internal_depth={format_depth_sampling(sampling)} "
            f"| elapsed={elapsed:.2f}s | output={output_dir}",
            "SUCCESS", path=output_root / "run.log",
        )
        results.append(
            {
                "index": index,
                "image": image_db,
                "x_range_mm": x_range,
                "z_range_mm": z_range,
                "width_mm": width_mm,
                "depth_mm": depth_mm,
                "width_pixels": len(x_grid),
                "depth_pixels": len(z_grid),
                "dx_mm": run_config["dx_mm"],
                "dz_mm": run_config["dz_mm"],
                "beamforming_seconds": elapsed,
                "output_dir": str(output_dir),
            }
        )

    summary_path = output_root / "metrics" / "grid_sweep_summary.csv"
    fields = (
        "index", "width_mm", "depth_mm", "x_range_mm", "z_range_mm",
        "width_pixels", "depth_pixels", "dx_mm", "dz_mm", "beamforming_seconds", "output_dir",
    )
    write_csv(summary_path, ({key: result[key] for key in fields} for result in results), fields)
    if len(results) > 1:
        save_grid_comparison(results, output_root / "figures", source_label, args.frame, dr=args.dr)
    emit(output_root, "done", f"[OUTPUT] directory={output_root} | summary={summary_path}")


if __name__ == "__main__":
    main()
