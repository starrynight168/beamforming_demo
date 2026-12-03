"""Provide Python utilities for run_one."""

import argparse
import importlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image

from algorithms.shared_core.common import (
    add_common_arguments,
    algorithm_metadata,
    configured_depth_subdivisions,
    add_scale_bar,
    ground_truth_db,
    merge_common_params,
    parse_depth_subdivisions,
    result_cache_signature,
    validate_db_output,
    validate_cached_outputs,
)
from evaluation.context import display_target_paths, load_picmus_context
from shared_core.cli_logging import log, scene_logging_context
from shared_core.grid_reporting import format_depth_sampling, format_grid, grid_metadata
from shared_core.plot_style import (
    DIAGNOSTIC,
    FONT_SIZE,
    PLOT_LOCK,
    apply_style,
    draw_bmode,
    save_figure,
    style_axes,
)
from shared_core.h5_schema import require_h5_schema
from shared_core.hashing import sha256_file
from shared_core.data import embedded_config
from shared_core.geometry import image_extent_mm
from shared_core.file_sets import replace_file_set
from shared_core.paths import portable_path as resolve_path
from algorithms.shared_core.labels import target_label
from algorithms.shared_core.run_logging import (
    format_command, read_run_details, remember_run_details, show_run_details,
)

ROOT = Path(__file__).resolve().parent

MAX_COMPARISON_IMAGES_PER_PAGE = 8


def run_subprocess(command, *, scene_summary=False, seen_details=None):
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    if scene_summary:
        env["BEAMFORMING_SCENE_SUMMARY"] = "1"
    if seen_details is not None:
        env["BEAMFORMING_SEEN_DETAILS"] = json.dumps(seen_details, ensure_ascii=False)
    else:
        env.pop("BEAMFORMING_SEEN_DETAILS", None)
    return subprocess.run(
        command, cwd=ROOT, text=True, encoding="utf-8", errors="replace",
        env=env, check=False,
    )


_ORIGINAL_SUBPROCESS_RUN = subprocess.run
_ORIGINAL_RUN_SUBPROCESS = run_subprocess


def _use_in_process(args):
    return (
        subprocess.run is _ORIGINAL_SUBPROCESS_RUN
        and run_subprocess is _ORIGINAL_RUN_SUBPROCESS
        and Path(args.python_exe).resolve() == Path(sys.executable).resolve()
    )


def _run_module_in_process(module_name, argv, *, scene_summary=False, seen_details=None):
    module = importlib.import_module(module_name)
    with scene_logging_context(scene_summary=scene_summary, seen_details=seen_details):
        try:
            module.main(argv=argv)
        except SystemExit as exc:
            code = 0 if exc.code is None else exc.code
            return subprocess.CompletedProcess(
                [sys.executable, "-m", module_name, *argv],
                code if isinstance(code, int) else 1,
            )
    return subprocess.CompletedProcess([sys.executable, "-m", module_name, *argv], 0)


def parse_args():
    """Parse args."""
    parser = argparse.ArgumentParser(
        description="Run one beamforming comparison scene.",
    )
    parser.add_argument(
        "--scene",
        default="simulation_contrast_speckle",
        help="Scene id in config.yaml (default: simulation_contrast_speckle)",
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--algorithms",
        default=None,
        help="Override algorithms, comma-separated",
    )
    parser.add_argument("--output_root", "--output-root", default="results")
    parser.add_argument("--python_exe", "--python-exe", default=sys.executable)
    parser.add_argument("--no_evaluate", "--no-evaluate", action="store_true", default=False)
    parser.add_argument(
        "--no_individual_images", "--no-individual-images",
        action="store_true",
        default=False,
        help="不生成场景目录下的 individual_images 单图目录",
    )
    parser.add_argument(
        "--keep_existing", "--keep-existing",
        action="store_true",
        default=False,
        help="Reuse existing algorithm npy files",
    )
    args, extra_algorithm_args = parser.parse_known_args()
    args.extra_algorithm_args = extra_algorithm_args
    return args


def load_config(path):
    """Load config."""
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return config


def find_scene(config, scene_id):
    """Execute find scene."""
    scene_ids(config)
    for scene in config["scenes"]:
        if scene.get("id") == scene_id:
            return scene
    raise ValueError(f"Scene not found: {scene_id}")


def scene_ids(config):
    """Return validated scene ids."""
    scenes = config.get("scenes")
    if not isinstance(scenes, list) or not all(
        isinstance(scene, dict) for scene in scenes
    ):
        raise ValueError("config.scenes 必须是场景字典列表")
    ids = [scene.get("id") for scene in scenes]
    if (
        not ids
        or any(not isinstance(value, str) or not value.strip() for value in ids)
        or len(ids) != len(set(ids))
    ):
        raise ValueError("config.scenes 必须包含非空且不重复的 id")
    if any("allow_evaluation" in scene for scene in scenes):
        raise ValueError("scene.allow_evaluation 已移除，关闭评估请使用 --no_evaluate")
    return ids


def select_algorithms(config, override):
    selected = ",".join(config["algorithms"]) if override is None else override
    methods = [
        method.strip().lower()
        for method in selected.split(",")
        if method.strip()
    ]
    if not methods:
        raise ValueError("至少需要选择一个算法")
    if len(methods) != len(set(methods)):
        raise ValueError(f"算法列表包含重复项: {methods}")
    for method in methods:
        algorithm_module_file(method)
    return methods


def algorithm_module_file(algorithm):
    if algorithm == "template_algorithm":
        raise ValueError("template_algorithm 是脚手架，不能作为运行算法")
    parts = algorithm.split(".")
    if not all(part.isidentifier() for part in parts):
        raise ValueError(f"算法模块名无效: {algorithm!r}")
    module_file = ROOT / Path("algorithms", *parts).with_suffix(".py")
    if not module_file.is_file():
        raise FileNotFoundError(f"Algorithm module not found: {module_file}")
    return module_file


def flag(cmd, enabled, name, no_name):
    """Execute flag."""
    cmd.append(name if enabled else no_name)


def value_to_cli_args(name, value):
    """Execute value to cli args."""
    if value is None:
        return []
    option = f"--{name}"
    if isinstance(value, bool):
        if value:
            return [option]
        negative_options = {
            "fbss": "--no_fbss",
            "dynamic_aperture": "--no_dynamic_aperture",
            "tgc": "--no_tgc",
        }
        negative = negative_options.get(name)
        return [negative] if negative else []
    if isinstance(value, (list, tuple)):
        return [option, ",".join(str(item) for item in value)]
    return [option, str(value)]


def algorithm_params(config, algorithm):
    """Execute algorithm params."""
    all_params = config.get("algorithm_params", {}) or {}
    return all_params.get(algorithm, {}) or {}


def algorithm_label(config, algorithm):
    """Execute algorithm label."""
    labels = config.get("algorithm_labels", {}) or {}
    return labels.get(algorithm, algorithm.upper())


def validate_algorithm_labels(config, algorithms, has_gt):
    labels = [algorithm_label(config, algorithm) for algorithm in algorithms]
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("算法显示名必须是非空字符串")
    names = (["GT"] if has_gt else []) + labels
    if len(names) != len(set(names)):
        raise ValueError(f"算法显示名必须唯一: {names}")
    return labels


def build_algorithm_cmd(args, config, scene, algorithm, scene_dir):
    """Build algorithm cmd."""
    params = merge_common_params(config)
    method_params = algorithm_params(config, algorithm)
    scene_options = {"h5_path", "h5_sample_idx", "output_dir", "signal_domain", "dr"}
    cli_options = (arg[2:].partition("=")[0] for arg in args.extra_algorithm_args if arg.startswith("--"))
    options = [*method_params, *cli_options]
    for option in options:
        name = option.replace("-", "_")
        if name and any(reserved.startswith(name) for reserved in scene_options):
            raise ValueError(f"算法参数 --{option} 不能覆盖场景设置，请修改运行配置或使用对应的运行参数")
    module = f"algorithms.{algorithm}"

    cmd = [
        args.python_exe,
        "-m",
        module,
        "--h5_path",
        str(resolve_path(scene["h5_path"])),
        "--h5_sample_idx",
        str(scene["sample_idx"]),
        "--output_dir",
        str(scene_dir),
        "--select_angles",
        str(params["select_angles"]),
        "--signal_domain",
        str(params["signal_domain"]),
        "--f_number",
        str(params["f_number"]),
        "--dr",
        str(params["dr"]),
    ]
    metadata = algorithm_metadata(algorithm)
    omitted = metadata.get("omit_common_options", ())
    for name in ("window", "interp"):
        if name not in omitted:
            cmd.extend([f"--{name}", str(params[name])])
    flag(
        cmd,
        bool(params["dynamic_aperture"]),
        "--dynamic_aperture",
        "--no_dynamic_aperture",
    )
    flag(cmd, bool(params["tgc"]), "--tgc", "--no_tgc")
    cmd.extend(["--tgc_alpha", str(params["tgc_alpha"])])
    if metadata.get("supports_depth_subdivisions"):
        mode = configured_depth_subdivisions(params, params["signal_domain"])
        cmd.extend(["--depth-subdivisions", str(mode)])
    for name, value in method_params.items():
        cmd.extend(value_to_cli_args(name, value))
    cmd.extend(args.extra_algorithm_args)
    return cmd


def load_grid_and_gt(h5_path, sample_idx, has_gt, signal_domain="iq"):
    """Load grid and gt."""
    with h5py.File(h5_path, "r") as hf:
        x_grid = hf["x_grid"][:].astype(np.float32)
        z_grid = hf["z_grid"][:].astype(np.float32)
        gt = None
        if has_gt:
            gt = ground_truth_db(hf, sample_idx, signal_domain=signal_domain)
    for name, grid in (("x_grid", x_grid), ("z_grid", z_grid)):
        if (
            grid.ndim != 1
            or grid.size < 2
            or not np.isfinite(grid).all()
            or not np.all(np.diff(grid) > 0)
        ):
            raise ValueError(f"{name} 必须是至少含两个点的有限严格递增一维网格")
    if gt is not None and gt.ndim == 3:
        if gt.shape[0] != 1:
            raise ValueError(f"GT 三维形状必须为 [1,H,W]，实际 {gt.shape}")
        gt = gt[0]
    if gt is not None and (
        gt.shape != (z_grid.size, x_grid.size) or not np.isfinite(gt).all()
    ):
        raise ValueError(f"GT 形状或数值非法: {gt.shape}")
    extent_mm = image_extent_mm(x_grid, z_grid)
    return extent_mm, gt


def scene_has_gt(scene, signal_domain="iq"):
    """Execute scene has gt."""
    h5_path = resolve_path(scene["h5_path"])
    sample_idx = int(scene["sample_idx"])
    with h5py.File(h5_path, "r") as hf:
        require_h5_schema(hf)
        config = embedded_config(hf)
        generation = config["generation"]
        ground_truth = generation["ground_truth"]
        algorithm = ground_truth["algorithm"]
        entry = generation["reference_targets"]["domain_targets"].get(signal_domain, {}).get(algorithm, {})
        paths = display_target_paths(signal_domain, entry, strict=True)
        for path in paths:
            if path not in hf:
                raise KeyError(f"声明的 GT 字段缺失: {path}")
            if hf[path].ndim < 1 or not 0 <= sample_idx < hf[path].shape[0]:
                raise ValueError(f"GT 样本索引超出范围: {path}, sample_idx={sample_idx}")
        return bool(paths)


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
    save_figure(fig, output_path, profile=DIAGNOSTIC)


def save_single_image(image, title, extent_mm, output_path, dr):
    """Save single image."""
    apply_style(DIAGNOSTIC)
    fig, ax = plt.subplots(figsize=(4.0, 4.4), constrained_layout=True)
    im = draw_bmode(ax, image, extent_mm, dr)
    ax.set_title(title, pad=6)
    ax.set_xlabel("Lateral (mm)")
    ax.set_ylabel("Depth (mm)")
    style_axes(ax)
    add_scale_bar(ax, extent_mm, fontsize=FONT_SIZE)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Amplitude (dB)")
    save_figure(fig, output_path, profile=DIAGNOSTIC)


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


def can_reuse_existing(scene_dir, config, scene, method, args, *, expected_shape=None, has_gt=False):
    """Execute can reuse existing."""
    params_path = scene_dir / "run_params.json"
    if not params_path.exists():
        return False, "missing run_params.json"
    try:
        with open(params_path, encoding="utf-8") as f:
            previous = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"cannot read run_params.json: {exc}"

    if not isinstance(previous, dict) or any(
        not isinstance(previous.get(key, {}), dict)
        for key in ("algorithm_params", "cache_signatures")
    ):
        return False, "invalid run_params.json"

    method_params = algorithm_params(config, method)
    save_envelope = any(
        name.replace("-", "_") == "save_envelope" and enabled for name, enabled in method_params.items()
    ) or any(
        arg.startswith("--") and len(arg) > 2 and "save_envelope".startswith(arg[2:].replace("-", "_"))
        for arg in args.extra_algorithm_args
    )

    expected = {
        "scene": scene,
        "params": merge_common_params(config),
        "method_params": method_params,
        "extra_algorithm_args": args.extra_algorithm_args,
        "cache_signature": result_cache_signature(
            resolve_path(scene["h5_path"]), method, method_params,
            extra_args=args.extra_algorithm_args,
        ),
    }
    actual = {
        "scene": previous.get("scene"),
        "params": previous.get("params", {}) or {},
        "method_params": (previous.get("algorithm_params", {}) or {}).get(method, {})
        or {},
        "extra_algorithm_args": previous.get("extra_algorithm_args", []),
        "cache_signature": (previous.get("cache_signatures", {}) or {}).get(method),
    }
    if actual != expected:
        return False, "existing result parameters differ from the request"
    try:
        method_dir = scene_dir / method
        record = json.loads((method_dir / "params.json").read_text(encoding="utf-8"))
        if (not isinstance(record, dict) or record.get("method") != method
                or not isinstance(record.get("depth_sampling"), dict)
                or record.get("cache_signature") != expected["cache_signature"]):
            raise ValueError("invalid algorithm parameters")
        images = [method_dir / f"{method}.png"]
        save_gt = any(
            name.replace("-", "_") == "save_gt" and enabled for name, enabled in method_params.items()
        ) or any(
            arg.startswith("--") and len(arg) > 2 and "save_gt".startswith(arg[2:].replace("-", "_").split("=")[0])
            for arg in args.extra_algorithm_args
        )
        if has_gt and save_gt:
            images.append(method_dir / f"{method}_comparison.png")
        for image_path in images:
            with Image.open(image_path) as image:
                image.verify()
        validate_cached_outputs(
            method_dir / f"{method}.npy", resolve_path(scene["h5_path"]),
            save_envelope=save_envelope, expected_shape=expected_shape,
        )
    except (OSError, EOFError, ValueError, TypeError, KeyError, FloatingPointError, UnicodeError) as exc:
        return False, f"invalid cached output: {exc}"
    return True, "parameters match"


def run_evaluation(args, config, scene, scene_dir, comparison_path):
    """Execute run evaluation."""
    params = merge_common_params(config)
    cmd = [
        args.python_exe,
        "-m",
        "evaluation.evaluate",
        "--comparison_npy",
        str(comparison_path),
        "--h5_path",
        str(resolve_path(scene["h5_path"])),
        "--h5_sample_idx",
        str(scene["sample_idx"]),
        "--dr",
        str(params["dr"]),
        "--out_dir",
        str(scene_dir / "metrics"),
        "--phantom_mode",
        "auto",
        "--phantom_source",
        "auto",
        "--signal_domain",
        str(params["signal_domain"]),
    ]
    if _use_in_process(args):
        result = _run_module_in_process("evaluation.evaluate", cmd[3:], scene_summary=True)
    else:
        result = run_subprocess(cmd, scene_summary=True)
    if result.returncode != 0:
        raise RuntimeError("Evaluation failed")
    metrics_dir = scene_dir / "metrics"
    if (metrics_dir / "evaluation_meta.json").exists():
        plot_cmd = [
            args.python_exe,
            "-m",
            "evaluation.plot_metrics",
            "--metrics_dir",
            str(metrics_dir),
            "--dr",
            str(params["dr"]),
        ]
        if _use_in_process(args):
            with PLOT_LOCK:
                result = _run_module_in_process("evaluation.plot_metrics", plot_cmd[3:])
        else:
            result = run_subprocess(plot_cmd)
        if result.returncode != 0:
            raise RuntimeError("Metric plotting failed")


def main():
    """Run the command-line workflow."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    run_scene(args)


def archive_previous_outputs(scene_dir):
    outputs = [scene_dir / name for name in ("metrics", "comparison.npy", "comparison.png", "individual_images") if (scene_dir / name).exists()]
    if outputs:
        archive_root = scene_dir / "previous_runs"
        archive_root.mkdir(exist_ok=True)
        archive = Path(tempfile.mkdtemp(prefix="run-", dir=archive_root))
        for output in outputs:
            output.rename(archive / output.name)
        return archive
    return None


def run_scene(args, *, executor=None):
    """Run one comparison scene, optionally offloading post-processing to executor."""
    scene_started = time.perf_counter()
    config = load_config(resolve_path(args.config))
    scene = find_scene(config, args.scene)
    common_parser = argparse.ArgumentParser(add_help=False)
    add_common_arguments(common_parser, merge_common_params(config))
    common_parser.add_argument("--depth-subdivisions", type=parse_depth_subdivisions)
    common_params, args.extra_algorithm_args = common_parser.parse_known_args(
        args.extra_algorithm_args
    )
    config["params"] = vars(common_params)
    depth_override = config["params"].pop("depth_subdivisions")
    methods = select_algorithms(config, args.algorithms)
    signal_domain = config["params"]["signal_domain"]
    if depth_override is not None:
        config["params"]["depth_subdivisions_by_domain"][signal_domain] = depth_override
    scene_dir = resolve_path(args.output_root) / scene["id"]
    commands = {method: build_algorithm_cmd(args, config, scene, method, scene_dir) for method in methods}
    evaluation_context = (
        load_picmus_context(
            resolve_path(scene["h5_path"]), scene["sample_idx"], signal_domain=signal_domain
        )
        if not args.no_evaluate else None
    )
    has_gt = scene_has_gt(scene, signal_domain)
    labels = validate_algorithm_labels(config, methods, has_gt)
    scene_dir.mkdir(parents=True, exist_ok=True)
    log_path = scene_dir / "run.log"
    with h5py.File(resolve_path(scene["h5_path"]), "r") as hf:
        x_grid, z_grid = hf["x_grid"][:], hf["z_grid"][:]
    grid = grid_metadata(x_grid, z_grid)
    expected_shape = (z_grid.size, x_grid.size)
    archive_previous_outputs(scene_dir)
    log(f"[SCENE] id={scene['id']} | h5={resolve_path(scene['h5_path'])} | domain={signal_domain} | frame={scene['sample_idx']}", path=log_path)
    log(f"[GRID] {format_grid(grid)}", path=log_path)
    algorithms_started = time.perf_counter()
    computed_methods = set()
    seen_details = {"signals": {}, "parameters": {}}
    for method in methods:
        expected = scene_dir / method / f"{method}.npy"
        algorithm_log = expected.with_name("algorithm.log")
        cmd = commands[method]
        command_line = format_command(cmd)
        print(flush=True)
        if args.keep_existing and expected.exists():
            reusable, reason = can_reuse_existing(
                scene_dir,
                config,
                scene,
                method,
                args,
                expected_shape=expected_shape,
                has_gt=has_gt,
            )
            if reusable:
                details = read_run_details(algorithm_log)
                if details.get("command") == command_line and all(
                    details.get(field) for field in ("completed", "signal", "device", "depth")
                ):
                    log(f"[CACHE] action=reuse | algorithm={method} | output={expected} | log={algorithm_log}", path=log_path)
                    show_run_details(details, seen_details)
                    remember_run_details(seen_details, method, details)
                    continue
                reason = "missing, incomplete, or mismatched algorithm.log"
            log(f"[CACHE] action=recompute | algorithm={method} | reason={reason}", "WARNING", path=log_path)
        if expected.parent.exists():
            archive_root = scene_dir / "previous_runs"
            archive_root.mkdir(exist_ok=True)
            archive = Path(tempfile.mkdtemp(prefix=f"{method}-", dir=archive_root))
            expected.parent.rename(archive / method)
        log(f"[ALGORITHM] algorithm={method} | log={algorithm_log}", path=log_path)
        log(f"[COMMAND] {command_line}", path=log_path, console=False)
        try:
            log_offset = algorithm_log.stat().st_size
        except FileNotFoundError:
            log_offset = 0
        log(f"[COMMAND] {command_line}", path=algorithm_log, console=False)
        if _use_in_process(args) and not algorithm_metadata(method).get("requires_subprocess"):
            result = _run_module_in_process(
                f"algorithms.{method}", cmd[3:], scene_summary=True, seen_details=seen_details
            )
        else:
            result = run_subprocess(cmd, scene_summary=True, seen_details=seen_details)
        if result.returncode != 0 or not expected.exists():
            log(
                f"[ALGORITHM] algorithm={method} | exit_code={result.returncode} "
                f"| output_exists={str(expected.exists()).lower()}",
                "ERROR", path=log_path,
            )
            raise RuntimeError(f"Algorithm failed or output missing: {method}")
        details = read_run_details(algorithm_log, log_offset)
        remember_run_details(seen_details, method, details)
        computed_methods.add(method)

    algorithms_finished = time.perf_counter()

    def _finalize():
        post_started = time.perf_counter()
        params = merge_common_params(config)
        dr = float(params["dr"])
        extent_mm, gt = load_grid_and_gt(
            resolve_path(scene["h5_path"]),
            int(scene["sample_idx"]),
            has_gt,
            signal_domain=params["signal_domain"],
        )
        images = []
        titles = []
        image_names = []
        rf_reference_method = None
        reference_depth_sampling = None
        if has_gt and gt is not None:
            images.append(gt)
            with h5py.File(resolve_path(scene["h5_path"]), "r") as hf:
                metadata = embedded_config(hf)
            reference_alg = metadata["generation"]["ground_truth"]["algorithm"]
            targets = metadata["generation"]["reference_targets"]["domain_targets"]
            reference = targets[params["signal_domain"]][reference_alg]
            reference_depth_sampling = reference.get("depth_sampling")
            log(
                f"[H5 REFERENCE] algorithm={reference_alg} | interpolation={reference.get('interpolation') or 'not_recorded'} "
                f"| internal_depth={format_depth_sampling(reference_depth_sampling)}", path=log_path,
            )
            if params["signal_domain"] == "rf":
                rf_reference_method = reference.get("rf_envelope_method")
            titles.append(target_label(metadata, params["signal_domain"], reference_alg))
            image_names.append("ground_truth")
        algorithm_depth_sampling = {}
        sampling_groups = {}
        compute_times = {}
        algorithm_plot_times = {}
        for method, label in zip(methods, labels, strict=True):
            path = scene_dir / method / f"{method}.npy"
            image = validate_db_output(np.load(path), expected_shape, method)
            record = path.with_name("params.json")
            if record.is_file():
                try:
                    metadata = json.loads(record.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    metadata = None
                sampling = metadata.get("depth_sampling") if isinstance(metadata, dict) else None
                if isinstance(metadata, dict) and method in computed_methods:
                    for key, timings_by_method in (("runtime_sec", compute_times), ("plot_wall_sec", algorithm_plot_times)):
                        elapsed = metadata.get(key)
                        if type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0:
                            timings_by_method[method] = elapsed
                if sampling is not None:
                    algorithm_depth_sampling[method] = sampling
                    sampling_groups.setdefault(format_depth_sampling(sampling), []).append(method)
            images.append(image)
            titles.append(label)
            image_names.append(method)

        for sampling, names in sampling_groups.items():
            log(f"[ALGORITHM GRID] algorithm={','.join(names)} | internal_depth={sampling}",
                path=log_path, console=False)

        comparison = np.stack(images, axis=0)
        comparison_path = scene_dir / "comparison.npy"
        np.save(comparison_path, comparison)
        plot_started = time.perf_counter()
        with PLOT_LOCK:
            save_comparison(images, titles, extent_mm, scene_dir / "comparison.png", dr)
            individual_dir = None
            if not args.no_individual_images:
                individual_dir = scene_dir / "individual_images"
                save_individual_images(
                    images,
                    titles,
                    image_names,
                    extent_mm,
                    individual_dir,
                    dr,
                )

        plot_finished = time.perf_counter()
        algorithm_wall = algorithms_finished - algorithms_started
        timings = {
            "algorithm_wall": algorithm_wall,
            "beamforming_by_method": compute_times,
            "algorithm_plot_wall_by_method": algorithm_plot_times,
            "post_queue": post_started - algorithms_finished,
            "comparison_plot_wall": plot_finished - plot_started,
        }
        run_params = {
            "scene": scene,
            "comparison_sha256": sha256_file(comparison_path),
            "algorithms": methods,
            "algorithm_labels": dict(zip(methods, labels, strict=True)),
            "params": params,
            "grid": grid,
            "algorithm_depth_sampling": algorithm_depth_sampling,
            "rf_reference_method": rf_reference_method,
            "reference_depth_sampling": reference_depth_sampling,
            "algorithm_params": {
                method: algorithm_params(config, method) for method in methods
            },
            "extra_algorithm_args": args.extra_algorithm_args,
            "cache_signatures": {
                method: result_cache_signature(
                    resolve_path(scene["h5_path"]),
                    method,
                    algorithm_params(config, method),
                    extra_args=args.extra_algorithm_args,
                )
                for method in methods
            },
            "runtime_sec": algorithm_wall,
            "timings_sec": timings,
            "output": {"methods": ",".join(methods)},
        }
        with open(scene_dir / "run_params.json", "w", encoding="utf-8") as f:
            json.dump(run_params, f, ensure_ascii=False, indent=2)

        evaluation_started = time.perf_counter()
        if not args.no_evaluate and has_gt and evaluation_context is not None:
            run_evaluation(args, config, scene, scene_dir, comparison_path)
            timings["evaluation_wall"] = time.perf_counter() - evaluation_started
        elif not args.no_evaluate and evaluation_context is None:
            log("[EVAL] status=skipped | reason=non_picmus_sample", path=log_path)
        elif not args.no_evaluate:
            log(f"[EVAL] status=skipped | reason=missing_display_gt | domain={params['signal_domain']}", path=log_path)

        timings["scene_wall"] = time.perf_counter() - scene_started
        with open(scene_dir / "run_params.json", "w", encoding="utf-8") as f:
            json.dump(run_params, f, ensure_ascii=False, indent=2)

        log(f"[OUTPUT] directory={scene_dir}", "SUCCESS", path=log_path)
        if individual_dir is not None:
            log(f"[OUTPUT] individual images={individual_dir}", path=log_path)

    if executor is not None:
        return executor.submit(_finalize)
    _finalize()
    return None


if __name__ == "__main__":
    main()
