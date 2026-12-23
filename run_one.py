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
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")

from algorithms.shared_core.registry import algorithm_module_file
from shared_core.data import load_grid_and_gt, scene_has_gt
from shared_core.scene_config import find_scene, load_config
from shared_core.figures import save_individual_images

import numpy as np
from PIL import Image

from shared_core.h5_metadata import target_label
from algorithms.shared_core.registry import algorithm_metadata, format_method_name, rf_envelope_grid
from shared_core.cli_logging import format_command, read_run_details, remember_run_details, show_run_details
from algorithms.shared_core.runtime import (
    add_common_arguments,
    merge_common_params,
    result_cache_signature,
)
from evaluation.context import load_picmus_context
from shared_core.figures import save_comparison
from algorithms.shared_core.runtime import validate_cached_outputs
from shared_core.cli_logging import log, scene_logging_context
from shared_core.h5_metadata import embedded_config
from shared_core.depth_grid import (
    configured_depth_subdivisions,
    parse_depth_subdivisions,
)
from shared_core.depth_grid import format_depth_sampling, format_grid, grid_metadata
from shared_core.io_utils import sha256_file
from shared_core.paths import portable_path as resolve_path
from shared_core.plot_style import PLOT_LOCK
from shared_core.validation import validate_db_output

ROOT = Path(__file__).resolve().parent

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





def parameter_to_cli_args(parser, name, value):
    name = name.replace("-", "_")
    actions = [action for action in parser._actions if action.dest == name and action.option_strings]
    if not actions:
        raise ValueError(f"不支持的算法参数: {name}")
    if value is None:
        return []
    def option_for(action):
        preferred = f"--{name}"
        return preferred if preferred in action.option_strings else action.option_strings[0]

    if isinstance(value, bool):
        for action in actions:
            if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)) and action.const is value:
                return [option_for(action)]
            if isinstance(action, argparse.BooleanOptionalAction):
                flags = [flag for flag in action.option_strings if flag.startswith("--no-") != value]
                if flags:
                    return [flags[0]]
        if parser.get_default(name) is value:
            return []
        raise ValueError(f"参数 {name} 不支持布尔值 {value}")
    option = option_for(actions[0])
    return [option, ",".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)]


def algorithm_params(config, algorithm):
    """Execute algorithm params."""
    all_params = config.get("algorithm_params", {}) or {}
    return all_params.get(algorithm, {}) or {}


def algorithm_label(config, algorithm):
    """Execute algorithm label."""
    labels = config.get("algorithm_labels", {}) or {}
    return labels.get(algorithm, format_method_name(algorithm))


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
    ]
    metadata = algorithm_metadata(algorithm)
    parser = importlib.import_module(module).build_parser()
    omitted = set(metadata.get("omit_common_options", ()))
    supported = {action.dest for action in parser._actions if action.option_strings}
    for name, value in params.items():
        if name in supported and name not in omitted:
            cmd.extend(parameter_to_cli_args(parser, name, value))
    if metadata.get("supports_depth_subdivisions"):
        mode = configured_depth_subdivisions(params, params["signal_domain"])
        cmd.extend(["--depth-subdivisions", str(mode)])
    for name, value in method_params.items():
        cmd.extend(parameter_to_cli_args(parser, name, value))
    for name, value in getattr(args, "common_cli_overrides", {}).items():
        if name in {key.replace("-", "_") for key in method_params}:
            cmd.extend(parameter_to_cli_args(parser, name, value))
    if metadata.get("supports_depth_subdivisions") and getattr(args, "depth_override", None) is not None:
        cmd.extend(["--depth-subdivisions", str(args.depth_override)])
    cmd.extend(args.extra_algorithm_args)
    return cmd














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
    from algorithms.shared_core.registry import SUPPORTED_ALGORITHMS, rf_envelope_grid

    rf_grids = {alg: grid for alg in SUPPORTED_ALGORITHMS if (grid := rf_envelope_grid(alg)) is not None}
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
    if rf_grids:
        cmd.extend(["--rf_envelope_grid_json", json.dumps(rf_grids)])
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
    for action in common_parser._actions:
        action.default = argparse.SUPPRESS
    common_parser._defaults.clear()
    common_params, args.extra_algorithm_args = common_parser.parse_known_args(
        args.extra_algorithm_args
    )
    args.common_cli_overrides = vars(common_params)
    depth_override = args.depth_override = args.common_cli_overrides.pop("depth_subdivisions", None)
    config["params"] = merge_common_params(config) | args.common_cli_overrides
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
            rf_grid_lookup=rf_envelope_grid,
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
