import argparse
import importlib
import inspect
import json
import math
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

from algorithms.shared_core.inputs import PackedSample, ground_truth_db, prepare_beamforming_input
from algorithms.shared_core.registry import algorithm_metadata
from shared_core.cli_logging import (
    format_command,
    get_seen_details,
    is_scene_summary,
    log,
    show_run_details,
)
from shared_core.images import beamformed_image
from shared_core.depth_grid import (
    DEFAULT_DEPTH_SUBDIVISIONS,
    beamforming_depth_grid,
    configured_depth_subdivisions,
    depth_sampling_metadata,
    normalize_depth_subdivisions,
    parse_depth_subdivisions,
)
from shared_core.figures import save_comparison_figure, save_figure
from shared_core.depth_grid import format_depth_sampling, format_grid, grid_metadata
from shared_core.io_utils import sha256_file
from shared_core.interpolation import INTERP_CHOICES
from shared_core.paths import PROJECT_ROOT, resolve_project_path
from shared_core.h5_metadata import ground_truth_label
from shared_core.plot_style import PLOT_LOCK
from shared_core.validation import (
    closed_unit_interval_float,
    nonnegative_float,
    positive_float,
    resolve_device,
    validate_db_output,
)

from algorithms.shared_core.registry import (
    APERTURE_MODES,
    APERTURE_PARAM_DEFAULTS,
    ARAT_NORMALIZATIONS,
    SIGNAL_DOMAINS,
    WINDOW_CHOICES,
    algorithm_depth_has_subdivisions,
    algorithm_depth_sampling_mode,
    format_method_name,
    supported_aperture_modes,
    supported_signal_domains,
    validate_algorithm_options,
    validate_aperture_mode_options,
    validate_aperture_params,
)


COMMON_PARAMS = {
    "signal_domain": "iq",
    "select_angles": "1",
    "f_number": 1.5,
    "dr": 60.0,
    "dynamic_aperture": True,
    **APERTURE_PARAM_DEFAULTS,
    "tgc": True,
    "tgc_alpha": 0.5,
    "window": "rect",
    "interp": "cubic",
    "depth_subdivisions_by_domain": DEFAULT_DEPTH_SUBDIVISIONS,
}


def parameter_specs(algorithm=None):
    """Introspect CLI parameter metadata from add_common_arguments or an algorithm's build_parser."""
    if algorithm is None:
        parser = argparse.ArgumentParser(add_help=False)
        add_common_arguments(parser)
    else:
        module = importlib.import_module(f"algorithms.{algorithm}")
        build_parser = getattr(module, "build_parser", None)
        if not callable(build_parser):
            raise ValueError(f"不支持算法 {algorithm}: 缺少 build_parser")
        parser = build_parser()
    specs = {}
    for action in parser._actions:
        if action.dest == "help" or action.dest in specs:
            continue
        is_bool = isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction, argparse.BooleanOptionalAction))
        choices = tuple(action.choices) if action.choices is not None else None
        if action.dest == "aperture_mode" and algorithm is not None:
            choices = supported_aperture_modes(algorithm)
        default = parser.get_default(action.dest)
        if choices is not None and default is not None and default not in choices:
            default = choices[0]
        specs[action.dest] = {
            "type": bool if is_bool else (action.type or str),
            "choices": choices,
            "default": default,
            "help": action.help or "",
            "is_bool": is_bool,
            "nullable": default is None,
        }
    return specs


def method_parameter_defaults(algorithm):
    common = set(parameter_specs()) | {
        "h5_path", "h5_sample_idx", "output_dir", "save_gt", "save_envelope", "depth_subdivisions",
    }
    return {name: spec["default"] for name, spec in parameter_specs(algorithm).items() if name not in common}


def is_integer_param(algorithm, name):
    """Return whether the algorithm parameter expects an integer value."""
    spec = parameter_specs(algorithm).get(name)
    if spec is None or spec["is_bool"]:
        return False
    converter = spec["type"]
    if converter is int:
        return True
    return isinstance(spec["default"], int) and not isinstance(spec["default"], bool)


def validate_parameter_value(algorithm, name, raw_value):
    """Parse and validate one parameter value using the algorithm's own CLI parser spec."""
    spec = parameter_specs(algorithm).get(name)
    if spec is None:
        raise ValueError(f"不支持的算法参数: {algorithm}.{name}")
    if raw_value is None and spec["nullable"]:
        return None
    if spec["is_bool"]:
        if not isinstance(raw_value, bool):
            raise ValueError(f"{algorithm}.{name} 必须是布尔值")
        return raw_value
    converter = spec["type"]
    if isinstance(raw_value, bool):
        raise ValueError(f"{algorithm}.{name} 不能为布尔值")
    if converter is int:
        if isinstance(raw_value, float) and not raw_value.is_integer():
            raise ValueError(f"{algorithm}.{name} 必须是整数")
        text = str(raw_value).strip()
        value = int(text)
        if str(value) != text and text != f"+{value}":
            raise ValueError(f"{algorithm}.{name} 必须是整数")
    else:
        try:
            value = converter(raw_value) if not isinstance(raw_value, str) and converter in (float, str) else converter(str(raw_value))
        except (TypeError, ValueError, argparse.ArgumentTypeError) as exc:
            raise ValueError(str(exc)) from exc
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{algorithm}.{name} 必须是有限数值")
    if spec["choices"] is not None and value not in spec["choices"]:
        raise ValueError(f"{algorithm}.{name} 只能从 {', '.join(str(c) for c in spec['choices'])} 中选择")
    return value

def load_common_params(config_path=None):
    config_path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    return merge_common_params(config)

def merge_common_params(config):
    if not isinstance(config, dict):
        raise ValueError("config must be a mapping")
    configured = config.get("params", {}) or {}
    if not isinstance(configured, dict):
        raise ValueError("config.params must be a mapping")
    unsupported = set(configured) - set(COMMON_PARAMS)
    if unsupported:
        raise ValueError(
            f"config.params contains unsupported fields: {sorted(unsupported)}"
        )
    params = COMMON_PARAMS | configured
    validate_aperture_params(params, prefix="config.params")
    params["depth_subdivisions_by_domain"] = normalize_depth_subdivisions(
        params["depth_subdivisions_by_domain"]
    )
    for name in ("dynamic_aperture", "tgc"):
        if not isinstance(params[name], bool):
            raise ValueError(f"config.params.{name} must be a boolean")
    params["select_angles"] = str(params["select_angles"])
    for name, choices in (("window", WINDOW_CHOICES), ("interp", INTERP_CHOICES), ("signal_domain", SIGNAL_DOMAINS)):
        if params[name] not in choices:
            raise ValueError(f"config.params.{name} must be one of {choices}")
    return params

def add_common_arguments(
    parser,
    params=None,
    select_help="角度选择: all, center, N(数量)",
    window_help="窗函数",
    kebab_case=False,
    traditional=True,
):
    params = load_common_params() if params is None else params
    def option(name):
        return f"--{name.replace('_', '-') if kebab_case else name}"

    parser.add_argument(option("signal_domain"), choices=("rf", "analytic_rf", "iq"),
                        default=params.get("signal_domain", "iq"), help="输入和成像信号域；优先读取同域缓存，缺失时从 RF 派生")
    parser.add_argument(
        option("select_angles"),
        type=str,
        default=params["select_angles"],
        help=select_help,
    )
    parser.add_argument(
        option("f_number"),
        type=positive_float,
        default=positive_float(params["f_number"]),
        help="F-Number",
    )
    parser.add_argument(
        option("dr"),
        type=positive_float,
        default=positive_float(params["dr"]),
        help="动态范围 dB",
    )
    parser.add_argument(
        option("dynamic_aperture"),
        action="store_true",
        default=bool(params["dynamic_aperture"]),
        help="启用动态孔径",
    )
    parser.add_argument(
        option("no_dynamic_aperture"),
        dest="dynamic_aperture",
        action="store_false",
        help="禁用动态孔径",
    )
    parser.add_argument(
        option("tgc"),
        action="store_true",
        default=bool(params["tgc"]),
        help="启用 TGC",
    )
    parser.add_argument(option("no_tgc"), dest="tgc", action="store_false", help="禁用 TGC")
    parser.add_argument(
        option("tgc_alpha"),
        type=nonnegative_float,
        default=nonnegative_float(params["tgc_alpha"]),
        help="TGC 衰减系数",
    )
    if not traditional:
        return
    parser.add_argument(*dict.fromkeys((option("aperture_mode"), "--aperture-mode", "--aperture_mode")),
                        choices=APERTURE_MODES, default=params["aperture_mode"],
                        help="动态接收孔径采用平移、几何截断或 ARAT 相干性选择")
    parser.add_argument("--cf-threshold", "--cf_threshold", type=closed_unit_interval_float,
                        default=params["cf_threshold"], help="ARAT 相干因子阈值，范围 [0, 1]")
    parser.add_argument("--arat-normalization", "--arat_normalization",
                        choices=ARAT_NORMALIZATIONS, default=params["arat_normalization"],
                        help="ARAT 孔径归一化方式")
    parser.set_defaults(
        depth_subdivisions_by_domain=params.get("depth_subdivisions_by_domain", DEFAULT_DEPTH_SUBDIVISIONS)
    )
    parser.add_argument(
        "--window",
        type=str,
        default=params["window"],
        choices=WINDOW_CHOICES,
        help=window_help,
    )
    parser.add_argument(
        "--interp",
        type=str,
        default=params["interp"],
        choices=INTERP_CHOICES,
        help="插值方式",
    )

def add_io_arguments(parser, save_gt_help="保存GT图像", *, depth_refinement=False):
    if depth_refinement:
        parser.add_argument("--depth-subdivisions", type=parse_depth_subdivisions, help="当前域的内部深度倍率，正整数或 auto")
    parser.add_argument(
        "--h5_path", "--h5-path",
        type=str,
        default="data/simulation.h5",
        help="H5 数据文件路径",
    )
    parser.add_argument("--h5_sample_idx", "--h5-sample-idx", type=int, default=0, help="H5 样本索引")
    parser.add_argument("--output_dir", "--output-dir", type=str, default="results", help="输出目录")
    parser.add_argument("--save_envelope", "--save-envelope", action="store_true", help="保存原始输入尺度的线性包络")
    parser.add_argument(
        "--save_gt", "--save-gt",
        action="store_true",
        default=False,
        help=save_gt_help,
    )

def resolve_beamformer_parameters(alg, params, alg_params):
    module_name = f"algorithms.{alg}"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name or module_name.startswith(f"{exc.name}."):
            raise ValueError(f"不支持算法 {alg}") from exc
        raise
    build_parser = getattr(module, "build_parser", None)
    if not callable(build_parser):
        raise ValueError(f"不支持算法 {alg}: 缺少 build_parser")
    parser = build_parser()
    non_compute = {
        "help", "output_dir", "h5_sample_idx", "save_gt", "h5_path",
        "select_angles", "save_envelope", "depth_subdivisions",
    }
    resolved = {
        action.dest: parser.get_default(action.dest)
        for action in parser._actions
        if action.dest not in non_compute
    }
    resolved.update({key: value for key, value in params.items() if key in resolved})
    resolved.update(alg_params)
    if (
        "interp" in resolved
        and "interp_by_domain" in params
        and "interp" not in params
        and "interp" not in alg_params
    ):
        resolved["interp"] = params["interp_by_domain"][resolved["signal_domain"]]
    return resolved

def algorithm_depth_grid(z_grid, c, fs, args):
    mode = configured_depth_subdivisions(vars(args), args.signal_domain)
    return beamforming_depth_grid(z_grid, args.signal_domain, subdivisions=mode, c=c, fs=fs)


def algorithm_compute_depth_grid(method_name, z_grid, c, fc, fs, args, module=None):
    hook = algorithm_metadata(method_name).get("rf_depth_grid_hook")
    if hook and args.signal_domain == "rf":
        module = module or importlib.import_module(f"algorithms.{method_name}")
        return getattr(module, hook)(z_grid, c, fc, fs, args.signal_domain)
    return algorithm_depth_grid(z_grid, c, fs, args)



def build_beamformer(
    beamformer_class,
    z_grid,
    x_grid,
    n_elem,
    pitch,
    c,
    fc,
    fs,
    t0,
    angles_rad,
    options,
    device=None,
    constructor_overrides=None,
    *,
    method_name=None,
):
    if isinstance(method_name, str):
        validate_algorithm_options(method_name, vars(options))
    else:
        validate_aperture_mode_options(getattr(options, "aperture_mode", "discrete"), vars(options))
    if getattr(options, "aperture_mode", "discrete") == "arat":
        strategy = beamformer_class.__dict__.get("arat_strategy")
        if strategy not in ("das", "mv"):
            raise ValueError("ARAT requires an explicit das or mv strategy on the beamformer class")
        from algorithms.shared_core.arat import AdaptiveAperture
        return AdaptiveAperture(beamformer_class, z_grid, x_grid, n_elem, pitch, c, fc, fs,
                                t0, angles_rad, options, device, constructor_overrides, _build_plain_beamformer, strategy)
    if (getattr(beamformer_class, "geometric_column_fallback", False)
            and getattr(options, "dynamic_aperture", False)
            and getattr(options, "aperture_mode", "discrete") == "geometry"):
        from algorithms.shared_core.geometric import GeometricColumns
        return GeometricColumns(beamformer_class, z_grid, x_grid, n_elem, pitch, c, fc, fs,
                                t0, angles_rad, options, device, constructor_overrides, _build_plain_beamformer)
    return _build_plain_beamformer(beamformer_class, z_grid, x_grid, n_elem, pitch, c, fc, fs, t0, angles_rad, options, device, constructor_overrides)


def _build_plain_beamformer(
    beamformer_class,
    z_grid,
    x_grid,
    n_elem,
    pitch,
    c,
    fc,
    fs,
    t0,
    angles_rad,
    options,
    device=None,
    constructor_overrides=None,
):
    signature = inspect.signature(beamformer_class.__init__)
    accepted = set(signature.parameters) - {"self"}
    geometry = {
        "z_grid": z_grid,
        "x_grid": x_grid,
        "n_elem": n_elem,
        "pitch": pitch,
        "c": c,
        "fc": fc,
        "fs": fs,
        "_t0_all": t0,
        "t0_all": t0,
        "angles_rad": angles_rad,
    }
    kwargs = {
        key: value
        for key, value in vars(options).items()
        if key in accepted and value is not None
    }
    kwargs.update({key: value for key, value in geometry.items() if key in accepted})
    if "options" in accepted:
        kwargs["options"] = options
    if "device" in accepted:
        kwargs["device"] = device
    kwargs.update(
        {
            key: value
            for key, value in (constructor_overrides or {}).items()
            if key in accepted
        }
    )
    return beamformer_class(**kwargs)

def run_beamformer(beamformer, i_data, q_data, selected_angles, t0, fs, device=None):
    device = resolve_device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    i_output, q_output = beamformer(i_data, q_data, selected_angles, t0, fs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return i_output, q_output, time.perf_counter() - start







def _reconstruction_sampling(sample, compute_z, args, method_name, depth_sampling_mode):
    if compute_z is None:
        return None
    if depth_sampling_mode is not None:
        mode = depth_sampling_mode
    else:
        mode = algorithm_depth_sampling_mode(method_name, sample.signal_domain, vars(args))
    return depth_sampling_metadata(sample.z_grid, compute_z, mode, has_subdivisions=algorithm_depth_has_subdivisions(method_name, sample.signal_domain, mode))

def log_beamforming_start(method_name, args, device, sample, angles, t0, compute_z, parameters=(), *, depth_sampling_mode=None):
    method_dir = Path(args.output_dir) / method_name
    method_dir.mkdir(parents=True, exist_ok=True)
    path = method_dir / "algorithm.log"
    label = format_method_name(method_name)
    device_info = str(device)
    if device_info.startswith("cuda"):
        memory = torch.cuda.get_device_properties(device).total_memory / 1e9
        device_info = f"{device_info} ({memory:.1f} GB)"
    nested = is_scene_summary()
    if not nested:
        log(f"[COMMAND] {format_command(sys.orig_argv)}", path=path, console=False)
    log(
        f"[BEAMFORMING] algorithm={label} | h5={args.h5_path} | frame={args.h5_sample_idx} "
        f"| device={device_info} | output_dir={method_dir}",
        path=path, console=not nested,
    )
    angle = f" ({np.degrees(angles[0]):.1f}°)" if len(angles) == 1 else ""
    time_zero = float(np.asarray(t0).flat[0])
    effective_c = getattr(args, "c", None)
    effective_c = sample.c if effective_c is None else effective_c
    signal = (
        f"domain={sample.signal_domain} | angles={len(angles)}/{len(sample.angles)}{angle} "
        f"| C={sample.n_elem} | fc={sample.fc / 1e6:.3f} MHz | fs={sample.fs / 1e6:.3f} MHz "
        f"| c={effective_c:g} m/s | wavelength={effective_c / sample.fc * 1000:.3f} mm "
        f"| pitch={sample.pitch * 1000:.3f} mm | probe_aperture={(sample.n_elem - 1) * sample.pitch * 1000:.3f} mm "
        f"| t0={time_zero * 1e6:.3f} μs | has_gt={str(sample.has_gt).lower()}"
    )
    log(f"[SIGNAL] {signal}", path=path, console=not nested)
    sampling = _reconstruction_sampling(sample, compute_z, args, method_name, depth_sampling_mode)
    grid = format_grid(grid_metadata(sample.x_grid, sample.z_grid))
    internal = format_depth_sampling(sampling)
    log(f"[GRID] {grid} | internal_depth={internal}", path=path, console=not nested)
    fields = [f"{name}={value}" for name, value in parameters]
    if fields:
        log("[PARAMETERS] " + " | ".join(fields), path=path, console=not nested)
    if nested:
        seen = get_seen_details()
        show_run_details(
            {"device": device_info, "depth": internal, "signal": signal, "parameters": fields},
            seen,
        )

def result_cache_signature(h5_path, method_name, parameters=None, *, extra_args=()):
    input_path = Path(resolve_project_path(h5_path, PROJECT_ROOT)).resolve(strict=True)
    input_stat = input_path.stat()
    effective_parameters = {name.replace("-", "_"): value for name, value in (parameters or {}).items()}
    for index, argument in enumerate(extra_args):
        if not argument.startswith("--"):
            continue
        name, separator, value = argument[2:].partition("=")
        name = name.replace("-", "_")
        if separator:
            effective_parameters[name] = value
        elif index + 1 < len(extra_args) and not extra_args[index + 1].startswith("--"):
            effective_parameters[name] = extra_args[index + 1]
    sources = {}
    metadata = algorithm_metadata(method_name)
    resolver = metadata.get("dependency_resolver")
    if resolver:
        module = importlib.import_module(f"algorithms.{method_name}")
        effective_parameters.update(getattr(module, resolver)(effective_parameters))
    root_parameter = metadata.get("dependency_root_parameter")
    for source_path in algorithm_source_paths(method_name, effective_parameters.get(root_parameter)):
        sources[str(source_path.resolve())] = sha256_file(source_path)
    dependencies = {}
    for name, value in effective_parameters.items():
        normalized_name = str(name).lower().replace("-", "_")
        if normalized_name == "h5_path" or not (
            normalized_name in metadata.get("dependency_file_parameters", ())
            or any(token in normalized_name for token in ("_path", "_file", "config"))
        ):
            continue
        if not isinstance(value, (str, Path)):
            continue
        path = Path(value)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path = path.resolve()
        if path.is_file():
            stat = path.stat()
            dependencies[str(path)] = {
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "file_id": getattr(stat, "st_ino", None),
            }

    return {
        "input": {
            "path": str(input_path),
            "size": input_stat.st_size,
            "mtime_ns": input_stat.st_mtime_ns,
            "file_id": getattr(input_stat, "st_ino", None),
        },
        "sources": sources,
        "dependencies": dependencies,
    }

def algorithm_source_paths(method_name, dependency_root=None):
    script_path = Path(__file__).resolve()
    algorithm_dir = script_path.parent.parent
    metadata = algorithm_metadata(method_name)
    dependency_root = Path(resolve_project_path(dependency_root, PROJECT_ROOT)) if dependency_root else PROJECT_ROOT / metadata.get("dependency_root_default", ".")
    extra_sources = tuple(dependency_root / source for source in metadata.get("dependency_sources", ()))
    extra_sources += tuple(PROJECT_ROOT / source for source in metadata.get("project_sources", ()))
    return (
        algorithm_dir / f"{method_name}.py",
        script_path,
        PROJECT_ROOT / "shared_core/geometry.py",
        PROJECT_ROOT / "shared_core/io_utils.py",
        PROJECT_ROOT / "shared_core/images.py",
        PROJECT_ROOT / "shared_core/interpolation.py",
        PROJECT_ROOT / "shared_core/selection.py",
        PROJECT_ROOT / "shared_core/signals.py",
        PROJECT_ROOT / "shared_core/normalization.py",
        PROJECT_ROOT / "shared_core/plot_style.py",
        PROJECT_ROOT / "shared_core/data.py",
        PROJECT_ROOT / "shared_core/h5_metadata.py",
        algorithm_dir / "shared_core/beamforming.py",
        algorithm_dir / "shared_core/mv_math.py",
        algorithm_dir / "shared_core/geometric.py",
        algorithm_dir / "shared_core/arat.py",
        algorithm_dir / "shared_core/registry.py",
        PROJECT_ROOT / "shared_core/validation.py",
        PROJECT_ROOT / "shared_core/depth_grid.py",
        algorithm_dir / "shared_core/inputs.py",
        PROJECT_ROOT / "shared_core/figures.py",
        *extra_sources,
    )


def save_algorithm_result(
    image_db,
    input_data,
    args,
    method_name,
    title,
    runtime_sec,
    extra_arrays=None,
    extra_params=None,
    *,
    linear_envelope=None,
    compute_z=None,
    depth_sampling_mode=None,
):
    """Save the standard algorithm artifacts and return the method directory."""
    method_dir = Path(args.output_dir) / method_name
    method_dir.mkdir(parents=True, exist_ok=True)
    image_path = method_dir / f"{method_name}.npy"
    np.save(image_path, np.asarray(image_db, dtype=np.float32))
    display_method = format_method_name(method_name)
    plot_started = time.perf_counter()
    with PLOT_LOCK:
        save_figure(
            image_db,
            input_data.extent_mm,
            method_dir / f"{method_name}.png",
            title,
            dr=args.dr,
            method_name=display_method,
        )
    plot_wall = time.perf_counter() - plot_started
    sample = input_data.sample
    if getattr(args, "save_envelope", False) and linear_envelope is not None:
        envelope = np.asarray(linear_envelope, dtype=np.float32) * sample.input_scale
        np.save(method_dir / f"{method_name}_envelope.npy", envelope)
    if sample.has_gt and args.save_gt:
        with h5py.File(resolve_project_path(args.h5_path, PROJECT_ROOT), "r") as hf:
            gt_db = ground_truth_db(hf, args.h5_sample_idx, signal_domain=args.signal_domain)
            gt_title = ground_truth_label(hf, args.signal_domain)
        plot_started = time.perf_counter()
        with PLOT_LOCK:
            save_comparison_figure(
                image_db,
                gt_db,
                input_data.extent_mm,
                method_dir / f"{method_name}_comparison.png",
                title,
                dr=args.dr,
                method_name=display_method,
                gt_title=gt_title,
            )
        plot_wall += time.perf_counter() - plot_started
    for suffix, values in (extra_arrays or {}).items():
        np.save(method_dir / f"{method_name}_{suffix}.npy", np.asarray(values))
    params = {**vars(args), "method": method_name, "runtime_sec": float(runtime_sec), "plot_wall_sec": plot_wall}
    if isinstance(sample, PackedSample):
        params["grid"] = grid_metadata(sample.x_grid, sample.z_grid)
        params["image_depth_rows"] = len(sample.z_grid)
        sampling = _reconstruction_sampling(sample, compute_z, args, method_name, depth_sampling_mode)
        if sampling is not None:
            params["depth_sampling"] = sampling
            params["beamforming_depth_rows"] = sampling["beamforming_depth_rows"]
    params.update(extra_params or {})
    params["cache_signature"] = result_cache_signature(
        args.h5_path, method_name, vars(args)
    )
    write_params(method_dir / "params.json", params)
    log(
        f"[BEAMFORMING] algorithm={display_method} | elapsed={runtime_sec:.2f}s | output={image_path}",
        "SUCCESS",
        path=method_dir / "algorithm.log",
    )
    return method_dir


def validate_cached_outputs(image_path, h5_path, *, save_envelope=False, expected_shape=None):
    if expected_shape is None:
        with h5py.File(h5_path, "r") as hf:
            expected_shape = (hf["z_grid"].size, hf["x_grid"].size)
    with image_path.open("rb") as stream:
        image = np.lib.format.read_array(stream, allow_pickle=False)
    if image.dtype.kind not in "iuf":
        raise ValueError(f"{image_path.name} must contain real numbers")
    validate_db_output(image, expected_shape, image_path.stem)
    for suffix, layout in algorithm_metadata(image_path.stem).get("required_cache_arrays", ()):
        path = image_path.with_name(f"{image_path.stem}_{suffix}.npy")
        with path.open("rb") as stream:
            array = np.lib.format.read_array(stream, allow_pickle=False)
        if layout == "image":
            valid_shape = array.shape == expected_shape and array.dtype.kind == "f"
        elif layout == "angle_image":
            valid_shape = (array.ndim == 3 and array.shape[0] > 0
                           and array.shape[1:] == expected_shape and array.dtype.kind in "iu")
        else:
            raise ValueError(f"unsupported cache array layout: {layout}")
        if not valid_shape or not np.isfinite(array).all() or np.any(array < 0):
            raise ValueError(f"{path.name} contains invalid {layout} data")
    if save_envelope:
        path = image_path.with_name(f"{image_path.stem}_envelope.npy")
        with path.open("rb") as stream:
            envelope = np.lib.format.read_array(stream, allow_pickle=False)
        if (
            envelope.shape != expected_shape
            or envelope.dtype.kind not in "iuf"
            or not np.isfinite(envelope).all()
            or np.any(envelope < 0)
        ):
            raise ValueError(
                f"{path.name} must contain a finite nonnegative envelope of shape {expected_shape}"
            )


def write_params(path, params):
    Path(path).write_text(
        json.dumps(params, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )


def format_common_title_parts(args, selected_angles, *, include_tgc=True, include_fbss=False):
    parts = [
        f"{np.degrees(selected_angles[0]):.1f}°"
        if len(selected_angles) == 1
        else f"{len(selected_angles)}A"
    ]
    if include_tgc:
        parts.append(f"TGC{args.tgc_alpha}" if args.tgc else "noTGC")
    parts.append("Dyn" if args.dynamic_aperture else "Full")
    if include_fbss:
        parts.append("FBSS" if args.fbss else "noFBSS")
    return parts


def run_algorithm_cli(
    argv,
    *,
    module,
    method_name,
    beamformer_class,
    parameters_fn,
    title_fn,
    argument_parser=None,
    prepare_args=None,
    depth_grid_fn=None,
    use_selected_angles_for_init=False,
    no_grad=False,
    postprocess_fn=None,
):
    """Run the standard prepare -> beamform -> image -> validate -> save CLI flow.

    The algorithm module supplies its parser and algorithm-specific callbacks.
    """
    parser = argument_parser if argument_parser is not None else module.build_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "signal_domain") and args.signal_domain not in supported_signal_domains(method_name):
        parser.error(f"{method_name} does not support signal_domain={args.signal_domain!r}")
    try:
        validate_algorithm_options(method_name, vars(args))
    except ValueError as exc:
        parser.error(str(exc))
    device = resolve_device()
    h5_path = resolve_project_path(args.h5_path, PROJECT_ROOT)
    if prepare_args is not None:
        prepare_args(args)
    input_data = prepare_beamforming_input(
        h5_path, args.h5_sample_idx, args.select_angles, signal_domain=args.signal_domain,
    )
    sample = input_data.sample
    c = sample.c if getattr(args, "c", None) is None else args.c
    default_depth_grid = algorithm_depth_grid
    if depth_grid_fn is not None:
        compute_z = depth_grid_fn(sample.z_grid, c, sample.fc, sample.fs, args, default_depth_grid)
    else:
        compute_z = algorithm_compute_depth_grid(method_name, sample.z_grid, c, sample.fc, sample.fs, args, module)

    log_params = parameters_fn(args, sample, compute_z)
    log_beamforming_start(
        method_name, args, device, sample, input_data.selected_angles,
        input_data.t0, compute_z, parameters=log_params,
    )
    angles_arg = input_data.selected_angles if use_selected_angles_for_init else sample.angles
    bf = build_beamformer(
        beamformer_class, compute_z, sample.x_grid, sample.n_elem, sample.pitch,
        c, sample.fc, sample.fs, input_data.t0, angles_arg, args, device, method_name=method_name,
    )
    run_fn = run_beamformer
    if no_grad:
        with torch.no_grad():
            i_out, q_out, dt = run_fn(
                bf, input_data.i_data, input_data.q_data,
                input_data.selected_angles, input_data.t0, sample.fs, device,
            )
    else:
        i_out, q_out, dt = run_fn(
            bf, input_data.i_data, input_data.q_data,
            input_data.selected_angles, input_data.t0, sample.fs, device,
        )

    envelope, image_db = beamformed_image(
        i_out, q_out, compute_z, sample.z_grid, sample.fc,
        args.tgc, args.tgc_alpha, args.signal_domain,
    )
    height, width = len(sample.z_grid), len(sample.x_grid)
    image_db = validate_db_output(
        image_db, (height, width), method_name,
    )

    extra_arrays = None
    extra_params = None
    after_save = None
    if postprocess_fn is not None:
        extra_arrays, extra_params, after_save = postprocess_fn(bf, compute_z, sample, args)

    title = title_fn(args, input_data.selected_angles)
    save_kwargs = {
        "linear_envelope": envelope,
        "compute_z": compute_z,
    }
    if extra_arrays is not None:
        save_kwargs["extra_arrays"] = extra_arrays
    if extra_params is not None:
        save_kwargs["extra_params"] = extra_params
    method_dir = save_algorithm_result(
        image_db,
        input_data,
        args,
        method_name,
        title,
        dt,
        **save_kwargs,
    )
    if after_save is not None:
        after_save(method_dir)
    return method_dir
