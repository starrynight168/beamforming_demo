"""Shared runtime, numerical, data, and output helpers for algorithms."""

import argparse
import inspect
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import NamedTuple

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import threading
import yaml
from matplotlib import patches
from matplotlib.gridspec import GridSpec

from algorithms.shared_core.registry import algorithm_metadata
from algorithms.shared_core.envelope import rf_envelope_grid
from shared_core.images import (
    RF_IMAGING_GRID_SUBDIVISIONS,
    apply_tgc,
    ground_truth_db as _ground_truth_db,
    to_db,
    to_envelope,
)
from shared_core.cli_logging import get_seen_details, is_scene_summary, log
from shared_core.plot_style import PLOT_LOCK
from algorithms.shared_core.run_logging import format_command, show_run_details
from shared_core.geometry import image_extent_mm
from shared_core.grid_reporting import format_depth_sampling, format_grid, grid_metadata
from shared_core.hashing import sha256_file
from shared_core.interpolation import INTERP_CHOICES as INTERP_CHOICES
from shared_core.signals import rf_to_analytic as rf_to_analytic, rf_to_iq as rf_to_iq
from shared_core.data import (
    embedded_config,
    load_input as load_input,
    load_input_from_h5,
    load_target as load_target,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WINDOW_CHOICES = ["rect", "tukey", "hann", "hamming", "blackman", "kaiser"]
DEFAULT_DEPTH_SUBDIVISIONS = {"rf": RF_IMAGING_GRID_SUBDIVISIONS, "analytic_rf": 1, "iq": 1}

COMMON_PARAMS = {
    "signal_domain": "iq",
    "select_angles": "1",
    "f_number": 1.5,
    "dr": 60.0,
    "dynamic_aperture": True,
    "tgc": True,
    "tgc_alpha": 0.5,
    "window": "rect",
    "interp": "cubic",
    "depth_subdivisions_by_domain": DEFAULT_DEPTH_SUBDIVISIONS,
}


class PackedSample(NamedTuple):
    c: float
    fc: float
    fs: float
    pitch: float
    n_elem: int
    angles: np.ndarray
    t0_vec: np.ndarray
    z_grid: np.ndarray
    x_grid: np.ndarray
    i_data: np.ndarray
    q_data: np.ndarray
    gt_data: np.ndarray | None
    has_gt: bool
    signal_domain: str = "iq"
    input_scale: float = 1.0


class BeamformingInput(NamedTuple):
    sample: PackedSample
    selected_indices: np.ndarray
    selected_angles: np.ndarray
    i_data: np.ndarray
    q_data: np.ndarray
    t0: np.ndarray
    extent_mm: tuple[float, float, float, float]


def resolve_device(device=None):
    return torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))


def positive_float(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be a finite number greater than 0")
    return value


def unit_interval_float(value):
    value = float(value)
    if not math.isfinite(value) or not 0 < value <= 1:
        raise argparse.ArgumentTypeError("must be a finite number in (0, 1]")
    return value


def nonnegative_float(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(
            "must be a finite number greater than or equal to 0",
        )
    return value


def closed_unit_interval_float(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("must be a finite number in [0, 1]")
    return value


def nonnegative_int(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError("must be greater than or equal to 0")
    return value


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return value


def positive_odd_int(value):
    value = int(value)
    if value < 1 or value % 2 == 0:
        raise argparse.ArgumentTypeError("must be a positive odd integer")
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
    params["depth_subdivisions_by_domain"] = normalize_depth_subdivisions(
        params["depth_subdivisions_by_domain"]
    )
    for name in ("dynamic_aperture", "tgc"):
        if not isinstance(params[name], bool):
            raise ValueError(f"config.params.{name} must be a boolean")
    params["select_angles"] = str(params["select_angles"])
    for name, choices in (("window", WINDOW_CHOICES), ("interp", INTERP_CHOICES), ("signal_domain", ("rf", "analytic_rf", "iq"))):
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
    import importlib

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


def resolve_project_path(path, project_root):
    path = Path(path)
    return str(path if path.is_absolute() else Path(project_root) / path)


def ground_truth_db(hf, sample_idx, signal_domain=None):
    return _ground_truth_db(hf, sample_idx, signal_domain=signal_domain, rf_envelope_grid=rf_envelope_grid)[None]


_H5_SAMPLE_CACHE = {}
_H5_SAMPLE_CACHE_MAX = 2
_H5_SAMPLE_CACHE_LOCK = threading.Lock()


def _load_cached_sample(h5_path, sample_idx=0, signal_domain="iq", *, load_gt=True):
    if isinstance(sample_idx, bool) or not isinstance(sample_idx, (int, np.integer)):
        raise TypeError(f"sample_idx must be an integer, got {type(sample_idx).__name__}")
    sample_idx = int(sample_idx)
    if sample_idx < 0:
        raise IndexError(f"sample_idx={sample_idx} must be nonnegative")
    resolved = Path(h5_path).resolve()
    stat = resolved.stat()
    cache_key = (
        str(resolved),
        sample_idx,
        str(signal_domain),
        bool(load_gt),
        stat.st_mtime_ns,
        stat.st_size,
        stat.st_ino,
    )
    with _H5_SAMPLE_CACHE_LOCK:
        cached = _H5_SAMPLE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    with h5py.File(resolved, "r") as hf:
        values = load_input_from_h5(hf, sample_idx, domain=signal_domain)
        i_data, q_data, fs = values["real"], values["imag"], values["fs"]
        angles, t0_vec = values["angles"].astype(np.float32), values["t0"].astype(np.float32)
        c = float(hf["c"][()])
        fc = float(hf["fc"][()])
        pitch = float(hf["pitch"][()])
        if not all(np.isfinite(value) and value > 0 for value in (c, fc, fs, pitch)):
            raise ValueError("c/fc/fs/pitch 必须是有限正数")

        n_elem = int(hf["num_channels"][()])
        if n_elem != i_data.shape[2]:
            raise ValueError(
                f"num_channels={n_elem} 与 {signal_domain} 通道数={i_data.shape[2]} 不一致",
            )

        z_grid = hf["z_grid"][:].astype(np.float32)
        x_grid = hf["x_grid"][:].astype(np.float32)
        for name, grid in (("z_grid", z_grid), ("x_grid", x_grid)):
            if grid.ndim != 1 or grid.size < 2:
                raise ValueError(f"{name} 必须是至少含 2 点的一维数组")
            if not np.all(np.isfinite(grid)) or not np.all(np.diff(grid) > 0):
                raise ValueError(f"{name} 必须全部有限且严格递增")
        if not np.all(np.isfinite(angles)) or not np.all(np.isfinite(t0_vec)):
            raise ValueError("采集角度或时间起点包含 NaN/Inf")

        gt_data = None
        has_gt = False
        generation = embedded_config(hf)["generation"]
        definition = generation["ground_truth"]
        targets = generation["reference_targets"]
        algorithm = definition.get("algorithm")
        entry = targets.get("domain_targets", {}).get(signal_domain, {}).get(algorithm, {}) if algorithm else {}
        image_path = entry.get("db")
        if load_gt and image_path is not None and (image_path not in hf or len(hf[image_path]) <= sample_idx):
            raise ValueError("GT 字段缺失或样本数少于输入样本数")
        has_gt = load_gt and bool(image_path or entry.get("envelope") or
                                 (signal_domain != "rf" and entry.get("signal")))
        if has_gt:
            gt_data = _ground_truth_db(
                hf, sample_idx, signal_domain=signal_domain, normalized=True, rf_envelope_grid=rf_envelope_grid
            )[None]
        if has_gt:
            expected_gt_shape = (1, z_grid.size, x_grid.size)
            if gt_data.shape not in (expected_gt_shape, expected_gt_shape[1:]):
                raise ValueError(f"GT 形状 {gt_data.shape} 与网格不匹配,期望 {expected_gt_shape}")
            if not np.all(np.isfinite(gt_data)):
                raise ValueError("GT 包含 NaN/Inf")

        sample = PackedSample(
            c=c,
            fc=fc,
            fs=fs,
            pitch=pitch,
            n_elem=n_elem,
            angles=angles,
            t0_vec=t0_vec,
            z_grid=z_grid,
            x_grid=x_grid,
            i_data=i_data,
            q_data=q_data,
            gt_data=gt_data,
            has_gt=has_gt,
            signal_domain=signal_domain,
            input_scale=values["scale"],
        )
        i_data.setflags(write=False)
        q_data.setflags(write=False)
        with _H5_SAMPLE_CACHE_LOCK:
            if cache_key not in _H5_SAMPLE_CACHE and len(_H5_SAMPLE_CACHE) >= _H5_SAMPLE_CACHE_MAX:
                _H5_SAMPLE_CACHE.pop(next(iter(_H5_SAMPLE_CACHE)))
            _H5_SAMPLE_CACHE[cache_key] = sample
        return sample


def load_from_h5(h5_path, sample_idx=0, signal_domain="iq", *, load_gt=True):
    sample = _load_cached_sample(h5_path, sample_idx, signal_domain, load_gt=load_gt)
    return PackedSample(*(value.copy() if isinstance(value, np.ndarray) else value for value in sample))


def prepare_beamforming_input(h5_path, sample_idx, select_str, signal_domain="iq", *, load_gt=True):
    cached = _load_cached_sample(h5_path, sample_idx, signal_domain, load_gt=load_gt)
    sample = cached._replace(
        i_data=cached.i_data.view(),
        q_data=cached.q_data.view(),
        angles=cached.angles.copy(),
        t0_vec=cached.t0_vec.copy(),
        z_grid=cached.z_grid.copy(),
        x_grid=cached.x_grid.copy(),
        gt_data=None if cached.gt_data is None else cached.gt_data.copy(),
    )
    selected_indices, selected_angles = parse_selected_angles(
        sample.angles,
        select_str,
    )
    return BeamformingInput(
        sample=sample,
        selected_indices=selected_indices,
        selected_angles=selected_angles,
        i_data=sample.i_data[selected_indices],
        q_data=sample.q_data[selected_indices],
        t0=sample.t0_vec[selected_indices],
        extent_mm=tuple(image_extent_mm(sample.x_grid, sample.z_grid)),
    )


def time_start_tensor(t_starts, n_angles, fs, device):
    values = np.asarray(t_starts, dtype=np.float32).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError("time starts must be finite")
    if values.size == 1:
        values = np.repeat(values, n_angles)
    if values.size != n_angles:
        raise ValueError(
            f"time starts must contain one value or exactly {n_angles} values, got {values.size}",
        )
    return torch.from_numpy(values).to(device) * fs


def validate_beamformer_input(i_data, q_data, angles, fs, expected_fs, n_channels):
    if i_data.shape != q_data.shape or i_data.ndim != 3 or min(i_data.shape) < 1:
        raise ValueError("I/Q must have matching nonempty [angles,time,channels] shapes")
    angles = np.asarray(angles)
    if angles.ndim != 1 or angles.size != i_data.shape[0] or not np.isfinite(angles).all():
        raise ValueError("selected_angles must match the IQ angle dimension and be finite")
    if i_data.shape[2] != n_channels:
        raise ValueError("IQ channel count does not match beamformer geometry")
    if not np.isfinite(fs) or fs <= 0 or not np.isclose(fs, expected_fs, rtol=1e-6, atol=0):
        raise ValueError("sampling frequency does not match beamformer geometry")
    if not np.isfinite(i_data).all() or not np.isfinite(q_data).all():
        raise ValueError("I/Q contains NaN/Inf")


def envelope_to_db(i_output, q_output, z_grid, fc, tgc_enabled, tgc_alpha):
    return beamformed_image_db(i_output, q_output, z_grid, z_grid, fc, tgc_enabled, tgc_alpha, "iq")


def _validated_depth_axis(z_grid):
    z_grid = np.asarray(z_grid, dtype=np.float64)
    if z_grid.ndim != 1 or z_grid.size < 2 or not np.isfinite(z_grid).all():
        raise ValueError("RF imaging depth grid must be a finite 1D grid with at least two points")
    if np.any(np.diff(z_grid) <= 0):
        raise ValueError("RF imaging depth grid must be strictly increasing")
    return z_grid


def adaptive_rf_depth_subdivisions(z_grid, c, fs, *, minimum=RF_IMAGING_GRID_SUBDIVISIONS):
    z_grid = _validated_depth_axis(z_grid)
    if c is None or fs is None or not np.isfinite([c, fs]).all() or c <= 0 or fs <= 0:
        raise ValueError("RF imaging sampling parameters must be finite and positive")
    return max(minimum, int(np.ceil(np.diff(z_grid).max() * 2 * fs / c)))


def subdivide_depth_grid(z_grid, subdivisions):
    z_grid = _validated_depth_axis(z_grid)
    if type(subdivisions) is not int or subdivisions < 1:
        raise ValueError("深度细分倍率必须为正整数")
    dense = np.empty(subdivisions * (z_grid.size - 1) + 1, dtype=np.float64)
    dense[::subdivisions] = z_grid
    for offset in range(1, subdivisions):
        fraction = offset / subdivisions
        dense[offset::subdivisions] = (
            (1 - fraction) * z_grid[:-1] + fraction * z_grid[1:]
        )
    return dense.astype(np.float32)


def parse_depth_subdivisions(value):
    return "auto" if value == "auto" else positive_int(value)


def normalize_depth_subdivisions(values):
    if not isinstance(values, dict) or values.keys() - DEFAULT_DEPTH_SUBDIVISIONS.keys():
        raise ValueError("depth_subdivisions_by_domain 只支持 rf、analytic_rf 和 iq")
    for domain, mode in values.items():
        if mode != "auto" and (type(mode) is not int or mode < 1):
            raise ValueError(f"depth_subdivisions_by_domain.{domain} 必须是正整数或 auto")
    return DEFAULT_DEPTH_SUBDIVISIONS | values


def configured_depth_subdivisions(params, signal_domain):
    explicit = params.get("depth_subdivisions")
    if explicit is not None:
        return explicit
    return params.get("depth_subdivisions_by_domain", {}).get(
        signal_domain, DEFAULT_DEPTH_SUBDIVISIONS[signal_domain]
    )


def beamforming_depth_grid(z_grid, signal_domain, *, subdivisions=None, c=None, fs=None):
    if subdivisions is None:
        subdivisions = DEFAULT_DEPTH_SUBDIVISIONS[signal_domain]
    if subdivisions == "auto":
        subdivisions = adaptive_rf_depth_subdivisions(z_grid, c, fs, minimum=DEFAULT_DEPTH_SUBDIVISIONS[signal_domain])
    return z_grid if type(subdivisions) is int and subdivisions == 1 else subdivide_depth_grid(z_grid, subdivisions)


def depth_sampling_metadata(z_grid, compute_z, configured, *, has_subdivisions=True):
    actual = None
    if has_subdivisions:
        actual = 1 if len(z_grid) == len(compute_z) else (len(compute_z) - 1) // (len(z_grid) - 1)
    return {
        "configured_subdivisions": configured,
        "subdivisions": actual,
        "image_depth_rows": len(z_grid),
        "beamforming_depth_rows": len(compute_z),
    }


def algorithm_depth_grid(z_grid, c, fs, args):
    mode = configured_depth_subdivisions(vars(args), args.signal_domain)
    return beamforming_depth_grid(z_grid, args.signal_domain, subdivisions=mode, c=c, fs=fs)


def resample_depth(values, computed_z, image_z):
    values = np.asarray(values, dtype=np.float32)
    computed_z = np.asarray(computed_z, dtype=np.float32)
    image_z = np.asarray(image_z, dtype=np.float32)
    if values.ndim != 2 or computed_z.shape != (values.shape[0],) or image_z.ndim != 1:
        raise ValueError("depth grids must match a 2D beamformer output")
    if values.shape[0] < 1 or image_z.size < 1:
        raise ValueError("depth resampling requires at least one source row and one target row")
    if not np.isfinite(values).all() or not np.isfinite(computed_z).all() or not np.isfinite(image_z).all():
        raise ValueError("depth resampling inputs must be finite")
    if np.any(np.diff(computed_z) <= 0):
        raise ValueError("computed_z must be strictly increasing")
    if computed_z.shape == image_z.shape and np.allclose(computed_z, image_z, rtol=0, atol=1e-9):
        return values
    if values.shape[0] < 2:
        raise ValueError("depth resampling requires at least two source rows and one target row")
    return np.column_stack([np.interp(image_z, computed_z, column) for column in values.T])


def nearest_row_indices(source_z, target_z):
    """Index of the nearest source depth for each target depth."""
    source_z = np.asarray(source_z, dtype=np.float64)
    target_z = np.asarray(target_z, dtype=np.float64)
    if source_z.ndim != 1 or target_z.ndim != 1 or source_z.size < 1 or target_z.size < 1:
        raise ValueError("nearest-row lookup requires nonempty one-dimensional depth grids")
    if not np.isfinite(source_z).all() or not np.isfinite(target_z).all():
        raise ValueError("nearest-row lookup requires finite depth grids")
    if source_z.size > 1 and np.any(np.diff(source_z) <= 0):
        raise ValueError("source_z must be strictly increasing")
    positions = np.searchsorted(source_z, target_z)
    left = np.clip(positions - 1, 0, source_z.size - 1)
    right = np.clip(positions, 0, source_z.size - 1)
    return np.where(
        np.abs(source_z[left] - target_z) <= np.abs(source_z[right] - target_z),
        left,
        right,
    )


def beamformed_envelope(real, imag, computed_z, image_z, fc, tgc_enabled, tgc_alpha, signal_domain):
    real = np.asarray(real, dtype=np.float32)
    imag = np.asarray(imag, dtype=np.float32)
    computed_z = np.asarray(computed_z, dtype=np.float32)
    image_z = np.asarray(image_z, dtype=np.float32)
    if real.ndim != 2 or real.shape != imag.shape:
        raise ValueError("beamformer outputs must have matching 2D shapes")
    if not np.isfinite(real).all() or not np.isfinite(imag).all():
        raise FloatingPointError("beamformer output contains NaN/Inf")
    if computed_z.shape != (real.shape[0],) or image_z.ndim != 1:
        raise ValueError("depth grids must match the beamformer output")
    if not np.isfinite(computed_z).all() or not np.isfinite(image_z).all():
        raise ValueError("depth grids must be finite")

    if signal_domain == "rf":
        from scipy.signal import hilbert

        if np.any(imag != 0):
            raise ValueError("RF 成像输出必须为实数，不能丢弃非零虚部")
        if computed_z.size > 2:
            depth = computed_z.astype(np.float64)
            spacing = np.diff(depth)
            step = (depth[-1] - depth[0]) / spacing.size
            tolerance = 2 * np.finfo(np.float32).eps * np.max(np.abs(depth))
            if np.any(np.abs(spacing - step) > tolerance):
                # The FFT Hilbert transform uses evenly spaced samples.
                uniform_z = np.linspace(depth[0], depth[-1], depth.size, dtype=np.float32)
                real = resample_depth(real, computed_z, uniform_z)
                computed_z = uniform_z
        pad_before = real.shape[0] // 2
        pad_after = real.shape[0] - pad_before
        padded = np.pad(real, ((pad_before, pad_after), (0, 0)))
        envelope = np.abs(hilbert(padded, axis=0)[pad_before:pad_before + real.shape[0]])
    else:
        envelope = to_envelope(real, imag)

    envelope = resample_depth(envelope, computed_z, image_z)
    if tgc_enabled:
        envelope = apply_tgc(envelope, image_z, fc, tgc_alpha)
    return np.asarray(envelope, dtype=np.float32)


def beamformed_image_db(real, imag, computed_z, image_z, fc, tgc_enabled, tgc_alpha, signal_domain):
    return beamformed_image(
        real, imag, computed_z, image_z, fc, tgc_enabled, tgc_alpha, signal_domain
    )[1]


def beamformed_image(real, imag, computed_z, image_z, fc, tgc_enabled, tgc_alpha, signal_domain):
    from shared_core.images import tgc_gain_db_from_depth

    envelope = beamformed_envelope(
        real, imag, computed_z, image_z, fc, False, tgc_alpha, signal_domain
    )
    gain_db = tgc_gain_db_from_depth(image_z, fc, tgc_alpha) if tgc_enabled else None
    return envelope, to_db(envelope, gain_db=gain_db)


def find_beamformer_class(module, algorithm):
    candidates = [
        getattr(module, name)
        for name in dir(module)
        if name.endswith("BeamformerIQ") and isinstance(getattr(module, name), type)
    ]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError(f"算法 {algorithm} 没有定义 *BeamformerIQ 类")
    raise ValueError(f"算法 {algorithm} 定义了多个 BeamformerIQ 类: {[cls.__name__ for cls in candidates]}")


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
    plot_started = time.perf_counter()
    with PLOT_LOCK:
        save_figure(
            image_db,
            input_data.extent_mm,
            method_dir / f"{method_name}.png",
            title,
            dr=args.dr,
            method_name=method_name,
        )
    plot_wall = time.perf_counter() - plot_started
    sample = input_data.sample
    if getattr(args, "save_envelope", False) and linear_envelope is not None:
        envelope = np.asarray(linear_envelope, dtype=np.float32) * sample.input_scale
        np.save(method_dir / f"{method_name}_envelope.npy", envelope)
    if sample.has_gt and args.save_gt:
        with h5py.File(resolve_project_path(args.h5_path, PROJECT_ROOT), "r") as hf:
            gt_db = ground_truth_db(hf, args.h5_sample_idx, signal_domain=args.signal_domain)
        plot_started = time.perf_counter()
        with PLOT_LOCK:
            save_comparison_figure(
                image_db,
                gt_db,
                input_data.extent_mm,
                method_dir / f"{method_name}_comparison.png",
                title,
                dr=args.dr,
                method_name=method_name,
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
        f"[BEAMFORMING] algorithm={format_method_name(method_name)} | elapsed={runtime_sec:.2f}s | output={image_path}",
        "SUCCESS", path=method_dir / "algorithm.log",
    )
    return method_dir


def format_method_name(method_name):
    return algorithm_metadata(method_name).get("display_name") or method_name.upper()


def algorithm_depth_sampling_mode(method_name, signal_domain, params):
    if signal_domain == "rf":
        mode = algorithm_metadata(method_name).get("rf_depth_sampling")
        if mode is not None:
            return mode
    return configured_depth_subdivisions(params, signal_domain)


def algorithm_depth_has_subdivisions(method_name, signal_domain, mode):
    metadata = algorithm_metadata(method_name)
    if signal_domain == "rf" and mode == metadata.get("rf_depth_sampling"):
        return metadata.get("rf_depth_has_subdivisions", True)
    return True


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
    signal = (
        f"domain={sample.signal_domain} | angles={len(angles)}/{len(sample.angles)}{angle} "
        f"| C={sample.n_elem} | fc={sample.fc / 1e6:.3f} MHz | fs={sample.fs / 1e6:.3f} MHz "
        f"| c={sample.c:g} m/s | wavelength={sample.c / sample.fc * 1000:.3f} mm "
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


def validate_db_output(image, expected_shape, method_name="algorithm"):
    image = np.asarray(image)
    if image.ndim != 2 or image.shape != tuple(expected_shape):
        raise ValueError(
            f"{method_name} output shape {image.shape} does not match {tuple(expected_shape)}",
        )
    if not np.all(np.isfinite(image)):
        bad_count = int(image.size - np.count_nonzero(np.isfinite(image)))
        raise FloatingPointError(
            f"{method_name} output contains {bad_count} NaN/Inf values",
        )
    peak = float(np.max(image))
    if not np.isclose(peak, 0.0, rtol=0.0, atol=1e-3):
        raise ValueError(
            f"{method_name} output is not normalized to 0 dB (peak={peak:g} dB)",
        )
    if not np.any(image < -1e-3):
        raise ValueError(f"{method_name} output has no measurable dynamic range")
    return image.astype(np.float32, copy=False)


def validate_cached_outputs(image_path, h5_path, *, save_envelope=False, expected_shape=None):
    if expected_shape is None:
        with h5py.File(h5_path, "r") as hf:
            expected_shape = (hf["z_grid"].size, hf["x_grid"].size)
    with image_path.open("rb") as stream:
        image = np.lib.format.read_array(stream, allow_pickle=False)
    if image.dtype.kind not in "iuf":
        raise ValueError(f"{image_path.name} must contain real numbers")
    validate_db_output(image, expected_shape, image_path.stem)
    if save_envelope:
        path = image_path.with_name(f"{image_path.stem}_envelope.npy")
        with path.open("rb") as stream:
            envelope = np.lib.format.read_array(stream, allow_pickle=False)
        if (envelope.shape != expected_shape or envelope.dtype.kind not in "iuf"
                or not np.isfinite(envelope).all() or np.any(envelope < 0)):
            raise ValueError(f"{path.name} must contain a finite nonnegative envelope of shape {expected_shape}")


def parse_selected_angles(angles, select_str):
    angles = np.asarray(angles)
    if angles.ndim != 1 or len(angles) == 0:
        raise ValueError("angles must be a non-empty 1D array")
    select_str = str(select_str).strip().lower()
    if select_str in ("all", "center") or select_str.isdigit():
        from shared_core.selection import select_angle_indices

        indices = select_angle_indices(angles, select_str)
        return indices, angles[indices]
    try:
        indices = [int(item.strip()) for item in select_str.split(",") if item.strip()]
    except ValueError as exc:
        raise ValueError(f"Invalid angle selection: {select_str!r}") from exc
    if not indices:
        raise ValueError(
            f"Angle selection {select_str!r} contains no valid indices in [0,{len(angles) - 1}]",
        )
    invalid = [idx for idx in indices if not 0 <= idx < len(angles)]
    if invalid:
        raise ValueError(
            f"Angle selection {select_str!r} contains out-of-range indices {invalid}; valid range is [0,{len(angles) - 1}]",
        )
    if len(set(indices)) != len(indices):
        raise ValueError(f"Angle selection {select_str!r} contains duplicate indices")
    indices = np.asarray(indices, dtype=np.int64)
    return indices, angles[indices]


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
):
    image_db = _to_2d(image_db)
    gt_db = _to_2d(gt_db)

    from shared_core.plot_style import (
        DIAGNOSTIC,
        apply_style,
        draw_bmode,
        save_figure as save_styled,
        style_axes,
    )

    apply_style(DIAGNOSTIC)
    fig = plt.figure(figsize=(10.0, 6.5))
    grid = GridSpec(1, 3, width_ratios=[1, 1, 0.05], figure=fig)

    gt_axis = fig.add_subplot(grid[0, 0])
    draw_bmode(gt_axis, gt_db, extent_mm, dr)
    gt_axis.set_title("Ground Truth", pad=6)
    gt_axis.set_xlabel("Lateral (mm)")
    gt_axis.set_ylabel("Depth (mm)")
    style_axes(gt_axis)

    image_axis = fig.add_subplot(grid[0, 1])
    image_handle = draw_bmode(image_axis, image_db, extent_mm, dr)
    image_axis.set_title(f"{format_method_name(method_name)}\n{title_str}", pad=6)
    image_axis.set_xlabel("Lateral (mm)")
    image_axis.set_ylabel("Depth (mm)")
    style_axes(image_axis)
    add_scale_bar(image_axis, extent_mm)

    color_axis = fig.add_subplot(grid[0, 2])
    colorbar = fig.colorbar(image_handle, cax=color_axis, fraction=0.8)
    colorbar.set_label("Amplitude (dB)")
    fig.tight_layout()
    save_styled(fig, out_path, profile=DIAGNOSTIC)


def save_figure(
    image_db, extent_mm, out_path, title_str, dr=60.0, method_name="Beamforming"
):
    from shared_core.plot_style import (
        DIAGNOSTIC,
        apply_style,
        draw_bmode,
        save_figure as save_styled,
        style_axes,
    )

    apply_style(DIAGNOSTIC)
    fig, axis = plt.subplots(figsize=(5.0, 6.5))
    image_handle = draw_bmode(axis, image_db, extent_mm, dr)
    axis.set_xlabel("Lateral (mm)")
    axis.set_ylabel("Depth (mm)")
    title = title_str if method_name is None else f"{format_method_name(method_name)}\n{title_str}"
    axis.set_title(title, pad=10)
    style_axes(axis)
    colorbar = fig.colorbar(image_handle, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label("Amplitude (dB)")
    add_scale_bar(axis, extent_mm)
    fig.tight_layout()
    save_styled(fig, out_path, profile=DIAGNOSTIC)


def write_params(path, params):
    Path(path).write_text(
        json.dumps(params, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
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
        PROJECT_ROOT / "shared_core/hashing.py",
        PROJECT_ROOT / "shared_core/images.py",
        PROJECT_ROOT / "shared_core/interpolation.py",
        PROJECT_ROOT / "shared_core/numerics.py",
        PROJECT_ROOT / "shared_core/phase.py",
        PROJECT_ROOT / "shared_core/selection.py",
        PROJECT_ROOT / "shared_core/signals.py",
        PROJECT_ROOT / "shared_core/normalization.py",
        PROJECT_ROOT / "shared_core/plot_style.py",
        PROJECT_ROOT / "shared_core/data.py",
        PROJECT_ROOT / "shared_core/h5_schema.py",
        algorithm_dir / "shared_core/beamforming.py",
        algorithm_dir / "shared_core/registry.py",
        algorithm_dir / "shared_core/envelope.py",
        *extra_sources,
    )
