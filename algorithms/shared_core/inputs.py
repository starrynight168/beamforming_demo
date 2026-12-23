import threading
from pathlib import Path
from typing import NamedTuple

import h5py
import numpy as np

from shared_core.data import ground_truth_db as _ground_truth_db
from algorithms.shared_core.registry import rf_envelope_grid
from shared_core.h5_metadata import embedded_config
from shared_core.data import load_input_from_h5
from shared_core.geometry import image_extent_mm

from shared_core.selection import parse_selected_angles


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
