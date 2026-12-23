"""Pack selected PICMUS signal domains and image references into HDF5."""

import argparse
import tempfile
from contextlib import contextmanager
from pathlib import Path
import sys
from time import perf_counter

import h5py
import matplotlib
import numpy as np
import torch
import yaml
from scipy.signal import hilbert

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches

MIN_GRID_POINTS = 2

BASE = "US/US_DATASET0000"
DYNAMIC_RANGE = 60.0
TGC_ALPHA = 0.5
F_NUMBER = 1.5
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from data.h5_schema import write_h5_schema
from shared_core.cli_logging import log
from shared_core.normalization import normalization_scale, normalize_storage_inputs, storage_normalization_mode
DEFAULT_SOURCE_ROOT = PROJECT_ROOT / "data" / "PICMUS"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@contextmanager
def atomic_h5_output(output_path):
    with tempfile.TemporaryDirectory(
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
    ) as temporary_dir:
        temporary_path = Path(temporary_dir) / output_path.name
        with h5py.File(temporary_path, "x") as handle:
            yield handle
        temporary_path.rename(output_path)


SIMULATION_SCENES = [
    {
        "name": "simulation_contrast_speckle",
        "mode": "contrast_speckle",
        "source": "simulation",
        "iq": "database/simulation/contrast_speckle/contrast_speckle_simu_dataset_iq.hdf5",
        "rf": "database/simulation/contrast_speckle/contrast_speckle_simu_dataset_rf.hdf5",
        "scan": "database/simulation/contrast_speckle/contrast_speckle_simu_scan.hdf5",
        "phantom": "database/simulation/contrast_speckle/contrast_speckle_simu_phantom.hdf5",
        "gt": "reconstructed_image/simulation/contrast_speckle/contrast_speckle_simu_img_from_iq.hdf5",
    },
    {
        "name": "simulation_resolution_distortion",
        "mode": "resolution_distortion",
        "source": "simulation",
        "iq": "database/simulation/resolution_distortion/resolution_distortion_simu_dataset_iq.hdf5",
        "rf": "database/simulation/resolution_distortion/resolution_distortion_simu_dataset_rf.hdf5",
        "scan": "database/simulation/resolution_distortion/resolution_distortion_simu_scan.hdf5",
        "phantom": "database/simulation/resolution_distortion/resolution_distortion_simu_phantom.hdf5",
        "gt": "reconstructed_image/simulation/resolution_distortion/resolution_distortion_simu_img_from_iq.hdf5",
    },
]

EXPERIMENT_SCENES = [
    {
        "name": "experiments_contrast_speckle",
        "mode": "contrast_speckle",
        "source": "experiments",
        "iq": "database/experiments/contrast_speckle/contrast_speckle_expe_dataset_iq.hdf5",
        "rf": "database/experiments/contrast_speckle/contrast_speckle_expe_dataset_rf.hdf5",
        "scan": "database/experiments/contrast_speckle/contrast_speckle_expe_scan.hdf5",
        "phantom": "database/experiments/contrast_speckle/contrast_speckle_expe_phantom.hdf5",
        "gt": "reconstructed_image/experiments/contrast_speckle/contrast_speckle_expe_img_from_iq.hdf5",
    },
    {
        "name": "experiments_resolution_distortion",
        "mode": "resolution_distortion",
        "source": "experiments",
        "iq": "database/experiments/resolution_distortion/resolution_distortion_expe_dataset_iq.hdf5",
        "rf": "database/experiments/resolution_distortion/resolution_distortion_expe_dataset_rf.hdf5",
        "scan": "database/experiments/resolution_distortion/resolution_distortion_expe_scan.hdf5",
        "phantom": "database/experiments/resolution_distortion/resolution_distortion_expe_phantom.hdf5",
        "gt": "reconstructed_image/experiments/resolution_distortion/resolution_distortion_expe_img_from_iq.hdf5",
    },
]

IN_VIVO_SCENES = [
    {
        "name": "carotid_cross",
        "mode": "in_vivo",
        "source": "in_vivo",
        "iq": "database/in_vivo/carotid_cross/carotid_cross_expe_dataset_iq.hdf5",
        "rf": "database/in_vivo/carotid_cross/carotid_cross_expe_dataset_rf.hdf5",
        "scan": "database/in_vivo/carotid_cross/carotid_cross_expe_scan.hdf5",
        "phantom": "",
        "gt": "generated:multi_angle_das",
    },
    {
        "name": "carotid_long",
        "mode": "in_vivo",
        "source": "in_vivo",
        "iq": "database/in_vivo/carotid_long/carotid_long_expe_dataset_iq.hdf5",
        "rf": "database/in_vivo/carotid_long/carotid_long_expe_dataset_rf.hdf5",
        "scan": "database/in_vivo/carotid_long/carotid_long_expe_scan.hdf5",
        "phantom": "",
        "gt": "generated:multi_angle_das",
    },
]


def validate_grid(values, name):
    """Validate a strictly increasing one-dimensional grid."""
    grid = np.asarray(values, dtype=np.float64)
    if (
        grid.ndim != 1
        or grid.size < MIN_GRID_POINTS
        or not np.isfinite(grid).all()
        or not np.all(np.diff(grid) > 0)
    ):
        raise ValueError(
            f"{name} 必须是至少含两个点的有限严格递增一维数组"
        )
    return grid


def _read_h5_scalar(handle, key):
    values = np.asarray(handle[key]).reshape(-1)
    if values.size != 1:
        raise ValueError(f"{key} 必须只包含一个数值，实际元素数 {values.size}")
    return float(values[0])


def validate_physical_parameters(fs, c, fc, pitch):
    """Validate the shared acquisition parameters."""
    if not all(
        np.isfinite(value) and value > 0 for value in (fs, c, fc, pitch)
    ):
        raise ValueError("fs/c/fc/pitch 必须是有限正数")


def read_gt(gt_path):
    """Read gt."""
    with h5py.File(gt_path, "r") as f:
        real_raw = f[f"{BASE}/data/real"]
        imag_raw = f[f"{BASE}/data/imag"]
        if (
            real_raw.shape != imag_raw.shape
            or real_raw.ndim != 3
            or min(real_raw.shape) < 1
        ):
            raise ValueError(
                f"GT real/imag 必须是形状一致的非空三维数组: "
                f"{real_raw.shape}/{imag_raw.shape}"
            )
        real = real_raw[-1].T.astype(np.float64)
        imag = imag_raw[-1].T.astype(np.float64)
    if not np.isfinite(real).all() or not np.isfinite(imag).all():
        raise ValueError("GT real/imag 包含 NaN/Inf")
    env_sq = real**2 + imag**2
    safe_max = float(np.sqrt(np.max(env_sq)))
    if not np.isfinite(safe_max) or safe_max <= 0:
        raise ValueError("GT 包络没有有效正峰值")
    env_sq /= safe_max**2 + 1e-24
    db = 10.0 * np.log10(env_sq + 1e-24)
    norm = (np.clip(db, -DYNAMIC_RANGE, 0.0) + DYNAMIC_RANGE) / DYNAMIC_RANGE
    return norm[np.newaxis, np.newaxis, ...].astype(np.float32), safe_max


def das_reference_from_iq(
    i_data,
    q_data,
    fs,
    c,
    fc,
    pitch,
    t0,
    angles,
    x_grid,
    z_grid,
    interp="cubic",
    row_block=24,
):
    """Build an in-vivo multi-angle DAS reference with GPU tensor operations using row blocks."""
    i_data = np.asarray(i_data, dtype=np.float32)
    q_data = np.asarray(q_data, dtype=np.float32)
    angles = np.asarray(angles, dtype=np.float32).reshape(-1)
    x_grid = np.asarray(x_grid, dtype=np.float32).reshape(-1)
    z_grid = np.asarray(z_grid, dtype=np.float32).reshape(-1)
    if i_data.shape != q_data.shape or i_data.ndim != 3:
        raise ValueError("DAS 输入 IQ 必须是形状一致的 [angle,time,channel]")
    n_angles, n_times, n_channels = i_data.shape
    if n_angles < 1 or n_times < 2 or n_channels < 1:
        raise ValueError("DAS 输入的角度/通道不能为空，时间维至少为 2")
    if not np.isfinite(i_data).all() or not np.isfinite(q_data).all():
        raise ValueError("DAS 输入 IQ 包含 NaN/Inf")
    validate_physical_parameters(fs, c, fc, pitch)
    if angles.size != n_angles or not np.isfinite(angles).all():
        raise ValueError("DAS angles 必须匹配 IQ 角度维且全部有限")
    validate_grid(x_grid, "DAS x_grid")
    validate_grid(z_grid, "DAS z_grid")
    if interp not in {"nearest", "linear", "cubic"}:
        raise ValueError(f"不支持的 DAS 插值方式: {interp}")
    t0 = np.asarray(t0, dtype=np.float32).reshape(-1)
    if t0.size == 1:
        t0 = np.repeat(t0, n_angles)
    if t0.size != n_angles or not np.isfinite(t0).all():
        raise ValueError("DAS initial_time 必须是标量或与角度数一致的有限数组")

    with torch.no_grad():
        z_t = torch.from_numpy(z_grid.astype(np.float32)).to(DEVICE)
        x_t = torch.from_numpy(x_grid.astype(np.float32)).to(DEVICE)
        x_mesh, z_mesh = torch.meshgrid(x_t, z_t, indexing="xy")

        sc = fs / c
        elements = torch.linspace(
            -(n_channels - 1) / 2 * pitch,
            (n_channels - 1) / 2 * pitch,
            n_channels,
            device=DEVICE,
        )
        transmit_z = z_mesh * sc
        transmit_x = x_mesh * sc
        ch = torch.arange(n_channels, device=DEVICE, dtype=torch.long).view(1, 1, -1)

        i_tensor = torch.from_numpy(i_data.astype(np.float32)).to(DEVICE)
        q_tensor = torch.from_numpy(q_data.astype(np.float32)).to(DEVICE)
        cos_a = torch.from_numpy(np.cos(angles).astype(np.float32)).to(DEVICE)
        sin_a = torch.from_numpy(np.sin(angles).astype(np.float32)).to(DEVICE)
        t_starts_t = torch.from_numpy(t0.astype(np.float32)).to(DEVICE) * fs

        out_i = torch.zeros(
            (len(z_grid), len(x_grid)),
            dtype=torch.float32,
            device=DEVICE,
        )
        out_q = torch.zeros_like(out_i)
        row_block = len(z_grid) if row_block <= 0 else max(1, row_block)

        for z0 in range(0, len(z_grid), row_block):
            z1 = min(z0 + row_block, len(z_grid))
            x_b = x_mesh[z0:z1]
            z_b = z_mesh[z0:z1]
            tx_z = transmit_z[z0:z1]
            tx_x = transmit_x[z0:z1]

            receive_samples = (
                torch.sqrt((x_b[..., None] - elements) ** 2 + z_b[..., None] ** 2) * sc
            )
            dx = x_b[..., None] - elements
            half_aperture = z_b[..., None] / (2.0 * F_NUMBER)
            aperture = (dx.abs() <= half_aperture).float()
            weights = aperture / (aperture.sum(-1, keepdim=True) + 1e-9)

            phi_rx = 2.0 * np.pi * fc * (receive_samples / fs)
            cos_rx = torch.cos(phi_rx)
            sin_rx = torch.sin(phi_rx)
            block_i = torch.zeros(
                (z1 - z0, len(x_grid)),
                dtype=torch.float32,
                device=DEVICE,
            )
            block_q = torch.zeros_like(block_i)

            for i in range(n_angles):
                tx_samples = tx_z * cos_a[i] + tx_x * sin_a[i]
                sample = tx_samples[..., None] + receive_samples - t_starts_t[i]
                sample_safe = sample.clamp(0.0, float(n_times - 1))
                i_angle = i_tensor[i]
                q_angle = q_tensor[i]

                if interp == "nearest":
                    valid = (sample >= 0) & (sample <= n_times - 1)
                    idx = sample_safe.round().long()
                    i_center = i_angle[idx, ch]
                    q_center = q_angle[idx, ch]
                elif interp == "cubic":
                    valid = (sample >= 0) & (sample <= n_times - 1)
                    idx0 = sample_safe.floor().long()
                    idx0 = idx0.clamp(0, n_times - 2)
                    frac = sample_safe - idx0.float()
                    frac2 = frac * frac
                    frac3 = frac2 * frac
                    c_m1 = -0.5 * frac3 + frac2 - 0.5 * frac
                    c_0 = 1.5 * frac3 - 2.5 * frac2 + 1.0
                    c_1 = -1.5 * frac3 + 2.0 * frac2 + 0.5 * frac
                    c_2 = 0.5 * frac3 - 0.5 * frac2
                    idx_m1 = torch.clamp(idx0 - 1, 0, n_times - 1)
                    idx_0 = torch.clamp(idx0, 0, n_times - 1)
                    idx_1 = torch.clamp(idx0 + 1, 0, n_times - 1)
                    idx_2 = torch.clamp(idx0 + 2, 0, n_times - 1)
                    i_center = (
                        i_angle[idx_m1, ch] * c_m1
                        + i_angle[idx_0, ch] * c_0
                        + i_angle[idx_1, ch] * c_1
                        + i_angle[idx_2, ch] * c_2
                    )
                    q_center = (
                        q_angle[idx_m1, ch] * c_m1
                        + q_angle[idx_0, ch] * c_0
                        + q_angle[idx_1, ch] * c_1
                        + q_angle[idx_2, ch] * c_2
                    )
                else:
                    valid = (sample >= 0) & (sample <= n_times - 1)
                    idx0 = sample_safe.floor().long()
                    idx0 = idx0.clamp(0, n_times - 2)
                    frac = sample_safe - idx0.float()
                    i_center = (
                        i_angle[idx0, ch] * (1.0 - frac) + i_angle[idx0 + 1, ch] * frac
                    )
                    q_center = (
                        q_angle[idx0, ch] * (1.0 - frac) + q_angle[idx0 + 1, ch] * frac
                    )

                valid_w = valid.float() * weights
                valid_w = valid_w / (valid_w.sum(dim=-1, keepdim=True) + 1e-9)
                i_rx = i_center * cos_rx - q_center * sin_rx
                q_rx = i_center * sin_rx + q_center * cos_rx
                i_sum = (i_rx * valid_w).sum(dim=-1)
                q_sum = (q_rx * valid_w).sum(dim=-1)

                phi_tx = 2.0 * np.pi * fc * (tx_samples / fs)
                cos_tx = torch.cos(phi_tx)
                sin_tx = torch.sin(phi_tx)
                block_i.add_(i_sum * cos_tx - q_sum * sin_tx)
                block_q.add_(i_sum * sin_tx + q_sum * cos_tx)

            out_i[z0:z1] = block_i / n_angles
            out_q[z0:z1] = block_q / n_angles

        tgc = 10.0 ** (TGC_ALPHA * (fc / 1e6) * (z_t * 100.0) * 2.0 / 20.0)
        env = torch.sqrt(out_i * out_i + out_q * out_q) * tgc[:, None]
        safe_max = env.max()
        if not torch.isfinite(safe_max) or safe_max <= 0:
            raise ValueError("DAS 参考包络没有有效正峰值")
        env = env / (safe_max + 1e-12)
        db = 20.0 * torch.log10(torch.clamp(env, min=1e-12))
        norm = (torch.clamp(db, -DYNAMIC_RANGE, 0.0) + DYNAMIC_RANGE) / DYNAMIC_RANGE
        return norm.cpu().numpy()[np.newaxis, np.newaxis, ...].astype(
            np.float32,
        ), float(safe_max.cpu())


DEFAULT_COMPRESSION = {"codec": "gzip", "level": 4, "shuffle": False}


def normalize_compression_config(value=None):
    """Normalize HDF5 compression configuration."""
    if value is not None and not isinstance(value, dict):
        raise ValueError("compression 必须是映射")
    supplied = value or {}
    config = dict(DEFAULT_COMPRESSION)
    config.update(supplied)
    unsupported = set(config) - {"codec", "level", "shuffle"}
    if unsupported:
        raise ValueError(f"compression 包含不支持的字段: {sorted(unsupported)}")
    if not isinstance(config["codec"], str):
        raise ValueError("compression.codec 必须是字符串")
    if not isinstance(config["shuffle"], bool):
        raise ValueError("compression.shuffle 必须是布尔值")
    codec = config["codec"]
    if codec not in {"none", "gzip", "lzf", "blosc_zstd"}:
        raise ValueError(f"不支持的 HDF5 压缩 codec: {codec}")
    level = config["level"]
    if codec in {"gzip", "blosc_zstd"}:
        if isinstance(level, bool) or not isinstance(level, int):
            raise ValueError("compression.level 必须是整数")
        if not 0 <= level <= 9:
            raise ValueError(f"{codec} 压缩 level 必须在 0-9")
    elif codec == "lzf":
        if "level" in supplied and level is not None:
            raise ValueError("lzf 不支持 compression.level")
        level = None
    else:
        if "level" in supplied and level is not None:
            raise ValueError("none 不支持 compression.level")
        if "shuffle" in supplied and config["shuffle"]:
            raise ValueError("none 不支持 compression.shuffle")
        level = None
        config["shuffle"] = False
    return {"codec": codec, "level": level, "shuffle": config["shuffle"]}


def compression_description(config):
    """Return a concise description of the compression configuration."""
    if config["codec"] == "none":
        return "none"
    suffix = " + shuffle" if config["shuffle"] else ""
    level = f"-{config['level']}" if config["level"] is not None else ""
    return f"{config['codec']}{level}{suffix}"


def compression_kwargs(config):
    """Build h5py.create_dataset keyword arguments for compression."""
    codec = config["codec"]
    if codec == "none":
        return {}
    if codec == "blosc_zstd":
        import hdf5plugin

        shuffle = (
            hdf5plugin.Blosc.BITSHUFFLE
            if config["shuffle"]
            else getattr(hdf5plugin.Blosc, "NOSHUFFLE", 0)
        )
        return dict(
            **hdf5plugin.Blosc(
                cname="zstd", clevel=config["level"], shuffle=shuffle
            )
        )
    kwargs = {"compression": codec}
    if codec == "gzip":
        kwargs["compression_opts"] = config["level"]
    if config["shuffle"]:
        kwargs["shuffle"] = True
    return kwargs


def select_angle_indices(all_angles, input_angles="all"):
    """Select input steering angle indices and embedded selection label."""
    total = len(all_angles)
    if total < 1:
        raise ValueError("all_angles 不能为空")
    if isinstance(input_angles, bool):
        raise ValueError("pack.input_angles 不能是布尔值")
    if isinstance(input_angles, str):
        text = input_angles.strip().lower()
        if text == "all":
            return np.arange(total, dtype=np.int64), "all_available"
        if text in ("center", "single"):
            count = 1
        else:
            try:
                count = int(text)
            except ValueError as exc:
                raise ValueError(
                    "pack.input_angles 必须是 all、center、single 或正整数"
                ) from exc
    elif isinstance(input_angles, (int, np.integer)):
        count = int(input_angles)
    else:
        raise ValueError("pack.input_angles 必须是 all、center、single 或正整数")

    if count < 1 or count > total:
        raise ValueError(
            f"pack.input_angles={count} 超出可用角度范围 [1, {total}]"
        )
    if count == 1:
        center_idx = int(np.argmin(np.abs(all_angles)))
        return np.array([center_idx], dtype=np.int64), 1
    order = np.argsort(all_angles)
    indices = order[np.linspace(0, total - 1, count, dtype=int)].astype(np.int64)
    return indices, count


def process_scene(scene, source_root, row_block=24, storage=None, input_angles="all"):
    """Execute process scene."""
    required_scene_keys = {"name", "mode", "source", "iq", "scan", "phantom", "gt"}
    present_scene_keys = set(scene) if isinstance(scene, dict) else set()
    if not required_scene_keys <= present_scene_keys:
        raise ValueError(
            f"场景配置缺少字段: {sorted(required_scene_keys - present_scene_keys)}"
        )
    for key in ("name", "mode", "source", "iq", "scan", "gt"):
        if not isinstance(scene[key], str) or not scene[key].strip():
            raise ValueError(f"场景字段 {key} 必须是非空字符串")
    if (scene["mode"], scene["source"]) not in {
        ("contrast_speckle", "simulation"),
        ("contrast_speckle", "experiments"),
        ("resolution_distortion", "simulation"),
        ("resolution_distortion", "experiments"),
        ("in_vivo", "in_vivo"),
    }:
        raise ValueError(
            f"不支持的模体组合: mode={scene['mode']}, source={scene['source']}"
        )
    if (
        scene["gt"].startswith("generated:")
        and scene["gt"] != "generated:multi_angle_das"
    ):
        raise ValueError(f"不支持的生成式 GT: {scene['gt']}")
    source_root = Path(source_root)
    iq_path = source_root / scene["iq"]
    scan_path = source_root / scene["scan"]
    gt_path = (
        source_root / scene["gt"]
        if scene["gt"] and not scene["gt"].startswith("generated:")
        else None
    )

    with h5py.File(iq_path, "r") as f:
        i_data = f[f"{BASE}/data/real"][:]
        q_data = f[f"{BASE}/data/imag"][:]
        settings = {"iq": {"dtype": "float16", "normalization": "rms"}} if storage is None else storage
        i_raw_trans = np.transpose(i_data.astype(np.float32), (0, 2, 1))
        q_raw_trans = np.transpose(q_data.astype(np.float32), (0, 2, 1))

        fs = _read_h5_scalar(f, f"{BASE}/sampling_frequency")
        c = _read_h5_scalar(f, f"{BASE}/sound_speed")
        if f"{BASE}/fc" in f:
            fc = _read_h5_scalar(f, f"{BASE}/fc")
        elif f"{BASE}/modulation_frequency" in f:
            fc = _read_h5_scalar(f, f"{BASE}/modulation_frequency")
        else:
            raise KeyError("IQ 源文件缺少 fc/modulation_frequency，不能推断载波频率")
        if f"{BASE}/pitch" in f:
            pitch = _read_h5_scalar(f, f"{BASE}/pitch")
        elif f"{BASE}/probe_geometry" in f:
            geom = np.asarray(f[f"{BASE}/probe_geometry"], dtype=np.float64)
            if geom.ndim != 2 or geom.shape[0] < 1 or geom.shape[1] != i_raw_trans.shape[2]:
                raise ValueError(f"probe_geometry 形状与通道数不一致: {geom.shape}")
            spacing = np.diff(geom[0])
            if (
                spacing.size == 0
                or not np.isfinite(spacing).all()
                or np.any(spacing == 0)
                or not (np.all(spacing > 0) or np.all(spacing < 0))
                or not np.allclose(
                    np.abs(spacing), np.median(np.abs(spacing)), rtol=1e-4, atol=1e-9
                )
            ):
                raise ValueError("probe_geometry 不是均匀线阵，无法推导 pitch")
            pitch = float(np.median(np.abs(spacing)))
        else:
            raise KeyError("IQ 源文件缺少 pitch/probe_geometry，不能推导阵元间距")
        t0_raw = np.asarray(f[f"{BASE}/initial_time"], dtype=np.float64).reshape(-1)
        if t0_raw.size == 1:
            t0_all = np.repeat(t0_raw, i_raw_trans.shape[0])
        elif t0_raw.size == i_raw_trans.shape[0]:
            t0_all = t0_raw
        else:
            raise ValueError(
                f"initial_time 长度 {t0_raw.size} 必须为 1 或角度数 {i_raw_trans.shape[0]}",
            )
        all_angles = np.array(f[f"{BASE}/angles"]).flatten().astype(np.float32)

    validate_physical_parameters(fs, c, fc, pitch)
    if all_angles.size != i_raw_trans.shape[0] or not np.isfinite(all_angles).all():
        raise ValueError("angles 必须匹配 IQ 角度维且全部有限")
    if not np.isfinite(t0_all).all():
        raise ValueError("initial_time 包含 NaN/Inf")

    idx_angles, angle_selection = select_angle_indices(all_angles, input_angles)
    scale_ref = normalization_scale(
        i_data[idx_angles], q_data[idx_angles], storage_normalization_mode(settings)
    )
    i_trans = i_raw_trans[idx_angles]
    q_trans = q_raw_trans[idx_angles]
    t0 = t0_all[idx_angles]
    angles = all_angles[idx_angles]

    with h5py.File(scan_path, "r") as f:
        x_grid = np.array(f[f"{BASE}/x_axis"]).flatten().astype(np.float32)
        z_grid = np.array(f[f"{BASE}/z_axis"]).flatten().astype(np.float32)
    validate_grid(x_grid, "x_grid")
    validate_grid(z_grid, "z_grid")

    if scene["gt"] == "generated:multi_angle_das":
        gt, safe_max = das_reference_from_iq(
            i_raw_trans,
            q_raw_trans,
            fs,
            c,
            fc,
            pitch,
            t0_all,
            all_angles,
            x_grid,
            z_grid,
            row_block=row_block,
        )
    else:
        gt, safe_max = read_gt(gt_path) if gt_path else (None, np.nan)

    if gt is None or gt.shape != (1, 1, z_grid.size, x_grid.size):
        raise ValueError(
            f"GT 形状必须为 [1,1,{z_grid.size},{x_grid.size}]，实际 {None if gt is None else gt.shape}",
        )
    if (
        not np.isfinite(gt).all()
        or float(np.min(gt)) < -1e-6
        or float(np.max(gt)) > 1.0 + 1e-6
    ):
        raise ValueError("GT 必须是位于 [0,1] 的有限数组")

    norm_ref = safe_max / (float(scale_ref) + 1e-12)
    if not np.isfinite(norm_ref) or norm_ref <= 0:
        raise ValueError("norm_ref 必须是有限正数")

    channels = {}
    if storage is not None and set(storage) & {"rf", "analytic_rf"}:
        with h5py.File(source_root / scene["rf"], "r") as handle:
            real = np.asarray(handle[f"{BASE}/data/real"], dtype=np.float32)
            imag = np.asarray(handle[f"{BASE}/data/imag"])
            rf_fs = _read_h5_scalar(handle, f"{BASE}/sampling_frequency")
            rf_c = _read_h5_scalar(handle, f"{BASE}/sound_speed")
            rf_angles = np.asarray(handle[f"{BASE}/angles"]).reshape(-1)
            rf_t0 = np.asarray(handle[f"{BASE}/initial_time"], dtype=np.float64).reshape(-1)
            geometry = np.asarray(handle[f"{BASE}/probe_geometry"])
        if (real.ndim != 3 or real.shape[:2] != (len(all_angles), i_trans.shape[2])
                or real.shape[2] < 2 or imag.shape != real.shape
                or not np.isfinite(real).all() or np.any(imag != 0)):
            raise ValueError("RF 必须是匹配角度和通道的有限实信号，虚部必须为零")
        if (not np.isfinite(rf_fs) or rf_fs <= 2 * fc or not np.isclose(rf_c, c)
                or not np.array_equal(rf_angles, all_angles)
                or geometry.shape != (3, i_trans.shape[2])
                or not np.isfinite(geometry).all()
                or not np.allclose(geometry[0], (np.arange(i_trans.shape[2]) - (i_trans.shape[2]-1)/2) * pitch, rtol=1e-4, atol=1e-9)
                or np.any(geometry[1:] != 0)):
            raise ValueError("RF 采样率、声速、角度或均匀线阵几何与场景定义不一致")
        if rf_t0.size == 1:
            rf_t0 = np.repeat(rf_t0, len(all_angles))
        if rf_t0.shape != all_angles.shape or not np.isfinite(rf_t0).all():
            raise ValueError("RF initial_time 必须匹配角度数量且有限")
        rf = real[idx_angles].transpose(0, 2, 1)
        channels.update(
            rf_fs=rf_fs,
            rf_angles=rf_angles[idx_angles].astype(np.float32),
            rf_t0=rf_t0[idx_angles][None],
        )
        if "rf" in storage:
            channels["rf"] = rf[None]
        if "analytic_rf" in storage:
            channels["ar_i"] = rf[None]
            channels["ar_q"] = hilbert(rf, axis=1).imag.astype(np.float32)[None]

    return {
        **channels,
        "I": i_trans[np.newaxis, ...],
        "Q": q_trans[np.newaxis, ...],
        "gt": gt,
        "t0": t0[np.newaxis, ...],
        "fs": fs,
        "c": c,
        "fc": fc,
        "pitch": pitch,
        "num_channels": i_trans.shape[2],
        "z_grid": z_grid,
        "x_grid": x_grid,
        "angles": angles,
        "all_angles": all_angles,
        "selected_angle_indices": idx_angles,
        "input_angle_selection": angle_selection,
        "scale_ref": scale_ref,
        "norm_ref": norm_ref,
        "meta": scene,
    }


def pad_and_concat(items, key):
    """Execute pad and concat."""
    arrays = [item[key] for item in items]
    max_t = max(arr.shape[2] for arr in arrays)
    padded = []
    for arr in arrays:
        padded.append(
            np.pad(
                arr,
                ((0, 0), (0, 0), (0, max_t - arr.shape[2]), (0, 0)),
                mode="constant",
            ),
        )
    return np.concatenate(padded, axis=0)


def compact_sequence_config(values):
    """Encode a long uniform numeric sequence without repeating every value."""
    array = np.asarray(values).reshape(-1)
    if array.size <= 8:
        return array.tolist()
    differences = np.diff(array.astype(np.float64))
    if differences.size and np.allclose(
        differences,
        differences[0],
        rtol=1e-5,
        atol=1e-9,
    ):
        integer_sequence = np.issubdtype(array.dtype, np.integer)
        return {
            "encoding": "arithmetic_sequence",
            "start": int(array[0]) if integer_sequence else float(array[0]),
            "step": int(round(differences[0]))
            if integer_sequence
            else float(differences[0]),
            "count": int(array.size),
            "dtype": str(array.dtype),
        }
    return array.tolist()


def build_embedded_config(
    items,
    output_path,
    row_block,
    storage=None,
    output_dtype="float16",
    compression=None,
):
    """Build embedded config."""
    has_official_gt = any(
        item["meta"]["gt"] and not item["meta"]["gt"].startswith("generated:")
        for item in items
    )
    has_generated_gt = any(
        item["meta"]["gt"] == "generated:multi_angle_das" for item in items
    )
    ground_truth_algorithm = "reference"
    ground_truth = {
        "algorithm": ground_truth_algorithm,
        "signal_domain": "iq",
        "reference_sampling_frequency_hz": float(items[0]["fs"]),
        "output_domain": "envelope_db_mapped_to_unit_interval",
        "dynamic_range_db": DYNAMIC_RANGE,
        "normalization": {
            "reference": "per_sample_envelope_peak",
            "db_formula": "20*log10(envelope/reference)",
            "clipped_db_range": [-DYNAMIC_RANGE, 0.0],
            "mapped_range": [0.0, 1.0],
            "norm_reference_dataset": "/reference_iq_ref",
            "norm_reference_formula": "ground_truth_peak / input_scale_ref",
        },
    }
    if has_official_gt:
        ground_truth["official_picmus_reference"] = {
            "source_domain": "complex_baseband_iq",
            "frame_selection": "last",
            "spatial_transpose": True,
            "envelope": "sqrt(real^2 + imag^2)",
            "peak_epsilon": 1.0e-12,
            "power_log_epsilon": 1.0e-24,
        }
    if has_generated_gt:
        ground_truth["generated_multi_angle_das"] = {
            "source_domain": "unnormalized_PICMUS_baseband_iq",
            "angle_selection": "all_available_input_angles",
            "element_positions": "centered_uniform_linear_array_from_pitch",
            "transmit_model": "plane_wave",
            "receive_model": "spherical_distance",
            "baseband_phase_rotation": "receive_then_transmit",
            "aperture_mode": "geometry",
            "dynamic_aperture": True,
            "f_number": F_NUMBER,
            "window": "rect",
            "aperture_weight_normalization": True,
            "interpolation": "cubic_convolution_a_minus_0.5",
            "interpolation_boundary": "clamped_indices",
            "out_of_range_samples": "zero",
            "valid_weight_renormalization": True,
            "angle_compounding": "complex_mean",
            "peak_division_epsilon": 1.0e-12,
            "envelope_log_floor": 1.0e-12,
            "tgc": {
                "enabled": True,
                "alpha_db_cm_mhz": TGC_ALPHA,
                "two_way": True,
                "formula": "10**(alpha*(fc_MHz)*(depth_cm)*2/20)",
            },
            "implementation": {
                "depth_row_block": int(row_block),
                "nonpositive_row_block_means_full_image": True,
            },
        }

    storage = {"iq": {"dtype": "float16", "normalization": "rms"}} if storage is None else storage
    norm_mode = storage_normalization_mode(storage)
    available = {"iq"} | set(storage) | ({"analytic_rf"} if "rf" in storage else set())
    config = {
        "schema_version": 3,
        "dataset": {
            "id": output_path.stem,
            "type": "PICMUS",
            "purpose": "algorithm_evaluation",
        },
        "provenance": {
            "generator": "data/pack_data.py",
            "source_kind": "official_PICMUS_data",
        },
        "h5_schema": {
            "input_layouts": {
                domain: ["sample", "angle", "time", "channel"] for domain in storage
            },
            "ground_truth_layout": ["sample", "image_channel", "z", "x"],
            "padding": {
                "value": 0.0,
                "time_valid_length_datasets": {
                    domain: {"iq": "/iq_length", "rf": "/rf_length", "analytic_rf": "/ar_length"}[domain]
                    for domain in storage
                },
            },
            "sample_metadata": "config_yaml.source_samples",
            "sample_labels": {"acquisition_id": "/acquisition_id"},
            "units": {
                "iq_fs": "Hz",
                "c": "m/s",
                "fc": "Hz",
                "pitch": "m",
                "x_grid": "m",
                "z_grid": "m",
                "iq_angles": "rad",
                "iq_t0": "s",
                **{f"{prefix}_{field}": unit
                   for domain, prefix in (("rf", "rf"), ("analytic_rf", "ar")) if domain in storage
                   for field, unit in (("fs", "Hz"), ("t0", "s"), ("angles", "rad"))},
            },
            "coordinate_system": {
                "x": "lateral_positive_right",
                "z": "depth_positive_away_from_probe",
                "array_origin": "center_of_linear_array",
            },
        },
        "generation": {
            "reconstruction_config": {
                "reconstruction": {"reference_sources": ground_truth},
                "algorithm_params": {},
                "outputs": {"reference": "reference_iq_db", "dtype": output_dtype},
                "storage": {"inputs": storage, "outputs": {"dtype": output_dtype}},
                "compression": dict(compression) if compression is not None else dict(DEFAULT_COMPRESSION),
            },
            "input_iq": {
                "source": "PICMUS_baseband_iq",
                "source_layout": ["angle", "channel", "time"],
                "input_angle_selection": items[0].get("input_angle_selection", "all_available"),
                "all_steering_angles_rad": compact_sequence_config(
                    items[0].get("all_angles", items[0]["angles"])
                ),
                "selected_angle_indices": compact_sequence_config(
                    items[0].get(
                        "selected_angle_indices",
                        np.arange(len(items[0]["angles"]), dtype=np.int64),
                    )
                ),
                "normalization": {
                    "mode": "complex_rms" if norm_mode == "rms" else norm_mode,
                    "formula": {"rms": "sqrt(mean(I^2 + Q^2) + epsilon)",
                                "env_std": "std(sqrt(I^2 + Q^2)) + epsilon",
                                "none": "none; scale reference is 1"}[norm_mode],
                    "epsilon": 1.0e-12,
                    "scale_reference_dataset": "/linear_scale_ref",
                    "scale_reference_source": "paired_official_PICMUS_IQ",
                },
                # PICMUS 的输入本身就是基带 IQ；没有在打包阶段执行抽取。
                # 根级 iq_fs 记录 IQ 采样率；source/packed 字段记录处理来源与抽取配置。
                "decimation_factor": 1,
                "source_sampling_frequency_hz": float(items[0]["fs"]),
                "packed_sampling_frequency_hz": float(items[0]["fs"]),
            },
            "storage": {
                "inputs": storage,
                "outputs": {"dtype": output_dtype},
            },
            "ground_truth": ground_truth,
            "reference_targets": {
                "domain_targets": {
                    domain: {ground_truth_algorithm: {"db": "/reference_iq_db", "kind": "image_reference", "source_domain": "iq"}}
                    for domain in available
                },
            },
        },
        "source_samples": {
            "encoding": "root_labels",
            "count": len(items),
            "acquisition_id_dataset": "/acquisition_id",
            "records": [
            {
                "sample_index": index,
                "id": item["meta"]["name"],
                "phantom_mode": item["meta"]["mode"],
                "phantom_source": item["meta"]["source"],
                "iq_path": item["meta"]["iq"],
                **({"rf_path": item["meta"]["rf"]} if "rf_fs" in item else {}),
                "scan_path": item["meta"]["scan"],
                "phantom_path": item["meta"]["phantom"],
                "gt_path": item["meta"]["gt"],
                "path_roles": {
                    **({"rf_path": "read_input"} if "rf_fs" in item else {}),
                    "iq_path": "read_input",
                    "scan_path": "read_input",
                    "phantom_path": "reference_only_not_read",
                    "gt_path": (
                        "generated_not_read"
                        if str(item["meta"]["gt"] or "").startswith("generated:")
                        else "read_input"
                    ),
                },
            }
            for index, item in enumerate(items)
            ],
        },
        "path_convention": {
            "type": "relative",
            "base": "PICMUS_ROOT",
        },
    }

    if "rf" in storage:
        config["generation"]["input_rf"] = {
            "source": "PICMUS_real_RF", "carrier_frequency_source": "paired_official_IQ.modulation_frequency",
            "scale_reference_dataset": "/linear_scale_ref",
        }
        if "iq" not in storage:
            source_fs = float(items[0]["rf_fs"])
            factor = round(source_fs / items[0]["fs"])
            if factor < 1 or not np.isclose(source_fs / factor, items[0]["fs"]):
                raise ValueError("RF 派生 IQ 需要整数降采样倍数")
            config["acquisition"] = {"fc_hz": float(items[0]["fc"])}
            config["generation"]["input_iq"].update(
                source="derived_from_PICMUS_RF", decimation_factor=factor,
                source_sampling_frequency_hz=source_fs,
                ddc={"phase_sign_q": -1, "mixing_gain": 1.0,
                     "lowpass": "firwin_64_then_filtfilt", "num_taps": 64,
                     "cutoff_hz": 0.8 * float(items[0]["fc"]),
                     "resampling": "scipy_resample_poly_kaiser_12"},
            )
    if "analytic_rf" in storage:
        config["generation"]["input_analytic_rf"] = {
            "source": "PICMUS_real_RF", "operation": "scipy.signal.hilbert along time before padding",
            "scale_reference_dataset": "/linear_scale_ref",
        }
    return config


def complete_h5_metadata(config, hf):
    """Record the evaluation template using the datasets actually stored in the H5."""
    acquisition = config.setdefault("acquisition", {})
    for label, key in (("c_m_per_s", "c"), ("fc_hz", "fc"), ("pitch_m", "pitch"), ("num_channels", "num_channels")):
        acquisition[label] = hf[key][()].item()
    acquisition["parameter_sources"] = {
        "sound_speed": "/c", "carrier_frequency": "/fc", "pitch": "/pitch", "channel_count": "/num_channels",
    }

    generation = config["generation"]
    reference = hf["reference_iq_db"]
    compression = reference.compression or "none"
    if reference.compression == "gzip":
        compression += f"-{reference.compression_opts}"
    if reference.shuffle:
        compression += " + shuffle"
    config["h5_schema"]["compression"] = compression
    generation["reconstruction_config"]["grid"] = {"source": "PICMUS_scan", "axes": ["/x_grid", "/z_grid"]}

    for domain, prefix, primary in (("iq", "iq", "iq_i"), ("rf", "rf", "rf"), ("analytic_rf", "ar", "ar_i")):
        if primary not in hf:
            continue
        entry = generation[f"input_{domain}"]
        for field, suffix in (("sampling_frequency", "fs"), ("time_start", "t0"),
                              ("valid_length", "length"), ("angles", "angles")):
            entry[f"{field}_dataset"] = f"/{prefix}_{suffix}"
        if domain == "rf":
            entry["dataset"] = "/rf"
            normalized = generation["storage"]["inputs"][domain]["normalization"] != "none"
            entry["amplitude"] = "normalized by /linear_scale_ref" if normalized else "source RF; no normalization"
        else:
            entry["datasets"] = {"real": f"/{prefix}_i", "imag": f"/{prefix}_q"}
        if domain != "iq":
            entry["sampling_frequency_hz"] = float(hf[f"{prefix}_fs"][()])
        if domain == "analytic_rf":
            entry["normalized"] = generation["storage"]["inputs"][domain]["normalization"] != "none"

    targets = generation["reference_targets"]
    targets["linear_scale_reference"] = "/linear_scale_ref"
    for entries in targets["domain_targets"].values():
        entries["reference"]["display_reference"] = "/reference_iq_ref"
    return config


def save_gt_images(items, image_dir, dr=DYNAMIC_RANGE):
    """Save gt images."""
    if not np.isfinite(dr) or dr <= 0:
        raise ValueError("GT 预览动态范围必须是有限正数")
    image_dir.mkdir(parents=True, exist_ok=True)

    def add_scale_bar(ax, extent_mm):
        """Execute add scale bar."""
        bar_length = 5.0
        bar_x = extent_mm[1] - bar_length - 2.0
        bar_y = extent_mm[2] - 2.0
        ax.add_patch(
            patches.Rectangle((bar_x, bar_y), bar_length, 0.5, color="white", zorder=5),
        )
        ax.text(
            bar_x + bar_length / 2,
            bar_y - 1.0,
            "5 mm",
            color="white",
            fontsize=9,
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    for item in items:
        gt = item["gt"]
        gt_sample = np.squeeze(gt).astype(np.float32)
        sample_name = item["meta"]["name"]
        out_path = image_dir / f"{sample_name}.png"

        x_grid = np.asarray(item["x_grid"], dtype=np.float32)
        z_grid = np.asarray(item["z_grid"], dtype=np.float32)
        extent_mm = [
            x_grid[0] * 1000.0,
            x_grid[-1] * 1000.0,
            z_grid[-1] * 1000.0,
            z_grid[0] * 1000.0,
        ]
        gt_db = np.clip(gt_sample, 0.0, 1.0) * dr - dr

        fig, ax = plt.subplots(figsize=(6, 7), dpi=150)
        im = ax.imshow(
            gt_db,
            cmap="gray",
            vmin=-dr,
            vmax=0.0,
            extent=extent_mm,
            aspect="equal",
        )
        ax.set_title(f"GT: {sample_name}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Lateral (mm)")
        ax.set_ylabel("Depth (mm)")
        add_scale_bar(ax, extent_mm)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Normalized Envelope (dB)", rotation=270, labelpad=15)

        plt.savefig(out_path, bbox_inches="tight")
        plt.close(fig)


def validate_shared_metadata(items):
    """Validate the shared physical and grid definition."""
    if not items:
        raise ValueError("至少需要一个待打包样本")
    base = items[0]
    required_keys = {
        "I",
        "Q",
        "gt",
        "t0",
        "fs",
        "c",
        "fc",
        "pitch",
        "num_channels",
        "z_grid",
        "x_grid",
        "angles",
        "scale_ref",
        "norm_ref",
        "meta",
    }
    for index, item in enumerate(items):
        missing = required_keys - set(item)
        if missing:
            raise ValueError(f"样本 {index} 缺少字段: {sorted(missing)}")
        i_data = np.asarray(item["I"])
        q_data = np.asarray(item["Q"])
        if (
            i_data.shape != q_data.shape
            or i_data.ndim != 4
            or i_data.shape[0] != 1
            or min(i_data.shape[1:]) < 1
            or i_data.shape[2] < 2
            or not np.isfinite(i_data).all()
            or not np.isfinite(q_data).all()
        ):
            raise ValueError(f"样本 {index} 的 IQ 必须是有限非空 [1,A,T,C] 且 T>=2")
        if (
            np.asarray(item["t0"]).shape != i_data.shape[:2]
            or not np.isfinite(item["t0"]).all()
        ):
            raise ValueError(f"样本 {index} 的 t0 必须是匹配 IQ 的有限 [1,A]")
        angles = np.asarray(item["angles"])
        if angles.shape != (i_data.shape[1],) or not np.isfinite(angles).all():
            raise ValueError(f"样本 {index} 的 angles 数量与 IQ 不一致")
        if (
            int(item["num_channels"]) != item["num_channels"]
            or int(item["num_channels"]) != i_data.shape[3]
        ):
            raise ValueError(f"样本 {index} 的 num_channels 与 IQ 不一致")
        for grid_name in ("z_grid", "x_grid"):
            validate_grid(item[grid_name], f"样本 {index} 的 {grid_name}")
        gt = np.asarray(item["gt"])
        expected_gt_shape = (1, 1, len(item["z_grid"]), len(item["x_grid"]))
        if gt.shape != expected_gt_shape or not np.isfinite(gt).all():
            raise ValueError(f"样本 {index} 的 GT 形状或数值非法: {gt.shape}")
        if float(np.min(gt)) < -1e-6 or float(np.max(gt)) > 1.0 + 1e-6:
            raise ValueError(f"样本 {index} 的 GT 必须位于 [0,1]")
        if not isinstance(item["meta"], dict):
            raise ValueError(f"样本 {index} 的 meta 必须是字典")
        if not all(
            np.isfinite(value) and value > 0
            for value in (
                item["fs"],
                item["c"],
                item["fc"],
                item["pitch"],
                item["scale_ref"],
                item["norm_ref"],
            )
        ):
            raise ValueError(f"样本 {index} 的物理参数或归一化参考必须是有限正数")
    scalar_keys = ("fs", "c", "fc", "pitch")
    exact_keys = ("num_channels",)
    array_keys = ("z_grid", "x_grid", "angles")
    for index, item in enumerate(items[1:], 1):
        for key in scalar_keys:
            if not np.isclose(item[key], base[key], rtol=1e-6, atol=0.0):
                raise ValueError(
                    f"样本 {index} 的 {key}={item[key]} 与首样本 {base[key]} 不一致",
                )
        for key in exact_keys:
            if item[key] != base[key]:
                raise ValueError(
                    f"样本 {index} 的 {key}={item[key]} 与首样本 {base[key]} 不一致",
                )
        for key in array_keys:
            current = np.asarray(item[key])
            reference = np.asarray(base[key])
            if current.shape != reference.shape or not np.allclose(
                current,
                reference,
                rtol=1e-6,
                atol=1e-9,
            ):
                raise ValueError(
                    f"样本 {index} 的 {key} 与首样本不一致,当前 H5 schema 无法共同打包",
                )


def validate_storage(storage):
    normalized = normalize_storage_inputs(storage)
    if not normalized:
        raise ValueError("storage.inputs 必须至少启用 rf、analytic_rf、iq 中的一种")
    return normalized


def write_channels(handle, name, items, component, options, h5_kw=None):
    arrays = []
    for item in items:
        values = item[component]
        if options["normalization"] != "none":
            values = values / item["scale_ref"]
        arrays.append({component: values})
    values = pad_and_concat(arrays, component).astype(options["dtype"])
    if not np.isfinite(values).all():
        raise OverflowError(f"{name} 转换为 {options['dtype']} 后产生 NaN/Inf")
    kwargs = {"compression": "gzip", "compression_opts": 4} if h5_kw is None else dict(h5_kw)
    handle.create_dataset(name, data=values, **kwargs)


def pack_dataset(
    scenes,
    output_path,
    source_root,
    row_block=24,
    save_gt_images_enabled=True,
    storage=None,
    output_dtype="float16",
    input_angles="all",
    compression=None,
):
    """Execute pack dataset."""
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"输出文件已存在，请先移除或更换路径: {output_path}")
    if output_dtype not in ("float16", "float32"):
        raise ValueError("storage.outputs.dtype must be float16 or float32")
    storage = validate_storage({"iq": {"dtype": "float16", "normalization": "rms"}} if storage is None else storage)
    compression_cfg = normalize_compression_config(compression)
    h5_kw = compression_kwargs(compression_cfg)
    start = perf_counter()
    inputs = ", ".join(f"{domain}:{settings['dtype']}:{settings['normalization']}" for domain, settings in storage.items())
    log(
        f"[PACK] file={output_path} | scenes={len(scenes)} | inputs={inputs} "
        f"| input_angles={input_angles} | reference_dtype={output_dtype} "
        f"| compression={compression_description(compression_cfg)}"
    )
    items = []
    for scene in scenes:
        item = process_scene(
            scene,
            source_root,
            row_block=row_block,
            storage=storage,
            input_angles=input_angles,
        )
        items.append(item)
        rates = ", ".join(f"{domain}:{(item['fs'] if domain == 'iq' else item['rf_fs']) / 1e6:.6g} MHz"
                          for domain in storage)
        reference_source = "multi_angle_das" if scene["gt"] == "generated:multi_angle_das" else "official_picmus"
        log(f"[PACK SCENE] id={scene['name']} | angles={len(item['angles'])} | channels={item['num_channels']} "
            f"| fs={rates} | reference={reference_source}")
    validate_shared_metadata(items)
    if set(storage) & {"rf", "analytic_rf"}:
        for item in items[1:]:
            if (item["rf_fs"] != items[0]["rf_fs"]
                    or not np.array_equal(item["rf_angles"], items[0]["rf_angles"])):
                raise ValueError("同一 H5 的 RF 采样率和角度必须一致")
    base = items[0]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    packed_gt = np.concatenate([item["gt"] for item in items], axis=0).astype(
        output_dtype,
        copy=False,
    )
    if not np.isfinite(packed_gt).all():
        raise OverflowError(f"GT 转换为 {output_dtype} 后产生 NaN/Inf")

    with atomic_h5_output(output_path) as hf:
        write_h5_schema(hf)
        hf.create_dataset("acquisition_id", data=[item["meta"]["name"] for item in items], dtype=h5py.string_dtype("utf-8"))
        hf.create_dataset(
            "reference_iq_db",
            data=packed_gt,
            **h5_kw,
        )

        hf.create_dataset(
            "linear_scale_ref",
            data=np.array([item["scale_ref"] for item in items], dtype=np.float32),
        )
        hf.create_dataset(
            "reference_iq_ref",
            data=np.array([item["norm_ref"] for item in items], dtype=np.float32),
        )
        hf.create_dataset(
            "iq_length",
            data=np.array([item["I"].shape[2] for item in items], dtype=np.int32),
        )

        hf.create_dataset(
            "iq_t0",
            data=np.concatenate([item["t0"] for item in items], axis=0),
            **h5_kw,
        )

        scalar_dtypes = {
            "iq_fs": np.float64,
            "c": np.float32,
            "fc": np.float32,
            "pitch": np.float32,
            "num_channels": np.int32,
        }
        for meta_key, dtype in scalar_dtypes.items():
            source_key = "fs" if meta_key == "iq_fs" else meta_key
            hf.create_dataset(meta_key, data=dtype(base[source_key]))
        for meta_key in ("z_grid", "x_grid", "iq_angles"):
            source_key = "angles" if meta_key == "iq_angles" else meta_key
            hf.create_dataset(
                meta_key, data=np.asarray(base[source_key], dtype=np.float32)
            )

        if "iq" in storage:
            for key, component in (("iq_i", "I"), ("iq_q", "Q")):
                write_channels(hf, key, items, component, storage["iq"], h5_kw=h5_kw)
        for domain, fields in (("rf", ("rf",)), ("analytic_rf", ("ar_i", "ar_q"))):
            if domain not in storage:
                continue
            prefix = "rf" if domain == "rf" else "ar"
            for field in fields:
                write_channels(hf, field, items, field, storage[domain], h5_kw=h5_kw)
            hf.create_dataset(f"{prefix}_fs", data=np.float64(items[0]["rf_fs"]))
            hf.create_dataset(f"{prefix}_angles", data=items[0]["rf_angles"])
            hf.create_dataset(f"{prefix}_t0", data=np.concatenate([item["rf_t0"] for item in items]))
            hf.create_dataset("rf_length" if domain == "rf" else "ar_length", data=np.array([item[fields[0]].shape[2] for item in items], dtype=np.int32))
        config = complete_h5_metadata(
            build_embedded_config(
                items,
                output_path,
                row_block,
                storage,
                output_dtype,
                compression=compression_cfg,
            ),
            hf,
        )
        hf.create_dataset("config_yaml", data=yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
                          dtype=h5py.string_dtype("utf-8"))

    if save_gt_images_enabled:
        save_gt_images(items, output_path.parent / "gt_preview")

    log(f"[PACK] output={output_path} | size_mib={output_path.stat().st_size / 1024**2:.2f} "
        f"| elapsed={perf_counter() - start:.2f}s", "SUCCESS")


def parse_args():
    """Parse args."""
    parser = argparse.ArgumentParser(description="Pack project H5 datasets.")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--source_root", default=str(DEFAULT_SOURCE_ROOT))
    parser.add_argument("--out_dir", default=str(PROJECT_ROOT / "data"))
    parser.add_argument(
        "--only",
        default=None,
        choices=("all", "simulation", "experiments", "in_vivo"),
        help="覆盖配置中的 datasets：all, simulation, experiments, in_vivo",
    )
    parser.add_argument(
        "--input_angles",
        default=None,
        help="覆盖配置中的 pack.input_angles：all, center, single 或正整数",
    )
    parser.add_argument(
        "--row_block",
        type=int,
        default=None,
        help="GPU按深度方向分块行数;<=0 表示整幅一次计算",
    )
    parser.add_argument(
        "--no_save_gt_images",
        action="store_true",
        default=None,
        help="不额外输出GT预览图",
    )
    args = parser.parse_args()
    if Path(args.source_root).resolve() != DEFAULT_SOURCE_ROOT.resolve():
        parser.error(
            "--source_root 必须是项目 data/PICMUS；H5 中的模体路径以该目录为基准"
        )
    return args


def normalize_pack_config(raw_pack=None):
    """Normalize optional pack section in data/config.yaml."""
    defaults = {
        "input_angles": "all",
        "datasets": ["simulation", "experiments", "in_vivo"],
        "row_block": 24,
        "save_gt_images": True,
    }
    if raw_pack is None:
        return defaults
    if not isinstance(raw_pack, dict):
        raise ValueError("pack 配置必须是映射")
    unsupported = set(raw_pack) - set(defaults)
    if unsupported:
        raise ValueError(f"pack 包含不支持的字段: {sorted(unsupported)}")
    pack_cfg = {**defaults, **raw_pack}
    datasets = pack_cfg["datasets"]
    valid_datasets = ("simulation", "experiments", "in_vivo")
    if (not isinstance(datasets, list) or not datasets
            or any(item not in valid_datasets for item in datasets)
            or len(set(datasets)) != len(datasets)):
        raise ValueError(f"pack.datasets 必须是 {valid_datasets} 的非空无重复子集")
    if isinstance(pack_cfg["row_block"], bool) or not isinstance(pack_cfg["row_block"], int):
        raise ValueError("pack.row_block 必须是整数")
    if not isinstance(pack_cfg["save_gt_images"], bool):
        raise ValueError("pack.save_gt_images 必须是布尔值")
    return pack_cfg


def main():
    """Run the command-line workflow."""
    args = parse_args()
    with args.config.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or not set(config) <= {"pack", "storage", "compression"} or "storage" not in config:
        raise ValueError("打包配置必须包含 storage，可选 pack 和 compression")
    if not isinstance(config["storage"], dict) or set(config["storage"]) != {"inputs", "outputs"}:
        raise ValueError("打包配置必须包含 storage.inputs 和 storage.outputs")
    storage = validate_storage(config["storage"]["inputs"])
    outputs = config["storage"]["outputs"]
    if not isinstance(outputs, dict) or set(outputs) != {"dtype"} or outputs["dtype"] not in ("float16", "float32"):
        raise ValueError("storage.outputs requires dtype: float16/float32")
    pack_cfg = normalize_pack_config(config.get("pack"))
    compression_cfg = normalize_compression_config(config.get("compression"))

    input_angles = pack_cfg["input_angles"] if args.input_angles is None else args.input_angles
    row_block = pack_cfg["row_block"] if args.row_block is None else args.row_block
    save_gt_images_enabled = pack_cfg["save_gt_images"] if args.no_save_gt_images is None else False

    source_root = Path(args.source_root)
    out_dir = Path(args.out_dir)
    if args.only is None:
        choices = pack_cfg["datasets"]
    elif args.only == "all":
        choices = ["simulation", "experiments", "in_vivo"]
    else:
        choices = [args.only]
    scene_map = {
        "simulation": (SIMULATION_SCENES, out_dir / "simulation.h5"),
        "experiments": (EXPERIMENT_SCENES, out_dir / "experiments.h5"),
        "in_vivo": (IN_VIVO_SCENES, out_dir / "in_vivo.h5"),
    }
    for choice in choices:
        scenes, output_path = scene_map[choice]
        pack_dataset(
            scenes,
            output_path,
            source_root,
            row_block=row_block,
            save_gt_images_enabled=save_gt_images_enabled,
            storage=storage,
            output_dtype=outputs["dtype"],
            input_angles=input_angles,
            compression=compression_cfg,
        )


if __name__ == "__main__":
    main()
