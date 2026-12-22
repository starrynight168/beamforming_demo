"""Read explicitly described channel representations and reference targets."""

from pathlib import Path

import h5py
import numpy as np

from shared_core.signals import ddc_lowpass_coefficients, ddc_lowpass_name, rf_to_analytic, rf_to_iq
from shared_core.h5_metadata import embedded_config, require_h5_schema
from shared_core.normalization import normalization_scale, storage_normalization_mode
from shared_core.paths import PROJECT_ROOT

from shared_core.geometry import image_extent_mm
from shared_core.h5_metadata import (
    display_target_paths,
    require_rf_envelope_method,
    rf_envelope_grid,
    source_sample_details,
    target_label,
)
from shared_core.images import (
    _dynamic_range_value,
    db_to_display,
    display_to_db,
    tgc_gain_db_from_depth,
    to_db,
    to_envelope,
)
from shared_core.paths import portable_path
import math

FULL_CHECK_SCHEMA = "h5-full-check-v1"


def _finite_real(value):
    return (
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, float, np.integer, np.floating))
        and np.isfinite(value)
    )


def full_check_certificate_path(h5_path):
    source = Path(h5_path).resolve()
    data_root = PROJECT_ROOT / "data"
    sidecar = source.with_name(f"{source.name}.check.json")
    if source.is_relative_to(data_root):
        certificate = data_root / "certificates" / source.parent.relative_to(data_root) / sidecar.name
    elif source.parent.name == "data":
        certificate = source.parent / "certificates" / sidecar.name
    else:
        return sidecar
    return certificate


def _require(hf, fields, message):
    missing = [field for field in fields if field not in hf]
    if missing:
        raise KeyError(f"{message}; missing H5 fields: {missing}")










def _metadata(hf):
    require_h5_schema(hf)
    config = embedded_config(hf)
    if not isinstance(config.get("generation"), dict):
        raise ValueError("config_yaml must describe generation as a mapping")
    return config


def _frame(hf, field, sample_idx):
    dataset = _real_dataset(hf, field)
    if dataset.ndim != 4 or min(dataset.shape) == 0:
        raise ValueError(f"{field} must have nonempty [sample,angle,time,channel] dimensions")
    if not 0 <= sample_idx < dataset.shape[0]:
        raise IndexError(f"sample_idx={sample_idx} is outside {field} sample count {dataset.shape[0]}")
    return dataset[sample_idx].astype(np.float32, copy=False)


def _real_dataset(hf, field, kinds="iuf"):
    dataset = hf[field]
    if not isinstance(dataset, h5py.Dataset) or dataset.dtype.kind not in kinds:
        raise ValueError(f"{field} must store real numeric values")
    return dataset


def _sampling(hf, values, sample_idx, *, fs_key, t0_key, length_key, angles_key):
    _require(hf, (fs_key, t0_key, length_key, angles_key), "Channel sampling metadata is incomplete")
    fs_dataset = _real_dataset(hf, fs_key)
    t0_dataset = _real_dataset(hf, t0_key)
    angles_dataset = _real_dataset(hf, angles_key)
    length_dataset = _real_dataset(hf, length_key, "iu")
    if (fs_dataset.ndim != 0 or t0_dataset.ndim != 2 or angles_dataset.ndim != 1
            or length_dataset.ndim != 1 or sample_idx >= min(t0_dataset.shape[0], length_dataset.shape[0])):
        raise ValueError("Channel sampling metadata must match the sample and angle dimensions")
    fs = float(fs_dataset[()])
    t0 = np.asarray(t0_dataset[sample_idx], dtype=np.float64)
    angles = np.asarray(angles_dataset[:], dtype=np.float64)
    length = int(length_dataset[sample_idx])
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"{fs_key} must be finite and positive")
    if t0.shape != (values.shape[0],) or angles.shape != t0.shape:
        raise ValueError(f"{t0_key}/{angles_key} must match the channel angle dimension")
    if not np.isfinite(t0).all() or not np.isfinite(angles).all():
        raise ValueError("Channel time origins and angles must be finite")
    if not 2 <= length <= values.shape[1]:
        raise ValueError(f"{length_key} must be an integer within the saved time dimension")
    values = values[:, :length]
    if not np.isfinite(values).all():
        raise ValueError("Valid channel samples must be finite")
    return values, fs, t0, angles


def _scale(hf, sample_idx, required=False):
    if "linear_scale_ref" not in hf:
        if required:
            raise KeyError("Normalized inputs and reference targets require H5 linear_scale_ref")
        return 1.0
    dataset = _real_dataset(hf, "linear_scale_ref")
    if dataset.ndim != 1 or sample_idx >= dataset.shape[0]:
        raise ValueError("linear_scale_ref must contain one scale per sample")
    scale = float(dataset[sample_idx])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("linear_scale_ref must be finite and positive")
    return scale


def input_is_normalized(hf, domain, *, config=None):
    config = _metadata(hf) if config is None else config
    storage = config["generation"].get("storage")
    if not isinstance(storage, dict):
        raise ValueError("generation.storage must be a mapping")
    inputs = storage.get("inputs")
    storage_normalization_mode(inputs)
    if domain not in inputs:
        raise ValueError(f"generation.storage.inputs.{domain} must be explicit")
    return inputs[domain]["normalization"] != "none"


def _rf_frame(hf, sample_idx):
    _require(hf, ('rf',), "RF input was not saved; select rf in storage.inputs")
    return _sampling(
        hf, _frame(hf, 'rf', sample_idx), sample_idx,
        fs_key='rf_fs', t0_key='rf_t0',
        length_key='rf_length', angles_key='rf_angles',
    )


def ddc_settings(hf, source_fs, *, config=None):
    config = _metadata(hf) if config is None else config
    settings = config["generation"].get("input_iq")
    if not isinstance(settings, dict):
        raise ValueError("generation.input_iq is required to derive IQ from RF")
    ddc = settings.get("rf_fallback_ddc", settings.get("ddc"))
    allowed_ddc_keys = {
        "phase_sign_q",
        "mixing_gain",
        "lowpass",
        "resampling",
        "num_taps",
        "cutoff_hz",
        "kaiser_beta",
        "source_sampling_frequency_hz",
    }
    if not isinstance(ddc, dict) or (
        not {"phase_sign_q", "mixing_gain", "lowpass", "resampling", "num_taps", "cutoff_hz"} <= set(ddc)
        or not set(ddc) <= allowed_ddc_keys
        or ddc.get("phase_sign_q") != -1
        or not _finite_real(ddc["mixing_gain"])
        or ddc["mixing_gain"] != 1.0
        or ddc.get("resampling") != "scipy_resample_poly_kaiser_12"
    ):
        raise ValueError("Unsupported generation.input_iq.ddc definition")
    if "source_sampling_frequency_hz" in ddc:
        ddc_fs = ddc["source_sampling_frequency_hz"]
        if (
            not _finite_real(ddc_fs)
            or ddc_fs <= 0
            or not np.isclose(ddc_fs, source_fs, rtol=1e-6)
        ):
            raise ValueError("Unsupported generation.input_iq.ddc definition")
    factor = settings.get("decimation_factor")
    if type(factor) is not int or factor < 1:
        raise ValueError("input_iq.decimation_factor must be a positive integer")
    fs = settings.get("source_sampling_frequency_hz")
    if not _finite_real(fs) or fs <= 0 or not np.isclose(fs, source_fs, rtol=1e-6):
        raise ValueError("input_iq.source_sampling_frequency_hz must match rf_fs")
    acquisition = config.get("acquisition")
    if not isinstance(acquisition, dict):
        raise ValueError("config_yaml.acquisition must describe the acquisition settings")
    fc = acquisition.get("fc_hz")
    if not _finite_real(fc) or not 0 < fc < fs / 2:
        raise ValueError("config_yaml.acquisition.fc_hz must describe the RF demodulation frequency")
    taps = ddc["num_taps"]
    cutoff = ddc["cutoff_hz"]
    if type(taps) is not int or taps < 2 or not _finite_real(cutoff) or not 0 < cutoff < fs / 2:
        raise ValueError("DDC FIR length/cutoff must describe a valid lowpass filter")
    if ddc["lowpass"] != ddc_lowpass_name(taps):
        raise ValueError("Unsupported generation.input_iq.ddc definition")
    normalization = settings.get("normalization")
    if not isinstance(normalization, dict) or normalization.get("mode") not in ("complex_rms", "env_std", "none"):
        raise ValueError("input_iq.normalization.mode must be complex_rms, env_std or none")
    epsilon = normalization.get("epsilon")
    if not _finite_real(epsilon) or epsilon <= 0:
        raise ValueError("input_iq.normalization.epsilon must be finite and positive")
    packed_fs = settings.get("packed_sampling_frequency_hz")
    if not _finite_real(packed_fs) or not np.isclose(packed_fs, fs / factor, rtol=1e-6):
        raise ValueError("input_iq packed sampling frequency does not match decimation_factor")
    beta = ddc.get("kaiser_beta")
    if beta is not None and (not _finite_real(beta) or beta < 0):
        raise ValueError("DDC kaiser_beta must be finite and nonnegative")
    window = "hamming" if beta is None else ("kaiser", beta)
    coefficients = ddc_lowpass_coefficients(fs, fc, taps=taps, cutoff_hz=cutoff, window=window)
    return fs, fc, coefficients, factor, normalization


def convert_channel_frame(real, imag, domain, source_fs, t0, *, normalized, scale, ddc=None, normalization=None):
    if imag is not None:
        if not normalized:
            real, imag = real.astype(np.float32) / scale, imag.astype(np.float32) / scale
        return real, imag, scale
    real = real.astype(np.float32)
    if normalized:
        real *= scale
    if domain == "iq":
        fc, coefficients, factor = ddc
        real, imag = rf_to_iq(real, source_fs, fc, t0, coefficients, factor)
        if scale is None:
            mode = normalization["mode"]
            scale = normalization_scale(real, imag, "rms" if mode == "complex_rms" else mode,
                                        normalization["epsilon"])
    elif domain == "analytic_rf":
        real, imag = rf_to_analytic(real)
    else:
        imag = np.zeros_like(real)
    return real / scale, imag / scale, scale


def load_input_from_h5(hf, sample_idx, domain="iq"):
    if not isinstance(sample_idx, (int, np.integer)) or isinstance(sample_idx, bool):
        raise ValueError("sample_idx must be an integer")
    if domain not in ("rf", "analytic_rf", "iq"):
        raise ValueError("domain must be rf, analytic_rf or iq")
    config = _metadata(hf)
    if domain == "iq":
        cache_names = ("iq_i", "iq_q")
        fs_key, t0_key, length_key, angles_key = "iq_fs", "iq_t0", "iq_length", "iq_angles"
    elif domain == "analytic_rf":
        cache_names = ("ar_i", "ar_q")
        fs_key, t0_key, length_key, angles_key = "ar_fs", "ar_t0", "ar_length", "ar_angles"
    else:
        cache_names = ()
    if any(field in hf for field in cache_names):
        _require(hf, cache_names, f"{domain.upper()} cache is incomplete; check storage.inputs")
        real = _frame(hf, cache_names[0], sample_idx)
        imag = _frame(hf, cache_names[1], sample_idx)
        if real.shape != imag.shape:
            raise ValueError("Cached complex components must have matching dimensions")
        keys = dict(fs_key=fs_key, t0_key=t0_key,
                    length_key=length_key, angles_key=angles_key)
        real, fs, t0, angles = _sampling(hf, real, sample_idx, **keys)
        imag = imag[:, :real.shape[1]]
        if not np.isfinite(imag).all():
            raise ValueError("Valid complex samples must be finite")
        normalized = input_is_normalized(hf, domain, config=config)
        scale = _scale(hf, sample_idx, required=normalized)
        real, imag, scale = convert_channel_frame(real, imag, domain, fs, t0,
                                                   normalized=normalized, scale=scale)
    else:
        real, fs, t0, angles = _rf_frame(hf, sample_idx)
        normalized_rf = input_is_normalized(hf, "rf", config=config)
        scale = _scale(hf, sample_idx, required=normalized_rf)
        ddc, normalization = None, None
        if domain == "iq":
            fs, fc, coefficients, factor, normalization = ddc_settings(hf, fs, config=config)
            ddc = (fc, coefficients, factor)
            if "linear_scale_ref" not in hf:
                scale = None
        real, imag, scale = convert_channel_frame(real, None, domain, fs, t0,
                                                   normalized=normalized_rf, scale=scale,
                                                   ddc=ddc, normalization=normalization)
        if ddc:
            fs /= factor
    return {"domain": domain, "real": real, "imag": imag, "fs": fs,
            "t0": t0, "angles": angles, "scale": scale}


def load_input(h5_path, sample_idx, domain="iq"):
    with h5py.File(h5_path, "r") as hf:
        return load_input_from_h5(hf, sample_idx, domain)


def load_target(h5_path, sample_idx, algorithm="mv", domain="iq", angles="input"):
    if not isinstance(sample_idx, (int, np.integer)) or isinstance(sample_idx, bool):
        raise ValueError("sample_idx must be an integer")
    if domain not in ("iq", "rf", "analytic_rf"):
        raise ValueError("domain must be rf, analytic_rf or iq")
    with h5py.File(h5_path, "r") as hf:
        targets = _metadata(hf)["generation"].get("reference_targets", {})
        if not isinstance(targets, dict):
            raise ValueError("generation.reference_targets must be a mapping")
        option = f"{domain}.{algorithm}"
        domain_targets = targets.get("domain_targets", {})
        if not isinstance(domain_targets, dict):
            raise ValueError("generation.reference_targets.domain_targets must be a mapping")
        mapping = domain_targets.get(domain, {})
        if not isinstance(mapping, dict) or algorithm not in mapping:
            raise KeyError(f"No {algorithm}/{domain} reference; select signal in outputs.{option}")
        entry = mapping[algorithm]
        if not isinstance(entry, dict):
            raise ValueError(f"Reference {algorithm}/{domain} metadata must be a mapping")
        angle_spec = entry.get("angles")
        if not isinstance(angle_spec, dict) or "selection" not in angle_spec:
            raise ValueError(f"Reference {algorithm} requires domain_targets.{domain}.{algorithm}.angles metadata")
        if angle_spec["selection"] != angles:
            raise ValueError(f"Reference {algorithm} uses angles={angle_spec['selection']!r}, requested {angles!r}")
        signal = entry.get("signal")
        if not isinstance(signal, dict) or not isinstance(signal.get("real"), str) or not signal["real"]:
            raise KeyError(f"Reference fields are incomplete; check outputs.{option}")
        if domain != "rf" and (not isinstance(signal.get("imag"), str) or not signal["imag"]):
            raise KeyError(f"Reference fields are incomplete; check outputs.{option}")
        if domain == "rf" and signal.get("imag") is not None:
            raise ValueError("RF reference must contain only signed real samples")
        paths = (signal["real"], signal["imag"]) if domain != "rf" else (signal["real"],)
        _require(hf, (*paths, "x_grid", "z_grid"), f"Reference fields are incomplete; check outputs.{option}")
        grid = {name: _real_dataset(hf, name)[()].astype(np.float32, copy=False) for name in ("x_grid", "z_grid")}
        for name, values in grid.items():
            if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all() or not np.all(np.diff(values) > 0):
                raise ValueError(f"{name} must contain finite increasing coordinates")
        expected_shape = (grid["z_grid"].size, grid["x_grid"].size)
        components = []
        for path in paths:
            dataset = _real_dataset(hf, path)
            if dataset.ndim != 4 or dataset.shape[1:] != (1, *expected_shape):
                raise ValueError(f"Reference {path} must have [N,1,H,W] dimensions matching its grid")
            if not 0 <= sample_idx < dataset.shape[0]:
                raise IndexError(f"sample_idx={sample_idx} is outside reference {path} sample count")
            value = dataset[sample_idx, 0].astype(np.float32, copy=False)
            if not np.isfinite(value).all():
                raise ValueError(f"Reference {path} must contain finite real components")
            components.append(value)
        real = components[0]
        imag = components[1] if len(components) == 2 else np.zeros_like(real)
        scale = _scale(hf, sample_idx, required=True)
    return {"algorithm": algorithm, "domain": domain, "real": real, "imag": imag,
            "grid": grid, "scale": scale, "angles": angles}


def _image(hf, path, sample_idx):
    if path not in hf:
        raise KeyError(f"H5 缺少显示目标字段 {path}")
    value = np.asarray(hf[path][sample_idx], dtype=np.float32)
    if value.ndim == 3 and value.shape[0] == 1:
        value = value[0]
    if value.ndim != 2 or not np.isfinite(value).all():
        raise ValueError(f"显示目标 {path} 必须是有限二维图像")
    return value


def _dynamic_range(ground_truth):
    dr = ground_truth.get("dynamic_range_db")
    if dr is None:
        raise ValueError("H5 ground_truth.dynamic_range_db 必须为有限正数")
    return _dynamic_range_value(dr)


def tgc_gain_db(hf, ground_truth, height):
    tgc = ground_truth.get("tgc")
    if type(tgc) is not bool:
        raise ValueError("H5 ground_truth.tgc 必须明确为布尔值")
    if not tgc:
        return np.zeros(height, dtype=np.float64)
    alpha = ground_truth.get("tgc_alpha_db_cm_mhz")
    if alpha is None or not np.isfinite(alpha) or alpha < 0:
        raise ValueError("H5 ground_truth.tgc_alpha_db_cm_mhz 必须为有限非负数")
    if "fc" not in hf or "z_grid" not in hf:
        raise KeyError("H5 必须包含 fc/z_grid 才能生成 TGC 显示目标")
    fc = float(hf["fc"][()])
    depth = np.asarray(hf["z_grid"][:], dtype=np.float32)
    if depth.shape != (height,):
        raise ValueError("H5 fc/z_grid 与 TGC 显示目标不匹配")
    return tgc_gain_db_from_depth(depth, fc, alpha)


def ground_truth_display_range(hf):
    from shared_core.h5_metadata import embedded_config

    return _dynamic_range(embedded_config(hf)["generation"]["ground_truth"])


def ground_truth_db(hf, sample_idx, algorithm=None, normalized=False, *, rf_envelope_grid, signal_domain=None, unclipped=False):
    from shared_core.h5_metadata import embedded_config

    require_h5_schema(hf)
    config = embedded_config(hf)
    if not isinstance(config.get("generation"), dict):
        raise ValueError("H5 config_yaml.generation 必须是映射")
    generation = config["generation"]
    ground_truth = generation.get("ground_truth", {})
    targets = generation.get("reference_targets", {})
    if not isinstance(ground_truth, dict) or not isinstance(targets, dict):
        raise ValueError("H5 ground_truth/reference_targets 必须是映射")
    main_algorithm = ground_truth.get("algorithm")
    main_domain = ground_truth.get("signal_domain")
    domain = main_domain if signal_domain is None else signal_domain
    algorithm = main_algorithm if algorithm is None else algorithm
    if not isinstance(algorithm, str) or not algorithm:
        raise ValueError("H5 ground_truth.algorithm 必须明确主目标算法")
    if domain not in ("rf", "analytic_rf", "iq"):
        raise ValueError("H5 ground_truth.signal_domain 必须为 rf/analytic_rf/iq")
    entry = targets.get("domain_targets", {}).get(domain, {}).get(algorithm, {})
    image_path = entry.get("db")
    envelope_path = entry.get("envelope")
    pair = entry.get("signal")
    has_complex = domain != "rf" and isinstance(pair, dict) and bool(pair.get("real") and pair.get("imag"))
    if unclipped and normalized:
        raise ValueError("未截断 dB 与显示归一化不能同时启用")
    if unclipped and not (envelope_path or has_complex):
        return None
    if domain == "rf" and (image_path or envelope_path) and entry.get("kind") != "image_reference":
        depth_grid = rf_envelope_grid(algorithm)
        require_rf_envelope_method(entry, algorithm, depth_grid=depth_grid)
    if image_path is not None and not unclipped:
        image = _image(hf, image_path, sample_idx)
        if np.any((image < 0) | (image > 1)):
            raise ValueError(f"缓存显示目标 {image_path} 必须位于 [0,1]")
        if normalized:
            return image
        dr = _dynamic_range(ground_truth)
        return display_to_db(image, dr)

    if envelope_path is not None:
        envelope = _image(hf, envelope_path, sample_idx).astype(np.float64)
        if np.any(envelope < 0):
            raise ValueError("显示目标包络必须非负")
    elif domain == "rf":
        raise KeyError(f"H5 缺少 RF 包络；请配置 outputs.rf.{algorithm} 保存 envelope，不能对有符号 RF 直接取绝对值")
    else:
        if not isinstance(pair, dict) or not pair.get("real") or not pair.get("imag"):
            raise KeyError(f"H5 缺少 {domain}/{algorithm} 显示缓存或复数标签；请配置 outputs.{domain}.{algorithm}")
        real = _image(hf, pair["real"], sample_idx)
        imag = _image(hf, pair["imag"], sample_idx)
        if real.shape != imag.shape:
            raise ValueError("显示目标实部/虚部必须具有相同形状")
        envelope = to_envelope(real, imag, domain=domain).astype(np.float64)
    dr = _dynamic_range(ground_truth)
    if not np.any(envelope > 0):
        raise ValueError("显示目标包络峰值必须为正数")
    db = to_db(envelope, dr=None if unclipped else dr, gain_db=tgc_gain_db(hf, ground_truth, envelope.shape[0]))
    return db_to_display(db, dr).astype(np.float32) if normalized else db


def load_grid_and_gt(h5_path, sample_idx, has_gt, signal_domain="iq"):
    """Load grid and gt."""
    with h5py.File(h5_path, "r") as hf:
        x_grid = hf["x_grid"][:].astype(np.float32)
        z_grid = hf["z_grid"][:].astype(np.float32)
        gt = None
        if has_gt:
            gt = ground_truth_db(hf, sample_idx, signal_domain=signal_domain, rf_envelope_grid=rf_envelope_grid)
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
    h5_path = portable_path(scene["h5_path"])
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


def inspect_h5(path, *, sample_idx=None):
    """Execute inspect h5."""
    with h5py.File(path, "r") as hf:
        require_h5_schema(hf)
        if "config_yaml" not in hf:
            raise ValueError("当前 H5 必须包含 config_yaml")
        config = embedded_config(hf)
        generation = config.get("generation", {})
        storage = generation.get("storage", {}) if isinstance(generation, dict) else {}
        declared = storage.get("inputs", {}) if isinstance(storage, dict) else {}
        if not isinstance(declared, dict):
            raise ValueError("generation.storage.inputs 必须是映射")
        available = []
        for domain in ("iq", "rf", "analytic_rf"):
            if domain not in declared:
                continue
            if domain == "iq":
                required = ("iq_i", "iq_q", "iq_fs", "iq_angles", "iq_t0", "iq_length")
            elif domain == "rf":
                required = ("rf", "rf_fs", "rf_angles", "rf_t0", "rf_length")
            else:
                required = ("ar_i", "ar_q", "ar_fs", "ar_angles", "ar_t0", "ar_length")
            missing = sorted(set(required) - set(hf.keys()))
            if missing:
                raise ValueError(f"storage.inputs.{domain} 声明的字段缺失:{', '.join(missing)}")
            available.append(domain)
        stored_domains = list(available)
        if "rf" in available:
            if "analytic_rf" not in available:
                available.append("analytic_rf")
            if "iq" not in available:
                try:
                    _, _, coefficients, factor, _ = ddc_settings(hf, float(hf["rf_fs"][()]))
                except (KeyError, TypeError, ValueError, OverflowError):
                    pass
                else:
                    lengths = hf["rf_length"][:]
                    if sample_idx is not None:
                        lengths = lengths[sample_idx:sample_idx + 1]
                    if np.any((lengths > 3 * coefficients.size) & (lengths > factor)):
                        available.append("iq")
        if not available:
            raise ValueError("H5 未保存可用的 rf、analytic_rf 或 iq 输入")
        default_domain = next((d for d in ("iq", "analytic_rf", "rf") if d in available), available[0])
        data_domain = next((d for d in ("iq", "analytic_rf", "rf") if d in stored_domains), stored_domains[0])
        if data_domain == "iq":
            data_name, imag_name = "iq_i", "iq_q"
            fs_name, angles_name, starts_name, length_name = "iq_fs", "iq_angles", "iq_t0", "iq_length"
        elif data_domain == "rf":
            data_name, imag_name = "rf", None
            fs_name, angles_name, starts_name, length_name = "rf_fs", "rf_angles", "rf_t0", "rf_length"
        else:
            data_name, imag_name = "ar_i", "ar_q"
            fs_name, angles_name, starts_name, length_name = "ar_fs", "ar_angles", "ar_t0", "ar_length"
        shape = hf[data_name].shape
        n = len(hf["acquisition_id"]) if "acquisition_id" in hf else shape[0]
        if len(shape) != 4 or shape[0] != n or min(shape[1], shape[3]) < 1 or shape[2] < 2:
            raise ValueError(f"{data_name} 必须是非空 [N,A,T,C] 数组")
        if imag_name and hf[data_name].shape != hf[imag_name].shape:
            raise ValueError(f"{data_name}/{imag_name} 形状必须一致")
        _, a, t, c = shape
        valid_time_dataset = hf[length_name]
        if valid_time_dataset.shape != (n,) or valid_time_dataset.dtype.kind not in "iu":
            raise ValueError(f"{length_name} 必须是长度为 N 的整数数组")
        valid_time = [int(value) for value in valid_time_dataset[:]]
        if any(value < 2 or value > t for value in valid_time):
            raise ValueError(f"{length_name} 必须为每个样本提供有效时间长度")
        if hf[starts_name].shape != (n, a) or hf[angles_name].shape != (a,):
            raise ValueError(f"{data_domain} 起始时间或角度形状与输入不匹配")
        if not np.isfinite(hf[angles_name][:]).all() or not np.isfinite(hf[starts_name][:]).all():
            raise ValueError(f"{data_domain} 角度或时间起点必须有限")
        required = {"c", "fc", "pitch", "num_channels", "z_grid", "x_grid"}
        missing = sorted(required - set(hf.keys()))
        if missing:
            raise ValueError(f"H5 缺少公共成像字段:{', '.join(missing)}")
        for name in ("z_grid", "x_grid"):
            values = np.asarray(hf[name][:], dtype=np.float32)
            if (
                values.ndim != 1
                or values.size < 2
                or not np.isfinite(values).all()
                or not np.all(np.diff(values) > 0)
            ):
                raise ValueError(f"{name} 必须是一维有限严格递增坐标")
        scalar_values = {}
        for name in ("c", "fc", fs_name, "pitch"):
            value = float(hf[name][()])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须是有限正数")
            scalar_values[name] = value
        if int(hf["num_channels"][()]) != c:
            raise ValueError(f"num_channels 必须与 {data_domain} 通道维度一致")
        targets = generation.get("reference_targets", {}) if isinstance(generation, dict) else {}
        ground_truth = generation.get("ground_truth", {}) if isinstance(generation, dict) else {}
        target_domains = targets.get("domain_targets", {}) if isinstance(targets, dict) else {}
        if not isinstance(ground_truth, dict) or not ground_truth.get("algorithm") or ground_truth.get("signal_domain") not in ("rf", "analytic_rf", "iq"):
            raise ValueError("config_yaml.generation.ground_truth 必须明确 algorithm 和 signal_domain")
        gt_by_domain = {}
        for domain in ("rf", "analytic_rf", "iq"):
            algorithm = ground_truth["algorithm"]
            entry = target_domains.get(domain, {}).get(algorithm, {}) if isinstance(target_domains, dict) else {}
            paths = display_target_paths(domain, entry)
            gt_by_domain[domain] = bool(paths and all(path in hf and hf[path].shape and hf[path].shape[0] == n for path in paths))
        main_domain = ground_truth["signal_domain"]
        gt = "有" if gt_by_domain.get(main_domain, False) else "无"
        angles = a
        fs = scalar_values[fs_name]
        fc = scalar_values["fc"]
        samples = config.get("source_samples")
        if not isinstance(samples, dict):
            raise ValueError("config_yaml.source_samples 必须是 schema v3 来源映射")
        sample_details = source_sample_details(samples, n)
        id_dataset = str(samples["acquisition_id_dataset"])
        if id_dataset not in hf or hf[id_dataset].shape != (n,):
            raise ValueError("紧凑样本元数据缺少有效 acquisition_id 标签")
        names = [
            str(value.decode("utf-8") if isinstance(value, bytes) else value)
            for value in hf[id_dataset][:]
        ]
        dataset = config["dataset"]
        in_vivo = [
            (sample.get("phantom_mode") or samples.get("phantom_mode") or dataset.get("phantom_mode")) == "in_vivo"
            or (sample.get("phantom_source") or samples.get("phantom_source") or dataset.get("phantom_source")) == "in_vivo"
            for sample in sample_details
        ]
    return {
        "n": n,
        "a": a,
        "t": t,
        "c": c,
        "gt": gt,
        "gt_label": target_label(config, main_domain, ground_truth["algorithm"]) if gt == "有" else "无",
        "angles": angles,
        "fs": fs,
        "fc": fc,
        "names": names,
        "valid_time": valid_time,
        "in_vivo": in_vivo,
        "domains": available,
        "default_domain": default_domain,
        "gt_by_domain": gt_by_domain,
    }


def supported_signal_domain(preferred, info):
    if preferred not in ("iq", "rf", "analytic_rf"):
        raise ValueError(f"不支持的 signal_domain={preferred!r}")
    return preferred if preferred in info["domains"] else info["default_domain"]
