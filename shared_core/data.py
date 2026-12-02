"""Read explicitly described channel representations and reference targets."""

from pathlib import Path

import h5py
import numpy as np
import yaml

from shared_core.signals import ddc_lowpass_coefficients, ddc_lowpass_name, rf_to_analytic, rf_to_iq
from shared_core.h5_schema import require_h5_schema
from shared_core.normalization import normalization_scale, storage_normalization_mode
from shared_core.paths import PROJECT_ROOT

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


def embedded_config(hf, *, field="config_yaml"):
    """Decode and parse the YAML mapping embedded in an HDF5 file.

    This is the single reader for the ``config_yaml`` contract; callers keep
    their own validation of the fields they consume.
    """
    if field not in hf:
        raise KeyError(f"H5 缺少 {field}")
    dataset = hf[field]
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(f"H5 {field} 必须是标量 YAML 文本")
    value = dataset[()]
    if isinstance(value, np.ndarray):
        if value.shape != ():
            raise ValueError(f"H5 {field} 必须是标量 YAML 文本")
        value = value.item()
    if isinstance(value, (bytes, np.bytes_)):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"H5 {field} 必须是有效 UTF-8 文本") from exc
    if not isinstance(value, str):
        raise ValueError(f"H5 {field} 必须是标量 YAML 文本")
    try:
        config = yaml.safe_load(value)
    except yaml.YAMLError as exc:
        raise ValueError(f"H5 {field} 不是有效 YAML: {exc}") from exc
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError(f"H5 {field} 必须是 YAML 映射")
    return config


def decode_compact_sequence(value) -> np.ndarray:
    if isinstance(value, list):
        return np.asarray(value)
    if not isinstance(value, dict):
        raise ValueError("Expected an array or a compact sequence mapping")
    encoding = value.get("encoding")
    if encoding == "arithmetic_sequence":
        count = int(value["count"])
        return np.asarray(value["start"]) + np.arange(count) * np.asarray(value["step"])
    if encoding == "symmetric_interleaved_arithmetic_sequence":
        pair_count = int(value["pair_count"])
        magnitudes = np.asarray(value["magnitude_start"]) + np.arange(
            pair_count
        ) * np.asarray(value["magnitude_step"])
        result = np.empty(pair_count * 2 + 1, dtype=np.float64)
        result[:-1:2] = -magnitudes
        result[1:-1:2] = magnitudes
        result[-1] = 0.0
        return result
    raise ValueError(f"Unsupported compact sequence encoding: {encoding}")



def source_sample_details(samples, count):
    if not isinstance(samples, dict):
        raise ValueError("config_yaml.source_samples must be a mapping")
    sample_count = samples.get("count")
    if type(sample_count) is not int or sample_count != count:
        raise ValueError("config_yaml.source_samples.count must match the H5 sample axis")
    if samples.get("encoding") not in ("root_labels", "root_labels_with_path_template"):
        raise ValueError("Unsupported config_yaml.source_samples.encoding")
    if "records" not in samples:
        return ({},) * count
    records = samples["records"]
    if not isinstance(records, list) or len(records) != count or not all(isinstance(row, dict) for row in records):
        raise ValueError("config_yaml.source_samples.records must contain one mapping per sample")
    return records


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
