"""HDF5 schema version and embedded reconstruction metadata contracts."""

import h5py
import numpy as np
import yaml

from shared_core.depth_grid import RF_IMAGING_GRID_SUBDIVISIONS


def decode_h5_text(value):
    return (
        value.decode("utf-8").strip("\x00")
        if isinstance(value, (bytes, np.bytes_))
        else str(value)
    )


def decode_value(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.bytes_):
        return value.astype(str).item()
    arr = np.asarray(value)
    if arr.shape == ():
        item = arr.item()
        if isinstance(item, bytes):
            return item.decode("utf-8", errors="replace")
        return item
    return value

H5_SCHEMA_VERSION = 3
RECONSTRUCTION_METADATA_VERSION = 3
INPUT_DOMAIN_FIELDS = {
    "iq": ("iq_i", "iq_q", "iq"),
    "rf": ("rf", None, "rf"),
    "analytic_rf": ("ar_i", "ar_q", "ar"),
}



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


def input_domain_fields(domain):
    if domain not in INPUT_DOMAIN_FIELDS:
        raise ValueError(f"Unsupported input domain: {domain}")
    return INPUT_DOMAIN_FIELDS[domain]


def write_h5_schema(hf):
    hf.create_dataset("h5_schema_version", data=H5_SCHEMA_VERSION, dtype="u1")


def require_h5_schema(hf):
    if "h5_schema_version" not in hf:
        raise ValueError("H5 缺少 h5_schema_version；旧 H5 必须重新打包")
    dataset = hf["h5_schema_version"]
    if dataset.shape != () or dataset.dtype.kind not in "iu":
        raise ValueError("H5 h5_schema_version must be a scalar integer")
    version = int(dataset[()])
    if version != H5_SCHEMA_VERSION:
        raise ValueError(
            f"不支持 H5 schema {version}，当前要求 {H5_SCHEMA_VERSION}；请重新打包"
        )


def require_reconstruction_config(config):
    if not isinstance(config, dict) or config.get("schema_version") != RECONSTRUCTION_METADATA_VERSION:
        raise ValueError(
            f"H5 重建元数据必须使用 schema_version={RECONSTRUCTION_METADATA_VERSION}，请重新生成"
        )
    generation = config.get("generation")
    snapshot = generation.get("reconstruction_config") if isinstance(generation, dict) else None
    required = {"reconstruction", "algorithm_params", "outputs", "storage", "compression"}
    if not isinstance(snapshot, dict) or any(
        not isinstance(snapshot.get(key), dict) for key in required
    ):
        raise ValueError("H5 缺少完整的 generation.reconstruction_config")
    return snapshot


def target_reconstruction(config, signal_domain, algorithm=None):
    from shared_core.interpolation import INTERP_CHOICES

    require_reconstruction_config(config)
    generation = config["generation"]
    if algorithm is None:
        ground_truth = generation.get("ground_truth")
        algorithm = ground_truth.get("algorithm") if isinstance(ground_truth, dict) else None
    targets = generation.get("reference_targets")
    domains = targets.get("domain_targets") if isinstance(targets, dict) else None
    entries = domains.get(signal_domain) if isinstance(domains, dict) else None
    entry = entries.get(algorithm) if isinstance(entries, dict) else None
    if (
        not isinstance(entry, dict)
        or not isinstance(entry.get("parameters"), dict)
        or not isinstance(entry.get("interpolation"), str)
        or entry["interpolation"] not in INTERP_CHOICES
    ):
        raise ValueError(f"H5 缺少 {signal_domain}/{algorithm} 的有效重建参数或插值")
    return entry


def read_target_reconstruction(hf, signal_domain, algorithm=None):
    return target_reconstruction(embedded_config(hf), signal_domain, algorithm)


def target_label(config, domain, algorithm):
    generation = config["generation"]
    entry = generation["reference_targets"]["domain_targets"][domain][algorithm]
    source_domain = entry.get("source_domain", domain)
    if entry.get("kind") == "image_reference":
        return f"GT ({source_domain.upper()})"
    name = config.get("algorithm_labels", {}).get(algorithm, algorithm.upper())
    angles = entry.get("angles")
    if angles is None:
        return f"GT ({name}, {domain.upper()})"
    source = generation["input_iq"]
    if "indices" in angles:
        indices = decode_compact_sequence(angles["indices"])
    elif angles["selection"] == "all":
        indices = np.arange(len(decode_compact_sequence(source["all_steering_angles_rad"])))
    elif angles["selection"] == "input":
        indices = decode_compact_sequence(source["selected_angle_indices"])
    else:
        raise ValueError("Target angles must declare indices or select input/all")
    if len(indices) == 1:
        angle = np.rad2deg(decode_compact_sequence(source["all_steering_angles_rad"])[int(indices[0])])
        return f"GT ({name}, {domain.upper()}, {angle:g}°)"
    return f"GT ({name}, {domain.upper()}, {len(indices)} angles)"


def ground_truth_label(hf, domain):
    config = embedded_config(hf)
    return target_label(config, domain, config["generation"]["ground_truth"]["algorithm"])


def compact_sequence_config(values):
    """Encode long arithmetic sequences without repeating every value."""
    array = np.asarray(values).reshape(-1)
    if array.size <= 8:
        return array.tolist()

    numeric = array.astype(np.float64)
    if array.size % 2 == 1 and np.isclose(numeric[-1], 0.0, atol=1e-9):
        negative = numeric[:-1:2]
        positive = numeric[1:-1:2]
        magnitude_differences = np.diff(positive)
        if (
            negative.size == positive.size
            and np.allclose(negative, -positive, rtol=1e-5, atol=1e-9)
            and magnitude_differences.size
            and np.allclose(
                magnitude_differences, magnitude_differences[0], rtol=1e-5, atol=1e-9
            )
        ):
            return {
                "encoding": "symmetric_interleaved_arithmetic_sequence",
                "pair_order": ["negative", "positive"],
                "magnitude_start": float(positive[0]),
                "magnitude_step": float(magnitude_differences[0]),
                "pair_count": int(positive.size),
                "zero_position": "end",
                "dtype": str(array.dtype),
            }

    differences = np.diff(numeric)
    if differences.size and np.allclose(
        differences, differences[0], rtol=1e-5, atol=1e-9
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


RF_ENVELOPE_OPERATION = "beamformed RF envelope with symmetric depth-Hilbert zero-padding on an evenly spaced axis and linear resampling to z_grid"


def rf_envelope_metadata(algorithm, subdivisions=RF_IMAGING_GRID_SUBDIVISIONS, *, depth_grid=None):
    grid = {"depth_grid": depth_grid} if depth_grid is not None else {"native_interval_subdivisions": subdivisions}
    return {"operation": RF_ENVELOPE_OPERATION, "tgc_applied": False, **grid}


def require_rf_envelope_method(entry, algorithm, *, depth_grid=None):
    method = entry.get("rf_envelope_method")
    subdivisions = method.get("native_interval_subdivisions") if isinstance(method, dict) else None
    valid_subdivisions = depth_grid is not None or (type(subdivisions) is int and subdivisions > 0)
    if not valid_subdivisions or method != rf_envelope_metadata(algorithm, subdivisions, depth_grid=depth_grid):
        raise ValueError(f"H5 RF 包络缓存已过期或方法元数据不匹配：{algorithm}，请重新打包")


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


def display_target_paths(domain, entry, *, strict=False):
    image = entry.get("db") or entry.get("envelope")
    if image:
        return (image,)
    if domain != "rf":
        signal = entry.get("signal")
        if isinstance(signal, dict):
            components = (signal.get("real"), signal.get("imag"))
            if all(components):
                return components
            if strict and any(components):
                raise ValueError(f"{domain} 复数 GT 必须同时声明实部和虚部")
        elif strict and signal is not None:
            raise ValueError(f"{domain} 复数 GT 的 signal 必须是映射")
    return ()
