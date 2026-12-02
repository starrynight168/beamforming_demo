"""打包 H5 文件体检脚本。"""

from __future__ import annotations

import argparse
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import yaml

BYTES_PER_UNIT = 1024
MIN_DATA_POINTS = 2
PREVIEW_MAX_ITEMS = 4096

# 脚本位于 data/;默认检查同目录的打包 H5,和启动时的工作目录无关。
DATA_DIR = Path(__file__).resolve().parent
ROOT = DATA_DIR.parent
sys.path.insert(0, str(ROOT))

from algorithms.shared_core.envelope import require_rf_envelope_method
from shared_core.cli_logging import log
from shared_core.data import decode_compact_sequence as decode_shared_sequence, embedded_config, load_input_from_h5
from shared_core.h5_schema import require_h5_schema
from shared_core.reconstruction_metadata import require_reconstruction_config
from shared_core.normalization import storage_normalization_mode
LOG_DIR = DATA_DIR / "logs"

KEY_FIELDS = (
    "iq_i",
    "iq_q",
    "h5_schema_version",
    "reference_iq_db",
    "linear_scale_ref",
    "reference_iq_ref",
    "iq_fs",
    "iq_t0",
    "iq_length",
    "iq_angles",
    "z_grid",
    "x_grid",
    "c",
    "fc",
    "pitch",
    "num_channels",
    "config_yaml",
)

REQUIRED_FIELDS = tuple(key for key in KEY_FIELDS if key not in {"reference_iq_db", "reference_iq_ref"}) + ("acquisition_id",)

MOVED_TO_CONFIG_FIELDS = {
    "sample_names",
    "phantom_mode",
    "phantom_source",
    "iq_path",
    "scan_path",
    "phantom_path",
    "gt_path",
}


class Tee:
    """Represent Tee."""

    def __init__(self, *streams):
        """Initialize the instance."""
        self.streams = streams

    def write(self, text: str) -> None:
        """Execute write."""
        for stream in self.streams:
            stream.write(text)

    def flush(self) -> None:
        """Execute flush."""
        for stream in self.streams:
            stream.flush()


def default_log_path() -> Path:
    """Execute default log path."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return LOG_DIR / f"check_data_{stamp}.txt"


def decode_value(value):
    """Execute decode value."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    arr = np.asarray(value)
    if arr.shape == ():
        item = arr.item()
        if isinstance(item, bytes):
            return item.decode("utf-8", errors="replace")
        return item
    return value


def display_width(value) -> int:
    """Execute display width."""
    width = 0
    for char in str(value):
        width += 2 if unicodedata.east_asian_width(char) in {"F", "W"} else 1
    return width


def shorten_text(text, limit: int = 110) -> str:
    """Execute shorten text."""
    text = str(text).replace("\n", " | ")
    if display_width(text) <= limit:
        return text
    suffix = " ..."
    max_width = max(limit - display_width(suffix), 0)
    shortened = []
    width = 0
    for char in text:
        char_width = display_width(char)
        if width + char_width > max_width:
            break
        shortened.append(char)
        width += char_width
    return "".join(shortened) + suffix


def format_value(value, max_items: int = 1) -> str:
    """Execute format value."""
    decoded = decode_value(value)
    if isinstance(decoded, np.ndarray):
        if decoded.dtype.kind in {"S", "O", "U"}:
            flat = [decode_value(item) for item in decoded.reshape(-1)]
            return " | ".join(shorten_text(item) for item in flat[:max_items])
        if decoded.ndim == 0:
            return shorten_text(decode_value(decoded[()]))
        return np.array2string(decoded, threshold=decoded.size, max_line_width=120)
    return shorten_text(decoded)


def dataset_preview(ds: h5py.Dataset) -> str:
    """Execute dataset preview."""
    if ds.shape == ():
        return format_value(ds[()])
    if ds.size == 0:
        return "空"
    if ds.dtype.kind in {"S", "U", "O"}:
        return format_value(ds[:])

    if ds.size <= PREVIEW_MAX_ITEMS:
        arr = np.asarray(ds[:], dtype=np.float64)
    else:
        index = (0, *tuple(slice(None) for _ in range(ds.ndim - 1)))
        arr = np.asarray(ds[index], dtype=np.float64)
    if arr.size == 0:
        return "空"
    if not np.isfinite(arr).all():
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return "非有限值"
        return f"[{finite.min():.4g}, {finite.max():.4g}] + 非有限值"
    return f"[{arr.min():.4g}, {arr.max():.4g}]"


def dataset_storage_bytes(ds: h5py.Dataset) -> int:
    """Execute dataset storage bytes."""
    return int(ds.id.get_storage_size())


def format_bytes(num_bytes: int) -> str:
    """Execute format bytes."""
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    value = float(num_bytes)
    for unit in units:
        if value < BYTES_PER_UNIT or unit == units[-1]:
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.3f} {unit}"
        value /= BYTES_PER_UNIT


def format_shape(shape) -> str:
    """Execute format shape."""
    return "scalar" if shape == () else "x".join(str(dim) for dim in shape)


def pad_display(value, width: int) -> str:
    """Execute pad display."""
    text = str(value)
    return text + " " * max(width - display_width(text), 0)


def print_table(rows, headers) -> None:
    """Execute print table."""
    widths = [display_width(header) for header in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], display_width(cell))
    print(
        "  "
        + "  ".join(pad_display(cell, widths[idx]) for idx, cell in enumerate(headers)),
    )
    print("  " + "  ".join("-" * width for width in widths))
    for row in rows:
        print(
            "  "
            + "  ".join(pad_display(cell, widths[idx]) for idx, cell in enumerate(row)),
        )


def scalar_float(hf: h5py.File, key: str) -> float | None:
    """Execute scalar float."""
    if key not in hf:
        return None
    try:
        return float(decode_value(hf[key][()]))
    except (OverflowError, TypeError, ValueError):
        return None


def dataset_shape(hf: h5py.File, key: str):
    """Return a dataset shape, or None for missing/non-dataset fields."""
    dataset = hf.get(key)
    return dataset.shape if isinstance(dataset, h5py.Dataset) else None


def decode_compact_sequence(value) -> np.ndarray:
    """Decode list or arithmetic-sequence config into an array."""
    if isinstance(value, dict) and value.get("encoding") == "symmetric_interleaved_arithmetic_sequence":
        return decode_shared_sequence(value)
    if isinstance(value, list):
        return np.asarray(value)
    if not isinstance(value, dict) or value.get("encoding") != "arithmetic_sequence":
        raise ValueError("必须是数组或 arithmetic_sequence")
    count_raw = value["count"]
    if type(count_raw) is not int or count_raw < 1:
        raise ValueError("count 必须是正整数")
    count = count_raw
    start = np.asarray(value["start"])
    step = np.asarray(value["step"])
    if (
        start.shape != ()
        or step.shape != ()
        or not np.isfinite(start)
        or not np.isfinite(step)
    ):
        raise ValueError("start/step 必须是有限标量")
    return start + np.arange(count) * step


def _config_mapping(config, key, label, problems):
    value = config.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        problems.append(f"{label} 必须是字典")
        return {}
    return value


def validate_config_schema(config: dict, hf: h5py.File, problems: list[str]) -> None:
    """Validate config schema."""
    schema_version = config.get("schema_version")
    if type(schema_version) is not int or schema_version != 3:
        problems.append(
            f"config_yaml.schema_version 应为整数 3,实际为 {schema_version}",
        )

    dataset = _config_mapping(config, "dataset", "config_yaml.dataset", problems)
    simulated = dataset.get("type") == "PICMUS_simulation"
    if dataset.get("purpose") != "algorithm_evaluation":
        problems.append("config_yaml.dataset.purpose 应为 algorithm_evaluation")

    schema = _config_mapping(config, "h5_schema", "config_yaml.h5_schema", problems)
    if schema.get("ground_truth_layout") != ["sample", "image_channel", "z", "x"]:
        problems.append(
            "config_yaml.h5_schema.ground_truth_layout 与实际 GT 布局不一致",
        )
    padding = _config_mapping(
        schema,
        "padding",
        "config_yaml.h5_schema.padding",
        problems,
    )
    if padding.get("value") != 0.0:
        problems.append("config_yaml.h5_schema.padding.value 应为 0")
    if schema.get("sample_metadata") != "config_yaml.source_samples":
        problems.append(
            "config_yaml.h5_schema.sample_metadata 应指向 config_yaml.source_samples",
        )
    units = _config_mapping(
        schema,
        "units",
        "config_yaml.h5_schema.units",
        problems,
    )
    expected_units = {
        "iq_fs": "Hz",
        "c": "m/s",
        "fc": "Hz",
        "pitch": "m",
        "x_grid": "m",
        "z_grid": "m",
        "iq_angles": "rad",
        "iq_t0": "s",
    }
    for key, expected_unit in expected_units.items():
        if key not in units:
            problems.append(f"config_yaml.h5_schema.units 缺少 {key}")
        elif units[key] != expected_unit:
            problems.append(f"config_yaml.h5_schema.units.{key} 应为 {expected_unit}")

    generation = _config_mapping(
        config,
        "generation",
        "config_yaml.generation",
        problems,
    )
    input_iq = _config_mapping(
        generation,
        "input_iq",
        "config_yaml.generation.input_iq",
        problems,
    )
    ground_truth = _config_mapping(
        generation,
        "ground_truth",
        "config_yaml.generation.ground_truth",
        problems,
    )
    if not input_iq:
        problems.append("config_yaml.generation.input_iq 必须是非空字典")
    if not ground_truth:
        problems.append("config_yaml.generation.ground_truth 必须是非空字典")
    try:
        require_reconstruction_config(config)
    except ValueError as exc:
        problems.append(str(exc))
    storage = _config_mapping(
        generation,
        "storage",
        "config_yaml.generation.storage",
        problems,
    )
    stored_inputs = _config_mapping(
        storage,
        "inputs",
        "config_yaml.generation.storage.inputs",
        problems,
    )
    if not stored_inputs:
        problems.append("storage.inputs 必须选择 rf、analytic_rf、iq 中至少一种")
    try:
        storage_normalization_mode(stored_inputs)
    except ValueError as exc:
        problems.append(str(exc))
    output_settings = storage.get("outputs")
    if (not isinstance(output_settings, dict) or set(output_settings) != {"dtype"}
            or output_settings["dtype"] not in ("float16", "float32")):
        problems.append("storage.outputs requires dtype=float16/float32")
    layouts = {domain: ["sample", "angle", "time", "channel"] for domain in stored_inputs}
    if schema.get("input_layouts") != layouts:
        problems.append("h5_schema.input_layouts 与保存的域不一致")
    lengths = {"iq": "/iq_length", "rf": "/rf_length", "analytic_rf": "/ar_length"}
    declared_lengths = padding.get("time_valid_length_datasets", padding.get("valid_length_datasets"))
    if declared_lengths != {domain: lengths[domain] for domain in stored_inputs if domain in lengths}:
        problems.append("h5_schema.padding.time_valid_length_datasets 与保存的域不一致")
    reference_fs = ground_truth.get("reference_sampling_frequency_hz")
    if (
        type(reference_fs) not in (int, float)
        or not np.isfinite(reference_fs)
        or reference_fs <= 0
    ):
        problems.append("ground_truth.reference_sampling_frequency_hz 必须是有限正数")
    input_norm = _config_mapping(
        input_iq,
        "normalization",
        "config_yaml.generation.input_iq.normalization",
        problems,
    )
    if input_norm.get("scale_reference_dataset") != "/linear_scale_ref":
        problems.append(
            "input_iq.normalization.scale_reference_dataset 应指向 /linear_scale_ref",
        )
    decimation = input_iq.get("decimation_factor")
    source_fs = input_iq.get("source_sampling_frequency_hz")
    packed_fs = input_iq.get("packed_sampling_frequency_hz")
    root_fs = scalar_float(hf, "iq_fs")
    if type(decimation) is not int or decimation < 1:
        problems.append(f"input_iq.decimation_factor 非法: {decimation}")
    elif type(source_fs) not in (int, float) or type(packed_fs) not in (int, float):
        problems.append("input_iq 的 source/packed sampling frequency 必须是数值")
    else:
        source_fs_value = source_fs
        packed_fs_value = packed_fs
        if not all(
            np.isfinite(value) and value > 0
            for value in (source_fs_value, packed_fs_value)
        ):
            problems.append(
                "input_iq 的 source/packed sampling frequency 必须是有限正数"
            )
        elif not np.isclose(
            source_fs_value / decimation, packed_fs_value, rtol=1e-5, atol=1.0
        ):
            problems.append(
                "input_iq source_sampling_frequency_hz/decimation_factor 与 packed iq_fs 不一致"
            )
        elif root_fs is None or not np.isclose(
            packed_fs_value, root_fs, rtol=1e-5, atol=1.0
        ):
            problems.append(
                "input_iq.packed_sampling_frequency_hz 与根数据集 iq_fs 不一致"
            )
        elif "ddc" not in input_iq and type(reference_fs) in (int, float) and not np.isclose(
            reference_fs, source_fs_value, rtol=1e-5, atol=1.0
        ):
            problems.append(
                "ground_truth.reference_sampling_frequency_hz 应与 input_iq.source_sampling_frequency_hz 一致"
            )
    try:
        all_angles = decode_compact_sequence(
            input_iq.get("all_steering_angles_rad", [])
        ).astype(np.float64)
        selected_raw = decode_compact_sequence(
            input_iq.get("selected_angle_indices", [])
        ).astype(np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        problems.append(f"config_yaml 输入角度编码非法: {exc}")
    else:
        angles_valid = (
            all_angles.ndim == 1
            and all_angles.size > 0
            and np.isfinite(all_angles).all()
        )
        if not angles_valid:
            problems.append(
                "config_yaml all_steering_angles_rad 必须是非空有限一维数组"
            )
        indices_valid = not (
            selected_raw.ndim != 1
            or selected_raw.size == 0
            or not np.isfinite(selected_raw).all()
            or not np.all(selected_raw == np.floor(selected_raw))
        )
        if not indices_valid:
            problems.append("config_yaml selected_angle_indices 必须是非空有限整数数组")
            selected_indices = np.empty(0, dtype=np.int64)
        else:
            selected_indices = selected_raw.astype(np.int64)
            if np.unique(selected_indices).size != selected_indices.size:
                problems.append("config_yaml selected_angle_indices 不能重复")
        selection = input_iq.get("input_angle_selection")
        if selection == "all_available" and (
            angles_valid
            and indices_valid
            and not np.array_equal(selected_indices, np.arange(all_angles.size))
        ):
            problems.append(
                "config_yaml all_available 必须选择全部输入角度且保持原顺序"
            )
        elif selection != "all_available" and (
            not simulated or type(selection) is not int or selection < 1 or selection != selected_raw.size
        ):
            problems.append("config_yaml input_angle_selection 与数据集类型或角度数量不一致")
        if (
            angles_valid
            and indices_valid
            and np.any(
                (selected_indices < 0) | (selected_indices >= len(all_angles)),
            )
        ):
            problems.append("config_yaml selected_angle_indices 越界")
        elif (
            angles_valid
            and indices_valid
            and "iq_angles" in hf
            and hf["iq_angles"].dtype.kind in "iuf"
            and (
                selected_indices.shape != hf["iq_angles"].shape
                or not np.allclose(
                    all_angles[selected_indices],
                    hf["iq_angles"][:],
                    rtol=1e-5,
                    atol=1e-6,
                )
            )
        ):
            problems.append("config_yaml 输入角度记录与根数据集 iq_angles 不一致")


def check_acquisition_ids(hf, count, problems):
    ids = hf.get("acquisition_id")
    if (not isinstance(ids, h5py.Dataset) or ids.shape != (count,)
            or h5py.check_string_dtype(ids.dtype) is None):
        problems.append("acquisition_id 必须是与样本数一致的一维 UTF-8 字符串数据集")
        return None
    try:
        values = ids.asstr(encoding="utf-8")[:].tolist()
    except UnicodeDecodeError:
        problems.append("acquisition_id 包含无效 UTF-8")
        return None
    if not all(value.strip() for value in values) or len(set(values)) != count:
        problems.append("acquisition_id 必须非空且唯一")
    return values


def main_reference_path(config):
    generation = config["generation"]
    reference = generation["ground_truth"]
    entries = generation["reference_targets"]["domain_targets"]
    return entries[reference["signal_domain"]][reference["algorithm"]]["db"]


def reference_label(ground_truth):
    sources = []
    if "official_picmus_reference" in ground_truth:
        sources.append("PICMUS 官方参考")
    if "generated_multi_angle_das" in ground_truth:
        sources.append("多角度 DAS")
    return " / ".join(sources) or ground_truth.get("algorithm")


def check_reference_targets(hf, config, count, problems):
    try:
        main_path = main_reference_path(config)
        generation = config["generation"]
        domains = generation["reference_targets"]["domain_targets"]
        dtype = np.dtype(generation["storage"]["outputs"]["dtype"])
        normalizer = generation["ground_truth"]["normalization"]["norm_reference_dataset"]
    except (KeyError, TypeError, ValueError):
        problems.append("主参考图、归一化字段或输出类型未在 config_yaml 中正确声明")
        return

    fields = {}

    def add_field(path, kind):
        if not isinstance(path, str) or not path.startswith("/") or path == "/":
            problems.append(f"参考字段 {path!r} 必须是 H5 绝对路径")
            return
        if path in fields and fields[path] != kind:
            problems.append(f"参考字段 {path} 声明了不一致的用途")
            return
        fields[path] = kind

    add_field(main_path, "db")
    add_field(normalizer, "display_reference")
    for domain, entries in domains.items():
        if domain not in {"rf", "analytic_rf", "iq"} or not isinstance(entries, dict):
            problems.append(f"参考数据域声明无效: {domain}")
            continue
        for algorithm, entry in entries.items():
            if not isinstance(entry, dict):
                problems.append(f"参考输出声明无效: {domain}/{algorithm}")
                continue
            if domain == "rf" and (entry.get("db") or entry.get("envelope")) and entry.get("kind") != "image_reference":
                try:
                    require_rf_envelope_method(entry, algorithm)
                except ValueError as exc:
                    problems.append(f"{domain}/{algorithm}: {exc}")
            for kind in ("db", "envelope", "display_reference", "display_peak"):
                if kind in entry:
                    add_field(entry[kind], kind)
            signal = entry.get("signal", {})
            if isinstance(signal, dict):
                for path in signal.values():
                    if path is not None:
                        add_field(path, "signal")
            else:
                problems.append(f"参考信号声明无效: {domain}/{algorithm}")

    grid = (hf["z_grid"].size, hf["x_grid"].size) if "z_grid" in hf and "x_grid" in hf else None
    for path, kind in fields.items():
        values = hf.get(path)
        key = path.lstrip("/")
        scalar = kind in {"display_reference", "display_peak"}
        if not isinstance(values, h5py.Dataset):
            problems.append(f"缺少声明的参考字段 {path}")
            continue
        if values.dtype != (np.dtype("float32") if scalar else dtype):
            problems.append(f"{key} 类型与参考输出声明不一致")
            continue
        shape = values.shape
        if scalar:
            valid_shape = shape == (count,)
        else:
            valid_shape = len(shape) == 4 and shape[:2] == (count, 1) and min(shape[2:]) > 0
            if valid_shape and grid is not None:
                valid_shape = shape[-1] == grid[-1] if kind == "signal" else shape[2:] == grid
        if not valid_shape:
            problems.append(f"{key} 形状与样本数或成像网格不一致: {shape}")
            continue
        for index in range(count):
            frame = values[index]
            if not np.isfinite(frame).all():
                problems.append(f"{key} 第 {index} 帧包含 NaN/Inf")
                break
            if (scalar and frame <= 0) or (kind == "envelope" and np.any(frame < 0)):
                problems.append(f"{key} 第 {index} 帧的参考尺度或包络无效")
                break
            if kind == "db" and (np.any(frame < -1e-3) or np.any(frame > 1.0 + 1e-3)):
                problems.append(f"{key} 必须位于 [0,1]")
                break


def run_checks(hf: h5py.File) -> tuple[str, list[str]]:
    """Execute run checks."""
    problems: list[str] = []
    try:
        require_h5_schema(hf)
    except ValueError as exc:
        problems.append(str(exc))
    config = None
    stored_inputs = {}
    if "config_yaml" in hf:
        try:
            config = embedded_config(hf)
        except (AttributeError, TypeError, ValueError) as exc:
            problems.append(f"config_yaml 不是合法 YAML: {exc}")
        else:
            generation = config.get("generation")
            storage = generation.get("storage") if isinstance(generation, dict) else None
            if isinstance(storage, dict):
                stored_inputs = storage.get("inputs", {})
    if not isinstance(stored_inputs, dict):
        stored_inputs = {}
    required = REQUIRED_FIELDS if "iq" in stored_inputs or not stored_inputs else tuple(
        key for key in REQUIRED_FIELDS if key not in ("iq_i", "iq_q")
    )
    missing = [key for key in required if key not in hf]
    if missing:
        problems.append("缺少字段: " + ", ".join(missing))

    duplicated = sorted(MOVED_TO_CONFIG_FIELDS.intersection(hf.keys()))
    if duplicated:
        problems.append(
            "以下逐样本元数据应只存在于 config_yaml: " + ", ".join(duplicated),
        )

    invalid_datasets = [
        key
        for key in REQUIRED_FIELDS
        if key in hf and not isinstance(hf[key], h5py.Dataset)
    ]
    problems.extend(f"{key} 必须是 dataset" for key in invalid_datasets)
    if invalid_datasets:
        return "失败", problems

    iq_dataset = hf.get("iq_i")
    q_dataset = hf.get("iq_q")
    iq_shape = None
    if isinstance(iq_dataset, h5py.Dataset):
        iq_shape = iq_dataset.shape
        if (
            len(iq_shape) != 4
            or min(iq_shape[0], iq_shape[1], iq_shape[3]) < 1
            or iq_shape[2] < 2
        ):
            problems.append(f"iq_i 应为非空 [N,A,T,C] 且 T>=2，实际 {iq_shape}")
            iq_shape = None

    if (
        isinstance(iq_dataset, h5py.Dataset)
        and isinstance(q_dataset, h5py.Dataset)
        and iq_dataset.shape != q_dataset.shape
    ):
        problems.append("iq_i / iq_q 形状不一致")

    for key in ("iq_fs", "c", "fc", "pitch"):
        if key in hf:
            if hf[key].shape != ():
                problems.append(f"{key} 必须是标量 dataset")
            dtypes = (np.float32, np.float64) if key == "iq_fs" else (np.float32,)
            if hf[key].dtype not in dtypes:
                problems.append(f"{key} 类型不符合浮点要求，实际为 {hf[key].dtype}")
    if "num_channels" in hf and hf["num_channels"].dtype != np.int32:
        problems.append(
            f"num_channels 类型应为 int32，实际为 {hf['num_channels'].dtype}"
        )
    if "num_channels" in hf and hf["num_channels"].shape != ():
        problems.append("num_channels 必须是标量 dataset")
    if "linear_scale_ref" in hf and hf["linear_scale_ref"].dtype != np.float32:
        problems.append("linear_scale_ref 类型应为 float32")
    if "iq_t0" in hf and hf["iq_t0"].dtype not in (np.float32, np.float64):
        problems.append("iq_t0 类型应为 float32 或 float64")
    for key in ("iq_angles", "z_grid", "x_grid"):
        if key in hf and hf[key].dtype != np.float32:
            problems.append(f"{key} 类型应为 float32，实际为 {hf[key].dtype}")
    if "iq_length" in hf and hf["iq_length"].dtype != np.int32:
        problems.append(
            f"iq_length 类型应为 int32，实际为 {hf['iq_length'].dtype}",
        )

    if iq_shape is not None and "iq_t0" in hf:
        time_start = np.asarray(hf["iq_t0"][:])
        if (
            time_start.shape != iq_shape[:2]
            or time_start.dtype.kind not in "iuf"
            or not np.isfinite(time_start).all()
        ):
            problems.append("iq_t0 必须是匹配 IQ [N,A] 的有限数组")

    if iq_shape is not None and "iq_angles" in hf:
        angles = np.asarray(hf["iq_angles"][:])
        if (
            angles.ndim != 1
            or angles.size != iq_shape[1]
            or angles.dtype.kind not in "iuf"
            or not np.isfinite(angles).all()
        ):
            problems.append("iq_angles 必须是匹配输入角度维的有限一维数组")

    if iq_shape is not None and "num_channels" in hf:
        try:
            channels = int(decode_value(hf["num_channels"][()]))
        except (OverflowError, TypeError, ValueError):
            problems.append("num_channels 必须是整数标量")
        else:
            if channels < 1 or channels != iq_shape[-1]:
                problems.append(
                    f"num_channels={channels}, 输入通道数={iq_shape[-1]}",
                )

    if (
        iq_shape is not None
        and isinstance(iq_dataset, h5py.Dataset)
        and isinstance(q_dataset, h5py.Dataset)
        and iq_dataset.shape == q_dataset.shape
        and "iq_length" in hf
    ):
        valid_ds = hf["iq_length"]
        valid = np.asarray(valid_ds[:])
        n_samples, _, n_time, _ = iq_shape
        if (
            valid.ndim != 1
            or valid.dtype.kind not in "iu"
            or valid.size != n_samples
        ):
            problems.append(
                f"iq_length 必须是长度 {n_samples} 的一维整数数组",
            )
        elif np.any((valid < MIN_DATA_POINTS) | (valid > n_time)):
            problems.append(
                f"iq_length 必须位于 [{MIN_DATA_POINTS},{n_time}],实际={valid.tolist()}",
            )
        else:
            for sample_idx, valid_time in enumerate(valid):
                if valid_time >= n_time:
                    continue
                i_tail = hf["iq_i"][sample_idx, :, valid_time:, :]
                q_tail = hf["iq_q"][sample_idx, :, valid_time:, :]
                if np.any(i_tail != 0) or np.any(q_tail != 0):
                    problems.append(
                        f"样本 {sample_idx} 在 iq_length={valid_time} 之后包含非零 IQ",
                    )

    domain_fields = {"iq": ("iq_i", "iq_q"), "rf": ("rf",), "analytic_rf": ("ar_i", "ar_q")}
    count = next((hf[key].shape[0] for key in ("iq_i", "rf", "ar_i")
                  if isinstance(hf.get(key), h5py.Dataset) and hf[key].ndim == 4), 0)
    if "linear_scale_ref" in hf:
        values = hf["linear_scale_ref"][()]
        if np.shape(values) != (count,):
            problems.append(f"linear_scale_ref 必须是长度 {count} 的一维数组")
        elif values.dtype.kind not in "iuf" or not np.isfinite(values).all() or np.any(values <= 0):
            problems.append("linear_scale_ref 必须全部为有限正数")

    for key in ("x_grid", "z_grid"):
        if key in hf:
            grid = np.asarray(hf[key][:])
            if grid.dtype.kind not in "iuf":
                problems.append(f"{key} 必须是数值数组")
            elif grid.ndim != 1 or grid.size < MIN_DATA_POINTS:
                problems.append(f"{key} 必须是至少含 2 点的一维数组")
            elif not np.isfinite(grid).all() or not np.all(np.diff(grid) > 0):
                problems.append(f"{key} 必须全部有限且严格递增")

    for key in ("iq_fs", "c", "fc", "pitch"):
        if key in hf:
            value = scalar_float(hf, key)
            if value is None or not np.isfinite(value) or value <= 0:
                problems.append(f"{key} 必须是有限正数")

    if config is not None:
        problems.extend(
            f"config_yaml 缺少顶层字段 {key}"
            for key in (
                "schema_version",
                "dataset",
                "provenance",
                "h5_schema",
                "generation",
                "source_samples",
            )
            if key not in config
        )
        validate_config_schema(config, hf, problems)
        sample_metadata = config.get("source_samples")
        n_samples = count
        labels = check_acquisition_ids(hf, count, problems)
        simulated = isinstance(config.get("dataset"), dict) and config["dataset"].get("type") == "PICMUS_simulation"
        if not isinstance(sample_metadata, dict) or sample_metadata.get("encoding") != "root_labels" or sample_metadata.get("count") != n_samples or sample_metadata.get("acquisition_id_dataset") != "/acquisition_id":
            problems.append("config_yaml.source_samples 必须描述根级样本标签")
            samples = None
        else:
            samples = sample_metadata.get("records")
        if not isinstance(samples, list) or len(samples) != n_samples:
            problems.append(
                "config_yaml.source_samples 数量必须与 H5 样本数一致",
            )
        else:
            for index, sample in enumerate(samples):
                if not isinstance(sample, dict):
                    problems.append(f"source_samples[{index}] 必须是字典")
                    continue
                if (not simulated or "sample_index" in sample) and sample.get("sample_index") != index:
                    problems.append(
                        f"source_samples[{index}].sample_index 应为 {index}",
                    )
                if not simulated or "id" in sample:
                    label = sample.get("id")
                    if not isinstance(label, str) or not label.strip():
                        problems.append(f"source_samples[{index}].id 不能为空，且必须是字符串")
                    elif labels is not None and labels[index] != label:
                        problems.append(f"acquisition_id[{index}] 与 source_samples[{index}].id 不一致")
                for key in (
                    "phantom_mode",
                    "phantom_source",
                    "iq_path",
                    "scan_path",
                    "phantom_path",
                    "gt_path",
                ):
                    if key not in sample:
                        problems.append(f"source_samples[{index}] 缺少 {key}")
                        continue
                    path = str(sample[key] or "")
                    if key in {"iq_path", "scan_path", "gt_path"} and not path:
                        problems.append(
                            f"source_samples[{index}].{key} 不能为空"
                        )
                    if (
                        key.endswith("_path")
                        and path
                        and Path(path).is_absolute()
                    ):
                        problems.append(
                            f"source_samples[{index}].{key} 必须是相对路径",
                        )
                mode = sample.get("phantom_mode")
                source = sample.get("phantom_source")
                if (
                    mode in ("contrast_speckle", "resolution_distortion")
                    and source in ("simulation", "experiments")
                ):
                    phantom_path = sample.get("phantom_path")
                    if (
                        not isinstance(phantom_path, str)
                        or not phantom_path.strip()
                    ):
                        problems.append(
                            f"source_samples[{index}].phantom_path 必须是非空字符串"
                        )
                    else:
                        picmus_root = (DATA_DIR / "PICMUS").resolve()
                        phantom_file = (picmus_root / phantom_path).resolve()
                        if not phantom_file.is_relative_to(picmus_root):
                            problems.append(
                                f"source_samples[{index}].phantom_path 必须指向 PICMUS 目录内文件: {phantom_path}"
                            )
                        elif not phantom_file.is_file():
                            problems.append(
                                f"source_samples[{index}].phantom_path 模体文件不存在: {phantom_path}"
                            )
                elif (mode, source) != ("in_vivo", "in_vivo"):
                    problems.append(
                        f"source_samples[{index}] 不支持的模体组合: mode={mode}, source={source}"
                    )
                expected_path_roles = {
                    **({"rf_path": "read_input"} if set(stored_inputs) & {"rf", "analytic_rf"} else {}),
                    "iq_path": "read_input",
                    "scan_path": "read_input",
                    "phantom_path": "reference_only_not_read",
                    "gt_path": (
                        "generated_not_read"
                        if str(sample.get("gt_path") or "").startswith(
                            "generated:"
                        )
                        else "read_input"
                    ),
                }
                if not simulated and sample.get("path_roles") != expected_path_roles:
                    problems.append(
                        f"source_samples[{index}].path_roles 未准确记录路径用途",
                    )
        convention = _config_mapping(
            config,
            "path_convention",
            "config_yaml.path_convention",
            problems,
        )
        if convention.get("type") != "relative":
            problems.append("config_yaml.path_convention.type 应为 relative")
        if convention.get("base") != "PICMUS_ROOT":
            problems.append("config_yaml.path_convention.base 应为 PICMUS_ROOT")

        check_reference_targets(hf, config, count, problems)

    for domain, options in stored_inputs.items():
        if domain not in domain_fields or not isinstance(options, dict):
            continue
        for field in domain_fields[domain]:
            if field not in hf:
                problems.append(f"{domain} 缺少 {field}")
            elif (not isinstance(hf[field], h5py.Dataset) or hf[field].ndim != 4
                  or hf[field].dtype.name != options.get("dtype") or hf[field].shape[0] != count):
                problems.append(f"{field} 类型或样本数与声明不一致")
        for index in range(count):
            try:
                loaded = load_input_from_h5(hf, index, domain)
                if loaded["real"].shape[-1] != int(hf["num_channels"][()]):
                    raise ValueError("通道数与 num_channels 不一致")
                length = loaded["real"].shape[1]
                for field in domain_fields[domain]:
                    if np.any(hf[field][index, :, length:, :] != 0):
                        raise ValueError(f"{field} 有效长度之后必须为零填充")
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                problems.append(f"{domain} 样本 {index}: {exc}")
                break
    for domain, fields in domain_fields.items():
        if domain not in stored_inputs and any(field in hf for field in fields):
            problems.append(f"{domain} 数据未在 storage.inputs 中声明")

    return ("通过" if not problems else "失败"), problems


def inspect_file(path: Path, *, show_config=False) -> bool:
    """Check one H5 and print its summary and field inventory."""
    print("=" * 88)
    label = f"{path.name}  ({path})"

    if not path.is_file():
        print(f"[FAIL] {label}")
        print("  File not found")
        print()
        return False

    reported = False
    try:
        with h5py.File(path, "r") as hf:
            status, problems = run_checks(hf)
            print(f"[{'PASS' if status == '通过' else 'FAIL'}] {label}")
            reported = True
            print("-" * 88)
            file_size = path.stat().st_size / 1024**2
            input_field = next((key for key in ("iq_i", "rf", "ar_i") if key in hf), "iq_i")
            input_shape = dataset_shape(hf, input_field)
            gt_algorithm = gt_domain = gt_path = None
            n_frames = input_shape[0] if input_shape else "?"
            gt_reference_fs = None
            decimation = None
            source = None
            config_dataset = hf.get("config_yaml")
            if isinstance(config_dataset, h5py.Dataset):
                try:
                    config = embedded_config(hf)
                    source = (config.get("provenance", {}) or {}).get("source_kind")
                    generation = config.get("generation", {}) or {}
                    ground_truth = generation.get("ground_truth", {}) or {}
                    gt_reference_fs = ground_truth.get("reference_sampling_frequency_hz")
                    gt_domain = ground_truth.get("signal_domain")
                    gt_algorithm = reference_label(ground_truth)
                    gt_path = main_reference_path(config)
                    decimation = (generation.get("input_iq", {}) or {}).get(
                        "decimation_factor"
                    )
                except (AttributeError, KeyError, TypeError, ValueError):
                    gt_reference_fs = None
                    decimation = None

            gt_shape = dataset_shape(hf, gt_path) if gt_path else None
            print(f"  Size   : {file_size:.2f} MiB    Frames : {n_frames}    Fields : {len(hf)}")
            print(f"  Source : {source or 'undeclared'}")
            for domain, key, fs_key in (("iq", "iq_i", "iq_fs"), ("rf", "rf", "rf_fs"), ("analytic_rf", "ar_i", "ar_fs")):
                field = hf.get(key)
                if isinstance(field, h5py.Dataset):
                    fs = format_frequency_mhz(scalar_float(hf, fs_key))
                    print(f"  Input  : {domain} {format_shape(field.shape)} @ {fs}")
            if "rf" in hf and "ar_i" not in hf and "ar_q" not in hf:
                print("  Input  : analytic_rf derived from /rf on read")
            target_shape = format_shape(gt_shape) if gt_shape else "not stored"
            print(f"  Target : {gt_domain or 'unknown'} {target_shape} @ {format_frequency_mhz(gt_reference_fs)} "
                  f"(decim={format_positive_integer(decimation)})")
            print(f"  Ref    : {gt_algorithm or 'undeclared'} | {gt_path or 'none'}")
            print("  Check  : all samples")

            field_rows = []
            keys = hf.keys()
            for key in keys:
                ds = hf[key]
                if not isinstance(ds, h5py.Dataset):
                    continue
                storage_bytes = dataset_storage_bytes(ds)
                row = (
                    key,
                    format_shape(ds.shape),
                    str(ds.dtype),
                    format_bytes(storage_bytes),
                    shorten_text(dataset_preview(ds).replace("\n", " | "), 56),
                )
                field_rows.append((storage_bytes, row))
            field_rows.sort(
                key=lambda item: (
                    {"h5_schema_version": 0, "config_yaml": 2}.get(item[1][0], 1),
                    -item[0],
                    item[1][0],
                ),
            )

            print()
            print("[FIELDS]")
            print_table(
                [row for _, row in field_rows],
                ("Field", "Shape", "Type", "Storage", "Range/example"),
            )

            if show_config and isinstance(config_dataset, h5py.Dataset):
                config_text = str(decode_value(config_dataset[()]))
                print()
                print("[CONFIG YAML]")
                print(config_text.rstrip())

            if problems:
                print()
                print("[ISSUES]")
                for item in problems:
                    print(f"  - {item}")
            print()

            return status == "通过"
    except (
        OSError,
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        RuntimeError,
        AttributeError,
        yaml.YAMLError,
    ) as exc:
        if not reported:
            print(f"[FAIL] {label}")
        print(f"[ERROR] {exc}")
        return False


def discover_default_files() -> list[Path]:
    """Execute discover default files."""
    return sorted(DATA_DIR.glob("*.h5"))


def format_frequency_mhz(value) -> str:
    if value is None:
        return "missing"
    if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
        return f"invalid: {value}"
    return f"{value / 1e6:.6g} MHz"


def format_positive_integer(value):
    if value is None:
        return "missing"
    if type(value) is not int or value < 1:
        return f"invalid: {value}"
    return value


def resolve_files(values: list[str] | None) -> list[Path]:
    """Execute resolve files."""
    if not values:
        return discover_default_files()
    return [Path(value).resolve() for value in values]


def main() -> None:
    """Run the command-line workflow."""
    parser = argparse.ArgumentParser(description="打包 H5 文件简洁体检。")
    parser.add_argument("files", nargs="*", help="H5 文件;默认检查 data/*.h5")
    parser.add_argument(
        "--log",
        default=None,
        help="日志路径;默认 data/logs/check_data_*.txt",
    )
    parser.add_argument("--no_log", "--no-log", action="store_true", help="只打印到命令行。")
    parser.add_argument("--show-config", action="store_true", help="显示完整的内嵌 YAML。")
    args = parser.parse_args()

    file_args = args.files
    files = resolve_files(file_args)
    if not files:
        raise SystemExit("未找到 H5 文件。请把 H5 放到 data/ 下,或显式传入路径。")

    log_path = None
    if args.no_log:
        results = [inspect_file(path, show_config=args.show_config) for path in files]
    else:
        log_path = Path(args.log) if args.log else default_log_path()
        log_path = log_path if log_path.is_absolute() else (ROOT / log_path).resolve()
        if any(path.resolve() == log_path.resolve() or
               (path.exists() and log_path.exists() and path.samefile(log_path)) for path in files):
            parser.error("日志路径不能与输入 H5 相同")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8", errors="replace") as f:
            old_stdout = sys.stdout
            sys.stdout = Tee(old_stdout, f)
            try:
                results = [inspect_file(path, show_config=args.show_config) for path in files]
                log(f"[LOG] path={log_path}")
            finally:
                sys.stdout = old_stdout

    passed_count = sum(results)
    failed_count = len(results) - passed_count
    log(
        f"[H5 CHECK SUMMARY] status={'passed' if failed_count == 0 else 'failed'} "
        f"| files={len(results)} | passed={passed_count} | failed={failed_count}",
        "SUCCESS" if failed_count == 0 else "ERROR",
        path=log_path,
    )
    if failed_count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
