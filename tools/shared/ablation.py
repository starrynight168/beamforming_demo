"""Shared ablation execution and result handling."""

import json
import math
import shutil
import subprocess
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import numpy as np
import h5py
import yaml
from shared_core.h5_metadata import ground_truth_label
from algorithms.shared_core.registry import (
    algorithm_depth_sampling_mode,
    algorithm_metadata,
)
from algorithms.shared_core.runtime import (
    COMMON_PARAMS,
    merge_common_params,
    method_parameter_defaults,
    result_cache_signature,
    validate_cached_outputs,
)
from evaluation.context import load_picmus_context
from tools.shared.workflow_common import relative_to_root
from shared_core.plot_style import DIAGNOSTIC, apply_style, draw_bmode, save_figure
from shared_core.cli_logging import emit
from tools.shared.run_output import run_process
from shared_core.io_utils import write_csv
import matplotlib.pyplot as plt
from shared_core.paths import resolved_project_path
from tools.shared.workflow_common import ROOT


PARAM_VALUE_LABELS = {
    "select_angles": "angles",
    "f_number": "fnumber",
    "dynamic_aperture": "dynamic_aperture",
    "dr": "dr",
    "tgc": "tgc",
    "tgc_alpha": "tgc_alpha",
    "window": "window",
    "interp": "interp",
    "aperture_mode": "aperture",
    "tx_subarray_ratio": "txsub",
    "gcf_tx_low_bins": "gcf_tx",
}

def safe_name(value):
    """Execute safe name."""
    text = str(value).strip().replace("\\", "_").replace("/", "_").replace(" ", "")
    return text.replace(",", "_")

def value_scene_id(param_name, value):
    """Execute value scene id."""
    prefix = PARAM_VALUE_LABELS.get(param_name, param_name)
    return f"{prefix}{safe_name(value)}"

def validate_available_signal_domains(values, available_domains):
    unsupported = sorted(set(values) - set(available_domains))
    if unsupported:
        raise ValueError(
            f"当前 H5 不支持 signal_domain: {', '.join(unsupported)}；"
            f"可用域为 {', '.join(available_domains)}。"
        )
    return values

def build_config(
    base_config,
    h5_path,
    sample_idx,
    algorithm,
    scope,
    param_name,
    value,
    scene_id,
):
    """Build config."""
    config = deepcopy(base_config)
    config["algorithms"] = [algorithm]
    config["scenes"] = [
        {
            "id": scene_id,
            "h5_path": str(relative_to_root(h5_path)).replace("\\", "/"),
            "sample_idx": int(sample_idx),
        },
    ]
    if scope == "global":
        config.setdefault("params", {})[param_name] = value
        method_params = (config.get("algorithm_params") or {}).get(algorithm)
        if isinstance(method_params, dict):
            normalized = param_name.replace("-", "_")
            for key in [k for k in method_params if k.replace("-", "_") == normalized]:
                method_params.pop(key, None)
    else:
        config.setdefault("algorithm_params", {}).setdefault(algorithm, {})[
            param_name
        ] = value
    return config

def save_config(config, out_dir, param_name, value):
    """Save config."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{value_scene_id(param_name, value)}.yaml"
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)
    return path

def can_reuse_flat_result(config_path, scene_dir, algorithm):
    """Return whether the existing scene result matches the requested config."""
    output_path = scene_dir / f"{algorithm}.npy"
    params_path = scene_dir / "params.json"
    if not output_path.exists() or not params_path.exists():
        return False
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    try:
        with open(params_path, encoding="utf-8") as f:
            actual = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(actual, dict):
        return False
    method_defaults = method_parameter_defaults(algorithm)
    defaults = COMMON_PARAMS | method_defaults
    expected = method_defaults | merge_common_params(config)
    method_params = (config.get("algorithm_params", {}) or {}).get(algorithm, {}) or {}
    expected.update({name.replace("-", "_"): value for name, value in method_params.items()})
    domain = expected.get("signal_domain", actual.get("signal_domain", "iq"))
    if algorithm_metadata(algorithm).get("supports_depth_subdivisions"):
        mode = algorithm_depth_sampling_mode(algorithm, domain, expected)
        if actual.get("depth_sampling", {}).get("configured_subdivisions") != mode:
            return False
    expected.pop("depth_subdivisions_by_domain", None)
    if "select_angles" in expected and expected["select_angles"] is not None:
        expected["select_angles"] = str(expected["select_angles"])
    scene = (config.get("scenes", []) or [{}])[0]
    expected["h5_path"] = str(resolved_project_path(scene.get("h5_path", ""), ROOT))
    expected["h5_sample_idx"] = int(scene.get("sample_idx", 0))
    expected["method"] = algorithm
    h5_path = resolved_project_path(scene.get("h5_path", ""), ROOT)
    expected["cache_signature"] = result_cache_signature(
        h5_path,
        algorithm,
        method_params,
    )
    if not all(
        (
            actual.get(name, defaults[name])
            if name in defaults and name not in actual
            else actual.get(name)
        )
        == value
        for name, value in expected.items()
    ):
        return False
    try:
        validate_cached_outputs(output_path, h5_path, save_envelope=expected.get("save_envelope", False))
    except (OSError, EOFError, ValueError, TypeError, KeyError, FloatingPointError):
        return False
    return True

def run_one(config_path, scene_id, output_root, keep_existing):
    """Run one scene, reusing a matching result when requested."""
    scene_dir = Path(output_root) / scene_id
    algorithm = (
        yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    ).get(
        "algorithms",
        [""],
    )[0]
    if keep_existing and can_reuse_flat_result(config_path, scene_dir, algorithm):
        emit(scene_dir, "info", f"[CACHE] action=reuse | file={scene_dir / f'{algorithm}.npy'}")
        return 0, []

    cmd = [
        sys.executable,
        str(ROOT / "run_one.py"),
        "--config",
        str(config_path),
        "--scene",
        scene_id,
        "--output_root",
        str(output_root),
    ]
    # 消融统一在根目录完成一次多方法评估,子目录只负责重建。
    cmd.append("--no_evaluate")
    if keep_existing:
        cmd.append("--keep_existing")

    scene_dir.mkdir(parents=True, exist_ok=True)
    emit(scene_dir, "run", f"[SCENE] id={scene_id}")
    emit(scene_dir, "run", subprocess.list2cmdline(cmd))
    return run_process(cmd, ROOT, scene_dir), cmd

def method_output_path(scene_dir, algorithm, suffix):
    return scene_dir / f"{algorithm}.{suffix}"

def _backup_flatten_target(path: Path, backup_root: Path) -> None:
    backup_root.mkdir(parents=True, exist_ok=True)
    target = backup_root / path.name
    suffix = 1
    while target.exists():
        target = backup_root / f"{path.name}.{suffix}"
        suffix += 1
    shutil.move(str(path), str(target))

def flatten_ablation_result(scene_dir, algorithm):
    """Move per-algorithm results into the scene directory and back up conflicts."""
    method_dir = scene_dir / algorithm
    if not method_dir.exists():
        return
    backup_root = None

    def backup_existing(path: Path) -> None:
        nonlocal backup_root
        if backup_root is None:
            backup_root = (
                scene_dir
                / "_flatten_backup"
                / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            )
        _backup_flatten_target(path, backup_root)

    for source in method_dir.iterdir():
        target = scene_dir / source.name
        if target.exists():
            backup_existing(target)
        shutil.move(str(source), str(target))
    method_dir.rmdir()
    individual_dir = scene_dir / "individual_images"
    gt_source = individual_dir / "ground_truth.png"
    gt_target = scene_dir / "ground_truth.png"
    if individual_dir.is_dir() and gt_target.exists():
        backup_existing(gt_target)
    if gt_source.exists():
        shutil.move(str(gt_source), str(gt_target))
    for name in ("comparison.npy", "comparison.png", "run_params.json", "run.log"):
        path = scene_dir / name
        if path.exists():
            backup_existing(path)
    for name in ("metrics", "individual_images"):
        path = scene_dir / name
        if path.exists():
            backup_existing(path)

def preserve_ground_truth(scene_dir, out_dir):
    """Keep one GT panel before per-value comparison files are flattened away."""
    target = out_dir / "data" / "ground_truth.npy"
    comparison_path = scene_dir / "comparison.npy"
    if not comparison_path.exists():
        return None
    comparison = np.load(comparison_path, mmap_mode="r")
    if comparison.ndim != 3 or comparison.shape[0] < 2:
        if comparison.ndim == 3 and comparison.shape[0] == 1:
            target.unlink(missing_ok=True)
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    np.save(target, np.asarray(comparison[0], dtype=np.float32))
    return target

def write_summary(rows, out_path):
    """Execute write summary."""
    fields = ["index", "parameter", "value", "scene_id", "status", "result_dir"]
    return write_csv(
        out_path,
        ({name: row.get(name, "") for name in fields} for row in rows),
        fields,
    )

def save_ablation_overview(rows, out_dir, algorithm, param_name):
    """Save ablation overview."""
    images = []
    titles = []
    display_drs = []
    gt_path = out_dir / "data" / "ground_truth.npy"
    gt_image = None
    if param_name != "signal_domain" and gt_path.is_file():
        gt_image = np.load(gt_path).astype(np.float32)
    gt_dr = 60.0
    gt_title = "GT"
    for row in rows:
        if row["status"] != "ok":
            continue
        scene_dir = Path(row["result_dir"])
        row_dr = 60.0
        config_path = out_dir / "configs" / f"{row['scene_id']}.yaml"
        if config_path.exists():
            with open(config_path, encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            row_dr = float((cfg.get("params", {}) or {}).get("dr", row_dr))
        method_path = method_output_path(scene_dir, algorithm, "npy")
        if not method_path.exists():
            continue
        if gt_image is not None and not images:
            gt_dr = row_dr
            if config_path.exists():
                scene = cfg["scenes"][0]
                domain = (cfg.get("params") or {}).get("signal_domain", "iq")
                with h5py.File(resolved_project_path(scene["h5_path"], ROOT), "r") as hf:
                    gt_title = ground_truth_label(hf, domain)
        images.append(np.load(method_path).astype(np.float32))
        titles.append(f"{param_name}={row['value']}")
        display_drs.append(row_dr)

    if not images:
        return None
    if gt_image is not None:
        images = [gt_image, *images]
        titles = [gt_title, *titles]
        display_drs = [gt_dr, *display_drs]

    stack = np.stack(images, axis=0)
    data_dir = out_dir / "data"
    figure_dir = out_dir / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    np.save(data_dir / "ablation_comparison.npy", stack)

    n_images = len(images)
    cols = min(4, n_images)
    rows_count = math.ceil(n_images / cols)
    apply_style(DIAGNOSTIC)
    fig, axes = plt.subplots(
        rows_count,
        cols,
        figsize=(3.4 * cols, 4.0 * rows_count),
        dpi=300,
        squeeze=False,
        constrained_layout=True,
    )
    for idx, (image, title, image_dr) in enumerate(
        zip(images, titles, display_drs, strict=True),
    ):
        ax = axes[idx // cols][idx % cols]
        draw_bmode(ax, image, None, image_dr)
        ax.set_title(title)
        ax.axis("off")
    for idx in range(n_images, rows_count * cols):
        axes[idx // cols][idx % cols].axis("off")
    path = figure_dir / "ablation_comparison.png"
    save_figure(fig, path, profile=DIAGNOSTIC)
    return path

def run_ablation_evaluation(
    rows, out_dir, h5_path, sample_idx, algorithm, has_gt, dr, signal_domain
):
    """Execute run ablation evaluation."""
    if not has_gt:
        return None
    if any(
        row["status"] == "ok" and row["parameter"] in {"dr", "signal_domain"}
        for row in rows
    ):
        return None
    comparison_path = out_dir / "data" / "ablation_comparison.npy"
    if not comparison_path.exists():
        return None
    valid_rows = [
        row
        for row in rows
        if row["status"] == "ok"
        and method_output_path(Path(row["result_dir"]), algorithm, "npy").is_file()
    ]
    if not valid_rows:
        return None
    comparison = np.load(comparison_path, mmap_mode="r")
    has_ground_truth = (out_dir / "data" / "ground_truth.npy").is_file()
    expected_panels = len(valid_rows) + int(has_ground_truth)
    if comparison.ndim != 3 or comparison.shape[0] != expected_panels:
        raise ValueError(
            "消融图像数量与成功运行及参考图数量不一致: "
            f"images={comparison.shape[0] if comparison.ndim else 0}, "
            f"expected={expected_panels}"
        )
    if load_picmus_context(h5_path, sample_idx, signal_domain=signal_domain) is None:
        return None
    method_ids = [f"ablation_{row['index']:02d}" for row in valid_rows]
    method_labels = [f"{row['parameter']}={row['value']}" for row in valid_rows]
    metrics_dir = out_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    from algorithms.shared_core.registry import SUPPORTED_ALGORITHMS, rf_envelope_grid

    rf_grids = {alg: grid for alg in SUPPORTED_ALGORITHMS if (grid := rf_envelope_grid(alg)) is not None}
    evaluate_cmd = [
        sys.executable,
        "-m",
        "evaluation.evaluate",
        "--comparison_npy",
        str(comparison_path),
        "--h5_path",
        str(h5_path),
        "--h5_sample_idx",
        str(sample_idx),
        "--dr",
        str(dr),
        "--methods",
        ",".join(method_ids),
        "--method_labels",
        ",".join(method_labels),
        "--out_dir",
        str(metrics_dir),
        "--phantom_mode",
        "auto",
        "--phantom_source",
        "auto",
        "--signal_domain",
        str(signal_domain),
    ]
    if rf_grids:
        evaluate_cmd.extend(["--rf_envelope_grid_json", json.dumps(rf_grids)])
    if run_process(evaluate_cmd, ROOT, out_dir) != 0:
        raise RuntimeError("消融统一评估失败")
    plot_cmd = [
        sys.executable,
        "-m",
        "evaluation.plot_metrics",
        "--metrics_dir",
        str(metrics_dir),
    ]
    if run_process(plot_cmd, ROOT, out_dir) != 0:
        raise RuntimeError("消融统一指标绘图失败")
    figure_dir = out_dir / "figures" / "metrics"
    for source in metrics_dir.glob("*.png"):
        figure_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, figure_dir / source.name)
    return metrics_dir

def collect_ablation_individual_images(rows, out_dir, algorithm, param_name):
    """Execute collect ablation individual images."""
    output_dir = out_dir / "figures" / "individual_images"
    copied = 0
    copied_gt = False
    for row in rows:
        if row["status"] != "ok":
            continue
        scene_dir = Path(row["result_dir"])
        source = method_output_path(scene_dir, algorithm, "png")
        if not source.exists():
            continue
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = (
            f"{row['index']:02d}_{param_name}_{safe_name(row['value'])}_{algorithm}.png"
        )
        shutil.copy2(source, output_dir / filename)
        copied += 1

        gt_source = scene_dir / "ground_truth.png"
        if param_name == "signal_domain":
            gt_target = output_dir / f"{row['index']:02d}_{param_name}_{safe_name(row['value'])}_ground_truth.png"
            if gt_source.is_file():
                shutil.copy2(gt_source, gt_target)
            else:
                gt_target.unlink(missing_ok=True)
        elif not copied_gt and gt_source.is_file():
            shutil.copy2(gt_source, output_dir / "ground_truth.png")
            copied_gt = True
    if param_name != "signal_domain" and copied and not copied_gt:
        (output_dir / "ground_truth.png").unlink(missing_ok=True)
    return output_dir if copied else None
