"""Shared input and interaction helpers for beamforming workflows."""

from shared_core.paths import PROJECT_ROOT
from shared_core.scene_config import scene_sample_index, validate_scene_ids
import argparse
from pathlib import Path

import numpy as np
import yaml

from algorithms.shared_core.registry import SUPPORTED_ALGORITHMS, algorithm_metadata
from evaluation.context import load_picmus_context
from shared_core.cli_logging import emit
from shared_core.paths import relative_path, resolved_project_path as _resolved_project_path

from shared_core.data import inspect_h5
from tools.shared.interactive import BackCommandError, ask_choice, ask_text

SAMPLE_HELP = "一个 H5 里可以有多个样本。样本编号就是选择第几帧/第几个场景来成像。"

ROOT = PROJECT_ROOT

DATA_DIR = ROOT / "data"

STANDARD_SCENE_IDS = (
    "simulation_contrast_speckle",
    "simulation_resolution_distortion",
    "experiments_contrast_speckle",
    "experiments_resolution_distortion",
)
RESOLUTION_SCENE_SOURCES = {
    "simulation_resolution_distortion": "simulation",
    "experiments_resolution_distortion": "experiments",
}
SCENE_LABELS = {
    "simulation_contrast_speckle": "Sim. contrast",
    "simulation_resolution_distortion": "Sim. resolution",
    "experiments_contrast_speckle": "Exp. contrast",
    "experiments_resolution_distortion": "Exp. resolution",
}


CATEGORICAL_PARAM_CHOICES = {
    "aperture_mode": ("discrete", "geometry"),
    "signal_domain": ("rf", "analytic_rf", "iq"),
    "mv_axis": ("rx", "tx", "joint"),
    "window": ("rect", "tukey", "hann", "hamming", "blackman", "kaiser"),
    "interp": (
        "nearest",
        "linear",
        "cubic",
        "catmull_rom",
        "quintic",
        "farrow",
        "sinc",
    ),
}





ALGORITHMS = {
    name: algorithm_metadata(name).get("description")
    or algorithm_metadata(name).get("display_name")
    or name.upper()
    for name in SUPPORTED_ALGORITHMS
}


def print_title(text):
    print()
    emit(None, "info", text)





























def relative_to_root(path):
    """Execute relative to root."""
    return Path(relative_path(Path(path).resolve(), ROOT))


def list_h5_files():
    """Execute list h5 files."""
    paths = sorted(DATA_DIR.rglob("*.h5"))
    return [p for p in paths if p.is_file()]





def sample_can_be_evaluated(h5_path, sample_idx, *, signal_domain=None):
    context = load_picmus_context(h5_path, sample_idx, signal_domain=signal_domain)
    return context is not None and context["meta"]["has_gt"]





def choose_h5():
    """Execute choose h5."""
    paths = list_h5_files()
    if paths:
        options = []
        for path in paths:
            rel = relative_to_root(path)
            try:
                info = inspect_h5(path)
                desc = f"{rel}  | 样本 {info['n']},角度 {info['a']},T={info['t']},通道={info['c']},GT={info['gt']}"
            except (
                OSError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
                yaml.YAMLError,
            ) as exc:
                desc = f"{rel}  | 无法读取:{exc}"
            options.append((str(path), desc))
        options.append(("manual", "手动输入 H5 路径"))
        choice = ask_choice("请选择要成像的 H5 文件", options, default_index=0)
        if choice != "manual":
            return Path(choice)
    while True:
        raw = ask_text("请输入 H5 路径")
        path = Path(raw.strip('"').strip("'"))
        if not path.is_absolute():
            path = ROOT / path
        if path.is_file():
            return path
        print("文件不存在,请重新输入。")


def choose_sample(path, teaching=True):
    """Execute choose sample."""
    info = inspect_h5(path)
    if teaching:
        print(f"\n说明:{SAMPLE_HELP}")
    print("\n这个 H5 的基本信息:")
    print(f"  样本数: {info['n']}")
    print(f"  输入形状: [N={info['n']}, A={info['a']}, T={info['t']}, C={info['c']}]")
    print(f"  可选信号域: {', '.join(info['domains'])}")
    if teaching:
        print("  形状说明: N=样本数,A=角度数,T=时间采样点,C=阵元/通道数")
    print(f"  H5 角度数: {info['angles']}")
    if info["fs"] is not None:
        print(f"  fs: {info['fs'] / 1e6:.3f} MHz")
    if info["fc"] is not None:
        print(f"  fc: {info['fc'] / 1e6:.3f} MHz")
    print(f"  GT: {info['gt_label']}")

    if info["n"] <= 20:
        options = []
        for idx, name in enumerate(info["names"]):
            options.append((idx, f"{idx}: {name}"))
        return int(ask_choice("请选择样本编号", options, default_index=0))

    preview_count = 5
    print("\n样本较多，以下仅显示首尾预览:")
    for idx, name in list(enumerate(info["names"][:preview_count])) + list(
        enumerate(info["names"][-preview_count:], info["n"] - preview_count),
    ):
        print(f"  {idx}: {name}")
    print("输入 0 起始的样本编号，或输入样本名/名称片段（直接回车选 0）。")
    while True:
        raw = ask_text("请选择样本", default="0")
        if raw.isdigit() and 0 <= int(raw) < info["n"]:
            return int(raw)
        matched = [
            (idx, name)
            for idx, name in enumerate(info["names"])
            if raw.lower() in name.lower()
        ]
        if len(matched) == 1:
            idx, name = matched[0]
            print(f"已匹配: {idx}: {name}")
            return idx
        if matched:
            print("匹配到多个样本，请输入更精确的名称或编号:")
            for idx, name in matched[:20]:
                print(f"  {idx}: {name}")
            if len(matched) > 20:
                print(f"  …其余 {len(matched) - 20} 个结果未显示")
        else:
            print(f"未找到样本 {raw!r}，请重新输入。")


def load_base_config():
    """Load base config."""
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    if not isinstance(config, dict):
        raise ValueError("config.yaml 顶层必须是映射")
    return config


def run_steps(steps):
    """Execute run steps."""

    def execute_step(step):
        """Execute execute step."""
        try:
            step()
            return True
        except BackCommandError:
            return False

    index = 0
    while index < len(steps):
        if execute_step(steps[index]):
            index += 1
        elif index == 0:
            print("已经是第一步,输入 q 可退出。")
        else:
            index -= 1
            print("\n已返回上一步。")


def resolve_project_path(path):
    return _resolved_project_path(path, ROOT)


def load_config(path):
    from shared_core.scene_config import load_config as _load_scene_config

    config = _load_scene_config(resolve_project_path(path))
    if not config.get("scenes"):
        raise ValueError("场景配置必须包含 scenes 列表。")
    return config


def load_scenes(config_path, scene_ids, *, sources=None):
    config = load_config(config_path)
    scenes = config.get("scenes")
    ids = validate_scene_ids(scenes)
    by_id = dict(zip(ids, scenes, strict=True))
    missing = [scene_id for scene_id in scene_ids if scene_id not in by_id]
    if missing:
        kind = "resolution" if sources is not None else "standard"
        raise ValueError(f"config.yaml is missing {kind} scenes: {missing}")
    selected = []
    for scene_id in scene_ids:
        scene = by_id[scene_id]
        sample_idx = scene_sample_index(scene)
        data_path = resolve_project_path(scene["h5_path"])
        if not data_path.is_file():
            raise FileNotFoundError(f"{scene_id}: H5 file not found: {data_path}")
        item = {"id": scene_id, "h5_path": data_path, "sample_idx": sample_idx}
        if sources is not None:
            item["expected_source"] = sources[scene_id]
        selected.append(item)
    return selected


DEFAULT_SCENE = "simulation_contrast_speckle"

def parse_float_list(text: str) -> list[float]:
    try:
        values = [float(value.strip()) for value in text.split(",") if value.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("请输入逗号分隔的数字") from error
    if not values or not np.isfinite(values).all():
        raise argparse.ArgumentTypeError("列表不能为空，且所有值必须为有限数")
    return values

def parse_int_list(text: str) -> list[int]:
    try:
        values = [int(value.strip()) for value in text.split(",") if value.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("请输入逗号分隔的整数") from error
    if not values or any(value < 2 for value in values):
        raise argparse.ArgumentTypeError("像素数列表不能为空，且每个值至少为 2")
    return values

def configured_scene(config_path: Path, scene_id: str) -> tuple[Path, int]:
    with resolve_project_path(config_path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    scenes = config.get("scenes")
    if not isinstance(scenes, list):
        raise ValueError("config.yaml 必须包含 scenes 列表")
    matches = [scene for scene in scenes if isinstance(scene, dict) and scene.get("id") == scene_id]
    if len(matches) != 1:
        raise ValueError(f"config.yaml 中必须恰好包含场景 {scene_id!r}")
    scene = matches[0]
    return resolve_project_path(Path(scene["h5_path"])), scene_sample_index(scene) + 1
