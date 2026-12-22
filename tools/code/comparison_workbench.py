import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from shared_core.cli_logging import PromptBack, PromptCancelled, ask, choice, number
from tools.shared.interactive import path_input
from shared_core.cli_logging import emit
from tools.shared.interactive import BackCommandError, ExitCommandError


def _run_grid_scan():
    from tools.code import rebeamform_invivo_grid as scan
    from tools.shared.interactive import ROOT
    from tools.shared.workflow_common import DEFAULT_SCENE, STANDARD_SCENE_IDS, configured_scene, parse_float_list, parse_int_list
    from shared_core.data import inspect_h5

    default_scene = DEFAULT_SCENE
    source = choice(
        "DAS 网格扫描数据源",
        [("config", "从 config.yaml 选择标准场景"), ("file", "指定 H5 文件")],
    )
    argv = []
    if source == "config":
        scenes = [(scene, scene.replace("_", " ")) for scene in STANDARD_SCENE_IDS]
        scene = choice(
            "选择场景",
            scenes,
            next((i for i, item in enumerate(STANDARD_SCENE_IDS) if item == default_scene), 0),
        )
        data_path, default_frame = configured_scene(ROOT / "config.yaml", scene)
        argv += ["--scene", scene]
    else:
        data_path = path_input("拖入 H5 文件", kind="file")
        default_frame = 1
        argv += ["--data", str(data_path)]

    info = inspect_h5(data_path)
    frame = number(
        f"H5 帧号（1–{info['n']}）",
        min(default_frame, info["n"]),
        int,
        lambda value: 1 <= value <= info["n"],
    )
    domain = choice(
        "DAS 输入信号域",
        [("iq", "IQ"), ("rf", "实 RF"), ("analytic_rf", "解析 RF")],
    )
    device = choice(
        "计算设备", [("auto", "自动（默认）"), ("cuda", "CUDA"), ("cpu", "CPU")]
    )
    argv += ["--frame", str(frame), "--signal-domain", domain, "--device", device]

    optional_lists = (
        ("--widths-mm", "横向视野宽度（mm，逗号分隔；留空保持原范围）", parse_float_list),
        ("--depth-lengths-mm", "深度长度（mm，逗号分隔；留空保持原范围）", parse_float_list),
        ("--width-pixels", "横向像素数（逗号分隔；留空保持原采样间距）", parse_int_list),
        ("--depth-pixels", "深度像素数（逗号分隔；留空保持原采样间距）", parse_int_list),
    )
    for option, prompt, parser in optional_lists:
        while True:
            raw = ask(prompt)
            if not raw:
                break
            try:
                parser(raw)
            except argparse.ArgumentTypeError as error:
                emit(None, "warning", str(error))
                continue
            argv.extend([option, raw])
            break
    scan.main(argv)


def _run_grid_comparison():
    from tools.code.compare_rf_iq_grid import main

    main()


def _run_multi_scene_comparison():
    from tools.code.compare_interpolation import main

    main()


def _run_rf_iq_diagnostic():
    from tools.shared.interactive import run_registered_tool

    run_registered_tool("compare_rf_iq.py")


def main():
    modes = (
        ("grid", "单样本：IQ / RF / 解析 RF × 插值 × 深度网格"),
        ("multi_scene", "多场景：信号域 × 插值组合评测"),
        ("rf_iq", "原始 RF、解析 RF、IQ 与 STFT 诊断"),
        ("das_grid", "DAS 视野与输出像素扫描"),
    )
    handlers = {
        "grid": _run_grid_comparison,
        "multi_scene": _run_multi_scene_comparison,
        "rf_iq": _run_rf_iq_diagnostic,
        "das_grid": _run_grid_scan,
    }
    while True:
        try:
            selected = choice("成像对比工作台", modes, default=None, allow_back=True)
        except (PromptBack, PromptCancelled):
            return
        try:
            handlers[selected]()
        except (PromptBack, BackCommandError):
            emit(None, "info", "status=returned_to_comparison_workbench")
        except (PromptCancelled, ExitCommandError):
            return


if __name__ == "__main__":
    main()
