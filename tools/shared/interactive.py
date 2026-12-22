from shared_core.paths import PROJECT_ROOT
import subprocess
import sys
from datetime import datetime
from importlib import import_module
from pathlib import Path

from shared_core.cli_logging import PromptBack, PromptCancelled, ask, choice, emit, number
from tools.shared.run_output import DEFAULT_OUTPUT_ROOT, run_process

ROOT = PROJECT_ROOT


def path_input(prompt, default=None, kind="file"):
    while True:
        raw = ask(prompt, default).strip().strip('"').strip("'")
        if not raw:
            print("请输入路径。")
            continue
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = ROOT / path
        if kind == "output" or (kind == "file" and path.is_file()) or (kind == "dir" and path.is_dir()) or (kind == "either" and path.exists()):
            return path.resolve()
        print("路径不存在或类型不正确，请重新输入。")


def sample_input(h5_path):
    import h5py
    from shared_core.h5_metadata import require_h5_schema

    from shared_core.h5_metadata import embedded_config

    with h5py.File(h5_path, "r") as f:
        require_h5_schema(f)
        config = embedded_config(f)
        inputs = config["generation"]["storage"]["inputs"]
        domain = next((name for name in ("iq", "analytic_rf", "rf") if name in inputs), None)
        if domain is None:
            raise ValueError("H5 未声明已保存的输入域。")
        field = {"iq": "iq_i", "analytic_rf": "ar_i", "rf": "rf"}[domain]
        count = f[field].shape[0]
        print(f"H5 共 {count} 帧，输入范围 0–{count - 1}。")
        selected = number("样本序号", 0, int, lambda value: 0 <= value < count)
        if "acquisition_id" in f:
            item = f["acquisition_id"][selected]
            print("样本:", item.decode("utf-8") if isinstance(item, bytes) else item)
        return selected


def output_input(default_name):
    default = DEFAULT_OUTPUT_ROOT / default_name / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return path_input("输出目录，可拖入文件夹或直接回车", default, "output")


def run(script, args):
    command = [sys.executable, "-m", f"tools.code.{Path(script).stem}", *map(str, args)]
    emit(None, "run", subprocess.list2cmdline(command))
    return_code = run_process(command, ROOT, None)
    if return_code:
        emit(None, "error", f"exit_code={return_code}")
        raise SystemExit(return_code)
    emit(None, "done", "status=completed")


def ask_field(field, state):
    key, label, kind, default = field
    if kind == "file":
        return key, path_input(f"拖入{label}", default, "file")
    if kind == "text":
        return key, ask(label, default)
    if kind == "rf_source":
        inferred = ROOT / "data/EPFL" / state["h5_path"].stem
        path = path_input(f"拖入{label}", inferred if inferred.is_dir() else None, "either")
        if path.is_file() and path.suffix.lower() != ".npz":
            raise ValueError("原始 RF 文件必须为 NPZ。")
        return ("rf_path" if path.is_file() else "rf_root"), path
    if kind == "settings":
        path = path_input(f"拖入{label}", default, "dir")
        for name in ("steering_angles.npy", "time_axis.npy"):
            if not (path / name).is_file():
                raise ValueError(f"settings 文件夹缺少 {name}")
        return key, path
    if kind in {"choice", "flag"}:
        return key, choice(label, default)
    rules = {
        "positive": (float, lambda v: v > 0),
        "nonnegative": (float, lambda v: v >= 0),
        "ratio": (float, lambda v: 0 < v <= 1),
        "positive_int": (int, lambda v: v > 0),
        "odd": (int, lambda v: v > 0 and v % 2 == 1),
        "even_ge_8": (int, lambda v: v >= 8 and v % 2 == 0),
    }
    cast, valid = rules[kind]
    return key, number(label, default, cast, valid)


def run_tool(spec):
    emit(None, "prepare", f"{spec['name']}；输入 q 返回总菜单。")
    h5_path = path_input("拖入 H5 文件")
    sample = sample_input(h5_path)
    state = {"h5_path": h5_path, "sample_idx": sample}
    args = [f"--{spec.get('h5_argument', 'h5-path')}", h5_path,
            f"--{spec.get('sample_argument', 'sample-idx')}", sample]
    for field in spec["basic"]:
        key, value = ask_field(field, state)
        state[key] = value
        args += [f"--{key.replace('_', '-')}", value]
    if choice("参数设置", [(False, "使用默认值"), (True, "手动设置")]):
        for field in spec["advanced"]:
            key, value = ask_field(field, state)
            state[key] = value
            if field[2] == "flag":
                if value:
                    args.append(f"--{key.replace('_', '-')}")
            else:
                args += [f"--{key.replace('_', '-')}", value]
    output = output_input(spec["output_name"])
    args += [f"--{spec.get('output_argument', 'output-dir')}", output]
    run(spec["script"], args)
    result = output if spec.get("direct_output") else output / f"{h5_path.stem}_sample_{sample}"
    emit(result, "done", f"output={result}")


def run_registered_tool(script):
    from tools.shared.registry import TOOLS, WORKBENCH_TOOLS

    spec = next(
        spec for spec in (*TOOLS, *WORKBENCH_TOOLS) if spec["script"] == script
    )
    if spec.get("mode") == "point_targets":
        h5_path = path_input("拖入点靶 H5 文件", ROOT / "data/point_targets.h5")
        output_dir = output_input("point_target_metrics")
        run(script, ["--h5-path", h5_path, "--output-dir", output_dir])
        return
    if spec.get("mode") == "native":
        import_module(spec["entry"]).main()
        return
    run_tool(spec)


class BackCommandError(PromptBack):
    """Represent BackCommandError."""


class ExitCommandError(PromptCancelled):
    """Represent ExitCommandError."""


def handle_nav_command(value):
    """Execute handle nav command."""
    low = value.strip().lower()
    if low in ("b", "back", "上一步", "返回"):
        raise BackCommandError
    if low in ("q", "quit", "exit", "退出"):
        raise ExitCommandError


def read_line(prompt):
    """Read line."""
    try:
        return input(prompt)
    except EOFError:
        print()
        raise SystemExit("输入已结束,向导退出。") from None


def ask_text(prompt, default=None):
    """Execute ask text."""
    suffix = f"(默认:{default})" if default not in (None, "") else ""
    value = read_line(f"{prompt}{suffix}: ").strip()
    handle_nav_command(value)
    if value == "" and default is not None:
        return str(default)
    return value


def ask_yes_no(prompt, default=True):
    """Execute ask yes no."""
    default_text = "Y/n" if default else "y/N"
    while True:
        value = read_line(f"{prompt} [{default_text}]: ").strip().lower()
        handle_nav_command(value)
        if value == "":
            return default
        if value in ("y", "yes", "是", "1"):
            return True
        if value in ("n", "no", "否", "0"):
            return False
        print("请输入 y 或 n。")


def ask_choice(prompt, options, default_index=0):
    """Execute ask choice."""
    if not options:
        raise ValueError("没有可选项。")
    print(f"\n{prompt}")
    for idx, (_, desc) in enumerate(options, 1):
        default_mark = "  ← 默认" if idx - 1 == default_index else ""
        print(f"  {idx}. {desc}{default_mark}")
    while True:
        raw = read_line("请输入序号: ").strip()
        handle_nav_command(raw)
        if raw == "":
            return options[default_index][0]
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1][0]
        for key, _ in options:
            if isinstance(key, str) and raw.lower() == key.lower():
                return key
        print("序号不合法,请重新输入。")


def configured_choice_index(options, value, setting_name):
    for index, (key, _) in enumerate(options):
        if key == value:
            return index
    raise ValueError(f"{setting_name} 配置值不受支持: {value}")


def ask_multi_choice(prompt, options, default_keys):
    """Execute ask multi choice."""
    option_keys = {key for key, _ in options}
    if (
        not isinstance(default_keys, (list, tuple))
        or not default_keys
        or any(not isinstance(key, str) for key in default_keys)
        or len(default_keys) != len(set(default_keys))
        or any(key not in option_keys for key in default_keys)
    ):
        raise ValueError("config.algorithms 必须是非空且仅含支持算法的列表")
    print(f"\n{prompt}")
    for idx, (key, desc) in enumerate(options, 1):
        print(f"  {idx}. {key:<7} {desc}")
    default_text = ",".join(default_keys)
    while True:
        raw = read_line(
            f"请输入序号或名称,多个用逗号分隔(默认:{default_text}): ",
        ).strip()
        handle_nav_command(raw)
        if raw == "":
            return default_keys
        selected = []
        ok = True
        for item in raw.split(","):
            token = item.strip().lower()
            if not token:
                continue
            if token.isdigit() and 1 <= int(token) <= len(options):
                selected.append(options[int(token) - 1][0])
            elif token in dict(options):
                selected.append(token)
            else:
                ok = False
                print(f"无法识别:{item}")
                break
        if ok and selected:
            if len(selected) != len(set(selected)):
                print("算法列表包含重复项,请重新选择。")
                continue
            return selected
        print("请选择至少一个合法算法。")
