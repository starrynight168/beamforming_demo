import subprocess
import sys
from datetime import datetime
from pathlib import Path

from shared_core.console import (
    PromptBack as PromptBack,
    PromptCancelled as PromptCancelled,
    ask,
    choice as choice,
    number,
)
from .run_output import TOOLS_OUTPUT_ROOT, emit, run_process

ROOT = Path(__file__).resolve().parents[2]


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
    from shared_core.h5_schema import require_h5_schema

    from shared_core.data import embedded_config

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
    default = TOOLS_OUTPUT_ROOT / default_name / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return path_input("输出目录，可拖入文件夹或直接回车", default, "output")


def run(script, args):
    command = [sys.executable, "-m", f"tools.code.{Path(script).stem}", *map(str, args)]
    emit(None, "run", subprocess.list2cmdline(command))
    return_code = run_process(command, ROOT, None)
    if return_code:
        emit(None, "error", f"exit_code={return_code}")
        raise SystemExit(return_code)
    emit(None, "done", "status=completed")
