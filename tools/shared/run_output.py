from shared_core.paths import PROJECT_ROOT
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

from shared_core.cli_logging import emit
from shared_core.io_utils import write_csv

ROOT = PROJECT_ROOT
DEFAULT_OUTPUT_ROOT = ROOT / "tools" / "output"


def resolve_output_dir(tool_name, output_dir=None):
    if output_dir is None:
        path = DEFAULT_OUTPUT_ROOT / tool_name / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    else:
        path = Path(output_dir).expanduser()
        if not path.is_absolute():
            path = ROOT / path
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def prepare_output_tree(run_dir):
    run_dir = Path(run_dir)
    for name in ("figures", "metrics", "data"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    return run_dir


def run_process(command, cwd, run_dir):
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["NO_COLOR"] = "1"
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    if process.stdout is not None:
        with process.stdout as stream:
            for line in stream:
                message = line.rstrip("\r\n")
                if message:
                    emit(run_dir, "progress", message)
    return process.wait()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return path




class RunOutput:
    def __init__(self, tool_name, output_dir=None):
        self.root = prepare_output_tree(resolve_output_dir(tool_name, output_dir))

    def path(self, area, name):
        if area not in {"figures", "metrics", "data"}:
            raise ValueError(f"Unknown output area: {area}")
        path = self.root / area / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def log(self, stage, message, *, flush=True):
        emit(self.root, stage, message, flush=flush)

    def config(self, payload):
        return write_json(self.root / "run_config.json", payload)

    def json(self, area, name, payload):
        return write_json(self.path(area, name), payload)

    def csv(self, area, name, rows, fieldnames=None):
        return write_csv(self.path(area, name), rows, fieldnames=fieldnames)

    def figure(self, name, fig, *, dpi=None, formats=None):
        from shared_core.plot_style import DIAGNOSTIC, save_figure

        paths = save_figure(
            fig,
            self.path("figures", name),
            profile=DIAGNOSTIC,
            dpi=dpi,
            formats=formats,
        )
        return paths[0] if len(paths) == 1 else paths


def append_run_log(entry):
    """追加一条运行记录到工具统一输出目录。"""
    log_path = DEFAULT_OUTPUT_ROOT / "run_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry.setdefault("time", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
