import csv
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

from shared_core.cli_logging import is_log_line, log, write_log_line

ROOT = Path(__file__).resolve().parents[2]
TOOLS_OUTPUT_ROOT = ROOT / "tools" / "output"
STAGES = {
    "prepare": "PREPARE",
    "run": "RUN",
    "progress": "PROGRESS",
    "evaluate": "EVAL",
    "warning": "TOOL",
    "error": "TOOL",
    "done": "OUTPUT",
    "info": "TOOL",
}


def resolve_output_dir(tool_name, output_dir=None):
    if output_dir is None:
        path = TOOLS_OUTPUT_ROOT / tool_name / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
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


def emit(run_dir, stage, message, *, flush=True):
    label = STAGES.get(stage, stage)
    path = None
    if run_dir is not None:
        path = Path(run_dir) / "run.log"
        path.parent.mkdir(parents=True, exist_ok=True)
    if is_log_line(message):
        write_log_line(message, path=path, flush=flush)
    else:
        level = {"done": "SUCCESS", "warning": "WARNING", "error": "ERROR"}.get(stage, "INFO")
        event = message if message.startswith("[") else f"[{label}] {message}"
        log(event, level, path=path, flush=flush)


def run_process(command, cwd, run_dir):
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["MBAN_NO_COLOR"] = "1"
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


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    columns = list(fieldnames or (rows[0].keys() if rows else ()))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


class ToolOutput:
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
