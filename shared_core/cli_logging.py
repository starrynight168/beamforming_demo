import builtins
import json
import os
import re
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_SCENE_SUMMARY_CTX: ContextVar[bool | None] = ContextVar("beamforming_scene_summary", default=None)
_SEEN_DETAILS_CTX: ContextVar[str | None] = ContextVar("beamforming_seen_details", default=None)


def is_scene_summary() -> bool:
    ctx = _SCENE_SUMMARY_CTX.get()
    if ctx is not None:
        return ctx
    return os.environ.get("BEAMFORMING_SCENE_SUMMARY") == "1"


def get_seen_details() -> dict:
    ctx = _SEEN_DETAILS_CTX.get()
    raw = ctx if ctx is not None else os.environ.get("BEAMFORMING_SEEN_DETAILS", "{}")
    return json.loads(raw)


@contextmanager
def scene_logging_context(*, scene_summary: bool = False, seen_details: dict | None = None):
    summary_token = _SCENE_SUMMARY_CTX.set(bool(scene_summary))
    seen_token = _SEEN_DETAILS_CTX.set(
        json.dumps(seen_details, ensure_ascii=False) if seen_details is not None else "{}"
    )
    try:
        yield
    finally:
        _SCENE_SUMMARY_CTX.reset(summary_token)
        _SEEN_DETAILS_CTX.reset(seen_token)


_LEVEL_COLORS = {
    "INFO": "\x1b[1;37m",
    "DEBUG": "\x1b[1;90m",
    "SUCCESS": "\x1b[1;92m",
    "WARNING": "\x1b[1;93m",
    "ERROR": "\x1b[1;91m",
    "CRITICAL": "\x1b[1;4;91m",
}
_RESET = "\x1b[0m"
_TIME_COLOR = "\x1b[37m"
_TRUE = {"1", "true", "yes", "on"}
_LOG_LINE = re.compile(r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\] \[([A-Z]+)\] ")


def format_log_line(message: str, level: str = "INFO", *, timestamp: str | None = None) -> str:
    timestamp = timestamp or time.strftime("%Y-%m-%d %H:%M:%S")
    message = " ".join(str(message).splitlines()).strip()
    if not message.startswith("["):
        message = f"[STATUS] {message}"
    return f"[{timestamp}] [{level}] {message}\n"


def _use_color(stream) -> bool:
    if os.environ.get("NO_COLOR", "").strip().lower() in _TRUE:
        return False
    if os.environ.get("FORCE_COLOR", "").strip().lower() in _TRUE:
        return True
    return getattr(stream, "isatty", lambda: False)()


def log(message: str, level: str = "INFO", *, path=None, timestamp=None, flush=True, console=True, wrap=True) -> None:
    line = format_log_line(message, level, timestamp=timestamp)
    parts = str(message).split(' | ')
    if (not console or not wrap or len(line.rstrip('\n')) <= 160 or len(parts) < 2
            or any(part.startswith(('status=', 'elapsed=', 'error=', 'reason=')) for part in parts[1:])):
        write_log_line(line, path=path, flush=flush, console=console)
        return
    prefix, separator, first = parts[0].partition('] ')
    if not separator or not prefix.startswith('['):
        write_log_line(line, path=path, flush=flush, console=console)
        return
    tag = prefix + '] '
    rows = [first]
    for part in parts[1:]:
        if len(tag) + len(rows[-1]) + len(part) + 3 + 29 > 160:
            rows.append(part)
        else:
            rows[-1] += ' | ' + part
    if len(rows) == 1:
        write_log_line(line, path=path, flush=flush, console=console)
        return
    stamp = line[1:20]
    console_stream = getattr(sys.stdout, "console_stream", sys.stdout)
    for index, row in enumerate(rows):
        write_log_line(
            format_log_line(tag + ('| ' if index else '') + row, level, timestamp=stamp),
            flush=flush, stream=console_stream,
        )
    write_capture = getattr(sys.stdout, "write_log_capture", None)
    if write_capture is not None:
        write_capture(line, flush=flush)
    if path:
        write_log_line(line, path=path, flush=flush, console=False)


def log_print(*values, sep=' ', end='\n', file=None, flush=False) -> None:
    if file is not None or end != '\n':
        builtins.print(*values, sep=sep, end=end, file=file, flush=flush)
        return
    log(sep.join(str(value) for value in values), flush=flush)


def write_log_line(line: str, *, path=None, flush=True, console=True, stream=None) -> None:
    if console:
        stream = sys.stdout if stream is None else stream
        display = line.rstrip("\r\n")
        match = _LOG_LINE.match(display)
        if match and _use_color(stream):
            color = _LEVEL_COLORS.get(match[1], _LEVEL_COLORS["INFO"])
            time_tag, separator, event = display.partition("] ")
            display = f"{_TIME_COLOR}{time_tag}{separator.rstrip()}{_RESET} {color}{event}{_RESET}"
        try:
            print(display, file=stream, flush=flush)
        except UnicodeEncodeError:
            encoding = getattr(stream, "encoding", None) or "utf-8"
            print(display.encode(encoding, errors="replace").decode(encoding), file=stream, flush=flush)
    if path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line.rstrip("\r\n") + "\n")


def is_log_line(line: str) -> bool:
    return _LOG_LINE.match(line) is not None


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
