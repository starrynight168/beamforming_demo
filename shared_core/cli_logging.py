import builtins
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import traceback
import unicodedata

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
    return bool(getattr(stream, "isatty", lambda: False)())


def use_color(stream=None) -> bool:
    return _use_color(sys.stdout if stream is None else stream)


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


_RECORD = re.compile(r"^\[[^\]]+\] \[([^\]]+)\] \[([^\]]+)\] (.*)$")

_COMMAND = re.compile(rb"(?m)^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\] \[INFO\] \[COMMAND\] ")

def format_command(argv):
    return subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)

def read_run_details(path, offset=None):
    try:
        with path.open("rb") as stream:
            if offset is None:
                end = stream.seek(0, os.SEEK_END)
                blocks = []
                while end:
                    start = max(0, end - 8192)
                    stream.seek(start)
                    block = stream.read(end - start)
                    boundary = blocks[-1][:64] if blocks else b""
                    blocks.append(block)
                    if _COMMAND.search(block + boundary):
                        break
                    end = start
                data = b"".join(reversed(blocks))
                commands = list(_COMMAND.finditer(data))
                data = data[commands[-1].start():] if commands else b""
            else:
                stream.seek(offset)
                data = stream.read()
    except (OSError, ValueError):
        return {}

    details = {"parameters": []}
    for line in data.decode("utf-8", errors="replace").splitlines():
        match = _RECORD.match(line)
        if not match:
            continue
        level, tag, payload = match.groups()
        if tag == "COMMAND":
            details["command"] = payload
        elif tag == "BEAMFORMING" and level == "INFO":
            details["device"] = payload.partition(" | device=")[2].partition(" | output_dir=")[0]
        elif tag == "BEAMFORMING" and level == "SUCCESS":
            details["completed"] = True
        elif tag == "GRID":
            details["depth"] = payload.partition(" | internal_depth=")[2]
        elif tag == "SIGNAL":
            details["signal"] = payload
        elif tag == "PARAMETERS":
            details["parameters"].extend(payload.split(" | "))
    return details

def show_run_details(details, seen):
    if details.get("device") and details.get("depth"):
        log(f"[DEVICE] device={details['device']} | internal_depth={details['depth']}")
    signal = details.get("signal")
    if signal:
        if signal in seen.get("signals", {}):
            log(f"[INPUT] signal_same_as={seen['signals'][signal]}")
        else:
            log(f"[SIGNAL] {signal}")
    parameters = seen.get("parameters", {})
    shared = {}
    new_fields = []
    for field in details.get("parameters", []):
        method = parameters.get(field)
        if method is None:
            new_fields.append(field)
        else:
            shared.setdefault(method, []).append(field.partition("=")[0])
    if new_fields:
        log("[PARAMETERS] " + " | ".join(new_fields))
    for method, fields in shared.items():
        log(f"[SHARED PARAMETERS] same_as={method} | fields={','.join(fields)}")

def remember_run_details(seen, method, details):
    if "signal" in details:
        seen["signals"].setdefault(details["signal"], method)
    for field in details.get("parameters", []):
        seen["parameters"].setdefault(field, method)


class PromptCancelled(SystemExit):
    pass


class PromptBack(Exception):
    pass


def ask(prompt, default=None, *, allow_back=False):
    hint = f" [默认: {default}]" if default is not None else ""
    raw = input(f"{prompt}{hint}: ").strip()
    if raw.lower() in {"q", "quit", "exit", "退出"}:
        raise PromptCancelled("已退出。")
    if allow_back and raw.lower() == "b":
        raise PromptBack
    return str(default) if not raw and default is not None else raw


def number(prompt, default, cast=float, valid=lambda value: True, *, allow_back=False):
    while True:
        raw = ask(prompt, default, allow_back=allow_back)
        try:
            value = cast(raw)
            if math.isfinite(value) and valid(value):
                return value
        except (ValueError, OverflowError):
            pass
        print("输入不合法，请重新输入。")


def choice(prompt, choices, default=0, *, allow_back=False):
    print(prompt)
    for index, (_, label) in enumerate(choices, 1):
        print(f"  {index}. {label}" + ("（默认）" if index - 1 == default else ""))
    default_number = None if default is None else default + 1
    selected = number("请输入序号", default_number, int, lambda value: 1 <= value <= len(choices), allow_back=allow_back)
    return choices[selected - 1][0]


@contextmanager
def record_traceback(stream):
    try:
        yield
    except (Exception, KeyboardInterrupt):
        traceback.print_exc(file=stream)
        stream.flush()
        raise


class Tee:
    """Write a stream to multiple destinations."""

    def __init__(self, *streams):
        self.streams = streams

    @property
    def encoding(self):
        return getattr(self.streams[0], "encoding", None)

    def isatty(self):
        return bool(getattr(self.streams[0], "isatty", lambda: False)())

    @property
    def console_stream(self):
        return getattr(self.streams[0], "console_stream", self.streams[0])

    def write_log_capture(self, line, *, flush):
        nested_capture = getattr(self.streams[0], "write_log_capture", None)
        if nested_capture is not None:
            nested_capture(line, flush=flush)
        for stream in self.streams[1:]:
            stream.write(line)
            if flush:
                stream.flush()

    def write(self, text: str) -> int:
        for index, stream in enumerate(self.streams):
            output = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text) if index else text
            try:
                stream.write(output)
            except UnicodeEncodeError:
                encoding = getattr(stream, "encoding", None) or "utf-8"
                stream.write(output.encode(encoding, errors="replace").decode(encoding))
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def display_width(value) -> int:
    return sum(
        2 if unicodedata.east_asian_width(char) in {"F", "W"} else 1
        for char in str(value)
    )


def _pad_display(value, width: int) -> str:
    text = str(value)
    return text + " " * max(width - display_width(text), 0)


def format_table(rows, headers) -> list[str]:
    widths = [display_width(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], display_width(cell))
    lines = [
        "  " + "  ".join(_pad_display(cell, widths[index]) for index, cell in enumerate(headers)),
        "  " + "  ".join("-" * width for width in widths),
    ]
    lines.extend(
        "  " + "  ".join(_pad_display(cell, widths[index]) for index, cell in enumerate(row))
        for row in rows
    )
    return lines
