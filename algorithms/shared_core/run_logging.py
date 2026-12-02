import os
import re
import shlex
import subprocess

from shared_core.cli_logging import log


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
