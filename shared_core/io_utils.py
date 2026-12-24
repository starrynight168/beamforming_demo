"""Standard-library file hashing, CSV I/O, and atomic file-set replacement."""

from __future__ import annotations

import csv
import hashlib
import os
import shutil
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO


def remove_generated_output(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha256_file(path, chunk_size=8 * 1024 * 1024):
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_dict_csv(
    path,
    required_fields=(),
    *,
    encoding="utf-8-sig",
    missing_ok=False,
    field_error_label="CSV",
    with_fieldnames=False,
):
    path = Path(path)
    if missing_ok and not path.exists():
        return ([], None) if with_fieldnames else []
    with path.open(encoding=encoding, newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(required_fields) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{field_error_label} 缺少列 {sorted(missing)}: {path}")
        rows = list(reader)
        return (rows, reader.fieldnames) if with_fieldnames else rows


def write_csv(path, rows, fieldnames=None, *, extrasaction="ignore"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    columns = list(fieldnames if fieldnames is not None else (rows[0].keys() if rows else ()))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction=extrasaction)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _normalized_path(path: Path | str) -> Path:
    return Path(os.path.normpath(os.path.abspath(os.fspath(path))))


def replace_file_set(
    staged_root: Path,
    target_root: Path,
    generated: Iterable[Path],
    managed: Iterable[Path],
) -> None:
    """Replace a related set of files and restore the old set on failure."""

    generated_paths = tuple(Path(path) for path in generated)
    managed_paths = tuple(dict.fromkeys(Path(path) for path in managed))
    if any(
        path.is_absolute() or ".." in path.parts
        for path in (*generated_paths, *managed_paths)
    ):
        raise ValueError("file-set paths must stay inside their staging and target roots")
    target_root.mkdir(parents=True, exist_ok=True)
    replace_files(
        (
            (staged_root / relative, target_root / relative)
            for relative in generated_paths
        ),
        (target_root / relative for relative in managed_paths),
        target_root,
    )


def replace_files(
    pending: Iterable[tuple[Path, Path]],
    managed: Iterable[Path],
    backup_root: Path,
) -> None:
    pending_paths = tuple((Path(source), Path(target)) for source, target in pending)
    managed_targets = [Path(target) for target in managed]
    managed_targets.extend(target for _, target in pending_paths)
    managed_paths = tuple(dict.fromkeys(managed_targets))
    backup_root = _normalized_path(backup_root)
    for target in managed_paths:
        try:
            _normalized_path(target).relative_to(backup_root)
        except ValueError as error:
            raise ValueError(
                f"managed target is outside backup root: {target}"
            ) from error
    backup_root.mkdir(parents=True, exist_ok=True)
    backup_directory = Path(
        tempfile.mkdtemp(prefix=".file-set-backup-", dir=backup_root)
    )
    backups: list[tuple[Path, Path]] = []
    installed: list[Path] = []
    preserve_backup = False
    try:
        for target in managed_paths:
            if target.is_file():
                backup = backup_directory / _normalized_path(target).relative_to(backup_root)
                backup.parent.mkdir(parents=True, exist_ok=True)
                target.replace(backup)
                backups.append((backup, target))
        for source, target in pending_paths:
            target.parent.mkdir(parents=True, exist_ok=True)
            source.replace(target)
            installed.append(target)
    except BaseException as error:
        rollback_errors: list[OSError] = []
        for target in reversed(installed):
            try:
                target.unlink(missing_ok=True)
            except OSError as rollback_error:
                rollback_errors.append(rollback_error)
        for backup, target in reversed(backups):
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                backup.replace(target)
            except OSError as rollback_error:
                rollback_errors.append(rollback_error)
        if rollback_errors:
            preserve_backup = True
            raise RuntimeError(
                "file-set replacement failed and rollback data remains in "
                f"{backup_directory}"
            ) from error
        raise
    finally:
        if not preserve_backup:
            shutil.rmtree(backup_directory, ignore_errors=True)


def publish_new_file(temporary, destination):
    if os.name == "nt":
        Path(temporary).rename(destination)
    else:
        os.link(temporary, destination)
        Path(temporary).unlink()


def replace_pages(pending: list[tuple[Path, Path]]) -> None:
    """Install rendered pages through the shared rollback-safe file helper."""
    if not pending:
        return
    targets = [target for _, target in pending]
    parents = {Path(os.path.abspath(target.parent)) for target in targets}
    if len(parents) != 1:
        raise ValueError("all replacement pages must share one target directory")
    backup_root = parents.pop()
    replace_files(pending, targets, backup_root)


@contextmanager
def atomic_output(path: str | os.PathLike[str]) -> Iterator[BinaryIO]:
    """Write to a temporary file in the target directory and replace atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_text(
    path: str | os.PathLike[str], text: str, encoding: str = "utf-8"
) -> None:
    """Atomically write UTF-8 (or specified encoding) text to ``path``."""
    with atomic_output(path) as stream:
        stream.write(text.encode(encoding))
