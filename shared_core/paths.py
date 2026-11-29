from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def portable_path(value: object) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else PROJECT_ROOT / path


def resolve_picmus_path(value: str | Path) -> Path:
    path = Path(value)
    canonical = "resolution_distortion"
    alternate = "resolution_distorsion"
    canonical_dir = Path(*(canonical if part == alternate else part for part in path.parent.parts))
    alternate_dir = Path(*(alternate if part == canonical else part for part in path.parent.parts))
    canonical_name = path.name
    if path.name == alternate or path.name.startswith((alternate + "_", alternate + ".")):
        canonical_name = canonical + path.name[len(alternate):]
    alternate_name = canonical_name
    if canonical_name == canonical or canonical_name.startswith((canonical + "_", canonical + ".")):
        alternate_name = alternate + canonical_name[len(canonical):]
    candidates = dict.fromkeys((
        canonical_dir / canonical_name,
        path,
        canonical_dir / alternate_name,
        alternate_dir / canonical_name,
        alternate_dir / alternate_name,
    ))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"PICMUS 文件不存在: {' 或 '.join(map(str, candidates))}")


def relative_path(path: str | Path, root: Path = PROJECT_ROOT) -> str:
    candidate = Path(path).expanduser()
    try:
        return candidate.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return candidate.as_posix()
