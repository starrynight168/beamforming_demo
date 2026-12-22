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


def resolve_project_path(path, project_root):
    path = Path(path)
    return str(path if path.is_absolute() else Path(project_root) / path)


def resolved_project_path(path, project_root=PROJECT_ROOT) -> Path:
    return Path(resolve_project_path(path, project_root)).resolve()


def validate_path_outputs(input_paths, output_paths):
    inputs = {Path(path).resolve() for path in input_paths}
    outputs = [Path(path).resolve() for path in output_paths]
    collisions = inputs.intersection(outputs)
    seen = set()
    duplicates = set()
    for path in outputs:
        if path in seen:
            duplicates.add(path)
        seen.add(path)
    if collisions:
        raise ValueError(f"输出路径与输入路径不能重合: {', '.join(map(str, sorted(collisions)))}")
    if duplicates:
        raise ValueError(f"输出路径不能重复: {', '.join(map(str, sorted(duplicates)))}")
