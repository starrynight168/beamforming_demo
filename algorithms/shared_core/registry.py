"""Traditional beamformer module registry."""

import ast
from importlib import import_module
from pathlib import Path

SUPPORTED_ALGORITHMS = ("das", "mv", "ccmv", "esbmv", "gcfmv", "cmsaw", "fdmas")


def validate_traditional_algorithm(algorithm):
    if algorithm not in SUPPORTED_ALGORITHMS:
        raise ValueError(f"不支持算法 {algorithm}; 可选 {SUPPORTED_ALGORITHMS}")


def import_traditional_algorithm(algorithm):
    validate_traditional_algorithm(algorithm)
    return import_module(f"algorithms.{algorithm}")


def algorithm_metadata(method_name):
    if not isinstance(method_name, str) or not method_name.isidentifier():
        return {}
    path = Path(__file__).resolve().parent.parent / f"{method_name}.py"
    if not path.is_file():
        return {}
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "ALGORITHM_METADATA" for target in node.targets):
            return ast.literal_eval(node.value)
    return {}
