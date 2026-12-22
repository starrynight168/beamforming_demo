"""Traditional beamformer module registry."""

import ast
from importlib import import_module
from pathlib import Path

from shared_core.depth_grid import RF_IMAGING_GRID_SUBDIVISIONS
from shared_core.h5_metadata import require_rf_envelope_method as _require_rf_envelope_method, rf_envelope_grid as _rf_envelope_grid, rf_envelope_metadata as _rf_envelope_metadata

from shared_core.depth_grid import configured_depth_subdivisions
from shared_core.paths import PROJECT_ROOT

WINDOW_CHOICES = ["rect", "tukey", "hann", "hamming", "blackman", "kaiser"]
SUPPORTED_ALGORITHMS = ("das", "arat_das", "mv", "ccmv", "esbmv", "gcfmv", "cmsaw", "fdmas")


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



def rf_envelope_metadata(algorithm, subdivisions=RF_IMAGING_GRID_SUBDIVISIONS):
    return _rf_envelope_metadata(algorithm, subdivisions, depth_grid=_rf_envelope_grid(algorithm))

def require_rf_envelope_method(entry, algorithm):
    return _require_rf_envelope_method(entry, algorithm, depth_grid=_rf_envelope_grid(algorithm))


def find_beamformer_class(module, algorithm):
    candidates = [
        getattr(module, name)
        for name in dir(module)
        if name.endswith("BeamformerIQ") and isinstance(getattr(module, name), type)
    ]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError(f"算法 {algorithm} 没有定义 *BeamformerIQ 类")
    raise ValueError(f"算法 {algorithm} 定义了多个 BeamformerIQ 类: {[cls.__name__ for cls in candidates]}")


def format_method_name(method_name):
    return algorithm_metadata(method_name).get("display_name") or method_name.upper()


def algorithm_depth_sampling_mode(method_name, signal_domain, params):
    if signal_domain == "rf":
        mode = algorithm_metadata(method_name).get("rf_depth_sampling")
        if mode is not None:
            return mode
    return configured_depth_subdivisions(params, signal_domain)


def algorithm_depth_has_subdivisions(method_name, signal_domain, mode):
    metadata = algorithm_metadata(method_name)
    if signal_domain == "rf" and mode == metadata.get("rf_depth_sampling"):
        return metadata.get("rf_depth_has_subdivisions", True)
    return True


def algorithm_module_file(algorithm):
    if algorithm == "template_algorithm":
        raise ValueError("template_algorithm 是脚手架，不能作为运行算法")
    parts = algorithm.split(".")
    if not all(part.isidentifier() for part in parts):
        raise ValueError(f"算法模块名无效: {algorithm!r}")
    module_file = PROJECT_ROOT / Path("algorithms", *parts).with_suffix(".py")
    if not module_file.is_file():
        raise FileNotFoundError(f"Algorithm module not found: {module_file}")
    return module_file
