"""Traditional beamformer module registry."""

import ast
from importlib import import_module
import math
from pathlib import Path

from shared_core.depth_grid import RF_IMAGING_GRID_SUBDIVISIONS
from shared_core.h5_metadata import require_rf_envelope_method as _require_rf_envelope_method, rf_envelope_metadata as _rf_envelope_metadata

from shared_core.depth_grid import configured_depth_subdivisions
from shared_core.paths import PROJECT_ROOT

WINDOW_CHOICES = ["rect", "tukey", "hann", "hamming", "blackman", "kaiser"]
APERTURE_MODES = ("discrete", "geometry", "arat")
ARAT_NORMALIZATIONS = ("sum", "nominal", "active")
APERTURE_PARAM_DEFAULTS = {
    "aperture_mode": "discrete",
    "cf_threshold": 0.12,
    "arat_normalization": "nominal",
}
APERTURE_RECONSTRUCTION_FIELDS = tuple(APERTURE_PARAM_DEFAULTS)
SIGNAL_DOMAINS = ("rf", "analytic_rf", "iq")
APERTURE_MODE_REQUIREMENTS = {"arat": {"signal_domain": "iq", "window": "rect", "mv_axis": "rx"}}
SUPPORTED_ALGORITHMS = ("das", "mv", "ccmv", "esbmv", "gcfmv", "cmsaw", "fdmas")
ROOT_MODEL_ALGORITHMS = ("mban",)


def validate_aperture_params(params, *, prefix="config.params"):
    """Validate and default aperture_mode, cf_threshold, and arat_normalization (Torch-free)."""
    mode = params.get("aperture_mode", APERTURE_PARAM_DEFAULTS["aperture_mode"])
    if mode not in APERTURE_MODES:
        raise ValueError(f"{prefix}.aperture_mode must be one of {APERTURE_MODES}")
    params["aperture_mode"] = mode
    cf = params.get("cf_threshold", APERTURE_PARAM_DEFAULTS["cf_threshold"])
    if isinstance(cf, bool):
        raise ValueError(f"{prefix}.cf_threshold must be a number in [0, 1]")
    try:
        cf_val = float(cf)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{prefix}.cf_threshold must be a number in [0, 1]") from exc
    if not math.isfinite(cf_val) or not 0.0 <= cf_val <= 1.0:
        raise ValueError(f"{prefix}.cf_threshold must be in [0, 1]")
    params["cf_threshold"] = cf_val
    norm = params.get("arat_normalization", APERTURE_PARAM_DEFAULTS["arat_normalization"])
    if norm not in ARAT_NORMALIZATIONS:
        raise ValueError(f"{prefix}.arat_normalization must be one of {ARAT_NORMALIZATIONS}")
    params["arat_normalization"] = norm
    return params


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



def rf_envelope_grid(algorithm):
    return algorithm_metadata(algorithm).get("rf_envelope_depth_grid")


def rf_envelope_metadata(algorithm, subdivisions=RF_IMAGING_GRID_SUBDIVISIONS):
    return _rf_envelope_metadata(algorithm, subdivisions, depth_grid=rf_envelope_grid(algorithm))

def require_rf_envelope_method(entry, algorithm):
    return _require_rf_envelope_method(entry, algorithm, depth_grid=rf_envelope_grid(algorithm))


def find_beamformer_class(module, algorithm):
    candidates = list(dict.fromkeys(
        getattr(module, name)
        for name in dir(module)
        if name.endswith("BeamformerIQ") and isinstance(getattr(module, name), type)
    ))
    local = [cls for cls in candidates if cls.__module__ == module.__name__]
    candidates = local or candidates
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError(f"算法 {algorithm} 没有定义 *BeamformerIQ 类")
    raise ValueError(f"算法 {algorithm} 定义了多个 BeamformerIQ 类: {[cls.__name__ for cls in candidates]}")


def format_method_name(method_name):
    return algorithm_metadata(method_name).get("display_name") or method_name.upper()


def supported_aperture_modes(method_name):
    modes = algorithm_metadata(method_name).get("supported_aperture_modes")
    return tuple(modes) if modes is not None else ("discrete",)


def supported_signal_domains(method_name):
    domains = algorithm_metadata(method_name).get("supported_signal_domains")
    return tuple(domains) if domains is not None else SIGNAL_DOMAINS


def available_aperture_modes(method_name, params):
    return tuple(
        mode for mode in supported_aperture_modes(method_name)
        if all(params.get(key, value) == value
               for key, value in APERTURE_MODE_REQUIREMENTS.get(mode, {}).items())
    )


def validate_aperture_mode_options(mode, params):
    if mode not in APERTURE_MODES:
        raise ValueError(f"不支持孔径模式 {mode!r}")
    for key, value in APERTURE_MODE_REQUIREMENTS.get(mode, {}).items():
        if params.get(key, value) != value:
            raise ValueError(f"{mode} requires {key}={value!r}")


def validate_algorithm_options(method_name, params):
    domain = params.get("signal_domain")
    if domain is not None and domain not in supported_signal_domains(method_name):
        raise ValueError(f"{method_name} does not support signal_domain={domain!r}")
    mode = params.get("aperture_mode", "discrete")
    if mode not in supported_aperture_modes(method_name):
        raise ValueError(f"{method_name} does not support aperture_mode={mode!r}")
    validate_aperture_mode_options(mode, params)


def list_algorithms():
    """Return all registered traditional algorithm names in canonical order."""
    return SUPPORTED_ALGORITHMS


def algorithm_spec(method_name):
    """Return the unified public capability spec for a registered algorithm (Torch-free)."""
    metadata = algorithm_metadata(method_name)
    display_name = metadata.get("display_name") or method_name.upper()
    return {
        "name": method_name,
        "display_name": display_name,
        "description": metadata.get("description") or display_name,
        "supported_aperture_modes": supported_aperture_modes(method_name),
        "supported_signal_domains": supported_signal_domains(method_name),
        "supports_depth_subdivisions": bool(metadata.get("supports_depth_subdivisions", False)),
        "omit_common_options": tuple(metadata.get("omit_common_options", ())),
    }


def algorithm_choices():
    """Return {algorithm_name: description} for interactive menus and CLI selectors."""
    return {name: algorithm_spec(name)["description"] for name in SUPPORTED_ALGORITHMS}


def default_algorithm_labels():
    return {algorithm: format_method_name(algorithm) for algorithm in SUPPORTED_ALGORITHMS}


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
    if algorithm not in ROOT_MODEL_ALGORITHMS:
        validate_traditional_algorithm(algorithm)
    return module_file
