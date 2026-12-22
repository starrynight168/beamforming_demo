import numpy as np

from shared_core.signals import component_magnitude


def normalize_storage_inputs(inputs):
    if not isinstance(inputs, dict) or set(inputs) - {"rf", "analytic_rf", "iq"}:
        raise ValueError("storage.inputs must select rf, analytic_rf or iq")
    active = {}
    for domain, options in inputs.items():
        if (not isinstance(options, dict)
                or not {"dtype", "normalization"} <= set(options) <= {"enabled", "dtype", "normalization"}
                or not isinstance(options.get("enabled", True), bool)):
            raise ValueError(f"storage.inputs.{domain} requires dtype=float16/float32, normalization=rms/env_std/none, and optional bool enabled")
        if options.get("enabled", True):
            active[domain] = {
                "dtype": options["dtype"],
                "normalization": options["normalization"],
            }
    storage_normalization_mode(active)
    return active


def storage_normalization_mode(inputs):
    if not isinstance(inputs, dict) or set(inputs) - {"rf", "analytic_rf", "iq"}:
        raise ValueError("storage.inputs must select rf, analytic_rf or iq")
    modes = set()
    for domain, options in inputs.items():
        if (not isinstance(options, dict) or set(options) != {"dtype", "normalization"}
                or options["dtype"] not in ("float16", "float32")
                or options["normalization"] not in ("rms", "env_std", "none")):
            raise ValueError(f"storage.inputs.{domain} requires dtype=float16/float32 and normalization=rms/env_std/none")
        if options["normalization"] != "none":
            modes.add(options["normalization"])
    if len(modes) > 1:
        raise ValueError("Stored domains must share one normalization method; rms and env_std cannot be mixed")
    return next(iter(modes), "none")


def normalization_statistic(real, imag, mode, epsilon=1e-12):
    target_dtype = np.result_type(np.asarray(real).dtype, np.asarray(imag).dtype, np.float32)
    real = np.asarray(real, dtype=target_dtype)
    imag = np.asarray(imag, dtype=target_dtype)
    if mode == "rms":
        return float(np.sqrt(np.mean(real * real + imag * imag) + epsilon))
    if mode == "env_std":
        return float(np.std(component_magnitude(real, imag)) + epsilon)
    raise ValueError(f"Unsupported normalization: {mode}")


def normalization_scale(real, imag, mode, epsilon=1e-12):
    real, imag = np.asarray(real, dtype=np.float32), np.asarray(imag, dtype=np.float32)
    if real.shape != imag.shape or real.size == 0 or not np.isfinite(real).all() or not np.isfinite(imag).all():
        raise ValueError("Normalization requires matching finite nonempty real/imaginary arrays")
    if mode == "none":
        return 1.0
    scale = normalization_statistic(real, imag, mode, epsilon)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Normalization scale must be finite and positive")
    return scale


def complex_scale_normalization(i_data, q_data, norm_mode="rms"):
    pass

    scale = normalization_scale(i_data, q_data, norm_mode)
    return np.asarray(i_data, dtype=np.float32) / scale, np.asarray(q_data, dtype=np.float32) / scale, scale
