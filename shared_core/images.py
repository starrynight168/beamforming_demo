"""Linear envelope and B-mode conversion shared by algorithm and data tools."""

import numpy as np

from shared_core.depth_grid import resample_depth
from shared_core.signals import component_magnitude














def to_envelope(real, imag=None, *, domain="iq"):
    if domain == "rf":
        raise ValueError("有符号 RF 不是包络；请在 outputs.rf 中保存 envelope，读取密网格生成的包络缓存")
    if domain not in ("iq", "analytic_rf") or imag is None:
        raise ValueError("取包络需要明确的 IQ/解析 RF 实部和虚部")
    real = np.asarray(real, dtype=np.float32)
    imag = np.asarray(imag, dtype=np.float32)
    if real.shape != imag.shape or real.ndim != 2:
        raise ValueError("复数成像输出必须为形状一致的二维实部和虚部")
    if not np.isfinite(real).all() or not np.isfinite(imag).all():
        raise ValueError("复数成像输出包含 NaN/Inf")
    return component_magnitude(real, imag)


def to_db(envelope, *, reference=None, dr=None, gain_db=None):
    envelope = np.asarray(envelope, dtype=np.float64)
    if envelope.ndim != 2 or not np.isfinite(envelope).all() or np.any(envelope < 0):
        raise ValueError("包络必须为有限非负二维数组")
    if not np.any(envelope > 0):
        raise ValueError("包络峰值必须为正数")
    db = np.full_like(envelope, -np.inf)
    np.log10(envelope, out=db, where=envelope > 0)
    db *= 20.0
    if gain_db is not None:
        gain_db = np.asarray(gain_db, dtype=np.float64)
        if gain_db.shape != (envelope.shape[0],) or not np.isfinite(gain_db).all():
            raise ValueError("深度增益必须为每行一个有限 dB 值")
        db += gain_db[:, None]
    if reference is None:
        db -= db.max()
    else:
        if not np.isfinite(reference) or reference <= 0:
            raise ValueError("参考幅度必须为有限正数")
        db -= 20.0 * np.log10(reference)
    db = np.maximum(db, -240.0)
    if dr is not None:
        dynamic_range = _dynamic_range_value(dr)
        db = np.clip(db, -dynamic_range, 0.0)
    return db.astype(np.float32)


def _dynamic_range_value(dynamic_range):
    value = float(dynamic_range)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("动态范围必须为有限正数")
    return value


def _unit_interval(values):
    clamp = getattr(values, "clamp", None)
    if callable(clamp):
        return clamp(0.0, 1.0)
    return np.clip(np.asarray(values), 0.0, 1.0)


def db_to_display(db, dynamic_range):
    """Map dB values into the normalized [0, 1] display interval.

    NumPy arrays and torch tensors are both accepted so that one definition of
    the display mapping serves generation, algorithms, and evaluation.
    """
    dynamic_range = _dynamic_range_value(dynamic_range)
    values = db if hasattr(db, "clamp") else np.asarray(db)
    return _unit_interval((values + dynamic_range) / dynamic_range)


def envelope_to_display(envelope, dynamic_range):
    if not isinstance(envelope, np.ndarray):
        import torch

        if torch.is_tensor(envelope):
            db = 20.0 * torch.log10(envelope + 1e-12)
            return db_to_display(db, dynamic_range)
    db = 20.0 * np.log10(np.asarray(envelope) + 1e-12)
    return db_to_display(db, dynamic_range)


def display_to_db(display, dynamic_range):
    """Map normalized [0, 1] display values back to dB (inverse of ``db_to_display``)."""
    dynamic_range = _dynamic_range_value(dynamic_range)
    return np.clip(np.asarray(display), 0.0, 1.0) * dynamic_range - dynamic_range


def envelope_from_db(db):
    """Convert dB amplitudes back to linear envelope values."""
    return np.power(10.0, np.asarray(db) / 20.0)








def tgc_attenuation_db(depth, fc, alpha):
    """Depth-dependent TGC attenuation in dB.

    This is the single definition of the TGC law; NumPy and torch callers apply
    it through :func:`tgc_gain_db_from_depth` / :func:`tgc_gain_from_depth_tensor`.
    """
    return alpha * (fc / 1e6) * (depth * 100.0) * 2.0


def _validate_tgc_parameters(fc, alpha):
    if not np.isfinite(fc) or fc <= 0:
        raise ValueError("TGC 中心频率必须为有限正数")
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("TGC 衰减系数必须为有限非负数")


def tgc_gain_db_from_depth(depth, fc, alpha):
    depth = np.asarray(depth, dtype=np.float64)
    if depth.ndim != 1 or not np.isfinite(depth).all():
        raise ValueError("TGC 深度必须为有限一维数组")
    fc, alpha = float(fc), float(alpha)
    _validate_tgc_parameters(fc, alpha)
    return tgc_attenuation_db(depth, fc, alpha)


def tgc_gain_from_depth(depth, fc, alpha, enabled=True):
    if not enabled:
        return np.ones_like(np.asarray(depth), dtype=np.float32)
    return np.power(10.0, tgc_gain_db_from_depth(depth, fc, alpha) / 20.0)


def tgc_gain_from_depth_tensor(depth, fc, alpha, enabled=True):
    """Torch counterpart of :func:`tgc_gain_from_depth` for tensor depth grids."""
    import torch

    if not enabled:
        return torch.ones_like(depth)
    fc, alpha = float(fc), float(alpha)
    _validate_tgc_parameters(fc, alpha)
    depth_f = depth.to(dtype=torch.promote_types(depth.dtype, torch.float32))
    return torch.pow(10.0, tgc_attenuation_db(depth_f, fc, alpha) / 20.0)


def apply_tgc(envelope, depth, fc, alpha, enabled=True, *, depth_axis=0):
    if not isinstance(envelope, np.ndarray):
        import torch

        if torch.is_tensor(envelope):
            if not torch.is_tensor(depth):
                depth = torch.as_tensor(
                    depth,
                    device=envelope.device,
                    dtype=torch.promote_types(envelope.dtype, torch.float32) if enabled else envelope.dtype,
                )
            gain = tgc_gain_from_depth_tensor(depth, fc, alpha, enabled)
        else:
            gain = tgc_gain_from_depth(depth, fc, alpha, enabled)
    else:
        gain = tgc_gain_from_depth(depth, fc, alpha, enabled)
    if getattr(gain, "ndim", 0) == 1 and getattr(envelope, "ndim", 0) > 1:
        axis = depth_axis if depth_axis >= 0 else envelope.ndim + depth_axis
        if not 0 <= axis < envelope.ndim:
            raise ValueError(f"TGC 深度轴越界: depth_axis={depth_axis}, ndim={envelope.ndim}")
        if envelope.shape[axis] != gain.shape[0]:
            raise ValueError(
                f"TGC 深度长度 ({gain.shape[0]}) 与包络深度维 ({envelope.shape[axis]}) 不一致"
            )
        shape = [1] * envelope.ndim
        shape[axis] = gain.shape[0]
        gain = gain.reshape(tuple(shape))
    elif getattr(gain, "ndim", 0) == 1 and getattr(envelope, "ndim", 0) == 1:
        if envelope.shape[0] != gain.shape[0]:
            raise ValueError(
                f"TGC 深度长度 ({gain.shape[0]}) 与包络长度 ({envelope.shape[0]}) 不一致"
            )
    return envelope * gain








def envelope_to_db(i_output, q_output, z_grid, fc, tgc_enabled, tgc_alpha):
    return beamformed_image_db(i_output, q_output, z_grid, z_grid, fc, tgc_enabled, tgc_alpha, "iq")

def beamformed_envelope(real, imag, computed_z, image_z, fc, tgc_enabled, tgc_alpha, signal_domain):
    real = np.asarray(real, dtype=np.float32)
    imag = np.asarray(imag, dtype=np.float32)
    computed_z = np.asarray(computed_z, dtype=np.float32)
    image_z = np.asarray(image_z, dtype=np.float32)
    if real.ndim != 2 or real.shape != imag.shape:
        raise ValueError("beamformer outputs must have matching 2D shapes")
    if not np.isfinite(real).all() or not np.isfinite(imag).all():
        raise FloatingPointError("beamformer output contains NaN/Inf")
    if computed_z.shape != (real.shape[0],) or image_z.ndim != 1:
        raise ValueError("depth grids must match the beamformer output")
    if not np.isfinite(computed_z).all() or not np.isfinite(image_z).all():
        raise ValueError("depth grids must be finite")

    if signal_domain == "rf":
        from scipy.signal import hilbert

        if np.any(imag != 0):
            raise ValueError("RF 成像输出必须为实数，不能丢弃非零虚部")
        if computed_z.size > 2:
            depth = computed_z.astype(np.float64)
            spacing = np.diff(depth)
            step = (depth[-1] - depth[0]) / spacing.size
            tolerance = 2 * np.finfo(np.float32).eps * np.max(np.abs(depth))
            if np.any(np.abs(spacing - step) > tolerance):
                # The FFT Hilbert transform uses evenly spaced samples.
                uniform_z = np.linspace(depth[0], depth[-1], depth.size, dtype=np.float32)
                real = resample_depth(real, computed_z, uniform_z)
                computed_z = uniform_z
        pad_before = real.shape[0] // 2
        pad_after = real.shape[0] - pad_before
        padded = np.pad(real, ((pad_before, pad_after), (0, 0)))
        envelope = np.abs(hilbert(padded, axis=0)[pad_before:pad_before + real.shape[0]])
    else:
        envelope = to_envelope(real, imag)

    envelope = resample_depth(envelope, computed_z, image_z)
    if tgc_enabled:
        envelope = apply_tgc(envelope, image_z, fc, tgc_alpha)
    return np.asarray(envelope, dtype=np.float32)

def beamformed_image_db(real, imag, computed_z, image_z, fc, tgc_enabled, tgc_alpha, signal_domain):
    return beamformed_image(
        real, imag, computed_z, image_z, fc, tgc_enabled, tgc_alpha, signal_domain
    )[1]

def beamformed_image(real, imag, computed_z, image_z, fc, tgc_enabled, tgc_alpha, signal_domain):
    envelope = beamformed_envelope(
        real, imag, computed_z, image_z, fc, False, tgc_alpha, signal_domain
    )
    gain_db = tgc_gain_db_from_depth(image_z, fc, tgc_alpha) if tgc_enabled else None
    return envelope, to_db(envelope, gain_db=gain_db)
