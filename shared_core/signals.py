"""Channel RF conversions, carrier phase helpers, and complex magnitude."""

import math

import numpy as np
from scipy.fft import next_fast_len
from scipy.signal import filtfilt, firwin, hilbert, resample_poly

DDC_LOWPASS_TAPS = 64
DDC_LOWPASS_CUTOFF_OVER_FC = 0.8


def ddc_lowpass_coefficients(
    fs,
    fc,
    taps=DDC_LOWPASS_TAPS,
    cutoff_over_fc=DDC_LOWPASS_CUTOFF_OVER_FC,
    *,
    cutoff_hz=None,
    window="hamming",
):
    """FIR anti-alias low-pass used by the RF→IQ demodulation path.

    Defaults to the project DDC settings. The cutoff and window may be
    specified explicitly by an acquisition's metadata or simulator.
    """
    fs, fc = float(fs), float(fc)
    if not np.isfinite(fs) or fs <= 0 or not np.isfinite(fc) or fc <= 0:
        raise ValueError("DDC 低通需要有限正采样率和中心频率")
    if type(taps) is not int or taps < 2:
        raise ValueError("DDC 低通阶数必须是至少为 2 的整数")
    cutoff = cutoff_over_fc * fc if cutoff_hz is None else cutoff_hz
    if isinstance(cutoff, bool) or not 0.0 < cutoff < fs / 2.0:
        raise ValueError("DDC 低通截止频率必须位于 (0, fs/2)")
    return firwin(taps, cutoff / (fs / 2.0), window=window)


def ddc_lowpass_name(taps):
    if type(taps) is not int or taps < 2:
        raise ValueError("DDC 低通阶数必须是至少为 2 的整数")
    return f"firwin_{taps}_then_filtfilt"


def _rf_array(rf):
    values = np.asarray(rf)
    if values.ndim != 3 or min(values.shape) == 0:
        raise ValueError("RF must have nonempty [angle,time,channel] dimensions")
    if np.iscomplexobj(values):
        raise ValueError("RF must contain finite real samples")
    with np.errstate(over="ignore", invalid="ignore"):
        values = values.astype(np.float32, copy=False)
    if not np.isfinite(values).all():
        raise ValueError("RF must contain finite real samples")
    return values


def _rf_device_tensor(values, device):
    import torch

    if not values.flags.writeable or min(values.strides) < 0:
        values = values.copy()
    return torch.from_numpy(values).to(device)


def _validate_iq_sampling(fs, fc):
    if not np.isfinite(fs) or fs <= 0 or not np.isfinite(fc) or not 0 < fc < fs / 2:
        raise ValueError("IQ conversion requires fs > 0 and 0 < fc < fs/2")


def minimum_ddc_samples(taps=DDC_LOWPASS_TAPS):
    return 3 * taps + 1


def _validate_iq_filter(lpf_coeffs, time_count):
    coefficients = np.asarray(lpf_coeffs)
    if (
        coefficients.ndim != 1
        or coefficients.size < 2
        or coefficients.dtype.kind not in "iuf"
        or not np.isfinite(coefficients).all()
    ):
        raise ValueError("lpf_coeffs must be a finite real one-dimensional FIR filter")
    if time_count < minimum_ddc_samples(coefficients.size):
        raise ValueError("RF time samples must exceed the filtfilt padding length")
    return coefficients


def rf_to_analytic(rf, *, device=None):
    values = _rf_array(rf)
    if device is not None:
        import torch

        device = torch.device(device)
        if device.type == "cuda":
            angle_count, time_count, channel_count = values.shape
            mask = torch.zeros(time_count, dtype=torch.float32, device=device)
            mask[0] = 1
            mask[1 : (time_count + 1) // 2] = 2
            if time_count % 2 == 0:
                mask[time_count // 2] = 1

            angles_per_batch = max(1, 8_000_000 // (time_count * channel_count))
            imag = np.empty_like(values)
            for start in range(0, angle_count, angles_per_batch):
                stop = start + angles_per_batch
                block = _rf_device_tensor(values[start:stop], device)
                spectrum = torch.fft.fft(block, dim=1)
                spectrum.mul_(mask[None, :, None])
                imag[start:stop] = torch.fft.ifft(spectrum, dim=1).imag.contiguous().cpu().numpy()
            return values, imag
    return values, hilbert(values, axis=1).imag.astype(np.float32)


def _ddc_filter_kernel(time_count, coefficients, device):
    import torch

    radius = len(coefficients) - 1
    fft_length = next_fast_len(time_count + 4 * radius)
    # Forward/backward FIR is a centered convolution on the odd extension.
    taps = np.convolve(coefficients, coefficients[::-1])
    kernel = torch.fft.fft(torch.as_tensor(taps, dtype=torch.float32, device=device), n=fft_length)
    return radius, kernel


def _filter_ddc_block(block, carrier, radius, kernel):
    import torch

    mixed = block * carrier[:, None, :]
    left = 2 * mixed[..., :1] - mixed[..., 1:radius + 1].flip(-1)
    right = 2 * mixed[..., -1:] - mixed[..., -radius - 1:-1].flip(-1)
    spectrum = torch.fft.fft(torch.cat((left, mixed, right), dim=-1), n=kernel.numel())
    spectrum.mul_(kernel)
    return torch.fft.ifft(spectrum)[..., 2 * radius:2 * radius + block.shape[-1]]


def _cuda_ddc(values, oscillator, coefficients, device):
    import torch

    angle_count, time_count, channel_count = values.shape
    radius, kernel = _ddc_filter_kernel(time_count, coefficients, device)
    carrier = torch.from_numpy(oscillator).to(device)
    i_data = np.empty(values.shape, dtype=np.float32)
    q_data = np.empty_like(i_data)
    angles_per_batch = max(1, 4_000_000 // (time_count * channel_count))
    for start in range(0, angle_count, angles_per_batch):
        stop = start + angles_per_batch
        block = _rf_device_tensor(values[start:stop], device).transpose(1, 2)
        filtered = _filter_ddc_block(block, carrier[start:stop], radius, kernel)
        result = filtered.transpose(1, 2).contiguous().cpu().numpy()
        i_data[start:stop], q_data[start:stop] = result.real, result.imag
    return i_data, q_data


def rf_tensor_to_iq(rf, fs, fc, t0, lpf_coeffs):
    """Convert finite, device-resident RF to complex IQ at the original rate."""
    import torch

    if rf.ndim != 3 or min(rf.shape) == 0 or not rf.is_floating_point():
        raise ValueError("RF must have nonempty real [angle,time,channel] dimensions")
    _validate_iq_sampling(fs, fc)
    angle_count, time_count, channel_count = rf.shape
    starts = torch.as_tensor(t0, dtype=torch.float64, device=rf.device)
    if starts.ndim == 0:
        starts = starts.expand(angle_count)
    if starts.shape != (angle_count,):
        raise ValueError("t0 must be finite and scalar or one value per angle")
    coefficients = _validate_iq_filter(lpf_coeffs, time_count)

    block = rf.float().transpose(1, 2)
    limits = torch.aminmax(block)
    finite_rf, finite_starts = torch.stack((
        torch.isfinite(limits.min) & torch.isfinite(limits.max), torch.isfinite(starts).all(),
    )).tolist()
    if not finite_rf:
        raise ValueError("RF must contain finite real samples")
    if not finite_starts:
        raise ValueError("t0 must be finite and scalar or one value per angle")

    time = starts[:, None] + torch.arange(time_count, dtype=torch.float64, device=rf.device) / fs
    phase = (-2.0 * np.pi * fc) * time
    carrier = torch.complex(phase.cos().float(), phase.sin().float())
    radius, kernel = _ddc_filter_kernel(time_count, coefficients, rf.device)
    angles_per_batch = max(1, 4_000_000 // (time_count * channel_count))
    if angle_count <= angles_per_batch:
        return _filter_ddc_block(block, carrier, radius, kernel).transpose(1, 2)
    result = torch.empty(rf.shape, dtype=torch.complex64, device=rf.device)
    for start in range(0, angle_count, angles_per_batch):
        stop = start + angles_per_batch
        result[start:stop] = _filter_ddc_block(block[start:stop], carrier[start:stop], radius, kernel).transpose(1, 2)
    return result


def rf_to_iq(rf, fs, fc, t0, lpf_coeffs, decimation_factor=1, *, device=None):
    values = _rf_array(rf)
    _validate_iq_sampling(fs, fc)
    if type(decimation_factor) is not int or decimation_factor < 1:
        raise ValueError("decimation_factor must be a positive integer")
    starts = np.asarray(t0, dtype=np.float64)
    if starts.ndim == 0:
        starts = np.full(values.shape[0], starts.item())
    if starts.shape != (values.shape[0],) or not np.isfinite(starts).all():
        raise ValueError("t0 must be finite and scalar or one value per angle")
    coefficients = _validate_iq_filter(lpf_coeffs, values.shape[1])
    time = starts[:, None] + np.arange(values.shape[1])[None, :] / fs
    oscillator = np.exp(-1j * 2 * np.pi * fc * time).astype(np.complex64)
    use_cuda = False
    if device is not None:
        import torch

        device = torch.device(device)
        use_cuda = device.type == "cuda"
    if use_cuda:
        i_data, q_data = _cuda_ddc(values, oscillator, coefficients, device)
    else:
        mixed = values * oscillator[:, :, None]
        i_data = filtfilt(coefficients, 1, mixed.real, axis=1).astype(np.float32)
        q_data = filtfilt(coefficients, 1, mixed.imag, axis=1).astype(np.float32)
    if decimation_factor == 1:
        return i_data, q_data
    return decimate_iq(i_data, q_data, decimation_factor, axis=1)


def decimate_iq(i_data, q_data, factor, *, axis):
    return tuple(
        resample_poly(component, up=1, down=factor, axis=axis, window=("kaiser", 12.0)).astype(np.float32)
        for component in (i_data, q_data)
    )


def component_magnitude(real, imag):
    if not isinstance(real, np.ndarray):
        import torch

        if torch.is_tensor(real):
            return torch.hypot(real, imag)
    return np.hypot(np.asarray(real), np.asarray(imag))


def carrier_phase(frequency, travel_time):
    return 2.0 * math.pi * frequency * travel_time


def phase_factors(phase):
    import torch

    return torch.cos(phase), torch.sin(phase)


def rotate_components(real, imag, cosine, sine):
    return real * cosine - imag * sine, real * sine + imag * cosine


def phase_factors_from_travel_time(frequency, travel_time):
    return phase_factors(carrier_phase(frequency, travel_time))


def receive_phase_factors(frequency, total_travel_time, transmit_travel_time):
    return phase_factors_from_travel_time(
        frequency, total_travel_time - transmit_travel_time
    )


def rotate_iq_by_travel_time(real, imag, frequency, travel_time):
    cosine, sine = phase_factors_from_travel_time(frequency, travel_time)
    return rotate_components(real, imag, cosine, sine)
