"""RF-domain MV computations shared by evaluation tools."""

import numpy as np
import torch
from scipy.signal import welch

from algorithms.shared_core.beamforming import (
    defer_mv_solve_checks,
    dynamic_aperture_channel_count,
    interpolate_channel_samples,
    load_joint_covariance,
    normalized_mv_weights,
    spatial_temporal_covariance,
)
from algorithms.shared_core.runtime import build_beamformer, run_beamformer
from shared_core.cli_logging import emit
from shared_core.data import input_is_normalized
from shared_core.depth_grid import beamforming_depth_grid, resample_depth
from shared_core.geometry import (
    element_positions,
    plane_wave_distance,
    receive_distance,
)
from shared_core.images import beamformed_envelope
from shared_core.signals import rf_to_analytic


def read_center_iq(hf, sample_idx, channel_count):
    required = ("iq_angles", "iq_fs", "iq_t0", "iq_length", "iq_i", "iq_q")
    missing = [name for name in required if name not in hf]
    if missing:
        raise ValueError(f"H5 lacks IQ fields required for comparison: {', '.join(missing)}")
    shape = hf["iq_i"].shape
    if (len(shape) != 4 or hf["iq_q"].shape != shape or shape[-1] != channel_count
            or not 0 <= sample_idx < shape[0]):
        raise ValueError("IQ 分量必须是匹配的 [N,A,T,C] 数组")
    angles = hf["iq_angles"][:]
    if angles.shape != (shape[1],) or not angles.size or not np.isfinite(angles).all():
        raise ValueError("iq_angles 必须与 IQ 角度维度匹配且有限")
    if hf["iq_length"].shape != (shape[0],) or hf["iq_t0"].shape != shape[:2]:
        raise ValueError("iq_length/iq_t0 必须与 IQ 样本和角度维度匹配")
    length = hf["iq_length"][sample_idx]
    if not isinstance(length, np.integer) or not 2 <= length <= shape[2]:
        raise ValueError("iq_length 必须是有效 IQ 样本长度")
    selected = int(np.argmin(np.abs(angles)))
    fs = float(hf["iq_fs"][()])
    t0 = float(hf["iq_t0"][sample_idx, selected])
    if not np.isfinite((fs, t0)).all() or fs <= 0:
        raise ValueError("IQ 采样频率必须是有限正数，时间起点必须有限")
    selection = np.s_[sample_idx, selected:selected + 1, :length]
    real, imag = hf["iq_i"][selection], hf["iq_q"][selection]
    scale = 1.0
    if input_is_normalized(hf, "iq"):
        if "linear_scale_ref" not in hf:
            raise ValueError("Normalized IQ requires H5 linear_scale_ref")
        scale = float(hf["linear_scale_ref"][sample_idx])
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("linear_scale_ref must be finite and positive")
    if np.iscomplexobj(real) or np.iscomplexobj(imag):
        raise ValueError("IQ 分量必须是实数数组")
    real = real.astype(np.float32, copy=False)
    imag = imag.astype(np.float32, copy=False)
    if scale != 1.0:
        real *= scale
        imag *= scale
    if not np.isfinite(real).all() or not np.isfinite(imag).all():
        raise ValueError("有效 IQ 样本必须有限")
    return real, imag, float(angles[selected]), fs, t0


def prepare_analytic_rf(raw):
    return rf_to_analytic(np.asarray(raw, dtype=np.float32)[None])


def rf_mv(raw, x, z, angle, fs, c, pitch, t0, loading, ratio, temporal_win, device, f_number=1.5, dynamic_aperture=True, interp="cubic", fbss=True, complex_weights=False, *, prepared_analytic=None):
    from types import SimpleNamespace

    from algorithms.mv import RowDynamicMVBeamformerIQ
    if complex_weights:
        real, imag = prepare_analytic_rf(raw) if prepared_analytic is None else prepared_analytic
        domain = "analytic_rf"
    else:
        signal = np.asarray(raw, dtype=np.float32)[None]
        real, imag = signal, np.zeros_like(signal)
        domain = "rf"
    options = SimpleNamespace(f_number=f_number, dynamic_aperture=dynamic_aperture,
                              window="rect", interp=interp, signal_domain=domain,
                              mv_dl=loading, fbss=fbss, subarray_ratio=ratio,
                              temporal_win=temporal_win)
    angles = np.array([angle])
    starts = np.array([t0])
    beamformer = build_beamformer(
        RowDynamicMVBeamformerIQ, z, x, raw.shape[1], pitch, c, fs / 4, fs,
        starts, angles, options, device,
    )
    out_real, out_imag, _ = run_beamformer(
        beamformer, real, imag, angles, starts, fs, device,
    )
    return out_real + 1j * out_imag if complex_weights else out_real



def rf_mv_signed_and_envelope(raw, x, z, angle, fs, c, pitch, t0, loading, ratio, temporal_win, device, f_number=1.5, dynamic_aperture=True, interp="cubic", fbss=True):
    z_dense = beamforming_depth_grid(z, "rf")
    signed_dense = rf_mv(
        raw, x, z_dense, angle, fs, c, pitch, t0, loading, ratio, temporal_win, device,
        f_number, dynamic_aperture, interp, fbss,
    )
    signed = resample_depth(signed_dense, z_dense, z)
    envelope = beamformed_envelope(
        signed_dense,
        np.zeros_like(signed_dense),
        z_dense,
        z,
        0.0,
        False,
        0.0,
        "rf",
    )
    return signed, envelope


def estimate_stft_frequency_bands(raw, fs, fc, window_len):
    nperseg = min(1024, len(raw))
    freq, power = welch(raw, fs=fs, axis=0, nperseg=nperseg)
    mean_power = power.mean(axis=1)
    search = (freq >= 0.5 * fc) & (freq <= 1.5 * fc)
    peak_idx = np.flatnonzero(search)[np.argmax(mean_power[search])]
    peak_db = 10 * np.log10(np.maximum(mean_power, 1e-30))
    stft_freq = np.fft.fftfreq(window_len, d=1 / fs)
    positive_bins = np.arange(1, (window_len + 1) // 2)
    bands = {}
    for threshold in (6, 20):
        mask = peak_db >= peak_db[peak_idx] - threshold
        left = right = int(peak_idx)
        while left > 0 and mask[left - 1]:
            left -= 1
        while right + 1 < len(mask) and mask[right + 1]:
            right += 1
        low, high = float(freq[left]), float(freq[right])
        bins = positive_bins[(stft_freq[positive_bins] >= low) & (stft_freq[positive_bins] <= high)]
        if not len(bins):
            bins = np.array([positive_bins[np.argmin(np.abs(stft_freq[positive_bins] - freq[peak_idx]))]])
        bands[threshold] = {
            "peak_hz": float(freq[peak_idx]),
            "band_hz": [low, high],
            "bins": bins.astype(int).tolist(),
            "frequencies_hz": stft_freq[bins].astype(float).tolist(),
        }
    return bands


def stft_frequency_mv(raw, x, z, angle, fs, fc, c, pitch, t0, loading, ratio, temporal_win, device, window_len=16, selected_bins=None, f_number=1.5, dynamic_aperture=True, interp="cubic", fbss=True, *, prepared_analytic=None):
    if window_len < 3:
        raise ValueError("STFT window length must be at least 3")
    _, quadrature = prepare_analytic_rf(raw) if prepared_analytic is None else prepared_analytic
    real = torch.as_tensor(raw, device=device)
    imag = torch.as_tensor(quadrature[0], device=device)
    xs = torch.as_tensor(x, device=device)
    n_channels = raw.shape[1]
    positions = element_positions(n_channels, pitch, device=device)
    angle_t = torch.tensor(angle, device=device)
    channel = torch.arange(n_channels, device=device)
    center_channel = torch.argmin(torch.abs(xs[:, None] - positions[None, :]), dim=1)
    frame_hop = max(1, round(window_len * 0.1))
    frame_offsets = (torch.arange(temporal_win, device=device) - temporal_win // 2) * frame_hop
    sample_offsets = torch.arange(window_len, device=device) - window_len // 2
    offsets = frame_offsets[:, None] + sample_offsets[None, :]
    window = torch.hann_window(window_len, periodic=False, device=device)
    reconstruction_scale = window_len * window[window_len // 2]
    frequencies = torch.fft.fftfreq(window_len, d=1 / fs).to(device)
    positive_bins = torch.arange(1, (window_len + 1) // 2, device=device)
    if selected_bins is None:
        selected_bins = positive_bins[torch.argsort(torch.abs(frequencies[positive_bins] - fc))[:3]]
    selected_bins = torch.as_tensor(selected_bins, dtype=torch.long, device=device).sort().values
    selected_bin_values = selected_bins.cpu().tolist()
    selected_frequencies = frequencies[selected_bins].cpu().numpy()
    phase = 2 * torch.pi * selected_bins.float() * (window_len // 2) / window_len
    reconstruction_phase = torch.complex(torch.cos(phase), torch.sin(phase))
    result = torch.empty((len(z), len(x)), dtype=torch.complex64, device=device)
    receive_cache = {}
    with torch.no_grad(), defer_mv_solve_checks():
        for row, depth in enumerate(z):
            aperture = dynamic_aperture_channel_count(float(depth), f_number, pitch, n_channels, dynamic_aperture)
            if aperture not in receive_cache:
                length = min(max(int(aperture * ratio), 2), aperture)
                start = (center_channel - aperture // 2).clamp(0, n_channels - aperture)
                active = start[:, None] + channel[None, :aperture]
                eye = torch.eye(length, dtype=torch.complex64, device=device)
                ones = torch.ones((len(x), length, 1), dtype=torch.complex64, device=device)
                receive_cache[aperture] = (length, active[:, :, None, None], positions[active], eye, ones)
            length, active, active_positions, eye, ones = receive_cache[aperture]
            tx = plane_wave_distance(xs, float(depth), torch.cos(angle_t), torch.sin(angle_t)) / c
            rx = receive_distance(xs[:, None], float(depth), active_positions) / c
            center_sample = ((tx[:, None] + rx - t0) * fs)[:, :, None, None]
            sample_index = center_sample + offsets[None, None, :, :]
            valid = (sample_index >= 0) & (sample_index <= len(raw) - 1)
            ir, iq = interpolate_channel_samples(real, imag, sample_index, active, interp)
            signal = torch.complex(ir, iq) * valid * window
            spectrum = torch.fft.fft(signal, dim=-1)
            row_output = torch.zeros(len(x), dtype=torch.complex64, device=device)
            for freq_idx, phase_factor in zip(selected_bin_values, reconstruction_phase):
                snapshots, cov = spatial_temporal_covariance(spectrum[..., freq_idx], length, temporal_win, fbss)
                cov = load_joint_covariance(cov, loading, eye)
                weights = normalized_mv_weights(cov, ones)
                center = snapshots[:, :, :, temporal_win // 2].mean(dim=2)
                row_output += (weights.squeeze(-1).conj() * center).sum(dim=1) * phase_factor
            result[row] = row_output / reconstruction_scale
            if (row + 1) % 100 == 0:
                emit(None, "progress", f"STFT-FD MV {row + 1}/{len(z)}")
    return result.cpu().numpy(), selected_frequencies
