import math
from types import SimpleNamespace

import numpy as np
import torch

from algorithms.shared_core.beamforming import validate_beamformer_input
from algorithms.shared_core.registry import validate_aperture_mode_options
from algorithms.shared_core.geometric import (
    GeometricColumns,
    aligned_pixels,
    coherence_tensors,
)
from shared_core.geometry import aperture_channel_count


def coherence_lowpass(cf, x, z, c, fc, pitch, nmax):
    dx = abs(float(np.median(np.diff(x)))) if len(x) > 1 else np.inf
    dz = abs(float(np.median(np.diff(z)))) if len(z) > 1 else np.inf
    sigma_f = (.6 * fc) / (2 * math.sqrt(2 * math.log(2)))
    axial_half = c * math.sqrt(2 * math.log(10)) / (4 * math.pi * sigma_f)
    hz = int(math.ceil(axial_half / dz))
    aperture = np.maximum((np.asarray(nmax) - 1) * pitch, pitch)
    lateral_half = 2.8523419 * (c / fc) * np.asarray(z) / (np.pi * aperture)
    hx = np.ceil(lateral_half / dx).astype(int)
    h, w = cf.shape
    integral = np.pad(cf.astype(np.float64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    rows, cols = np.arange(h), np.arange(w)
    r0, r1 = np.maximum(rows - hz, 0), np.minimum(rows + hz + 1, h)
    c0, c1 = np.maximum(cols[None, :] - hx[:, None], 0), np.minimum(cols[None, :] + hx[:, None] + 1, w)
    total = (integral[r1[:, None], c1] - integral[r0[:, None], c1]
             - integral[r1[:, None], c0] + integral[r0[:, None], c0])
    return total / ((r1 - r0)[:, None] * (c1 - c0)), {"axial_radius_pixels": hz,
            "lateral_radius_range_pixels": [int(hx.min()), int(hx.max())]}


def coherence_selection(data, nominal, interp, device, tensors, threshold=.12):
    if not 0 <= threshold <= 1:
        raise ValueError("CF threshold must be in [0, 1]")
    s = data.sample
    h, w = len(s.z_grid), len(s.x_grid)
    cf = np.empty(h * w, np.float32)
    max_k, min_k = np.empty(h * w, np.int64), np.empty(h * w, np.int64)
    elements = torch.arange(s.n_elem, device=device)
    candidates = torch.arange(1, s.n_elem + 1, device=device)
    offsets = torch.zeros(1, device=device)
    for first in range(0, h * w, 2048):
        ids = torch.arange(first, min(first + 2048, h * w), device=device)
        nmax = torch.as_tensor(nominal, device=device)[ids // w]
        channels = elements.expand(len(ids), -1)
        values, _ = aligned_pixels(data, ids, channels, offsets, tensors, interp)
        values = values[..., 0]
        starts = torch.round(tensors[0][ids % w, None] / s.pitch + (s.n_elem - candidates) / 2).long()
        starts = starts.clamp_min(0).minimum(s.n_elem - candidates)
        prefix = torch.nn.functional.pad(values.cumsum(1), (1, 0))
        sums = prefix.gather(1, starts + candidates) - prefix.gather(1, starts)
        energy = torch.nn.functional.pad(values.abs().square().cumsum(1), (1, 0))
        max_start = starts.gather(1, (nmax - 1)[:, None])
        max_sum = sums.gather(1, (nmax - 1)[:, None]).squeeze(1)
        max_energy = (energy.gather(1, max_start + nmax[:, None]) - energy.gather(1, max_start)).squeeze(1)
        cf[first:first + len(ids)] = (max_sum.abs().square() / (nmax * max_energy).clamp_min(
            torch.finfo(max_energy.dtype).tiny)).clamp(0, 1).cpu().numpy()
        allowed = (candidates >= ((nmax + 1) // 2)[:, None]) & (candidates <= nmax[:, None])
        amplitude = sums.abs()
        max_k[first:first + len(ids)] = (amplitude.masked_fill(~allowed, -torch.inf).argmax(1) + 1).cpu().numpy()
        min_k[first:first + len(ids)] = (amplitude.masked_fill(~allowed, torch.inf).argmin(1) + 1).cpu().numpy()
    filtered, kernel = coherence_lowpass(cf.reshape(h, w), s.x_grid, s.z_grid, s.c, s.fc, s.pitch, nominal)
    main = filtered >= threshold
    selected = np.where(main, max_k.reshape(h, w), min_k.reshape(h, w))
    return selected, {"selection": "Li ARAT selector", "CF_threshold": threshold,
                      "N_min": "ceil(Nmax/2)", "filter": kernel,
                      "filter_model": "2D box, -20 dB rectangular-aperture / Gaussian-pulse PSF; assumed 60% bandwidth",
                      "mainlobe_fraction": float(main.mean()), "mean_filtered_CF": float(filtered.mean())}

def das_pixels(data, counts, opts, device, tensors, reference=None):
    s = data.sample
    flat = counts.ravel()
    signal = np.zeros(flat.size, np.complex64)
    scaled = np.zeros_like(signal) if reference is not None else None
    ref = reference.ravel() if reference is not None else None
    offsets = torch.zeros(1, device=device)
    angle = float(data.selected_angles[0])
    width = len(s.x_grid)
    for k in np.unique(flat):
        k = int(k)
        if k <= 0:
            continue
        group = np.flatnonzero(flat == k)
        for first in range(0, len(group), 2048):
            positions = group[first:first + 2048]
            ids = torch.as_tensor(positions, device=device)
            x, z = tensors[0][ids % width], tensors[1][ids // width]
            starts = torch.round(x / s.pitch + (s.n_elem - k) / 2).long().clamp(0, s.n_elem - k)
            channels = starts[:, None] + torch.arange(k, device=device)
            active, valid = aligned_pixels(data, ids, channels, offsets, tensors, opts.interp)
            total = active[..., 0].sum(1)
            tx = x * np.sin(angle) + z * np.cos(angle)
            total = total * torch.exp(1j * (2 * torch.pi * s.fc / s.c) * tx)
            valid_count = valid[..., 0].sum(1).clamp_min(1)
            signal[positions] = (total / valid_count).cpu().numpy()
            if scaled is not None:
                denominator = torch.as_tensor(ref[positions], device=device).clamp_min(1)
                scaled[positions] = (total / denominator).cpu().numpy()
    return signal.reshape(counts.shape), None if scaled is None else scaled.reshape(counts.shape)




 
class AdaptiveAperture:
    def __init__(self, beamformer_class, z, x, n, pitch, c, fc, fs, t0, angles, options, device, overrides, builder, strategy):
        from shared_core.validation import resolve_device

        validate_aperture_mode_options("arat", vars(options))
        if overrides:
            raise ValueError("ARAT does not accept aperture overrides")
        self.beamformer_class = beamformer_class
        self.strategy = strategy
        self.builder = builder
        self.z, self.x, self.n, self.pitch = z, x, n, pitch
        self.c, self.fc, self.fs, self.t0, self.angles = c, fc, fs, t0, angles
        self.options, self.device, self.overrides = options, resolve_device(device), overrides

    @torch.inference_mode()
    def __call__(self, i_data, q_data, selected_angles, t_starts, fs):
        validate_beamformer_input(i_data, q_data, selected_angles, fs, self.fs, self.n)
        times = np.asarray(t_starts).reshape(-1)
        if times.size == 1:
            times = np.repeat(times, len(selected_angles))
        if times.size != len(selected_angles):
            raise ValueError("Time starts must match selected angles")
        opts = self.options
        normalization = getattr(opts, "arat_normalization", "nominal")
        if normalization not in ("sum", "nominal", "active"):
            raise ValueError("Invalid ARAT normalization")
        if opts.dynamic_aperture:
            nominal = np.clip(aperture_channel_count(np.asarray(self.z, np.float64), opts.f_number, self.pitch),
                              1, self.n).astype(np.int64)
        else:
            nominal = np.full(len(self.z), self.n, dtype=np.int64)
        reference = np.broadcast_to(nominal[:, None], (len(self.z), len(self.x)))
        sample = SimpleNamespace(z_grid=self.z, x_grid=self.x, n_elem=self.n, pitch=self.pitch,
                                 c=self.c, fc=self.fc, fs=self.fs)
        output = np.zeros(reference.shape, np.complex64)
        self.last_aperture_counts = []
        for a in range(len(selected_angles)):
            angles, t0 = selected_angles[a:a + 1], times[a:a + 1]
            data = SimpleNamespace(sample=sample, i_data=i_data[a:a + 1], q_data=q_data[a:a + 1],
                                   selected_angles=angles, t0=t0)
            tensors = coherence_tensors(data, self.device)
            counts, _ = coherence_selection(data, nominal, opts.interp, self.device, tensors,
                                            getattr(opts, "cf_threshold", .12))
            self.last_aperture_counts.append(counts)
            if self.strategy == "das":
                active, scaled = das_pixels(data, counts, opts, self.device, tensors, reference)
                output += active if normalization == "active" else scaled if normalization == "nominal" else scaled * reference
            else:
                self.counts = counts
                k = torch.as_tensor(counts, device=self.device)
                starts = torch.round(tensors[0][None, :] / self.pitch + (self.n - k) / 2)
                self.starts = starts.long().clamp_min(0).minimum(self.n - k).cpu().numpy()
                value, valid_counts = GeometricColumns._receive_mv(
                    self, data.i_data, data.q_data, angles, t0, fs, return_counts=True,
                )
                scale = 1 if normalization == "active" else valid_counts / reference if normalization == "nominal" else valid_counts
                output += value * scale
        output /= len(selected_angles)
        return output.real.copy(), output.imag.copy()
