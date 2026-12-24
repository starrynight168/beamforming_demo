import math
from types import SimpleNamespace

import numpy as np
import torch

from algorithms.shared_core.beamforming import (
    interpolate_channel_samples,
    load_joint_covariance,
    mv_row_output,
    optional_aperture_window_1d,
    validate_beamformer_input,
)
from algorithms.shared_core.mv_math import normalized_mv_weights, spatial_temporal_covariance
from shared_core.geometry import geometric_aperture
from shared_core.validation import resolve_device


def aligned_pixels(data, pixel_ids, channels, offsets, tensors, interp):
    s = data.sample
    x_grid, z_grid, elements, i, q = tensors
    width = len(s.x_grid)
    x, z = x_grid[pixel_ids % width], z_grid[pixel_ids // width]
    rx = torch.sqrt((x[:, None] - elements[channels]).square() + z[:, None].square())
    angle = float(data.selected_angles[0])
    tx = x * math.sin(angle) + z * math.cos(angle)
    sample = ((rx + tx[:, None]) * (s.fs / s.c) - float(data.t0[0]) * s.fs)[..., None] + offsets
    valid = (sample >= 0) & (sample <= i.shape[0] - 1)
    iv, qv = interpolate_channel_samples(i, q, sample, channels[..., None], interp)
    values = torch.complex(iv, qv) * torch.exp(1j * (2 * torch.pi * s.fc / s.c) * rx[..., None])
    return values * valid, valid


def coherence_tensors(data, device):
    s = data.sample
    return (torch.as_tensor(s.x_grid, dtype=torch.float32, device=device),
            torch.as_tensor(s.z_grid, dtype=torch.float32, device=device),
            (torch.arange(s.n_elem, device=device) - (s.n_elem - 1) / 2) * s.pitch,
            torch.as_tensor(data.i_data[0], device=device), torch.as_tensor(data.q_data[0], device=device))


def pixel_mv(data, selected, opts, device, tensors, start_indices=None, beamformer=None):
    s = data.sample
    flat = selected.ravel()
    output = np.zeros(flat.size, np.complex64)
    actual = np.zeros(flat.size, np.int64)
    offsets = torch.arange(-(opts.temporal_win // 2), opts.temporal_win // 2 + 1, device=device)
    for k in np.unique(flat):
        k = int(k)
        if k == 0:
            continue
        group = np.flatnonzero(flat == k)
        size = min(max(int(k * opts.subarray_ratio), 2), k)
        batch = min(1024, max(16, 2_000_000 // (size * size)))
        eye = torch.eye(size, dtype=torch.complex64, device=device)
        for first in range(0, len(group), batch):
            positions = group[first:first + batch]
            ids = torch.as_tensor(positions, device=device)
            if start_indices is None:
                starts = torch.round(tensors[0][ids % len(s.x_grid)] / s.pitch + (s.n_elem - k) / 2)
                starts = starts.long().clamp(0, s.n_elem - k)
            else:
                starts = torch.as_tensor(start_indices.ravel()[positions], device=device)
            channels = starts[:, None] + torch.arange(k, device=device)
            active, valid = aligned_pixels(data, ids, channels, offsets, tensors, opts.interp)
            if beamformer is None:
                subarrays, covariance = spatial_temporal_covariance(active, size, opts.temporal_win,
                                                                      opts.fbss, normalize=True)
            else:
                subarrays, covariance = beamformer.estimate_covariance(active, size, opts.temporal_win, opts.fbss)
            loaded = load_joint_covariance(covariance, opts.mv_dl, eye)
            steering = torch.ones((len(ids), size, 1), dtype=active.dtype, device=device)
            weights = (normalized_mv_weights(loaded, steering) if beamformer is None
                       else beamformer.solve_weights(loaded, steering))
            if beamformer is None:
                row = {"window": None, "aperture_window": None}
            else:
                row = {"window": optional_aperture_window_1d(k - size + 1, opts.window, device),
                       "aperture_window": optional_aperture_window_1d(k, opts.window, device)}
            result = mv_row_output(weights, subarrays, active, valid, row, valid_is_active=True)
            if beamformer is not None:
                result = beamformer.weight_rx_output(result, active)
            angle = float(data.selected_angles[0])
            tx = tensors[0][ids % len(s.x_grid)] * math.sin(angle) + tensors[1][ids // len(s.x_grid)] * math.cos(angle)
            result = result.reshape(-1) * torch.exp(1j * (2 * torch.pi * s.fc / s.c) * tx)
            output[positions] = result.reshape(-1).cpu().numpy()
            actual[positions] = valid[..., opts.temporal_win // 2].sum(1).cpu().numpy()
    return output.reshape(selected.shape), actual.reshape(selected.shape)


class GeometricColumns:
    def __init__(self, beamformer_class, z, x, n, pitch, c, fc, fs, t0, angles, options, device, overrides, builder):
        self.beamformer_class = beamformer_class
        self.builder = builder
        self.z, self.x, self.n, self.pitch = z, x, n, pitch
        self.c, self.fc, self.fs, self.t0, self.angles = c, fc, fs, t0, angles
        self.options, self.device, self.overrides = options, device, overrides
        self.counts, self.starts, _ = geometric_aperture(x, z, pitch, n, options.f_number)

    def __call__(self, i_data, q_data, selected_angles, t_starts, fs):
        pass

        validate_beamformer_input(i_data, q_data, selected_angles, fs, self.fs, self.n)
        starts = np.asarray(t_starts).reshape(-1)
        if starts.size not in (1, len(selected_angles)):
            raise ValueError("Time starts must match selected angles")
        if (getattr(self.beamformer_class, "estimate_covariance", None)
                and self.options.signal_domain == "iq" and getattr(self.options, "mv_axis", "rx") == "rx"
                and not self.overrides):
            return self._receive_mv(i_data, q_data, selected_angles, t_starts, fs)
        i_out = np.zeros((len(self.z), len(self.x)), np.float32)
        q_out = np.zeros_like(i_out)
        for col in range(len(self.x)):
            counts = self.counts[:, col]
            starts = self.starts[:, col]
            opts = SimpleNamespace(**vars(self.options))
            opts.aperture_mode = "discrete"
            opts._receive_counts = np.maximum(counts, 1)
            opts._receive_starts = np.minimum(starts, self.n - opts._receive_counts)[:, None]
            bf = self.builder(self.beamformer_class, self.z, self.x[col:col + 1], self.n,
                                  self.pitch, self.c, self.fc, self.fs, self.t0, self.angles,
                                  opts, self.device, self.overrides)
            i, q = bf(i_data, q_data, selected_angles, t_starts, fs)
            i_out[:, col] = np.where(counts > 0, i[:, 0], 0)
            q_out[:, col] = np.where(counts > 0, q[:, 0], 0)
            del bf
        return i_out, q_out

    def _receive_mv(self, i_data, q_data, selected_angles, t_starts, fs, *, return_counts=False):
        device = resolve_device(self.device)
        opts = SimpleNamespace(**vars(self.options))
        opts.aperture_mode = "discrete"
        delegate = self.builder(self.beamformer_class, self.z[:1], self.x[:1], self.n, self.pitch,
                                    self.c, self.fc, self.fs, self.t0, self.angles, opts, device)
        delegate._covariance_windows = {
            k: optional_aperture_window_1d(k - min(max(int(k * opts.subarray_ratio), 2), k) + 1,
                                           opts.window, device)
            for k in np.unique(self.counts) if k > 0
        }
        starts = np.asarray(t_starts).reshape(-1)
        if starts.size == 1:
            starts = np.repeat(starts, len(selected_angles))
        sample = SimpleNamespace(z_grid=self.z, x_grid=self.x, n_elem=self.n, pitch=self.pitch,
                                 c=self.c, fc=self.fc, fs=self.fs)
        output = np.zeros((len(self.z), len(self.x)), np.complex64)
        counts = np.zeros(output.shape, np.float64) if return_counts else None
        for a in range(len(selected_angles)):
            data = SimpleNamespace(sample=sample, i_data=i_data[a:a + 1], q_data=q_data[a:a + 1],
                                   selected_angles=selected_angles[a:a + 1], t0=starts[a:a + 1])
            value, valid_counts = pixel_mv(data, self.counts, opts, device, coherence_tensors(data, device),
                                           self.starts, delegate)
            output += value
            if counts is not None:
                counts += valid_counts
        output /= len(selected_angles)
        if counts is not None:
            return output, counts / len(selected_angles)
        return output.real.copy(), output.imag.copy()
