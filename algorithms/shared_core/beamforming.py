"""Shared beamforming geometry and numerical kernels."""

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import torch

from shared_core.geometry import (
    aperture_channel_count,
    element_positions,
    receive_distance,
)
from shared_core.interpolation import interpolate_samples


def aperture_half_width(depth, f_number, n_channels, pitch, dynamic_aperture):
    if dynamic_aperture:
        return depth / (2.0 * f_number)
    return torch.full_like(depth, (n_channels - 1) * pitch / 2.0)


def dynamic_aperture_channel_count(
    depth,
    f_number,
    pitch,
    n_channels,
    dynamic_aperture,
):
    if not dynamic_aperture:
        return n_channels
    count = int(aperture_channel_count(depth, f_number, pitch))
    if count < 1:
        raise ValueError("动态孔径必须包含至少一个物理通道")
    return min(count, n_channels)


def aperture_start_indices(x_positions, n_channels, aperture_size, pitch):
    starts = torch.round(
        x_positions / pitch + (n_channels - aperture_size) / 2
    )
    if torch.is_tensor(aperture_size):
        return torch.minimum(starts.long().clamp_min(0), n_channels - aperture_size)
    return starts.long().clamp(0, n_channels - aperture_size)


def _aperture_window(x_norm, window_type, tukey_alpha, kaiser_beta):
    if window_type == "rect":
        return torch.ones_like(x_norm)
    if window_type == "tukey":
        win = torch.ones_like(x_norm)
        transition = x_norm > (1.0 - tukey_alpha)
        val = 0.5 * (
            1.0 + torch.cos(torch.pi * (x_norm - (1.0 - tukey_alpha)) / tukey_alpha)
        )
        win[transition] = val[transition]
        return win
    if window_type == "hann":
        return 0.5 * (1.0 + torch.cos(torch.pi * x_norm))
    if window_type == "hamming":
        return 0.54 + 0.46 * torch.cos(torch.pi * x_norm)
    if window_type == "blackman":
        return (0.42 + 0.5 * torch.cos(torch.pi * x_norm) + 0.08 * torch.cos(2.0 * torch.pi * x_norm)).clamp_min(0)
    if window_type == "kaiser":
        beta = torch.as_tensor(kaiser_beta, dtype=x_norm.dtype, device=x_norm.device)
        arg = beta * torch.sqrt(torch.clamp(1.0 - x_norm.square(), min=0.0))
        return torch.i0(arg) / torch.i0(beta)
    raise ValueError(f"Unsupported window type: {window_type}")


def aperture_window_from_dx(dx, half_a, window_type, tukey_alpha=0.25, kaiser_beta=8.6):
    x_norm = dx.abs() / (half_a + 1e-9)
    in_aperture = (x_norm <= 1.0).float()
    if window_type == "rect":
        return in_aperture
    win = _aperture_window(x_norm, window_type, tukey_alpha, kaiser_beta)
    weighted = torch.where(in_aperture.bool(), win.clamp_min(0), torch.zeros_like(win))
    return torch.where(
        in_aperture.sum(-1, keepdim=True) <= 2,
        in_aperture,
        weighted,
    )


def aperture_window_1d(
    k,
    window_type,
    device,
    dtype=torch.float32,
    tukey_alpha=0.25,
    kaiser_beta=8.6,
):
    if k < 1:
        raise ValueError("aperture size must be positive")
    if window_type == "rect" or k <= 2:
        return torch.ones(k, dtype=dtype, device=device)
    x = torch.linspace(-1.0, 1.0, k, dtype=dtype, device=device)
    return _aperture_window(x.abs(), window_type, tukey_alpha, kaiser_beta)


def optional_aperture_window_1d(k, window_type, device, dtype=torch.float32):
    if window_type == "rect":
        return None
    return aperture_window_1d(k, window_type, device, dtype=dtype)


def channel_tensor(data, device):
    values = np.asarray(data, dtype=np.float32)
    if min(values.strides) < 0 or not values.flags.writeable:
        values = values.copy()
    return torch.from_numpy(values).to(device)


def discrete_receive_rows(z_grid, x, n_channels, pitch, f_number, dynamic, *, aperture_counts=None,
                          aperture_starts=None):
    if aperture_counts is not None:
        aperture_counts = np.asarray(aperture_counts)
        if (not dynamic or aperture_counts.shape != (len(z_grid),)
                or aperture_counts.dtype.kind not in "iu"
                or np.any((aperture_counts < 1) | (aperture_counts > n_channels))):
            raise ValueError("Dynamic aperture requires one valid integer channel count per depth")
    cached = {}
    offsets = torch.arange(n_channels, device=x.device)
    if aperture_starts is not None:
        aperture_starts = np.asarray(aperture_starts)
        if (aperture_counts is None or aperture_starts.shape != (len(z_grid), len(x))
                or aperture_starts.dtype.kind not in "iu" or np.any(aperture_starts < 0)
                or np.any(aperture_starts + aperture_counts[:, None] > n_channels)):
            raise ValueError("Invalid receive aperture starts")
    for index, depth in enumerate(z_grid):
        count = (dynamic_aperture_channel_count(depth, f_number, pitch, n_channels, dynamic)
                 if aperture_counts is None else int(aperture_counts[index]))
        key = (count, tuple(aperture_starts[index])) if aperture_starts is not None else count
        if key not in cached:
            starts = (torch.as_tensor(aperture_starts[index], device=x.device) if aperture_starts is not None
                      else aperture_start_indices(x, n_channels, count, pitch))
            cached[key] = (count, starts, starts[:, None] + offsets[:count])
        yield cached[key]


def select_receive_channels(values, indices):
    return values if indices is None else values.gather(-1, indices)


class ReceiveAperture:
    def __init__(self, z_grid, x, n_channels, pitch, f_number, dynamic, window, *, geometry=None):
        self.n_channels = n_channels
        self.channels = torch.arange(n_channels, device=x.device).view(1, 1, -1)
        self.starts = None
        self.counts = None
        if not dynamic:
            weights = aperture_window_1d(n_channels, window, x.device)
            self.window = (weights / (weights.sum() + 1e-9)).expand(len(z_grid), len(x), -1)
            return

        if geometry is None:
            weights = torch.zeros((len(z_grid), len(x), n_channels), device=x.device, dtype=torch.float32)
            depths = np.asarray(z_grid, dtype=np.float32).astype(np.float64)
            rows = list(discrete_receive_rows(depths, x, n_channels, pitch, f_number, dynamic))
            self.counts = [count for count, _, _ in rows]
            self.starts = torch.stack([starts for _, starts, _ in rows])
            windows = {count: aperture_window_1d(count, window, x.device) for count in set(self.counts)}
            for row, (count, _, indices) in enumerate(rows):
                weights[row].scatter_(1, indices, windows[count].expand(len(x), -1))
        else:
            x_mesh, z_mesh, elements = geometry
            half_width = aperture_half_width(z_mesh[..., None], f_number, n_channels, pitch, dynamic)
            weights = aperture_window_from_dx(x_mesh[..., None] - elements, half_width, window)
            active = weights != 0
            self.starts = torch.where(active, self.channels, n_channels).amin(dim=-1)
            ends = torch.where(active, self.channels, -1).amax(dim=-1)
            self.counts = (ends - self.starts + 1).amax(dim=-1).clamp_min(1).cpu().tolist()
        self.window = weights / (weights.sum(-1, keepdim=True) + 1e-9)

    def block(self, distances, start, stop):
        distances = distances[start:stop]
        weights = self.window[start:stop]
        if self.counts is None:
            return distances, weights, self.channels
        count = max(self.counts[start:stop])
        if count == self.n_channels:
            return distances, weights, self.channels
        # Shift a padded span at the right edge without dropping any active channels.
        starts = self.starts[start:stop].clamp_max(self.n_channels - count)
        indices = starts[..., None] + self.channels[..., :count]
        return (select_receive_channels(distances, indices),
                select_receive_channels(weights, indices), indices)


def build_row_dynamic_geometry(
    z_grid,
    x_grid,
    n_elem,
    pitch,
    c,
    fc,
    fs,
    f_number,
    dynamic_aperture,
    window,
    subarray_ratio,
    temporal_win,
    device,
    *,
    aperture_counts=None,
    aperture_starts=None,
):
    """Build shared geometry and row caches for MV-family beamformers."""
    if temporal_win < 1 or temporal_win % 2 != 1:
        raise ValueError("temporal_win must be a positive odd integer")
    if not np.isfinite(subarray_ratio) or not 0 < subarray_ratio <= 1:
        raise ValueError("subarray_ratio must be in (0,1]")
    height, width, n_channels = len(z_grid), len(x_grid), n_elem
    x_tensor = torch.from_numpy(x_grid).float().to(device)
    z_tensor = torch.from_numpy(z_grid).float().to(device)
    lateral_channel = element_positions(n_channels, pitch, device=device)
    x_mesh, z_mesh = torch.meshgrid(x_tensor, z_tensor, indexing="xy")
    drs = receive_distance(x_mesh[..., None], z_mesh[..., None], lateral_channel) * (fs / c)
    ch = torch.arange(n_channels, device=device).view(1, n_channels, 1)
    row_cache = []
    cache_by_size = {}
    depths = np.asarray(z_grid, dtype=np.float32).astype(np.float64)
    apertures = discrete_receive_rows(depths, x_tensor, n_channels, pitch, f_number, dynamic_aperture,
                                      aperture_counts=aperture_counts, aperture_starts=aperture_starts)
    for row_index, (aperture_size, _, ch_idx) in enumerate(apertures):
        key = (aperture_size, tuple(aperture_starts[row_index])) if aperture_starts is not None else aperture_size
        if key in cache_by_size:
            row_cache.append(cache_by_size[key])
            continue
        subarray_size = min(max(int(aperture_size * subarray_ratio), 2), aperture_size)
        subarray_count = aperture_size - subarray_size + 1
        cached = {
            "aperture_size": aperture_size,
            "subarray_size": subarray_size,
            "subarray_count": subarray_count,
            "ch_idx": ch_idx if aperture_size < n_channels else None,
            "ch_idx_t": ch_idx.unsqueeze(-1).expand(-1, -1, temporal_win),
            "window": optional_aperture_window_1d(subarray_count, window, device),
            "aperture_window": optional_aperture_window_1d(aperture_size, window, device),
            "eye": torch.eye(
                subarray_size,
                dtype=torch.complex64,
                device=device,
            ).unsqueeze(0),
            "ones": torch.ones(
                (width, subarray_size, 1),
                dtype=torch.complex64,
                device=device,
            ),
        }
        cache_by_size[key] = cached
        row_cache.append(cached)
    return {
        "height": height,
        "width": width,
        "N": n_channels,
        "x_grid": x_tensor,
        "z_grid": z_tensor,
        "pitch": pitch,
        "fc": float(fc),
        "fs": fs,
        "sc": fs / c,
        "x_mesh": x_mesh,
        "z_mesh": z_mesh,
        "drs": drs,
        "ch": ch,
        "row_cache": row_cache,
    }


_MV_SOLVE_FAILURES = ContextVar("mv_solve_failures", default=None)


@contextmanager
def defer_mv_solve_checks():
    failures = {}
    token = _MV_SOLVE_FAILURES.set(failures)
    try:
        yield
        for failed in failures.values():
            if failed.item():
                raise torch.linalg.LinAlgError("MV covariance solve failed for at least one pixel")
    finally:
        _MV_SOLVE_FAILURES.reset(token)


def normalized_mv_weights(covariance, steering):
    covariance = 0.5 * (covariance + covariance.mH)
    dtype = covariance.real.dtype
    scale = covariance.abs().amax(dim=(-2, -1), keepdim=True)
    normalized = covariance / scale.clamp_min(torch.finfo(dtype).tiny)
    size = covariance.shape[-1]
    eye = torch.eye(size, dtype=covariance.dtype, device=covariance.device)
    # A relative numerical floor also stabilizes zero user-specified loading.
    normalized = normalized + (10 * size * torch.finfo(dtype).eps) * eye
    failures = _MV_SOLVE_FAILURES.get()
    if normalized.is_cuda and failures is not None:
        solved, info = torch.linalg.solve_ex(normalized, steering, check_errors=False)
        failed = info.ne(0).any()
        if info.device in failures:
            failures[info.device].logical_or_(failed)
        else:
            failures[info.device] = failed
    else:
        solved = torch.linalg.solve(normalized, steering)
    denominator = (steering.mH @ solved).real
    nonzero = denominator.abs() > torch.finfo(dtype).tiny
    safe_denominator = torch.where(nonzero, denominator, torch.ones_like(denominator))
    weights = solved / safe_denominator
    return torch.where((scale > 0) & nonzero, weights, torch.zeros_like(weights))


def forward_backward_covariance(covariance, enabled):
    if enabled:
        return 0.5 * (covariance + covariance.conj().flip(-1, -2))
    return covariance


def spatial_temporal_covariance(
    x_active, subarray_size, temporal_win, use_fbss, spatial_weights=None, normalize=False,
):
    if x_active.shape[-1] != temporal_win:
        raise ValueError("temporal_win must match the snapshot time dimension")
    x_subarrays = x_active.unfold(1, subarray_size, 1).permute(0, 3, 1, 2)
    covariance_subarrays = x_subarrays
    if normalize:
        scale = x_active.abs().amax(dim=(-2, -1), keepdim=True)
        normalized = x_active / scale.clamp_min(torch.finfo(x_active.real.dtype).tiny)
        covariance_subarrays = normalized.unfold(1, subarray_size, 1).permute(0, 3, 1, 2).contiguous()
    snapshots = x_subarrays.shape[2] * temporal_win
    x_snapshots = covariance_subarrays.reshape(x_active.shape[0], subarray_size, snapshots)
    if spatial_weights is not None:
        snapshot_weights = spatial_weights.repeat_interleave(temporal_win)
        x_snapshots = x_snapshots * snapshot_weights.sqrt()
        snapshots = snapshot_weights.sum()
    covariance_forward = torch.matmul(x_snapshots, x_snapshots.mH) / snapshots
    covariance = forward_backward_covariance(covariance_forward, use_fbss)
    return x_subarrays, covariance


def mv_row_output(weights, x_subarrays, x_active, valid_mask, row, *, valid_is_active=False):
    """Combine subarrays, falling back to valid-channel DAS for incomplete apertures."""
    center = x_subarrays.shape[-1] // 2
    values = x_subarrays[..., center]
    if row["window"] is None:
        mean = values.mean(dim=2)
    else:
        window = row["window"] / row["window"].sum()
        mean = (values * window).sum(dim=2)
    output = (weights.mH @ mean.unsqueeze(-1)).squeeze(-1).squeeze(-1)
    valid = valid_mask[..., center]
    if not valid_is_active:
        valid = torch.gather(valid, 1, row["ch_idx_t"][..., center])
    fallback_weights = valid.to(x_active.real.dtype)
    if row["aperture_window"] is not None:
        windowed_weights = fallback_weights * row["aperture_window"]
        windowed_sum = windowed_weights.sum(dim=1, keepdim=True)
        valid_sum = fallback_weights.sum(dim=1, keepdim=True)
        fallback_weights = torch.where(
            windowed_sum > 0,
            windowed_weights / windowed_sum.clamp_min(1e-12),
            fallback_weights / valid_sum.clamp_min(1e-12),
        )
    else:
        fallback_weights = fallback_weights / fallback_weights.sum(
            dim=1, keepdim=True
        ).clamp_min(1e-12)
    fallback = (x_active[..., center] * fallback_weights).sum(dim=1)
    return torch.where(valid.bool().all(dim=1), output, fallback).view(-1, 1, 1)


def generalized_coherence_factor(data, low_bins):
    return generalized_coherence_factor_nd(data, (low_bins,))


def generalized_coherence_factor_nd(data, low_bins):
    dims = tuple(range(-len(low_bins), 0))
    scale = data.abs().amax(dim=dims, keepdim=True)
    data = data / scale.clamp_min(torch.finfo(data.real.dtype).tiny)
    spectrum = torch.fft.fftshift(torch.fft.fftn(data, dim=dims), dim=dims).abs().square()
    slices = tuple(
        slice(max(0, data.shape[dim] // 2 - bins), min(data.shape[dim], data.shape[dim] // 2 + bins + 1))
        for dim, bins in zip(dims, low_bins)
    )
    low = spectrum[(..., *slices)].sum(dim=dims)
    total = spectrum.sum(dim=dims)
    return (low / total.clamp_min(torch.finfo(total.dtype).tiny)).clamp(0, 1)


def interpolate_channel_samples(i_data, q_data, sample, channel_index, interp):
    return interpolate_samples(
        sample,
        i_data.shape[0],
        interp,
        lambda index: (i_data[index, channel_index], q_data[index, channel_index]),
    )


def interpolate_multi_angle_channel_samples(
    i_data,
    q_data,
    sample,
    angle_index,
    channel_index,
    interp,
):
    n_samples = i_data.shape[1]

    def gather(idx):
        return i_data[angle_index, idx, channel_index], q_data[
            angle_index,
            idx,
            channel_index,
        ]

    return interpolate_samples(sample, n_samples, interp, gather)


def load_joint_covariance(covariance, dl_factor, eye):
    trace = covariance.diagonal(dim1=-2, dim2=-1).real.sum(-1)
    return covariance + (dl_factor / covariance.shape[-1]) * trace.view(-1, 1, 1) * eye


def time_start_tensor(t_starts, n_angles, fs, device):
    values = np.asarray(t_starts, dtype=np.float32).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError("time starts must be finite")
    if values.size == 1:
        values = np.repeat(values, n_angles)
    if values.size != n_angles:
        raise ValueError(
            f"time starts must contain one value or exactly {n_angles} values, got {values.size}",
        )
    return torch.from_numpy(values).to(device) * fs


def validate_beamformer_input(i_data, q_data, angles, fs, expected_fs, n_channels):
    if i_data.shape != q_data.shape or i_data.ndim != 3 or min(i_data.shape) < 1:
        raise ValueError("I/Q must have matching nonempty [angles,time,channels] shapes")
    angles = np.asarray(angles)
    if angles.ndim != 1 or angles.size != i_data.shape[0] or not np.isfinite(angles).all():
        raise ValueError("selected_angles must match the IQ angle dimension and be finite")
    if i_data.shape[2] != n_channels:
        raise ValueError("IQ channel count does not match beamformer geometry")
    if not np.isfinite(fs) or fs <= 0 or not np.isclose(fs, expected_fs, rtol=1e-6, atol=0):
        raise ValueError("sampling frequency does not match beamformer geometry")
    if not np.isfinite(i_data).all() or not np.isfinite(q_data).all():
        raise ValueError("I/Q contains NaN/Inf")


def joint_spatial_covariance(data, valid, axis, subarray_size, use_fbss, weights, cross=False):
    width = data.shape[0]
    scale = data.abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(
        torch.finfo(data.real.dtype).tiny,
    )
    unfolded = (data / scale).unfold(axis, subarray_size, 1)
    valid_windows = valid.unfold(axis, subarray_size, 1).all(dim=-1)
    if axis == 2:
        window_count = unfolded.shape[2]
        n_outer, n_inner = data.shape[1], data.shape[3]
    else:
        window_count = unfolded.shape[1]
        n_outer, n_inner = data.shape[2], data.shape[3]
    if cross:
        mean = data.new_zeros((width, subarray_size, n_outer, n_inner))
        weight_sum = data.real.new_zeros((width, n_outer, n_inner))
    else:
        covariance = data.new_zeros((width, subarray_size, subarray_size))
        denominator = data.real.new_zeros(width)
    for start in range(0, window_count, 16):
        stop = min(start + 16, window_count)
        count = stop - start
        if axis == 2:
            block = unfolded[:, :, start:stop]
            mask = valid_windows[:, :, start:stop]
            weights_shape = (1, 1, count, 1)
            repeats = (width, n_outer, count, n_inner)
        else:
            block = unfolded[:, start:stop]
            mask = valid_windows[:, start:stop]
            weights_shape = (1, count, 1, 1)
            repeats = (width, count, n_outer, n_inner)
        if weights is None:
            sample_weights = torch.ones(
                weights_shape, dtype=data.real.dtype, device=data.device,
            )
        else:
            sample_weights = weights[start:stop].view(weights_shape)
        sample_weights = sample_weights.expand(repeats).reshape(width, -1)
        sample_weights = sample_weights * mask.reshape(width, -1).to(data.real.dtype)
        if cross:
            block_weights = sample_weights.view(repeats)
            mean += (block * block_weights.unsqueeze(-1)).sum(dim=axis).permute(0, 3, 1, 2)
            weight_sum += block_weights.sum(dim=axis)
        else:
            snapshots = block.permute(0, 4, 1, 2, 3).reshape(width, subarray_size, -1)
            snapshots = snapshots * sample_weights.sqrt().unsqueeze(1)
            covariance += snapshots @ snapshots.mH
            denominator += sample_weights.sum(dim=-1)
    if cross:
        mean = mean / weight_sum.clamp_min(torch.finfo(data.real.dtype).tiny).unsqueeze(1)
        mean = mean.flatten(2)
        covariance = mean @ mean.mH
        denominator = (weight_sum > 0).sum(dim=(1, 2)).to(data.real.dtype)
    covariance = covariance / denominator.clamp_min(
        torch.finfo(data.real.dtype).tiny,
    ).view(-1, 1, 1)
    return forward_backward_covariance(covariance, use_fbss)


def generalized_coherence_factor_2d(data, tx_low_bins, rx_low_bins):
    return generalized_coherence_factor_nd(data, (tx_low_bins, rx_low_bins))
