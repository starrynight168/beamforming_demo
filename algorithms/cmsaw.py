"""Provide Python utilities for cmsaw."""

# ruff: noqa: E402

import sys
from pathlib import Path

import numpy as np
import torch

if __package__:
    from algorithms.bootstrap import initialize_project_path
else:
    from bootstrap import initialize_project_path

PROJECT_ROOT = initialize_project_path(__file__)

from algorithms import mv
from algorithms.shared_core.beamforming import (
    aperture_window_1d,
    discrete_receive_rows,
    interpolate_multi_angle_channel_samples,
)
from algorithms.shared_core.runtime import (
    build_beamformer,
    format_common_title_parts,
    run_algorithm_cli,
)
from shared_core.cli_logging import log
from shared_core.depth_grid import nearest_row_indices, resample_depth
from shared_core.geometry import (
    element_positions,
    geometric_aperture,
    plane_wave_distance,
    receive_distance,
)
from shared_core.signals import carrier_phase, phase_factors, rotate_components
from shared_core.validation import resolve_device


# ================= 命令行参数配置 =================
def build_parser(params=None):
    parser = mv.build_parser(params)
    parser.description = "CMSAW Beamforming"
    # ---- CMSAW 核心参数 ----
    parser.add_argument(
        "--lmax_ratio", "--lmax-ratio",
        type=float,
        default=0.5,
        help="最大子阵列长度比例 Lmax = ratio x aperture_size",
    )
    parser.add_argument("--min_subarray_len", "--min-subarray-len", type=int, default=2, help="最小子阵列长度")
    parser.add_argument("--delta_max", "--delta-max", type=float, default=1.0, help="对角线缩放因子最大值")
    parser.add_argument("--gamma", type=float, default=1.0, help="可选权重幂次;1 保留原始 CMSAW MSR")
    parser.add_argument(
        "--clip_percentile", "--clip-percentile",
        type=float,
        default=100.0,
        help="可选权重裁剪百分位数;100 禁用裁剪",
    )
    return parser



ALGORITHM_METADATA = {
    "display_name": "CMSAW",
    "description": "CMSAW:基于 MV 相位的内存加权方法",
    "supports_depth_subdivisions": True,
    "supported_aperture_modes": ("discrete", "geometry"),
    "project_sources": ("algorithms/mv.py",),
    "required_cache_arrays": (("weight", "image"), ("subarray_length", "angle_image")),
}

METHOD_NAME = "cmsaw"


def validate_cmsaw_params(
    lmax_ratio,
    min_subarray_len,
    delta_max,
    gamma,
    clip_percentile,
    temporal_win,
):
    if not 0 < lmax_ratio <= 0.5 or min_subarray_len < 2:
        raise ValueError("Require lmax_ratio in (0, 0.5] and min_subarray_len >= 2")
    if int(min_subarray_len) != min_subarray_len:
        raise ValueError("min_subarray_len must be an integer")
    if not 0 <= delta_max <= 1 or not 0 < gamma <= 1 or not 0 < clip_percentile <= 100:
        raise ValueError(
            "Require delta_max in [0,1], gamma in (0,1], clip_percentile in (0,100]",
        )
    if temporal_win < 1 or int(temporal_win) != temporal_win or temporal_win % 2 == 0:
        raise ValueError("temporal_win must be a positive odd integer")


def _delay_geometry(sample, n_channels, device):
    z = torch.from_numpy(sample["z"]).to(device)
    x = torch.from_numpy(sample["x"]).to(device)
    z_mesh, x_mesh = torch.meshgrid(z, x, indexing="ij")
    elements = element_positions(n_channels, sample["pitch"], device=device)
    receive = receive_distance(x_mesh[..., None], z_mesh[..., None], elements)
    channel_index = torch.arange(n_channels, device=device)[None, None, None, :]
    receive_phase = None
    if sample["signal_domain"] == "iq":
        cos_rx, sin_rx = phase_factors(carrier_phase(sample["fc"], receive / sample["c"]))
        receive_phase = (cos_rx[None], sin_rx[None])
    return z_mesh, x_mesh, receive, channel_index, receive_phase


def delayed_iq(sample, angle_idx, interp, device=None, *, geometry=None, return_valid=False):
    """Delay channel data for the selected transmit angles."""
    device = resolve_device(device)
    i_data = torch.from_numpy(sample["I"][angle_idx]).to(device)
    q_data = torch.from_numpy(sample["Q"][angle_idx]).to(device)
    angles = torch.from_numpy(sample["angles"][angle_idx]).to(device)
    t0 = torch.from_numpy(np.atleast_1d(sample["t0"][angle_idx])).to(device)
    n_angles, n_samples, n_channels = i_data.shape
    if geometry is None:
        geometry = _delay_geometry(sample, n_channels, device)
    z_mesh, x_mesh, receive, channel_index, receive_phase = geometry
    transmit = plane_wave_distance(x_mesh[None, ..., None], z_mesh[None, ..., None],
                                   torch.cos(angles)[:, None, None, None], torch.sin(angles)[:, None, None, None])
    tof = (transmit + receive[None]) / sample["c"]
    exact = (tof - t0[:, None, None, None]) * sample["fs"]
    valid = (exact >= 0) & (exact <= n_samples - 1)

    angle_index = torch.arange(n_angles, device=device)[:, None, None, None]

    i, q = interpolate_multi_angle_channel_samples(
        i_data,
        q_data,
        exact,
        angle_index,
        channel_index,
        interp,
    )

    if receive_phase is not None:
        i, q = rotate_components(i, q, *receive_phase)
    delayed = torch.complex(i, q) * valid
    if return_valid:
        return delayed, valid
    return delayed


def _aperture_rows(z_grid, x_grid, n_channels, pitch, f_number, dynamic_aperture, window, device,
                   aperture_counts=None, aperture_starts=None):
    x_t = torch.from_numpy(x_grid).to(device)
    rows = list(discrete_receive_rows(z_grid, x_t, n_channels, pitch, f_number, dynamic_aperture,
                                      aperture_counts=aperture_counts, aperture_starts=aperture_starts))
    windows = {k: aperture_window_1d(k, window, device)[None] for k in {row[0] for row in rows}}
    return [(k, channels, windows[k]) for k, _, channels in rows]


def _geometric_cmsaw_weights(data, geometry, window, lmax_ratio, min_subarray_len,
                             delta_max, gamma, clip_percentile, valid_mask, return_lengths):
    counts, starts = (np.asarray(part) for part in geometry)
    height, width, channels = data.shape[1:]
    if (counts.shape != (height, width) or starts.shape != counts.shape
            or np.any(counts < 0) or np.any(starts < 0) or np.any(starts + counts > channels)):
        raise ValueError("Invalid geometric receive aperture")
    device = data.device
    if valid_mask is not None:
        valid_mask = valid_mask.to(device=device, dtype=torch.bool)
    groups = []
    for k in np.unique(counts):
        if k == 0:
            continue
        pixels = np.flatnonzero(counts.reshape(-1) == k)
        first = starts.reshape(-1)[pixels]
        groups.append((int(k), torch.as_tensor(pixels, device=device), torch.as_tensor(first, device=device),
                       aperture_window_1d(int(k), window, device)))
    angle_weights, angle_lengths = [], []
    for angle_index, angle in enumerate(data):
        angle = angle / angle.abs().amax().clamp_min(torch.finfo(angle.real.dtype).tiny)
        flat = angle.reshape(-1, channels)
        mask = valid_mask[angle_index].reshape(-1, channels) if valid_mask is not None else None
        sigma = torch.zeros(height * width, device=device, dtype=torch.float32)
        adaptive = torch.zeros(height * width, device=device, dtype=torch.bool)
        for k, pixels, first, weights in groups:
            indices = first[:, None] + torch.arange(k, device=device)
            active = flat[pixels].gather(1, indices) * weights
            valid = ((mask[pixels].gather(1, indices) & (weights != 0)).any(dim=1)
                     if mask is not None else (active.abs() > 0).any(dim=1))
            sigma[pixels] = active.abs().std(dim=1, unbiased=False)
            adaptive[pixels] = valid & (k > 1)
        sigma_prime = torch.zeros_like(sigma)
        if adaptive.any():
            raw = (sigma[adaptive] + 1e-12).pow(-1.0 / 3.0)
            sigma_prime[adaptive] = (raw - raw.min()) / (raw.max() - raw.min() + 1e-12)
        weight = torch.zeros_like(sigma)
        lengths = torch.zeros(height * width, device=device, dtype=torch.int16)
        for k, pixels, first, weights in groups:
            indices = first[:, None] + torch.arange(k, device=device)
            raw = flat[pixels].gather(1, indices).reshape(1, 1, -1, k)
            valid = mask[pixels].gather(1, indices).reshape_as(raw) if mask is not None else None
            group_weight, group_length = cmsaw_weight_from_delayed_data(
                raw, [0], np.arange(pixels.numel()), 1, 1, True, window,
                lmax_ratio, min_subarray_len, delta_max, 1.0, 100.0, True,
                aperture_rows=[(k, None, weights[None])], valid_mask=valid,
                _normalize_input=False, _sigma_prime_override=sigma_prime[pixels].reshape(1, -1),
            )
            weight[pixels] = group_weight.reshape(-1)
            lengths[pixels] = group_length.reshape(-1)
        if clip_percentile < 100:
            positive = weight[adaptive & (weight > 0)]
            if positive.numel():
                weight = torch.where(adaptive, weight.clamp(max=torch.quantile(positive, clip_percentile / 100)), weight)
        if gamma != 1:
            weight.pow_(gamma)
        angle_weights.append(weight.reshape(height, width))
        angle_lengths.append(lengths.reshape(height, width))
    combined = torch.stack(angle_weights).mean(dim=0)
    return (combined, torch.stack(angle_lengths)) if return_lengths else combined


def cmsaw_weight_from_delayed_data(
    data,
    z_grid,
    x_grid,
    pitch,
    f_number,
    dynamic_aperture,
    window,
    lmax_ratio,
    min_subarray_len,
    delta_max,
    gamma,
    clip_percentile,
    return_lengths=False,
    *,
    aperture_rows=None,
    valid_mask=None,
    aperture_geometry=None,
    _normalize_input=True,
    _sigma_prime_override=None,
):
    """Compute CMSAW weights for delayed channel data."""
    validate_cmsaw_params(
        lmax_ratio, min_subarray_len, delta_max, gamma, clip_percentile, 1,
    )
    if data.ndim == 3:
        data = data.unsqueeze(0)
    if data.ndim != 4 or data.shape[0] < 1:
        raise ValueError("delayed IQ 必须是 [A,height,width,C] 或 [height,width,C]")
    if not torch.isfinite(data).all():
        raise ValueError("delayed IQ contains NaN/Inf")
    if valid_mask is not None:
        if valid_mask.ndim == 3:
            valid_mask = valid_mask.unsqueeze(0)
        if valid_mask.shape != data.shape:
            raise ValueError("valid_mask shape must match delayed IQ")

    _, height, width, n_channels = data.shape
    data_device = data.device
    z_grid = np.asarray(z_grid, dtype=np.float32)
    x_grid = np.asarray(x_grid, dtype=np.float32)
    if z_grid.shape != (height,) or x_grid.shape != (width,) or n_channels < 1:
        raise ValueError("delayed IQ shape must match the image grids and have channels")
    if aperture_geometry is not None:
        return _geometric_cmsaw_weights(
            data, aperture_geometry, window, lmax_ratio, min_subarray_len,
            delta_max, gamma, clip_percentile, valid_mask, return_lengths,
        )
    if aperture_rows is None:
        aperture_rows = _aperture_rows(
            z_grid, x_grid, n_channels, pitch, f_number, dynamic_aperture, window, data_device,
        )
    adaptive_rows = torch.tensor(
        [k > 1 for k, _, _ in aperture_rows], dtype=torch.bool, device=data_device
    ).unsqueeze(1)

    # Group rows by aperture size k so gather/covariance/unique(lengths) run in batches.
    k_groups_raw = {}
    for iz, (k, channels, weights) in enumerate(aperture_rows):
        k_groups_raw.setdefault(k, []).append((iz, channels, weights))
    k_groups = []
    for k, entries in k_groups_raw.items():
        row_idx = torch.tensor([iz for iz, _, _ in entries], dtype=torch.long, device=data_device)
        row_weights = [weights.reshape(1, -1) if weights.ndim == 1 else weights for _, _, weights in entries]
        weights_batch = torch.stack(torch.broadcast_tensors(*row_weights), dim=0)
        if k == n_channels:
            channels_batch = None
        else:
            channels_batch = torch.stack([ch for _, ch, _ in entries], dim=0)
        k_groups.append((k, row_idx, channels_batch, weights_batch))

    angle_weights = []
    angle_lengths = []
    for angle_index, angle_data in enumerate(data):
        if _normalize_input:
            scale = angle_data.abs().amax().clamp_min(torch.finfo(angle_data.real.dtype).tiny)
            angle_data = angle_data / scale
        sigma = torch.empty((height, width), dtype=torch.float32, device=data_device)
        valid_pixel = torch.empty((height, width), dtype=torch.bool, device=data_device)
        active_groups = []
        angle_valid = valid_mask[angle_index].to(device=data_device, dtype=torch.bool) if valid_mask is not None else None
        for k, row_idx, channels_batch, weights_batch in k_groups:
            row_data = angle_data[row_idx]
            active_group = (row_data if channels_batch is None else row_data.gather(2, channels_batch)) * weights_batch
            if angle_valid is not None:
                row_valid = angle_valid[row_idx]
                active_valid = row_valid if channels_batch is None else row_valid.gather(2, channels_batch)
                valid_pixel[row_idx] = (active_valid & (weights_batch != 0)).any(dim=2)
            else:
                valid_pixel[row_idx] = (active_group.abs() > 0).any(dim=2)
            sigma[row_idx] = torch.std(torch.abs(active_group), dim=2, unbiased=False)
            active_groups.append((k, row_idx, active_group))

        sigma_prime = torch.zeros_like(sigma)
        adaptive_pixels = valid_pixel & adaptive_rows
        if adaptive_pixels.any():
            raw_sigma_prime = torch.pow(sigma[adaptive_pixels] + 1e-12, -1.0 / 3.0)
            sigma_prime[adaptive_pixels] = (raw_sigma_prime - raw_sigma_prime.min()) / (
                raw_sigma_prime.max() - raw_sigma_prime.min() + 1e-12
            )
        if _sigma_prime_override is not None:
            sigma_prime = _sigma_prime_override
        weight = torch.zeros_like(sigma)
        length_map = torch.zeros(
            (height, width),
            dtype=torch.int16,
            device=data_device,
        )

        for k, row_idx, active_group in active_groups:
            lmax = min(
                max(min_subarray_len, int(np.floor(k * lmax_ratio))),
                k,
            )
            min_l = min(min_subarray_len, lmax)
            sigma_group = sigma_prime[row_idx]
            lengths_group = (
                torch.floor(sigma_group * lmax)
                .long()
                .clamp(min_l, lmax)
            )
            length_map[row_idx] = lengths_group.to(torch.int16)
            coherent = torch.abs(active_group.sum(dim=2)).square()
            total = k * torch.abs(active_group).square().sum(dim=2)
            coherence = (coherent / (total + 1e-12)).clamp(0, 1)
            delta_group = torch.pow(coherence + 1e-12, sigma_group) * delta_max

            for length_tensor in torch.unique(lengths_group):
                length = int(length_tensor.item())
                r_idx, c_idx = torch.where(lengths_group == length)
                target_rows = row_idx[r_idx]
                if length < 2:
                    # Spatial covariance requires at least a 2x2 subarray; keep neutral gain on valid pixels.
                    weight[target_rows, c_idx] = valid_pixel[target_rows, c_idx].to(weight.dtype)
                    continue
                subset_all = active_group[r_idx, c_idx]
                delta_all = delta_group[r_idx, c_idx]
                chunk_pixels = max(256, (64 * 1024**2) // max(1, length * length * 32))
                for start in range(0, subset_all.shape[0], chunk_pixels):
                    stop = min(start + chunk_pixels, subset_all.shape[0])
                    subset = subset_all[start:stop]
                    sub = subset.unfold(1, length, 1).transpose(1, 2)
                    covariance = sub @ sub.mH / float(k - length + 1)
                    transpose = covariance.transpose(-2, -1)
                    rotary = 0.25 * (
                        covariance
                        + transpose.flip(-2)
                        + covariance.flip((-2, -1))
                        + transpose.flip(-1)
                    )
                    diagonal = torch.diag_embed(
                        torch.diagonal(rotary, dim1=-2, dim2=-1),
                    )
                    matrix = rotary - delta_all[start:stop, None, None] * diagonal
                    weight[target_rows[start:stop], c_idx[start:stop]] = (
                        matrix.mean(dim=(-2, -1)).abs()
                        / (matrix.std(dim=(-2, -1), unbiased=False) + 1e-12)
                    )
            weight[row_idx] = torch.where(
                valid_pixel[row_idx], weight[row_idx], torch.zeros_like(weight[row_idx])
            )

        if clip_percentile < 100:
            positive = weight[adaptive_pixels & (weight > 0)]
            if positive.numel():
                limit = torch.quantile(positive, clip_percentile / 100.0)
                weight = torch.where(adaptive_pixels, weight.clamp(max=limit), weight)
        if gamma != 1:
            weight.pow_(gamma)
        angle_weights.append(weight)
        angle_lengths.append(length_map)

    combined = torch.stack(angle_weights, dim=0).mean(dim=0)
    if return_lengths:
        return combined, torch.stack(angle_lengths, dim=0)
    return combined


class CMSAWBeamformerIQ:
    """Apply covariance-based adaptive weights to the MV output."""

    def __init__(
        self,
        z_grid,
        x_grid,
        n_elem,
        pitch,
        c,
        fc,
        fs,
        t0_all,
        angles_rad,
        mv_dl=0.0,
        fbss=True,
        subarray_ratio=0.25,
        temporal_win=9,
        lmax_ratio=0.5,
        min_subarray_len=2,
        delta_max=1.0,
        gamma=1.0,
        clip_percentile=100.0,
        options=None,
        device=None,
    ):
        """Initialize the instance."""
        self.device = resolve_device(device)
        self.options = options if options is not None else build_parser().parse_args([])
        self.signal_domain = self.options.signal_domain
        validate_cmsaw_params(
            lmax_ratio,
            min_subarray_len,
            delta_max,
            gamma,
            clip_percentile,
            temporal_win,
        )

        self.z_grid = np.asarray(z_grid, dtype=np.float32)
        self.x_grid = np.asarray(x_grid, dtype=np.float32)
        self.n_elem = int(n_elem)
        self.pitch = float(pitch)
        self.c = float(c)
        self.fs = float(fs)
        self.fc = float(fc)
        if getattr(self.options, "aperture_mode", "discrete") == "arat":
            raise ValueError("ARAT aperture is supported by DAS and receive-axis MV variants")
        self.aperture_geometry = (
            geometric_aperture(self.x_grid, self.z_grid, self.pitch, self.n_elem, self.options.f_number)[:2]
            if getattr(self.options, "dynamic_aperture", False)
            and getattr(self.options, "aperture_mode", "discrete") == "geometry" else None
        )
        self.lmax_ratio = float(lmax_ratio)
        self.min_subarray_len = int(min_subarray_len)
        self.delta_max = float(delta_max)
        self.gamma = float(gamma)
        self.clip_percentile = float(clip_percentile)

        self.mv_bf = build_beamformer(
            mv.RowDynamicMVBeamformerIQ,
            self.z_grid,
            self.x_grid,
            self.n_elem,
            self.pitch,
            self.c,
            self.fc,
            self.fs,
            t0_all,
            angles_rad,
            self.options,
            self.device,
            {
                "mv_dl": mv_dl,
                "fbss": fbss,
                "subarray_ratio": subarray_ratio,
                "temporal_win": temporal_win,
                "signal_domain": self.signal_domain,
            },
        )
        self.last_weight = None
        self.last_lengths = None

    def __call__(self, i_data, q_data, selected_angles, t_starts, fs):
        """Run the callable operation."""
        i_mv, q_mv = self.mv_bf(i_data, q_data, selected_angles, t_starts, fs)
        t0 = np.asarray(t_starts, dtype=np.float32).reshape(-1)
        if t0.size == 1:
            t0 = np.repeat(t0, len(selected_angles))
        sample = {
            "I": np.asarray(i_data, dtype=np.float32),
            "Q": np.asarray(q_data, dtype=np.float32),
            "t0": t0,
            "z": self.z_grid,
            "x": self.x_grid,
            "angles": np.asarray(selected_angles, dtype=np.float32),
            "fs": float(fs),
            "c": self.c,
            "fc": self.fc,
            "pitch": self.pitch,
            "signal_domain": self.signal_domain,
        }
        geometry = _delay_geometry(sample, self.n_elem, self.device)
        aperture_rows = _aperture_rows(
            self.z_grid, self.x_grid, self.n_elem, self.pitch, self.options.f_number,
            self.options.dynamic_aperture, self.options.window, self.device,
            getattr(self.options, "_receive_counts", None), getattr(self.options, "_receive_starts", None),
        ) if self.aperture_geometry is None else None
        angle_weights = []
        angle_lengths = []
        for angle_idx in range(len(selected_angles)):
            data, valid = delayed_iq(
                sample, np.array([angle_idx]), self.options.interp, self.device, geometry=geometry, return_valid=True,
            )
            angle_weight, angle_length = cmsaw_weight_from_delayed_data(
                data,
                self.z_grid,
                self.x_grid,
                self.pitch,
                self.options.f_number,
                self.options.dynamic_aperture,
                self.options.window,
                self.lmax_ratio,
                self.min_subarray_len,
                self.delta_max,
                self.gamma,
                self.clip_percentile,
                return_lengths=True,
                aperture_rows=aperture_rows,
                valid_mask=valid,
                aperture_geometry=self.aperture_geometry,
            )
            angle_weights.append(angle_weight)
            angle_lengths.append(angle_length[0])
        weight = torch.stack(angle_weights, dim=0).mean(dim=0)
        self.last_weight = weight.detach()
        self.last_lengths = torch.stack(angle_lengths, dim=0).detach()
        weight_np = weight.cpu().numpy().astype(np.float32)
        return i_mv * weight_np, q_mv * weight_np


# ================= 主程序 =================
def main(argv=None):
    """Run the command-line workflow."""
    def _postprocess(mv_bf, compute_z, sample, args):
        height = len(sample.z_grid)
        weight_np = mv_bf.last_weight.cpu().numpy().astype(np.float32)
        dynamic_l_np = mv_bf.last_lengths.cpu().numpy()
        if weight_np.shape[-2] != height:
            weight_np = resample_depth(weight_np, compute_z, sample.z_grid).astype(np.float32)
            rows = nearest_row_indices(compute_z, sample.z_grid)
            dynamic_l_np = dynamic_l_np[:, rows]

        def _after_save(method_dir):
            p1, p50, p99 = np.percentile(weight_np, [1, 50, 99])
            log(f"[WEIGHTS] p1={p1:.8g} | p50={p50:.8g} | p99={p99:.8g}", path=method_dir / "algorithm.log")

        return (
            {"weight": weight_np, "subarray_length": dynamic_l_np},
            {"method_dir": str(Path(args.output_dir) / METHOD_NAME), "mv_phase_source": "in_memory"},
            _after_save,
        )

    return run_algorithm_cli(
        argv,
        module=sys.modules[__name__],
        method_name=METHOD_NAME,
        beamformer_class=CMSAWBeamformerIQ,
        prepare_args=lambda args: validate_cmsaw_params(
            args.lmax_ratio,
            args.min_subarray_len,
            args.delta_max,
            args.gamma,
            args.clip_percentile,
            args.temporal_win,
        ),
        use_selected_angles_for_init=True,
        no_grad=True,
        postprocess_fn=_postprocess,
        parameters_fn=lambda args, _sample, _compute_z: [
            ("mv_axis", args.mv_axis),
            ("f_number", args.f_number),
            ("aperture", "dynamic" if args.dynamic_aperture else "fixed_full"),
            ("FBSS", "true" if args.fbss else "false"),
            ("diagonal_loading", args.mv_dl),
            ("subarray_ratio", args.subarray_ratio),
            ("temporal_window", args.temporal_win),
            ("window", args.window.upper()),
            ("interpolation", args.interp),
            ("Lmax", args.lmax_ratio),
            ("min_subarray_length", args.min_subarray_len),
            ("Delta max", args.delta_max),
            ("Gamma", args.gamma),
            ("Clip", f"{args.clip_percentile}%"),
            ("tgc", "true" if args.tgc else "false"),
            *([("tgc_alpha", f"{args.tgc_alpha} dB/MHz/cm")] if args.tgc else []),
            ("dynamic_range", f"{args.dr} dB"),
        ],
        title_fn=lambda args, selected_angles: " | ".join([
            f"F{args.f_number}",
            f"{args.window.upper()}",
            f"{args.interp[:3]}",
            f"subarray_size{args.lmax_ratio}",
            f"min{args.min_subarray_len}",
            f"g{args.gamma}",
            f"P{args.clip_percentile:.0f}",
            *format_common_title_parts(args, selected_angles, include_tgc=False),
        ]),
    )


if __name__ == "__main__":
    main()
