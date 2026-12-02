"""Provide Python utilities for fdmas."""

# ruff: noqa: E402

import argparse

import numpy as np
import torch

from scipy.signal import filtfilt, firwin

if __package__:
    from algorithms.bootstrap import initialize_project_path
else:
    from bootstrap import initialize_project_path

PROJECT_ROOT = initialize_project_path(__file__)

from shared_core.geometry import plane_wave_distance, receive_distance
from shared_core.phase import carrier_phase, phase_factors, rotate_components

from algorithms.shared_core.beamforming import (
    ReceiveAperture,
    channel_tensor,
    interpolate_channel_samples,
)
from algorithms.shared_core.common import (
    build_beamformer,
    resolve_device,
    add_common_arguments,
    add_io_arguments,
    algorithm_depth_grid,
    beamformed_image,
    adaptive_rf_depth_subdivisions,
    subdivide_depth_grid,
    prepare_beamforming_input,
    log_beamforming_start,
    resolve_project_path,
    run_beamformer,
    save_algorithm_result,
    time_start_tensor,
    validate_db_output,
    validate_beamformer_input,
)

# ================= 命令行参数配置 =================
def build_parser(params=None):
    parser = argparse.ArgumentParser(
        description="F-DMAS beamforming for RF, analytic RF, and IQ data (H5)",
    )
    add_common_arguments(parser, params=params)
    add_io_arguments(parser, save_gt_help="保存GT对比图", depth_refinement=True)
    parser.add_argument(
        "--row_block", "--row-block",
        type=int,
        default=24,
        help="GPU按深度方向分块行数;<=0 表示整幅一次计算",
    )
    return parser



ALGORITHM_METADATA = {
    "display_name": "F-DMAS",
    "description": "F-DMAS:非线性延迟乘加方法",
    "supports_depth_subdivisions": True,
    "rf_depth_grid_hook": "fdmas_depth_grid",
    "rf_depth_sampling": "fdmas_filter",
    "rf_depth_has_subdivisions": False,
    "rf_signal_native_grid": False,
    "rf_envelope_grid": "fdmas_filter",
}

METHOD_NAME = "fdmas"
RF_FILTER_TAPS = 33




class FDMASBeamformerIQ:
    """Filtered delay-multiply-and-sum beamformer for channel signals."""

    def __init__(self, z_grid, x_grid, n_elem, pitch, c, fc, fs, _t0_all, angles_rad, options=None, device=None):
        """Initialize the instance."""
        self.device = resolve_device(device)
        self.options = options if options is not None else build_parser().parse_args([])
        self.signal_domain = self.options.signal_domain
        self.height, self.width, self.N = len(z_grid), len(x_grid), n_elem
        self.x_grid = torch.from_numpy(x_grid).float().to(self.device)
        self.z_grid = torch.from_numpy(z_grid).float().to(self.device)
        self.pitch, self.fc, self.fs = pitch, float(fc), fs
        self.sc = fs / c
        self.rf_filter = None
        self.rf_filter_padlen = None
        if self.signal_domain == "rf":
            if fs <= 2.0 * self.fc:
                raise ValueError(
                    f"RF 输入采样率必须高于载频的 Nyquist 下限 2fc={2.0 * self.fc:.6g} Hz，"
                    f"当前 fs={fs:.6g} Hz"
                )
            # Interpolate RF onto the depth grid before the nonlinear pair operation.
            depth_fs = c / (2.0 * _uniform_depth_spacing(z_grid))
            self.rf_filter = design_rf_fdmas_filter(self.fc, depth_fs)
            self.rf_filter_padlen = 3 * (RF_FILTER_TAPS - 1)
            if self.height <= self.rf_filter_padlen:
                raise ValueError(
                    f"RF F-DMAS 带通滤波至少需要 {self.rf_filter_padlen + 1} 个密深度行，"
                    f"当前只有 {self.height} 行"
                )

        self.ep = torch.linspace(
            -(n_elem - 1) / 2 * pitch,
            (n_elem - 1) / 2 * pitch,
            n_elem,
            device=self.device,
        )
        x_mesh, z_mesh = torch.meshgrid(self.x_grid, self.z_grid, indexing="xy")
        self.x_mesh, self.z_mesh = x_mesh, z_mesh
        self.drs = (
            receive_distance(x_mesh[..., None], z_mesh[..., None], self.ep)
            * self.sc
        )

        self.aperture = ReceiveAperture(
            z_grid, self.x_grid, n_elem, pitch, self.options.f_number,
            self.options.dynamic_aperture, self.options.window,
        )
        self.window = self.aperture.window

    @staticmethod
    def _complex_fdmas(i_aligned, q_aligned, weights):
        """Average complex channel pairs after square-root amplitude compression."""
        z = torch.complex(i_aligned, q_aligned)
        tiny = torch.finfo(z.real.dtype).tiny
        q = z / torch.sqrt(torch.abs(z).clamp_min(tiny))
        qw = q * weights
        pair_sum = (qw[..., 1:] * qw[..., :-1].cumsum(dim=-1)).sum(dim=-1)
        pair_norm = (
            weights[..., 1:] * weights[..., :-1].cumsum(dim=-1)
        ).sum(dim=-1)
        return torch.where(
            pair_norm > 0, pair_sum / pair_norm.clamp_min(tiny), torch.zeros_like(pair_sum),
        )

    def _filter_rf_output(self, values):
        pad = self.rf_filter_padlen
        padded = np.pad(values, ((pad, pad), (0, 0)), mode="reflect")
        filtered = filtfilt(
            self.rf_filter,
            [1.0],
            padded,
            axis=0,
            padlen=pad,
        )
        return filtered[pad:-pad].astype(np.float32)

    def __call__(self, i_data, q_data, selected_angles, t_starts, fs):
        """Run the callable operation."""
        validate_beamformer_input(i_data, q_data, selected_angles, fs, self.fs, self.N)
        if self.signal_domain == "rf" and np.any(q_data != 0):
            raise ValueError("RF F-DMAS requires real RF input with a zero imaginary component")
        n_a = i_data.shape[0]
        n_s = i_data.shape[1]
        max_sample = float(n_s - 1)

        i_tensor = channel_tensor(i_data, self.device)
        q_tensor = channel_tensor(q_data, self.device)
        cos_a = torch.from_numpy(np.cos(selected_angles).astype(np.float32)).to(self.device)
        sin_a = torch.from_numpy(np.sin(selected_angles).astype(np.float32)).to(self.device)

        t_starts_t = time_start_tensor(t_starts, n_a, fs, self.device)

        beam_out = torch.zeros(
            (self.height, self.width), dtype=torch.complex64, device=self.device
        )
        row_block = self.height if self.options.row_block <= 0 else max(1, self.options.row_block)
        compensate_phase = self.signal_domain == "iq"

        for z0 in range(0, self.height, row_block):
            z1 = min(z0 + row_block, self.height)
            x_block = self.x_mesh[z0:z1]
            z_block = self.z_mesh[z0:z1]
            drs_b, weights_b, ch = self.aperture.block(self.drs, z0, z1)
            tx_z = z_block * self.sc
            tx_x = x_block * self.sc

            block_sum = torch.zeros(
                (z1 - z0, self.width),
                dtype=torch.complex64,
                device=self.device,
            )

            if compensate_phase:
                cos_rx, sin_rx = phase_factors(carrier_phase(self.fc, drs_b / fs))

            for i in range(n_a):
                tx_samples = plane_wave_distance(tx_x, tx_z, cos_a[i], sin_a[i])
                sample = tx_samples.unsqueeze(-1) + drs_b - t_starts_t[i]
                valid = (sample >= 0) & (sample <= max_sample)
                i_angle = i_tensor[i]
                q_angle = q_tensor[i]

                i_center, q_center = interpolate_channel_samples(
                    i_angle,
                    q_angle,
                    sample,
                    ch,
                    self.options.interp,
                )

                valid_w = valid.float() * weights_b
                valid_w = valid_w / (valid_w.sum(dim=-1, keepdim=True) + 1e-9)
                if compensate_phase:
                    i_center, q_center = rotate_components(i_center, q_center, cos_rx, sin_rx)
                pair_sum = self._complex_fdmas(i_center, q_center, valid_w)

                if compensate_phase:
                    cos_tx, sin_tx = phase_factors(2.0 * carrier_phase(self.fc, tx_samples / fs))
                    i_rot, q_rot = rotate_components(pair_sum.real, pair_sum.imag, cos_tx, sin_tx)
                    pair_sum = torch.complex(i_rot, q_rot)
                block_sum.add_(pair_sum)

            beam_out[z0:z1] = block_sum / n_a

        real = beam_out.real.cpu().numpy()
        if self.signal_domain == "rf":
            return self._filter_rf_output(real), np.zeros_like(real)
        return real, beam_out.imag.cpu().numpy()


def design_rf_fdmas_filter(fc, sample_rate):
    passband = (1.5 * fc, 2.5 * fc)
    if passband[1] >= sample_rate / 2:
        raise ValueError(
            f"RF F-DMAS 需要足够采样率通过 2f0 谐波带："
            f"2.5fc={passband[1]:.6g} Hz 必须低于 Nyquist={sample_rate / 2:.6g} Hz"
        )
    return firwin(RF_FILTER_TAPS, passband, pass_zero=False, fs=sample_rate, window=("kaiser", 8.6))


def _uniform_depth_spacing(z_grid):
    z_grid = np.asarray(z_grid, dtype=np.float64)
    if z_grid.ndim != 1 or z_grid.size < 2 or not np.isfinite(z_grid).all():
        raise ValueError("RF F-DMAS depth grid must be a finite 1D grid with at least two points")
    spacing = np.diff(z_grid)
    step = (z_grid[-1] - z_grid[0]) / spacing.size
    # Allow rounding when a uniform grid is stored in float32.
    tolerance = 2 * np.finfo(np.float32).eps * np.max(np.abs(z_grid))
    if np.any(spacing <= 0) or np.any(np.abs(spacing - step) > tolerance):
        raise ValueError("RF F-DMAS requires a strictly increasing, uniformly spaced depth grid")
    return step


def fdmas_depth_grid(z_grid, c, fc, fs, signal_domain):
    if signal_domain != "rf":
        return z_grid
    _uniform_depth_spacing(z_grid)
    # Leave transition room above the 2.5fc filter edge.
    filter_sample_rate = 6.0 * fc
    dense_sample_rate = max(fs, np.nextafter(filter_sample_rate, np.inf))
    subdivisions = adaptive_rf_depth_subdivisions(z_grid, c, dense_sample_rate, minimum=1)
    dense = subdivide_depth_grid(z_grid, subdivisions)
    step = _uniform_depth_spacing(dense)
    # Keep the deep image boundary away from filter edges; the shallow edge is reflected before filtering.
    pad_rows = 2 * 3 * (RF_FILTER_TAPS - 1)
    extension = float(dense[-1]) + step * np.arange(1, pad_rows + 1, dtype=np.float64)
    return np.concatenate((dense, extension.astype(dense.dtype)))


# ================= 主程序 =================
def main(argv=None):
    """Run the command-line workflow."""
    args = build_parser().parse_args(argv)
    device = resolve_device()
    h5_path = resolve_project_path(args.h5_path, PROJECT_ROOT)

    input_data = prepare_beamforming_input(
        h5_path,
        args.h5_sample_idx,
        args.select_angles,
        signal_domain=args.signal_domain,
    )
    sample = input_data.sample
    c, fc, fs, pitch, n_elem = (
        sample.c,
        sample.fc,
        sample.fs,
        sample.pitch,
        sample.n_elem,
    )
    angles_all, z_grid, x_grid = sample.angles, sample.z_grid, sample.x_grid
    compute_z = (
        fdmas_depth_grid(z_grid, c, fc, fs, args.signal_domain)
        if args.signal_domain == "rf"
        else algorithm_depth_grid(z_grid, c, fs, args)
    )
    selected_angles = input_data.selected_angles
    i_sub, q_sub, t0_sub = input_data.i_data, input_data.q_data, input_data.t0
    height, width = len(z_grid), len(x_grid)

    log_beamforming_start(
        METHOD_NAME, args, device, sample, selected_angles, t0_sub, compute_z,
        parameters=[
            *([("rf_output_depth_sampling", f"{c / (2.0 * np.diff(compute_z).mean()) / 1e6:.3f} MHz")] if args.signal_domain == "rf" else []),
            ("f_number", args.f_number),
            ("aperture", "dynamic" if args.dynamic_aperture else "fixed_full"),
            ("window", args.window.upper()),
            ("interpolation", args.interp),
            ("tgc", "true" if args.tgc else "false"),
            *([("tgc_alpha", f"{args.tgc_alpha} dB/MHz/cm")] if args.tgc else []),
            ("dynamic_range", f"{args.dr} dB"),
        ],
    )

    beamformer = build_beamformer(
        FDMASBeamformerIQ, compute_z, x_grid, n_elem, pitch, c, fc, fs,
        t0_sub, angles_all, args, device,
    )

    i_out, q_out, dt = run_beamformer(
        beamformer,
        i_sub,
        q_sub,
        selected_angles,
        t0_sub,
        fs,
        device,
    )
    envelope, fdmas_db = beamformed_image(
        i_out, q_out, compute_z, z_grid, fc, args.tgc, args.tgc_alpha, args.signal_domain,
    )
    fdmas_db = validate_db_output(fdmas_db, (height, width), METHOD_NAME)

    # ========== 生成图标题(所有参数简写) ==========
    title_parts = [
        f"F{args.f_number}",
        f"{args.window.upper()}",
        f"{args.interp[:3]}",
    ]
    if len(selected_angles) == 1:
        title_parts.append(f"{np.degrees(selected_angles[0]):.1f}°")
    else:
        title_parts.append(f"{len(selected_angles)}A")
    if args.tgc:
        title_parts.append(f"TGC{args.tgc_alpha}")
    else:
        title_parts.append("noTGC")
    if args.dynamic_aperture:
        title_parts.append("Dyn")
    else:
        title_parts.append("Full")
    title_params = " | ".join(title_parts)

    save_algorithm_result(
        fdmas_db,
        input_data,
        args,
        METHOD_NAME,
        title_params,
        dt,
        linear_envelope=envelope,
        compute_z=compute_z,
    )



if __name__ == "__main__":
    main()
