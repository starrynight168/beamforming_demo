"""Provide Python utilities for das."""

# ruff: noqa: E402

import argparse
import sys

import numpy as np
import torch

if __package__:
    from algorithms.bootstrap import initialize_project_path
else:
    from bootstrap import initialize_project_path

PROJECT_ROOT = initialize_project_path(__file__)

from algorithms.shared_core.beamforming import (
    ReceiveAperture,
    channel_tensor,
    interpolate_channel_samples,
)
from algorithms.shared_core.beamforming import time_start_tensor, validate_beamformer_input
from algorithms.shared_core.runtime import (
    add_common_arguments,
    add_io_arguments,
    format_common_title_parts,
    run_algorithm_cli,
)
from shared_core.geometry import plane_wave_distance, receive_distance
from shared_core.signals import carrier_phase, phase_factors, rotate_components
from shared_core.validation import resolve_device


# ================= 命令行参数配置 =================
def build_parser(params=None):
    parser = argparse.ArgumentParser(description="DAS Beamforming - Baseband IQ Data (H5)")
    add_common_arguments(parser, params=params)
    add_io_arguments(parser, save_gt_help="保存GT图像", depth_refinement=True)
    parser.add_argument(
        "--row_block", "--row-block",
        type=int,
        default=24,
        help="GPU按深度方向分块行数;<=0 表示整幅一次计算",
    )
    return parser



ALGORITHM_METADATA = {
    "display_name": "DAS",
    "description": "DAS:最基础、最快,适合入门观察",
    "supports_depth_subdivisions": True,
    "supported_aperture_modes": ("discrete", "geometry", "arat"),
}

METHOD_NAME = "das"




class DASBeamformerIQ:
    arat_strategy = "das"
    """Represent DASBeamformerIQ."""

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

        geometry = (x_mesh, z_mesh, self.ep) if getattr(self.options, "aperture_mode", "discrete") == "geometry" else None
        self.aperture = ReceiveAperture(
            z_grid, self.x_grid, n_elem, pitch, self.options.f_number,
            self.options.dynamic_aperture, self.options.window, geometry=geometry,
        )
        self.window = self.aperture.window

    def __call__(self, i_data, q_data, selected_angles, t_starts, fs):
        """Run the callable operation."""
        validate_beamformer_input(i_data, q_data, selected_angles, fs, self.fs, self.N)
        if self.signal_domain == "rf" and np.any(q_data != 0):
            raise ValueError("RF 输入的虚部必须为零")
        n_a = i_data.shape[0]
        n_s = i_data.shape[1]
        max_sample = float(n_s - 1)

        i_tensor = channel_tensor(i_data, self.device)
        q_tensor = channel_tensor(q_data, self.device)
        cos_a = torch.from_numpy(np.cos(selected_angles).astype(np.float32)).to(self.device)
        sin_a = torch.from_numpy(np.sin(selected_angles).astype(np.float32)).to(self.device)

        t_starts_t = time_start_tensor(t_starts, n_a, fs, self.device)

        i_output = torch.zeros(
            (self.height, self.width), dtype=torch.float32, device=self.device
        )
        q_output = torch.zeros(
            (self.height, self.width), dtype=torch.float32, device=self.device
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

            i_block = torch.zeros(
                (z1 - z0, self.width), dtype=torch.float32, device=self.device
            )
            q_block = torch.zeros(
                (z1 - z0, self.width), dtype=torch.float32, device=self.device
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
                i_sum = (i_center * valid_w).sum(dim=-1)
                q_sum = (q_center * valid_w).sum(dim=-1)

                if compensate_phase:
                    cos_tx, sin_tx = phase_factors(carrier_phase(self.fc, tx_samples / fs))
                    i_sum, q_sum = rotate_components(i_sum, q_sum, cos_tx, sin_tx)
                i_block.add_(i_sum)
                q_block.add_(q_sum)

            i_output[z0:z1] = i_block / n_a
            q_output[z0:z1] = q_block / n_a

        return i_output.cpu().numpy(), q_output.cpu().numpy()


# ================= 主程序 =================
def main(argv=None):
    """Run the command-line workflow."""
    return run_algorithm_cli(
        argv,
        module=sys.modules[__name__],
        method_name=METHOD_NAME,
        beamformer_class=DASBeamformerIQ,
        parameters_fn=lambda args, _sample, _compute_z: [
            ("f_number", args.f_number),
            ("aperture", "dynamic" if args.dynamic_aperture else "fixed_full"),
            ("aperture_mode", args.aperture_mode),
            ("window", args.window.upper()),
            ("interpolation", args.interp),
            ("tgc", "true" if args.tgc else "false"),
            *([("tgc_alpha", f"{args.tgc_alpha} dB/MHz/cm")] if args.tgc else []),
            ("dynamic_range", f"{args.dr} dB"),
        ],
        title_fn=lambda args, selected_angles: " | ".join([
            f"F{args.f_number}",
            f"{args.window.upper()}",
            f"{args.interp[:3]}",
            *format_common_title_parts(args, selected_angles),
            args.aperture_mode,
        ]),
    )



if __name__ == "__main__":
    main()
