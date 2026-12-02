"""Provide Python utilities for gcfmv."""

# ruff: noqa: E402

import numpy as np

if __package__:
    from algorithms.bootstrap import initialize_project_path
else:
    from bootstrap import initialize_project_path

PROJECT_ROOT = initialize_project_path(__file__)

from algorithms import mv
from algorithms.shared_core.beamforming import generalized_coherence_factor, generalized_coherence_factor_nd
from algorithms.shared_core.common import (
    build_beamformer,
    resolve_device,
    algorithm_depth_grid,
    beamformed_image,
    nonnegative_float,
    nonnegative_int,
    prepare_beamforming_input,
    log_beamforming_start,
    resolve_project_path,
    run_beamformer,
    save_algorithm_result,
    validate_db_output,
)

# ================= 命令行参数配置 =================
def build_parser(params=None):
    parser = mv.build_parser(params)
    parser.description = "GCFMV Beamforming"
    parser.add_argument(
        "--gcf_low_bins", "--gcf-low-bins",
        type=nonnegative_int,
        default=1,
        help="GCF低空间频率半宽;1表示保留中心频点及左右各1个频点",
    )
    parser.add_argument(
        "--gcf_power", "--gcf-power",
        type=nonnegative_float,
        default=1.0,
        help="GCF后加权指数;1为标准GCF,0表示退化为MV",
    )
    parser.add_argument(
        "--gcf_tx_low_bins", "--gcf-tx-low-bins",
        type=nonnegative_int,
        default=None,
        help="多角度 Tx 方向 GCF 低频半宽;默认沿用 gcf_low_bins",
    )
    return parser



ALGORITHM_METADATA = {
    "display_name": "GCF-MV",
    "description": "GCF-MV:带相干因子的 MV",
    "supports_depth_subdivisions": True,
    "project_sources": ("algorithms/mv.py",),
}

METHOD_NAME = "gcfmv"




class RowDynamicMVBeamformerIQ(mv.RowDynamicMVBeamformerIQ):
    normalize_covariance = True

    def get_options(self):
        return build_parser().parse_args([])

    def weight_rx_output(self, output, data):
        if self.options.gcf_power == 0:
            return output
        factor = generalized_coherence_factor(data[..., self.temporal_win // 2], self.options.gcf_low_bins)
        return output * factor.pow(self.options.gcf_power).view(-1, 1, 1)

    def combine_subarrays(self, values, valid=None, tx_weights=None, rx_weights=None):
        output = super().combine_subarrays(
            values, valid=valid, tx_weights=tx_weights, rx_weights=rx_weights,
        )
        if self.options.gcf_power == 0:
            return output
        tx_bins = self.options.gcf_tx_low_bins
        if tx_bins is None:
            tx_bins = self.options.gcf_low_bins
        return output * generalized_coherence_factor_2d(
            values, tx_bins, self.options.gcf_low_bins,
        ).pow(self.options.gcf_power)


def generalized_coherence_factor_2d(data, tx_low_bins, rx_low_bins):
    return generalized_coherence_factor_nd(data, (tx_low_bins, rx_low_bins))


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
        sample.c if args.c is None else args.c,
        sample.fc,
        sample.fs,
        sample.pitch,
        sample.n_elem,
    )
    angles_all, z_grid, x_grid = sample.angles, sample.z_grid, sample.x_grid
    compute_z = algorithm_depth_grid(z_grid, c, fs, args)
    selected_angles = input_data.selected_angles
    beamforming_mode = {"rx": "1D_RX", "tx": "1D_TX", "joint": "2D_JTR"}[args.mv_axis]
    tx_subarray_ratio = (
        args.tx_subarray_ratio
        if args.tx_subarray_ratio is not None
        else args.subarray_ratio
    )
    gcf_tx_low_bins = (
        args.gcf_tx_low_bins
        if args.gcf_tx_low_bins is not None
        else args.gcf_low_bins
    )
    args.beamforming_mode = beamforming_mode
    args.tx_subarray_ratio_effective = tx_subarray_ratio
    args.gcf_tx_low_bins_effective = gcf_tx_low_bins
    i_sub, q_sub, t0_sub = input_data.i_data, input_data.q_data, input_data.t0
    height, width = len(z_grid), len(x_grid)

    log_beamforming_start(
        METHOD_NAME, args, device, sample, selected_angles, t0_sub, compute_z,
        parameters=[
            ("f_number", args.f_number),
            ("aperture", "dynamic" if args.dynamic_aperture else "fixed_full"),
            ("FBSS", "true" if args.fbss else "false"),
            ("diagonal_loading", args.mv_dl),
            ("subarray_ratio", args.subarray_ratio),
            ("temporal_window", args.temporal_win),
            ("GCF bins", args.gcf_low_bins),
            ("GCF power", args.gcf_power),
            ("Beamforming mode", beamforming_mode),
            ("Tx subarray ratio", tx_subarray_ratio),
            ("Tx GCF bins", gcf_tx_low_bins),
            ("window", args.window.upper()),
            ("interpolation", args.interp),
            ("tgc", "true" if args.tgc else "false"),
            *([("tgc_alpha", f"{args.tgc_alpha} dB/MHz/cm")] if args.tgc else []),
            ("dynamic_range", f"{args.dr} dB"),
        ],
    )

    # 初始化 GCF-MV + FBSS 波束合成器
    bf = build_beamformer(
        RowDynamicMVBeamformerIQ, compute_z, x_grid, n_elem, pitch, c, fc, fs,
        t0_sub, angles_all, args, device,
    )

    i_out, q_out, dt = run_beamformer(
        bf,
        i_sub,
        q_sub,
        selected_angles,
        t0_sub,
        fs,
        device,
    )
    envelope, mv_db = beamformed_image(
        i_out, q_out, compute_z, z_grid, fc, args.tgc, args.tgc_alpha, args.signal_domain,
    )
    mv_db = validate_db_output(mv_db, (height, width), METHOD_NAME)

    # ========== 生成图标题(所有参数简写) ==========
    title_parts = [
        beamforming_mode,
        f"F{args.f_number}",
        f"DL{args.mv_dl}",
        f"sub{args.subarray_ratio}",
        f"Tw{args.temporal_win}",
        f"{args.window.upper()}",
        f"{args.interp[:3]}",
        f"GCFb{args.gcf_low_bins}",
        f"GCFp{args.gcf_power:g}",
    ]
    if len(selected_angles) > 1:
        title_parts.extend(
            [f"txsub{tx_subarray_ratio:g}", f"GCFtx{gcf_tx_low_bins}"],
        )
    # 角度信息
    if len(selected_angles) == 1:
        title_parts.append(f"{np.degrees(selected_angles[0]):.1f}°")
    else:
        title_parts.append(f"{len(selected_angles)}A")
    # TGC
    if args.tgc:
        title_parts.append(f"TGC{args.tgc_alpha}")
    else:
        title_parts.append("noTGC")
    # 孔径
    if args.dynamic_aperture:
        title_parts.append("Dyn")
    else:
        title_parts.append("Full")
    # FBSS
    if args.fbss:
        title_parts.append("FBSS")
    else:
        title_parts.append("noFBSS")
    title_params = " | ".join(title_parts)

    save_algorithm_result(
        mv_db,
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
