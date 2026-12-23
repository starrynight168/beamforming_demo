"""Provide Python utilities for gcfmv."""

# ruff: noqa: E402

import sys


if __package__:
    from algorithms.bootstrap import initialize_project_path
else:
    from bootstrap import initialize_project_path

PROJECT_ROOT = initialize_project_path(__file__)

from algorithms.shared_core.beamforming import generalized_coherence_factor_2d
from algorithms import mv
from algorithms.shared_core.beamforming import generalized_coherence_factor
from algorithms.shared_core.runtime import (
    format_common_title_parts,
    run_algorithm_cli,
)
from shared_core.validation import (
    nonnegative_float,
    nonnegative_int,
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
    "supported_aperture_modes": ("discrete", "geometry", "arat"),
    "project_sources": ("algorithms/mv.py",),
}

METHOD_NAME = "gcfmv"




class RowDynamicMVBeamformerIQ(mv.RowDynamicMVBeamformerIQ):
    arat_strategy = "mv"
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





# ================= 主程序 =================
def main(argv=None):
    """Run the command-line workflow."""
    def _prepare_args(args):
        args.beamforming_mode = {"rx": "1D_RX", "tx": "1D_TX", "joint": "2D_JTR"}[args.mv_axis]
        args.tx_subarray_ratio_effective = (
            args.tx_subarray_ratio if args.tx_subarray_ratio is not None else args.subarray_ratio
        )
        args.gcf_tx_low_bins_effective = (
            args.gcf_tx_low_bins if args.gcf_tx_low_bins is not None else args.gcf_low_bins
        )

    def _title(args, selected_angles):
        parts = [
            args.beamforming_mode,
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
            parts.extend([f"txsub{args.tx_subarray_ratio_effective:g}", f"GCFtx{args.gcf_tx_low_bins_effective}"])
        parts.extend(format_common_title_parts(args, selected_angles, include_fbss=True))
        return " | ".join(parts)

    return run_algorithm_cli(
        argv,
        module=sys.modules[__name__],
        method_name=METHOD_NAME,
        beamformer_class=RowDynamicMVBeamformerIQ,
        prepare_args=_prepare_args,
        parameters_fn=lambda args, _sample, _compute_z: [
            ("f_number", args.f_number),
            ("aperture", "dynamic" if args.dynamic_aperture else "fixed_full"),
            ("FBSS", "true" if args.fbss else "false"),
            ("diagonal_loading", args.mv_dl),
            ("subarray_ratio", args.subarray_ratio),
            ("temporal_window", args.temporal_win),
            ("GCF bins", args.gcf_low_bins),
            ("GCF power", args.gcf_power),
            ("Beamforming mode", args.beamforming_mode),
            ("Tx subarray ratio", args.tx_subarray_ratio_effective),
            ("Tx GCF bins", args.gcf_tx_low_bins_effective),
            ("window", args.window.upper()),
            ("interpolation", args.interp),
            ("tgc", "true" if args.tgc else "false"),
            *([("tgc_alpha", f"{args.tgc_alpha} dB/MHz/cm")] if args.tgc else []),
            ("dynamic_range", f"{args.dr} dB"),
        ],
        title_fn=_title,
    )



if __name__ == "__main__":
    main()
