"""Provide Python utilities for esbmv."""

# ruff: noqa: E402

import sys

import torch

if __package__:
    from algorithms.bootstrap import initialize_project_path
else:
    from bootstrap import initialize_project_path

PROJECT_ROOT = initialize_project_path(__file__)

from algorithms import mv
from algorithms.shared_core.runtime import (
    format_common_title_parts,
    run_algorithm_cli,
)
from shared_core.validation import (
    closed_unit_interval_float,
    nonnegative_int,
)

MAX_GPU_EIGH_SUBARRAY_SIZE = 32

# ================= 命令行参数配置 =================
def build_parser(params=None):
    parser = mv.build_parser(params)
    parser.description = "ESBMV Beamforming"
    # ---- ESBMV 子空间参数 ----
    parser.add_argument(
        "--num_eig", "--num-eig",
        type=nonnegative_int,
        default=0,
        help="信号子空间特征向量数量;0 时使用 eig_threshold 自动选择",
    )
    parser.add_argument(
        "--eig_threshold", "--eig-threshold",
        type=closed_unit_interval_float,
        default=0.05,
        help="自动选择时保留加载协方差中 lambda >= threshold * lambda_max 的特征向量",
    )
    parser.add_argument(
        "--force_gpu_eigh", "--force-gpu-eigh",
        action="store_true",
        default=False,
        help="强制在 GPU 上进行特征值分解",
    )
    return parser



ALGORITHM_METADATA = {
    "display_name": "ESBMV",
    "description": "ESBMV:MV 的特征空间版本,速度较慢",
    "supports_depth_subdivisions": True,
    "supported_aperture_modes": ("discrete", "geometry", "arat"),
    "project_sources": ("algorithms/mv.py",),
}

METHOD_NAME = "esbmv"




def project_signal_subspace(covariance, weights, num_eig, threshold, force_gpu=False):
    target_device = covariance.device
    if target_device.type == "cuda" and covariance.shape[-1] > MAX_GPU_EIGH_SUBARRAY_SIZE and not force_gpu:
        covariance = covariance.cpu()
    eigvals, eigvecs = torch.linalg.eigh(covariance)
    eigvals = eigvals.flip(-1).to(target_device)
    eigvecs = eigvecs.flip(-1).to(target_device)
    if num_eig > 0:
        space = eigvecs[..., :min(num_eig, weights.shape[-2])]
        return space @ (space.mH @ weights)
    keep = eigvals >= threshold * eigvals[..., :1].clamp_min(0)
    keep[..., 0] = True
    return eigvecs @ ((eigvecs.mH @ weights) * keep.unsqueeze(-1))


class RowDynamicMVBeamformerIQ(mv.RowDynamicMVBeamformerIQ):
    arat_strategy = "mv"
    normalize_covariance = True

    def get_options(self):
        return build_parser().parse_args([])

    def solve_weights(self, covariance, steering):
        weights = super().solve_weights(covariance, steering)
        return project_signal_subspace(
            covariance, weights, self.options.num_eig,
            self.options.eig_threshold, self.options.force_gpu_eigh,
        )


# ================= 主程序 =================
def main(argv=None):
    """Run the command-line workflow."""
    return run_algorithm_cli(
        argv,
        module=sys.modules[__name__],
        method_name=METHOD_NAME,
        beamformer_class=RowDynamicMVBeamformerIQ,
        parameters_fn=lambda args, _sample, _compute_z: [
            ("mv_axis", args.mv_axis),
            ("f_number", args.f_number),
            ("aperture", "dynamic" if args.dynamic_aperture else "fixed_full"),
            ("FBSS", "true" if args.fbss else "false"),
            ("diagonal_loading", args.mv_dl),
            ("subarray_ratio", args.subarray_ratio),
            ("temporal_window", args.temporal_win),
            ("Num eig", args.num_eig),
            ("Eig threshold", args.eig_threshold),
            ("window", args.window.upper()),
            ("interpolation", args.interp),
            ("tgc", "true" if args.tgc else "false"),
            *([("tgc_alpha", f"{args.tgc_alpha} dB/MHz/cm")] if args.tgc else []),
            ("dynamic_range", f"{args.dr} dB"),
        ],
        title_fn=lambda args, selected_angles: " | ".join([
            f"F{args.f_number}",
            f"DL{args.mv_dl}",
            f"sub{args.subarray_ratio}",
            f"ne{args.num_eig}" if args.num_eig > 0 else f"thr{args.eig_threshold}",
            f"Tw{args.temporal_win}",
            f"{args.window.upper()}",
            f"{args.interp[:3]}",
            *format_common_title_parts(args, selected_angles, include_fbss=True),
        ]),
    )



if __name__ == "__main__":
    main()
