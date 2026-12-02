"""Provide Python utilities for esbmv."""

# ruff: noqa: E402

import numpy as np
import torch

if __package__:
    from algorithms.bootstrap import initialize_project_path
else:
    from bootstrap import initialize_project_path

PROJECT_ROOT = initialize_project_path(__file__)

from algorithms import mv
from algorithms.shared_core.common import (
    build_beamformer,
    resolve_device,
    closed_unit_interval_float,
    algorithm_depth_grid,
    beamformed_image,
    nonnegative_int,
    prepare_beamforming_input,
    log_beamforming_start,
    resolve_project_path,
    run_beamformer,
    save_algorithm_result,
    validate_db_output,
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
    i_sub, q_sub, t0_sub = input_data.i_data, input_data.q_data, input_data.t0
    height, width = len(z_grid), len(x_grid)

    log_beamforming_start(
        METHOD_NAME, args, device, sample, selected_angles, t0_sub, compute_z,
        parameters=[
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
    )

    # 初始化 ESBMV + FBSS 波束合成器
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
        f"F{args.f_number}",
        f"DL{args.mv_dl}",
        f"sub{args.subarray_ratio}",
        f"ne{args.num_eig}" if args.num_eig > 0 else f"thr{args.eig_threshold}",
        f"Tw{args.temporal_win}",
        f"{args.window.upper()}",
        f"{args.interp[:3]}",
    ]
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
