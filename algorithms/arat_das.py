# ruff: noqa: E402

import argparse
import sys
from types import SimpleNamespace

if __package__:
    from algorithms.bootstrap import initialize_project_path
else:
    from bootstrap import initialize_project_path

PROJECT_ROOT = initialize_project_path(__file__)

from algorithms.shared_core.runtime import (
    add_common_arguments,
    add_io_arguments,
    build_beamformer,
    run_algorithm_cli,
)

ALGORITHM_METADATA = {
    "display_name": "ARAT-DAS",
    "description": "Li 相干因子自适应接收孔径延时求和",
    "supports_depth_subdivisions": True,
    "project_sources": ("algorithms/das.py",),
}
METHOD_NAME = "arat_das"


def build_parser(params=None):
    parser = argparse.ArgumentParser(description="ARAT-DAS adaptive receive aperture (IQ)")
    add_common_arguments(parser, params=params)
    parser.set_defaults(aperture_mode="discrete")
    add_io_arguments(parser, depth_refinement=True)
    return parser


class ARATDASBeamformerIQ:
    aperture_policy_alias = True

    def __init__(self, z_grid, x_grid, n_elem, pitch, c, fc, fs, _t0_all, angles_rad,
                 options=None, device=None):
        from algorithms.das import DASBeamformerIQ

        opts = SimpleNamespace(**vars(options if options is not None else build_parser().parse_args([])))
        opts.aperture_mode = "arat"
        self.beamformer = build_beamformer(DASBeamformerIQ, z_grid, x_grid, n_elem, pitch, c, fc, fs,
                                           _t0_all, angles_rad, opts, device)

    def __call__(self, i_data, q_data, selected_angles, t_starts, fs):
        return self.beamformer(i_data, q_data, selected_angles, t_starts, fs)


def main(argv=None):
    return run_algorithm_cli(
        argv,
        module=sys.modules[__name__],
        method_name=METHOD_NAME,
        beamformer_class=ARATDASBeamformerIQ,
        parameters_fn=lambda args, _sample, _compute_z: [
            ("f_number", args.f_number),
            ("cf_threshold", args.cf_threshold),
            ("arat_normalization", args.arat_normalization),
        ],
        title_fn=lambda args, _selected_angles: (
            f"F{args.f_number} | CF{args.cf_threshold} | {args.arat_normalization}"
        ),
    )


if __name__ == "__main__":
    main()
