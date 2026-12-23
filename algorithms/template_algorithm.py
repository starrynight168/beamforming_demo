"""Template for a registered traditional beamformer."""

# ruff: noqa: E402

import argparse
import sys

if __package__:
    from algorithms.bootstrap import initialize_project_path
else:
    from bootstrap import initialize_project_path

initialize_project_path(__file__)

from algorithms.shared_core.runtime import (
    add_common_arguments,
    add_io_arguments,
    format_common_title_parts,
    run_algorithm_cli,
)

METHOD_NAME = "template_algorithm"

ALGORITHM_METADATA = {
    "display_name": "Template",
    "description": "Replace with the algorithm description",
    "supports_depth_subdivisions": True,
    "supported_aperture_modes": ("discrete",),
}


def build_parser(params=None):
    parser = argparse.ArgumentParser(description=METHOD_NAME)
    add_common_arguments(parser, params=params)
    add_io_arguments(parser, depth_refinement=True)
    return parser


class TemplateBeamformerIQ:
    def __init__(self, z_grid, x_grid, n_elem, pitch, c, fc, fs, _t0_all, angles_rad, options=None, device=None):
        raise NotImplementedError("Implement the beamformer constructor")

    def __call__(self, i_data, q_data, selected_angles, t0, fs):
        raise NotImplementedError("Return beamformed I and Q arrays")


def main(argv=None):
    return run_algorithm_cli(
        argv,
        module=sys.modules[__name__],
        method_name=METHOD_NAME,
        beamformer_class=TemplateBeamformerIQ,
        parameters_fn=lambda args, _sample, _compute_z: [
            ("f_number", args.f_number),
            ("aperture_mode", args.aperture_mode),
            ("window", args.window),
            ("interpolation", args.interp),
        ],
        title_fn=lambda args, angles: " | ".join(format_common_title_parts(args, angles)),
    )


if __name__ == "__main__":
    main()
