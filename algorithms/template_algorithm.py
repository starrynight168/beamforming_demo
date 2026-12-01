"""Template for adding a new beamforming algorithm.

Copy this file to algorithms/my_method.py, set METHOD_NAME, then implement
beamform(). The command-line flags and the output layout are what run_one.py and
run_all.py expect, so keep them intact:

    results/<scene>/<method>/<method>.npy   # 2D B-mode image in dB
    results/<scene>/<method>/<method>.png   # rendered figure
    results/<scene>/<method>/params.json    # run parameters

Reusable pieces live in algorithms/shared_core/common.py: input loading and angle selection
(prepare_beamforming_input), device handling and GPU timing (run_beamformer),
signal-domain-aware image and dB conversion (beamformed_image), and standard artifact
output (save_algorithm_result). Use them instead of re-implementing the boilerplate.

To use this method as an H5 pack-time teacher as well, expose one uniquely named
*BeamformerIQ class whose __call__(i_data, q_data, selected_angles, t_starts, fs)
returns (i_output, q_output); see data/scripts/pack_EPFL.py for the discovery
contract.
"""

# ruff: noqa: E402

import argparse
import time

if __package__:
    from algorithms.bootstrap import initialize_project_path
else:
    from bootstrap import initialize_project_path

PROJECT_ROOT = initialize_project_path(__file__)

from algorithms.shared_core.common import (
    log_beamforming_start,
    add_common_arguments,
    add_io_arguments,
    prepare_beamforming_input,
    resolve_project_path,
    save_algorithm_result,
    validate_db_output,
)

METHOD_NAME = "template_algorithm"


def parse_args():
    """Build the command-line interface expected by run_one.py."""
    parser = argparse.ArgumentParser(description=f"{METHOD_NAME} beamforming template")
    add_io_arguments(parser)

    # Common options used by run_one.py. Keep them even if your method ignores some.
    add_common_arguments(parser)

    # Add your own method-specific parameters here.
    parser.add_argument("--demo_gain", type=float, default=1.0)
    return parser.parse_args()


def beamform(input_data, args):
    """Implement your algorithm here and return the dB image.

    Inputs:
        input_data.i_data, input_data.q_data: signal components, shape [n_angles, time, channels];
            RF uses a zero-valued q_data, while IQ and analytic RF use both components
        input_data.selected_angles: selected steering angles (rad)
        input_data.t0: per-angle start time (s)
        input_data.sample: PackedSample with c, fc, fs, pitch, n_elem, z_grid,
            x_grid, angles, gt_data and has_gt
        args: parsed command-line arguments

    Return:
        image_db: 2D B-mode image in dB, shape [len(z_grid), len(x_grid)], with the
        peak normalized to about 0 dB.

    A delay-and-sum style method only needs a beamformer callable plus the shared
    helpers, which keeps device handling, GPU timing and the dB conversion
    consistent with the other algorithms:

        from algorithms.shared_core.common import beamformed_image, run_beamformer
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        i_out, q_out, elapsed = run_beamformer(
            beamformer, input_data.i_data, input_data.q_data,
            input_data.selected_angles, input_data.t0, input_data.sample.fs, device,
        )
        return beamformed_image(
            i_out, q_out,
            input_data.sample.z_grid, input_data.sample.z_grid,
            input_data.sample.fc, args.tgc, args.tgc_alpha, args.signal_domain,
        )[1]

    If the method performs delayed channel sampling, mask out-of-range samples and
    renormalize the remaining aperture weights before summation.
    """
    raise NotImplementedError(
        "Copy this file, set METHOD_NAME, and implement beamform().",
    )


def save_outputs(image_db, input_data, args, elapsed):
    """Write the image, the figure and the parameter record."""
    return save_algorithm_result(
        image_db,
        input_data,
        args,
        METHOD_NAME,
        METHOD_NAME,
        elapsed,
    )


def main():
    """Run the command-line workflow."""
    args = parse_args()
    input_data = prepare_beamforming_input(
        resolve_project_path(args.h5_path, PROJECT_ROOT),
        args.h5_sample_idx,
        args.select_angles,
        signal_domain=args.signal_domain,
    )
    sample = input_data.sample

    log_beamforming_start(METHOD_NAME, args, "auto", sample, input_data.selected_angles, input_data.t0, None)
    started = time.perf_counter()
    image_db = beamform(input_data, args)
    elapsed = time.perf_counter() - started
    image_db = validate_db_output(
        image_db,
        (len(sample.z_grid), len(sample.x_grid)),
        METHOD_NAME,
    )
    save_outputs(image_db, input_data, args, elapsed)


if __name__ == "__main__":
    main()
