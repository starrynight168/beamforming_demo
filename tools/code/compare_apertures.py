import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

import matplotlib.pyplot as plt
import numpy as np
import torch

from algorithms.shared_core.inputs import prepare_beamforming_input
from algorithms.shared_core.registry import (
    APERTURE_MODES,
    ARAT_NORMALIZATIONS,
    SUPPORTED_ALGORITHMS,
    import_traditional_algorithm,
    supported_aperture_modes,
    supported_signal_domains,
)
from algorithms.shared_core.runtime import algorithm_source_paths, build_beamformer, merge_common_params, resolve_beamformer_parameters, run_beamformer
from algorithms.shared_core.registry import find_beamformer_class
from evaluation.context import load_picmus_context
from evaluation.metrics import (
    PICMUS_DISTORTION_HALF_WIDTH_MM,
    build_square_label_map,
    contrast_roi_metrics,
    mean_or_nan,
    picmus_distortion_pass,
    standard_speckle_quality,
    target_resolution,
)
from shared_core.images import beamformed_image
from shared_core.geometry import aperture_channel_count, geometric_aperture
from shared_core.io_utils import sha256_file
from shared_core.scene_config import load_config
from shared_core.plot_style import DIAGNOSTIC, apply_style, draw_bmode
from tools.shared.run_output import RunOutput
from tools.shared.workflow_common import STANDARD_SCENE_IDS, load_scenes

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[2]

MODES = APERTURE_MODES
WINDOW_MM = 1.8


def measure(db, ctx):
    ph, x, z = ctx["phantom"], ctx["x_mm"], ctx["z_mm"]
    lateral = ph.get("lateral_resolution_mm")
    contrast, speckle, targets = [], [], []
    if ctx["mode"] == "contrast_speckle":
        env = np.power(10., db.astype(float) / 20.)
        for roi in ph["contrast_rois"]:
            contrast.append(contrast_roi_metrics(db, x, z, roi, lateral))
        for roi in ph["speckle_rois"]:
            speckle.append(standard_speckle_quality(env, x, z, roi, lateral, ph["axial_resolution_mm"]))
    else:
        points = ph["resolution_targets"]
        labels = build_square_label_map(x, z, points, WINDOW_MM)
        roi_labels = inside_labels = None
        if ctx["source"] == "simulation":
            offset = ctx.get("distortion_z_offset_mm", 0.)
            roi_labels = build_square_label_map(x, z, points, WINDOW_MM, z_offset_mm=offset)
            inside_labels = build_square_label_map(x, z, points, PICMUS_DISTORTION_HALF_WIDTH_MM,
                                                   z_offset_mm=offset)
        for index, point in enumerate(points, 1):
            result = target_resolution(db, x, z, point, WINDOW_MM, target_idx=index,
                                       label_map=labels, include_unmeasurable=True)
            result["distortion_pass"] = picmus_distortion_pass(
                db, index, ctx["source"], roi_label_map=roi_labels, inside_label_map=inside_labels)
            targets.append(result)

    def avg(rows, key):
        value = mean_or_nan([r[key] for r in rows if r is not None])
        return float(value) if np.isfinite(value) else None

    metrics = dict(CR_dB=avg(contrast, "CR_dB"), CNR_env=avg(contrast, "CNR_env"), gCNR=avg(contrast, "gCNR"),
                   speckle_SNR=avg(speckle, "speckle_SNR"),
                   speckle_KS_D=avg(speckle, "speckle_KS_D"), speckle_KS_p=avg(speckle, "speckle_KS_p"),
                   FWHM_axial_mm=avg(targets, "FWHM_axial_mm"),
                   FWHM_lateral_mm=avg(targets, "FWHM_lateral_mm"),
                   distortion_pass_rate=avg(targets, "distortion_pass"),
                   localization_error_mm=avg(targets, "localization_error_mm"),
                   pslr_db=avg(targets, "pslr_db"), pslr_lateral_db=avg(targets, "pslr_lateral_db"),
                   detected=avg(targets, "target_response_detected"))
    return metrics, targets, contrast


def options_for(algorithm, mode, args):
    module = import_traditional_algorithm(algorithm)
    config = getattr(args, "experiment_config", {})
    common = merge_common_params(config)
    overrides = dict((config.get("algorithm_params", {}) or {}).get(algorithm, {}) or {})
    overrides.update((config.get("aperture_comparison", {}).get("algorithm_params", {}) or {}).get(algorithm, {}) or {})
    opts = SimpleNamespace(**resolve_beamformer_parameters(algorithm, common, overrides))
    opts.signal_domain, opts.aperture_mode = "iq", mode
    opts.dynamic_aperture, opts.window = True, "rect"
    if args.f_number is not None:
        opts.f_number = args.f_number
    opts.interp, opts.tgc, opts.tgc_alpha = "cubic", True, .5
    if args.cf_threshold is not None:
        opts.cf_threshold = args.cf_threshold
    if args.arat_normalization is not None:
        opts.arat_normalization = args.arat_normalization
    return module, opts


def comparison_pairs(algorithms, modes, excluded=()):
    return [(algorithm, mode) for algorithm in algorithms for mode in modes
            if mode in supported_aperture_modes(algorithm) and (algorithm, mode) not in excluded]


def reconstruct(algorithm, mode, data, module, opts, device):
    s = data.sample
    cls = find_beamformer_class(module, algorithm)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    bf = build_beamformer(cls, s.z_grid, s.x_grid, s.n_elem, s.pitch, s.c, s.fc, s.fs,
                          data.t0, s.angles, opts, device, method_name=algorithm)
    i, q, _ = run_beamformer(bf, data.i_data, data.q_data, data.selected_angles, data.t0, s.fs, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    if mode == "arat":
        aperture_counts = getattr(bf, "last_aperture_counts", None)
        if aperture_counts is None:
            aperture_counts = getattr(getattr(bf, "beamformer", None), "last_aperture_counts", None)
        if aperture_counts is None:
            raise ValueError(f"{algorithm} does not provide ARAT aperture counts")
        counts = np.mean(aperture_counts, axis=0)
    elif mode == "geometry":
        counts, _, _ = geometric_aperture(s.x_grid, s.z_grid, s.pitch, s.n_elem, opts.f_number)
    else:
        k = np.clip(aperture_channel_count(s.z_grid.astype(np.float64), opts.f_number, s.pitch), 1, s.n_elem)
        counts = np.broadcast_to(k[:, None], i.shape)
    return i + 1j * q, counts, elapsed


def plot(output, scene, ctx, images, counts):
    x, z = ctx["x_mm"], ctx["z_mm"]
    extent = (x[0], x[-1], z[-1], z[0])
    for kind in ("bmode", "aperture"):
        fig, axes = plt.subplots(1, len(images), figsize=(4 * len(images), 5), squeeze=False,
                                 layout="constrained")
        for ax, (key, db) in zip(axes.flat, images.items()):
            if kind == "bmode":
                draw_bmode(ax, np.clip(db, -60, 0), extent, 60.)
            else:
                im = ax.imshow(counts[key], extent=extent, aspect="auto", cmap="viridis")
                fig.colorbar(im, ax=ax, label="Selected elements")
            ax.set(title=key, xlabel="Lateral (mm)", ylabel="Depth (mm)")
        output.figure(f"{scene}_{kind}.png", fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument("--scenes", nargs="+", choices=STANDARD_SCENE_IDS, default=STANDARD_SCENE_IDS)
    p.add_argument("--algorithms", nargs="+", choices=SUPPORTED_ALGORITHMS)
    p.add_argument("--modes", nargs="+", choices=MODES)
    p.add_argument("--include-arat-mv", action="store_true")
    p.add_argument("--f-number", type=float)
    p.add_argument("--cf-threshold", type=float)
    p.add_argument("--arat-normalization", choices=ARAT_NORMALIZATIONS)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--output-dir", type=Path)
    args = p.parse_args()
    args.experiment_config = load_config(args.config)
    settings = args.experiment_config.get("aperture_comparison", {}) or {}
    args.algorithms = args.algorithms or settings.get("algorithms", ["das", "mv"])
    args.modes = args.modes or settings.get("modes", list(MODES))
    if not set(args.algorithms) <= set(SUPPORTED_ALGORITHMS) or not set(args.modes) <= set(MODES):
        p.error("Invalid aperture comparison algorithms or modes")
    unsupported = [algorithm for algorithm in args.algorithms if "iq" not in supported_signal_domains(algorithm)]
    if unsupported:
        p.error(f"Algorithms do not support IQ: {unsupported}")
    if ((args.f_number is not None and args.f_number <= 0)
            or (args.cf_threshold is not None and not 0 <= args.cf_threshold <= 1)
            or args.warmup < 0 or args.repeats < 1):
        p.error("Invalid F, CF threshold or repeat count")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    scenes = load_scenes(args.config, args.scenes)
    output_dir = args.output_dir or ROOT / "tools" / "output" / "compare_apertures" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = RunOutput("compare_apertures", output_dir)
    if (output.root / "run_config.json").exists():
        p.error("Choose a fresh output directory")
    excluded = {tuple(pair) for pair in settings.get("excluded_pairs", [["mv", "arat"]])}
    if args.include_arat_mv:
        excluded.discard(("mv", "arat"))
    pairs = comparison_pairs(args.algorithms, args.modes, excluded)
    if not pairs:
        p.error("No methods selected")
    output.config(dict(args=vars(args), scenes=scenes, pairs=pairs, device=str(device),
                       code_sha256={f: sha256_file(ROOT / f) for f in (
                           "tools/code/compare_apertures.py",
                           "algorithms/shared_core/runtime.py",
                           "algorithms/shared_core/inputs.py",
                           "shared_core/depth_grid.py",
                           "shared_core/images.py",
                           "algorithms/shared_core/arat.py",
                           "algorithms/shared_core/beamforming.py")}
                       | {str(path.relative_to(ROOT)): sha256_file(path)
                          for algorithm in args.algorithms for path in algorithm_source_paths(algorithm)},
                       h5_sha256={str(s["h5_path"]): sha256_file(s["h5_path"]) for s in scenes}))
    apply_style(DIAGNOSTIC)
    rows, trials = [], []
    for scene in scenes:
        key, path, idx = scene["id"], scene["h5_path"], scene["sample_idx"]
        ctx = load_picmus_context(path, idx, signal_domain="iq", fwhm_window_mm=WINDOW_MM)
        data = prepare_beamforming_input(path, idx, "center", signal_domain="iq")
        images, maps = {}, {}
        for algorithm, mode in pairs:
            module, opts = options_for(algorithm, mode, args)
            timings = []
            for j in range(args.warmup + args.repeats):
                signal, counts, seconds = reconstruct(algorithm, mode, data, module, opts, device)
                if j >= args.warmup:
                    timings.append(seconds)
                    trials.append(dict(scene=key, algorithm=algorithm, aperture=mode,
                                       repeat=j - args.warmup + 1, seconds=seconds))
            s = data.sample
            _, db = beamformed_image(signal.real, signal.imag, s.z_grid, s.z_grid, s.fc,
                                     opts.tgc, opts.tgc_alpha, "iq")
            metrics, _, _ = measure(db, ctx)
            name = f"{algorithm}_{mode}"
            images[name], maps[name] = db, counts
            rows.append(dict(scene=key, algorithm=algorithm, aperture=mode, **metrics,
                             mean_selected_K=float(counts.mean()), median_seconds=float(np.median(timings))))
            output.log("progress", f"{key} | {name} | {np.median(timings):.3f} s")
        plot(output, key, ctx, images, maps)
        np.savez_compressed(output.path("data", f"{key}.npz"),
                            **{f"db_{k}": v for k, v in images.items()},
                            **{f"counts_{k}": v for k, v in maps.items()})
        output.csv("metrics", "summary.csv", rows)
        output.csv("metrics", "timing.csv", trials)
    output.log("done", str(output.root))


if __name__ == "__main__":
    main()
