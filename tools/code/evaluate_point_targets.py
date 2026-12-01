import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import algorithms.mv as mv
from shared_core.data import embedded_config, load_input_from_h5
from shared_core.h5_schema import require_h5_schema
from tools.shared.rf_beamforming import (
    prepare_analytic_rf,
    rf_mv,
    rf_mv_signed_and_envelope,
    stft_frequency_mv,
)
from shared_core.plot_style import DIAGNOSTIC, apply_style, style_axes
from tools.shared.run_output import ToolOutput
import matplotlib.pyplot as plt

METHODS = ("RF MV", "Analytic RF MV", "IQ MV", "STFT-FD MV")
METRICS = (
    "lateral_fwhm_mm",
    "lateral_pslr_db",
    "lateral_islr_db",
    "lateral_peak_error_mm",
    "axial_fwhm_mm",
    "axial_pslr_db",
    "axial_islr_db",
    "axial_peak_error_mm",
)


def scaled_grid(grid, scale):
    if scale == 1:
        return grid.copy()
    result = np.linspace(
        float(grid[0]), float(grid[-1]), (len(grid) - 1) * scale + 1, dtype=np.float32
    )
    result[::scale] = grid
    return result


def measure_profile(
    profile, coordinates, expected, roi_half, peak_half, smooth_sigma=1.0
):
    profile = np.asarray(profile, dtype=np.float64)
    coordinates = np.asarray(coordinates, dtype=np.float64)
    ids = np.flatnonzero(np.abs(coordinates - expected) <= roi_half)
    if len(ids) < 5 or not np.isfinite(profile[ids]).all():
        return (float("nan"),) * 4
    values, positions = profile[ids], coordinates[ids]
    near = np.abs(positions - expected) <= peak_half
    if not near.any():
        return (float("nan"),) * 4
    peak_idx = int(np.flatnonzero(near)[np.argmax(values[near])])
    peak = float(values[peak_idx])
    if not np.isfinite(peak) or peak <= 0:
        return (float("nan"),) * 4
    half = peak * 0.5
    left = peak_idx
    while left > 0 and values[left] > half:
        left -= 1
    right = peak_idx
    while right < len(values) - 1 and values[right] > half:
        right += 1

    def crossing(a, b):
        if values[b] == values[a]:
            return float((positions[a] + positions[b]) * 0.5)
        return float(
            positions[a]
            + (half - values[a])
            * (positions[b] - positions[a])
            / (values[b] - values[a])
        )

    fwhm = float("nan")
    if (
        left < peak_idx
        and right > peak_idx
        and values[left] <= half
        and values[right] <= half
    ):
        fwhm = crossing(right, right - 1) - crossing(left, left + 1)
    minima, _ = find_peaks(-gaussian_filter1d(values, smooth_sigma))
    left_min = int(minima[minima < peak_idx][-1]) if np.any(minima < peak_idx) else 0
    right_min = (
        int(minima[minima > peak_idx][0])
        if np.any(minima > peak_idx)
        else len(values) - 1
    )
    main_lobe = np.zeros(len(values), dtype=bool)
    main_lobe[left_min : right_min + 1] = True
    side_peak = float(values[~main_lobe].max()) if np.any(~main_lobe) else 0.0
    pslr = 20 * np.log10(max(side_peak, 1e-15) / peak)
    main_energy = float(np.sum(values[main_lobe] ** 2))
    side_energy = float(np.sum(values[~main_lobe] ** 2))
    islr = 10 * np.log10(max(side_energy, 1e-30) / max(main_energy, 1e-30))
    return fwhm * 1e3, pslr, islr, float(positions[peak_idx] - expected) * 1e3


def point_profiles(
    method, raw, iq_i, iq_q, xs, target_x, target_z, geom, args, loading, device,
    *, axial_cache=None, prepared_analytic=None, iq_timing=None,
):
    c, fs, fc, pitch, t0 = (geom[key] for key in ("c", "fs", "fc", "pitch", "t0"))
    angle = float(geom["angles"][0])
    z_grid = geom["z_grid"].astype(np.float32)
    z_lateral = np.array(
        [z_grid[np.argmin(np.abs(z_grid - target_z))]], dtype=np.float32
    )
    z_axial = z_grid[np.abs(z_grid - target_z) <= args.axial_roi_mm / 1000].astype(
        np.float32
    )
    x_axial = np.array([target_x], dtype=np.float32)
    dynamic = not args.no_dynamic_aperture
    fbss = not args.no_fbss

    if method == "RF MV":
        dz = c / (2.0 * fs)
        z_fine = np.arange(
            max(float(z_grid[0]), target_z - args.axial_roi_mm / 1000),
            min(float(z_grid[-1]), target_z + args.axial_roi_mm / 1000) + 0.5 * dz,
            dz,
            dtype=np.float32,
        )
        _, envelope = rf_mv_signed_and_envelope(
            raw,
            xs,
            z_fine,
            angle,
            fs,
            c,
            pitch,
            t0,
            loading,
            args.subarray_ratio,
            args.temporal_win,
            device,
            args.f_number,
            dynamic,
            args.interp,
            fbss,
        )
        ix = int(np.argmin(np.abs(xs - target_x)))
        iz = int(np.argmin(np.abs(z_fine - target_z)))
        axial = np.abs(z_fine - target_z) <= args.axial_roi_mm / 1000
        return envelope[iz], xs, envelope[axial, ix], z_fine[axial]

    if method == "Analytic RF MV":
        def beam(x_grid, z_values):
            return rf_mv(
                raw, x_grid, z_values, angle, fs, c, pitch, t0, loading,
                args.subarray_ratio, args.temporal_win, device, args.f_number,
                dynamic, args.interp, fbss, complex_weights=True,
                prepared_analytic=prepared_analytic,
            )
    elif method == "IQ MV":
        iq_fs, iq_t0 = (fs, t0) if iq_timing is None else iq_timing
        options = SimpleNamespace(
            f_number=args.f_number,
            dynamic_aperture=dynamic,
            window="rect",
            interp=args.interp,
            signal_domain="iq",
            mv_dl=loading,
            fbss=fbss,
            subarray_ratio=args.subarray_ratio,
            temporal_win=args.temporal_win,
        )

        def beam(x_grid, z_values):
            beamformer = mv.build_beamformer(
                mv.RowDynamicMVBeamformerIQ,
                z_values,
                x_grid,
                geom["channels"],
                pitch,
                c,
                fc,
                iq_fs,
                iq_t0,
                np.array([angle], dtype=np.float32),
                options,
                device,
            )
            with torch.no_grad():
                out_i, out_q = beamformer(
                    iq_i, iq_q, np.array([angle], dtype=np.float32), iq_t0, iq_fs
                )
            return out_i + 1j * out_q

    else:
        def beam(x_grid, z_values):
            result, _ = stft_frequency_mv(
                raw, x_grid, z_values, angle, fs, fc, c, pitch, t0, loading,
                args.subarray_ratio, args.temporal_win, device,
                window_len=args.stft_window, selected_bins=args.stft_bins,
                f_number=args.f_number, dynamic_aperture=dynamic, interp=args.interp,
                fbss=fbss, prepared_analytic=prepared_analytic,
            )
            return result

    lateral = np.abs(np.asarray(beam(xs, z_lateral)).reshape(-1))
    cache_key = method, loading
    if axial_cache is not None and cache_key in axial_cache:
        axial = axial_cache[cache_key]
    else:
        axial = np.abs(np.asarray(beam(x_axial, z_axial)).reshape(-1))
        if axial_cache is not None:
            axial_cache[cache_key] = axial
    return lateral, xs, axial, z_axial


def summarize(rows):
    summary = {}
    keys = sorted({(row["method"], row["grid_scale"], row["mv_dl"]) for row in rows})
    for method, scale, loading in keys:
        subset = [
            row
            for row in rows
            if row["method"] == method
            and row["grid_scale"] == scale
            and row["mv_dl"] == loading
        ]
        summary_key = f"{method}|scale={scale}|mv_dl={loading:g}"
        summary[summary_key] = {"n": len(subset)}
        for metric in METRICS:
            values = np.asarray([row[metric] for row in subset], dtype=float)
            values = values[np.isfinite(values)]
            summary[summary_key][metric] = {
                "n": int(len(values)),
                "median": float(np.median(values)) if len(values) else None,
                "q25": float(np.percentile(values, 25)) if len(values) else None,
                "q75": float(np.percentile(values, 75)) if len(values) else None,
            }
    return summary


def parse_args():
    parser = argparse.ArgumentParser(
        description="测量单点目标的分辨率、旁瓣和定位误差，并比较信号域、网格密度与 MV 对角加载。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--h5-path", type=Path, default=ROOT / "data/point_targets.h5")
    parser.add_argument(
        "--output-dir", type=Path
    )
    parser.add_argument(
        "--sample-indices",
        type=int,
        nargs="+",
        help="只评估指定的 H5 样本；默认使用所有 single-point 场景",
    )
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument(
        "--grid-scales", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8]
    )
    parser.add_argument("--loadings", type=float, nargs="+", default=[0.0])
    parser.add_argument("--f-number", type=float, default=1.5)
    parser.add_argument("--subarray-ratio", type=float, default=0.25)
    parser.add_argument("--temporal-win", type=int, default=9)
    parser.add_argument("--interp", choices=("linear", "cubic"), default="cubic")
    parser.add_argument("--no-dynamic-aperture", action="store_true")
    parser.add_argument("--no-fbss", action="store_true")
    parser.add_argument("--stft-window", type=int, default=16)
    parser.add_argument("--stft-bins", type=int, nargs="+", default=[3, 4, 5])
    parser.add_argument("--lateral-roi-mm", type=float, default=5.0)
    parser.add_argument("--axial-roi-mm", type=float, default=3.0)
    parser.add_argument("--peak-search-mm", type=float, default=1.5)
    args = parser.parse_args()
    if (
        not args.grid_scales
        or any(scale < 1 for scale in args.grid_scales)
        or len(set(args.grid_scales)) != len(args.grid_scales)
    ):
        parser.error("grid-scales must be unique positive integers")
    if len(set(args.methods)) != len(args.methods):
        parser.error("methods must be unique")
    if args.sample_indices is not None and len(set(args.sample_indices)) != len(
        args.sample_indices
    ):
        parser.error("sample-indices must be unique")
    if not args.loadings or any(
        not np.isfinite(value) or value < 0 for value in args.loadings
    ):
        parser.error("loadings must be finite nonnegative values")
    if len(set(args.loadings)) != len(args.loadings):
        parser.error("loadings must be unique")
    if len(set(args.stft_bins)) != len(args.stft_bins):
        parser.error("stft-bins must be unique")
    numeric = (
        args.f_number,
        args.subarray_ratio,
        args.lateral_roi_mm,
        args.axial_roi_mm,
        args.peak_search_mm,
    )
    if (
        not args.methods
        or not np.isfinite(numeric).all()
        or args.f_number <= 0
        or not 0 < args.subarray_ratio <= 1
    ):
        parser.error("methods, f_number and subarray_ratio are invalid")
    if args.temporal_win < 1 or args.temporal_win % 2 != 1:
        parser.error("temporal_win must be a positive odd integer")
    if (
        args.stft_window < 8
        or args.stft_window % 2 != 0
        or any(
            value < 1 or value >= (args.stft_window + 1) // 2
            for value in args.stft_bins
        )
    ):
        parser.error(
            "STFT window must be even and at least 8; bins must be positive and below Nyquist"
        )
    if min(args.lateral_roi_mm, args.axial_roi_mm, args.peak_search_mm) <= 0:
        parser.error("ROI and peak search sizes must be positive")
    return args


def read_center_frame(handle, sample_idx, domain, channels):
    frame = load_input_from_h5(handle, sample_idx, domain)
    if frame["real"].shape[-1] != channels:
        raise ValueError(f"{domain} channel data disagrees with H5 num_channels")
    center = int(np.argmin(np.abs(frame["angles"])))
    selection = slice(center, center + 1)
    return (
        frame["real"][selection],
        frame["imag"][selection],
        float(frame["angles"][center]),
        frame["fs"],
        float(frame["t0"][center]),
    )


def main():
    args = parse_args()
    h5_path = args.h5_path.expanduser()
    output_dir = args.output_dir
    h5_path = h5_path.resolve() if h5_path.is_absolute() else (ROOT / h5_path).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    primary_domain = "iq" if args.methods == ["IQ MV"] else "rf"
    with h5py.File(h5_path, "r") as handle:
        require_h5_schema(handle)
        scenes = embedded_config(handle)["generation"]["simulation"]["scenes"]
        ids = handle["acquisition_id"].asstr()[:]
        if (
            not isinstance(scenes, list)
            or len(scenes) != len(ids)
            or any(not isinstance(scene, dict) or scene.get("id") != sample_id
                   for scene, sample_id in zip(scenes, ids))
        ):
            raise ValueError("Embedded scene metadata does not match H5 sample IDs")
        selected = [
            (idx, scene)
            for idx, scene in enumerate(scenes)
            if scene.get("kind") == "points" and scene.get("point_layout") == "single"
        ]
        if args.sample_indices is not None:
            requested = set(args.sample_indices)
            available = {idx for idx, _ in selected}
            missing = sorted(requested - available)
            if missing:
                raise ValueError(f"Samples are not single-point scenes: {missing}")
            selected = [(idx, scene) for idx, scene in selected if idx in requested]
        if not selected:
            raise ValueError("No single-point scenes selected")
        points = handle["point_targets"]
        frame_indices = points["frame_index"][:]
        centers_m = np.column_stack((points["center_x_mm"][:], points["center_z_mm"][:])) / 1000
        if (
            frame_indices.ndim != 1
            or frame_indices.dtype.kind not in "iu"
            or np.any((frame_indices < 0) | (frame_indices >= len(ids)))
            or centers_m.shape != (len(frame_indices), 2)
            or not np.isfinite(centers_m).all()
        ):
            raise ValueError("H5 point target annotations are invalid")
        selected_targets = []
        for idx, scene in selected:
            target_data = centers_m[frame_indices == idx]
            if len(target_data) != 1:
                raise ValueError(f"Scene {idx} does not contain exactly one target")
            measured_snr = float(scene["measured_rf_snr_db"]["mean"])
            if not np.isfinite(measured_snr):
                raise ValueError(f"Scene {idx} has invalid measured RF SNR")
            selected_targets.append((idx, target_data[0], measured_snr))

        geom = {key: float(handle[key][()]) for key in ("c", "fc", "pitch")}
        if any(not np.isfinite(value) or value <= 0 for value in geom.values()):
            raise ValueError("H5 c, fc and pitch must be finite and positive")
        geom["channels"] = int(handle["num_channels"][()])
        for key in ("x_grid", "z_grid"):
            grid = handle[key][:].astype(np.float32)
            if (
                grid.ndim != 1 or len(grid) < 2 or not np.isfinite(grid).all()
                or not np.all(np.diff(grid) > 0)
            ):
                raise ValueError(f"H5 {key} must contain at least two finite increasing coordinates")
            geom[key] = grid

        output = ToolOutput("evaluate_point_targets", output_dir)
        output_dir = output.root
        output.config(
            {
                "tool": "evaluate_point_targets",
                "h5_path": str(h5_path),
                "sample_indices": args.sample_indices,
                "methods": args.methods,
                "grid_scales": args.grid_scales,
                "loadings": args.loadings,
                "f_number": args.f_number,
                "subarray_ratio": args.subarray_ratio,
                "temporal_win": args.temporal_win,
                "interp": args.interp,
                "stft_window": args.stft_window,
                "stft_bins": args.stft_bins,
                "lateral_roi_mm": args.lateral_roi_mm,
                "axial_roi_mm": args.axial_roi_mm,
                "peak_search_mm": args.peak_search_mm,
                "device": str(device),
            },
        )
        output.log("prepare", f"[EVAL] h5={h5_path} | device={device}")
        for n, (idx, (target_x, target_z), measured_snr) in enumerate(selected_targets, 1):
            frame = read_center_frame(handle, idx, primary_domain, geom["channels"])
            real, _, angle, fs, t0 = frame
            sample_geom = {**geom, "angles": (angle,), "fs": fs, "t0": t0}
            raw = real[0] if primary_domain == "rf" else None
            iq_i = iq_q = iq_timing = None
            if "IQ MV" in args.methods:
                iq_i, iq_q, iq_angle, iq_fs, iq_t0 = (
                    frame if primary_domain == "iq"
                    else read_center_frame(handle, idx, "iq", geom["channels"])
                )
                if not np.isclose(iq_angle, angle, rtol=0, atol=1e-7):
                    raise ValueError("保存的 IQ 和 RF 中心角度不一致")
                iq_timing = iq_fs, iq_t0
            axial_cache = {}
            analytic = (
                prepare_analytic_rf(raw)
                if {"Analytic RF MV", "STFT-FD MV"}.intersection(args.methods)
                else None
            )
            for scale in args.grid_scales:
                full_x = scaled_grid(geom["x_grid"].astype(np.float32), scale)
                xs = full_x[np.abs(full_x - target_x) <= args.lateral_roi_mm / 1000]
                for loading in args.loadings:
                    for method in args.methods:
                        lateral, lateral_x, axial, axial_z = point_profiles(
                            method,
                            raw,
                            iq_i,
                            iq_q,
                            xs,
                            target_x,
                            target_z,
                            sample_geom,
                            args,
                            loading,
                            device,
                            axial_cache=axial_cache,
                            prepared_analytic=analytic,
                            iq_timing=iq_timing,
                        )
                        lateral_metrics = measure_profile(
                            lateral,
                            lateral_x,
                            target_x,
                            args.lateral_roi_mm / 1000,
                            args.peak_search_mm / 1000,
                            smooth_sigma=float(scale),
                        )
                        axial_metrics = measure_profile(
                            axial,
                            axial_z,
                            target_z,
                            args.axial_roi_mm / 1000,
                            args.peak_search_mm / 1000,
                        )
                        rows.append(
                            {
                                "sample_index": idx,
                                "scene_id": str(ids[idx]),
                                "method": method,
                                "grid_scale": scale,
                                "mv_dl": loading,
                                "dx_mm": float(np.diff(full_x).mean() * 1e3),
                                "target_x_mm": target_x * 1e3,
                                "target_z_mm": target_z * 1e3,
                                "snr_db": measured_snr,
                                **dict(zip(METRICS[:4], lateral_metrics)),
                                **dict(zip(METRICS[4:], axial_metrics)),
                            }
                        )
            output.log("progress", f"[POINT TARGETS] scene={n}/{len(selected)} | acquisition_id={ids[idx]}")

    output.csv("metrics", "point_target_metrics.csv", rows)
    summary = summarize(rows)
    output.json(
        "metrics",
        "point_target_summary.json",
        {
            "parameters": vars(args)
            | {"h5_path": str(h5_path), "output_dir": str(output_dir)},
            "summary": summary,
        },
    )

    apply_style(DIAGNOSTIC)
    fig, ax = plt.subplots(figsize=(9, 5))
    for method in args.methods:
        for loading in args.loadings:
            values = []
            for scale in args.grid_scales:
                key = f"{method}|scale={scale}|mv_dl={loading:g}"
                value = summary[key]["lateral_fwhm_mm"]["median"]
                values.append(np.nan if value is None else value)
            label = f"{method}, DL={loading:g}"
            ax.plot(args.grid_scales, values, marker="o", label=label)
    ax.set_xticks(args.grid_scales)
    ax.set_xlabel("Lateral grid scale")
    ax.set_ylabel("Median lateral FWHM (mm)")
    style_axes(ax, grid=True)
    ax.legend(ncol=2)
    fig.tight_layout()
    output.figure("lateral_fwhm_vs_grid.png", fig)
    output.log("done", f"[OUTPUT] metrics_and_images={output_dir}")


if __name__ == "__main__":
    main()
