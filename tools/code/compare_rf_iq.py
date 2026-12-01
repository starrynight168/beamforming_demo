import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms import mv
from algorithms.shared_core.common import build_beamformer, run_beamformer
from shared_core.h5_schema import require_h5_schema
from shared_core.geometry import image_extent_mm
from tools.shared.rf_beamforming import (
    estimate_stft_frequency_bands,
    prepare_analytic_rf,
    read_center_iq,
    rf_mv,
    rf_mv_signed_and_envelope,
    stft_frequency_mv,
)
from shared_core.plot_style import DIAGNOSTIC, apply_style, draw_bmode, style_axes
from tools.shared.run_output import ToolOutput


def decode_h5_text(value):
    return (
        value.decode("utf-8") if isinstance(value, (bytes, np.bytes_)) else str(value)
    )


def validate_time_axis(time_axis, sample_count, t0, fs):
    time_axis = np.asarray(time_axis, dtype=np.float64)
    if time_axis.ndim != 1 or len(time_axis) < sample_count or sample_count < 2:
        raise ValueError("RF samples exceed or do not fit the configured time axis")
    time_axis = time_axis[:sample_count]
    if (
        not np.isfinite(time_axis).all()
        or abs(float(time_axis[0]) - t0) > 1e-9
        or not np.allclose(np.diff(time_axis), 1 / fs, rtol=1e-5, atol=1e-12)
    ):
        raise ValueError("RF 时间轴与原始 RF 采样设置不一致")
    return time_axis


def raw_rf_timing(time_axis, sample_count):
    axis = np.asarray(time_axis, dtype=np.float64)
    if axis.ndim != 1 or not 2 <= sample_count <= axis.size:
        raise ValueError("RF samples exceed or do not fit the configured time axis")
    t0 = float(axis[0])
    step = float((axis[sample_count - 1] - t0) / (sample_count - 1))
    if not np.isfinite(step) or step <= 0:
        raise ValueError("RF 时间轴必须有限且严格递增")
    fs = 1.0 / step
    validate_time_axis(axis, sample_count, t0, fs)
    return fs, t0


def main():
    parser = argparse.ArgumentParser(
        description="Compare RF, analytic-RF, IQ and STFT frequency-domain MV from matching EPFL acquisitions",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--h5-path", type=Path, required=True)
    rf_source = parser.add_mutually_exclusive_group(required=True)
    rf_source.add_argument(
        "--rf-root", type=Path, help="Directory containing region/acquisition.npz"
    )
    rf_source.add_argument("--rf-path", type=Path, help="Explicit raw RF NPZ path")
    parser.add_argument(
        "--settings-dir", type=Path, default=ROOT / "data/EPFL/settings"
    )
    parser.add_argument("--sample-idx", type=int, default=0)
    parser.add_argument(
        "--output-dir", type=Path
    )
    parser.add_argument("--mv-dl", type=float, default=0.01)
    parser.add_argument("--subarray-ratio", type=float, default=0.25)
    parser.add_argument("--temporal-win", type=int, default=3)
    parser.add_argument("--f-number", type=float, default=1.5)
    parser.add_argument("--no-dynamic-aperture", action="store_true")
    parser.add_argument("--no-fbss", action="store_true")
    parser.add_argument("--interp", choices=("linear", "cubic"), default="cubic")
    parser.add_argument("--dr", type=float, default=60.0)
    parser.add_argument(
        "--display-scale", choices=("independent", "shared"), default="independent"
    )
    parser.add_argument(
        "--iq-gain",
        type=float,
        default=2.0,
        help="IQ amplitude correction for shared display",
    )
    parser.add_argument(
        "--stft-window",
        type=int,
        default=16,
        help="Axial STFT window length in RF samples",
    )
    args = parser.parse_args()
    continuous_values = (
        args.mv_dl,
        args.subarray_ratio,
        args.f_number,
        args.dr,
        args.iq_gain,
    )
    valid_parameters = (
        args.sample_idx >= 0
        and args.mv_dl >= 0
        and 0 < args.subarray_ratio <= 1
        and args.temporal_win >= 1
        and args.temporal_win % 2 == 1
        and args.f_number > 0
        and args.dr > 0
        and args.iq_gain > 0
        and args.stft_window >= 8
        and args.stft_window % 2 == 0
    )
    if not np.isfinite(continuous_values).all() or not valid_parameters:
        parser.error("Invalid sample, MV, aperture or display parameters")

    def resolve(path):
        path = path.expanduser()
        return path.resolve() if path.is_absolute() else (ROOT / path).resolve()

    h5_path = resolve(args.h5_path)
    settings = resolve(args.settings_dir)
    output_root = resolve(args.output_dir) if args.output_dir else None
    output_root = (
        output_root / f"{h5_path.stem}_sample_{args.sample_idx}"
        if output_root is not None
        else None
    )
    with h5py.File(h5_path, "r") as f:
        require_h5_schema(f)
        if args.sample_idx >= len(f["acquisition_id"]):
            parser.error("sample_idx exceeds H5 sample count")
        acquisition = decode_h5_text(f["acquisition_id"][args.sample_idx])
        region = decode_h5_text(f["body_region"][args.sample_idx])
        x = f["x_grid"][:].astype(np.float32)
        z = f["z_grid"][:].astype(np.float32)
        c, pitch, fc = (float(f[k][()]) for k in ("c", "pitch", "fc"))
        channel_count = int(f["num_channels"][()])
        i, q, angle, iq_fs, iq_t0 = read_center_iq(f, args.sample_idx, channel_count)
    path = (
        resolve(args.rf_path)
        if args.rf_path
        else resolve(args.rf_root) / region / (acquisition + ".npz")
    )
    if path.stem.casefold() != acquisition.casefold():
        raise ValueError(f"RF NPZ 采集 ID {path.stem!r} 与 H5 样本 {acquisition!r} 不一致")
    angles = np.load(settings / "steering_angles.npy")
    angle_idx = int(np.argmin(np.abs(angles - angle)))
    if abs(float(angles[angle_idx]) - angle) > 1e-6:
        raise ValueError("RF 与 IQ 角度不一致")
    with np.load(path) as f:
        if "data" not in f:
            raise ValueError(f"RF NPZ 缺少 data 字段: {path}")
        raw_data = np.asarray(f["data"])
    if (
        raw_data.ndim != 4
        or raw_data.shape[0] != 1
        or raw_data.shape[1] != len(angles)
        or raw_data.shape[2] != channel_count
        or angle_idx >= raw_data.shape[1]
        or raw_data.shape[3] < 2
    ):
        raise ValueError(
            f"RF data 必须为 [1,{len(angles)},{channel_count},T]，实际 {raw_data.shape}"
        )
    if np.iscomplexobj(raw_data) or not np.isfinite(raw_data).all():
        raise ValueError("RF data 必须是有限实数数组")
    rf = raw_data[0, angle_idx].T.astype(np.float32, copy=True)
    rf_fs, rf_t0 = raw_rf_timing(np.load(settings / "time_axis.npy"), len(rf))
    output = ToolOutput("compare_rf_iq", output_root)
    output.log("prepare", f"[COMPARE] h5={h5_path} | frame={args.sample_idx}")
    output.log("info", f"[SIGNAL] domain=rf | verified_input={path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loading, ratio, temporal_win = args.mv_dl, args.subarray_ratio, args.temporal_win
    dynamic, fbss = not args.no_dynamic_aperture, not args.no_fbss
    spectral_bands = estimate_stft_frequency_bands(rf, rf_fs, fc, args.stft_window)
    for threshold, band in spectral_bands.items():
        output.log(
            "info",
            f"[SPECTRUM] peak={band['peak_hz'] / 1e6:.3f} MHz | threshold=-{threshold} dB | band="
            f"{band['band_hz'][0] / 1e6:.3f}–{band['band_hz'][1] / 1e6:.3f} MHz | "
            f"stft_bins={len(band['frequencies_hz'])}",
        )
    start = time.time()
    rf_result, rf_envelope = rf_mv_signed_and_envelope(
        rf,
        x,
        z,
        angle,
        rf_fs,
        c,
        pitch,
        rf_t0,
        loading,
        ratio,
        temporal_win,
        device,
        args.f_number,
        dynamic,
        args.interp,
        fbss,
    )
    output.log("progress", f"[BEAMFORMING] algorithm=mv | domain=rf | elapsed={time.time() - start:.1f}s")
    start = time.time()
    analytic = prepare_analytic_rf(rf)
    analytic_rf_result = rf_mv(
        rf,
        x,
        z,
        angle,
        rf_fs,
        c,
        pitch,
        rf_t0,
        loading,
        ratio,
        temporal_win,
        device,
        args.f_number,
        dynamic,
        args.interp,
        fbss,
        complex_weights=True,
        prepared_analytic=analytic,
    )
    output.log("progress", f"[BEAMFORMING] algorithm=mv | domain=analytic_rf | elapsed={time.time() - start:.1f}s")
    options = SimpleNamespace(
        f_number=args.f_number,
        dynamic_aperture=dynamic,
        window="rect",
        interp=args.interp,
        signal_domain="iq",
        mv_dl=loading,
        fbss=fbss,
        subarray_ratio=ratio,
        temporal_win=temporal_win,
    )
    angles_rad = np.array([angle], dtype=np.float32)
    beamformer = build_beamformer(
        mv.RowDynamicMVBeamformerIQ, z, x, rf.shape[1], pitch, c, fc, iq_fs,
        iq_t0, angles_rad, options, device,
    )
    with torch.no_grad():
        i_out, q_out, _ = run_beamformer(
            beamformer, i, q, angles_rad, iq_t0, iq_fs, device
        )
    iq_result = i_out + 1j * q_out
    stft_results = {}
    for threshold, band in spectral_bands.items():
        start = time.time()
        stft_results[threshold], _ = stft_frequency_mv(
            rf,
            x,
            z,
            angle,
            rf_fs,
            fc,
            c,
            pitch,
            rf_t0,
            loading,
            ratio,
            temporal_win,
            device,
            window_len=args.stft_window,
            selected_bins=band["bins"],
            f_number=args.f_number,
            dynamic_aperture=dynamic,
            interp=args.interp,
            fbss=fbss,
            prepared_analytic=analytic,
        )
        output.log(
            "progress",
            f"[BEAMFORMING] algorithm=stft_mv | band_threshold=-{threshold} dB | elapsed={time.time() - start:.1f}s",
        )
    db = []
    displayed_results = (
        rf_envelope,
        analytic_rf_result,
        args.iq_gain * iq_result,
        stft_results[6],
        stft_results[20],
    )
    reference = float(rf_envelope.max())
    for result in displayed_results:
        env = np.abs(result)
        norm = float(env.max()) if args.display_scale == "independent" else reference
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Reconstruction contains invalid or zero amplitudes")
        db.append(np.maximum(20 * np.log10(np.maximum(env / norm, 1e-8)), -args.dr))
    corr_rf_iq = float(np.corrcoef(db[0].ravel(), db[2].ravel())[0, 1])
    mae_rf_iq = float(np.mean(np.abs(db[0] - db[2])))
    corr_rf_analytic = float(np.corrcoef(db[0].ravel(), db[1].ravel())[0, 1])
    mae_rf_analytic = float(np.mean(np.abs(db[0] - db[1])))
    corr_rf_stft_6db = float(np.corrcoef(db[0].ravel(), db[3].ravel())[0, 1])
    mae_rf_stft_6db = float(np.mean(np.abs(db[0] - db[3])))
    corr_rf_stft_20db = float(np.corrcoef(db[0].ravel(), db[4].ravel())[0, 1])
    mae_rf_stft_20db = float(np.mean(np.abs(db[0] - db[4])))
    apply_style(DIAGNOSTIC)
    fig, axes = plt.subplots(1, 5, figsize=(25, 6), constrained_layout=True)
    extent = image_extent_mm(x, z)
    titles = (
        "RF MV (real weights)",
        "Analytic RF MV (complex weights)",
        "IQ MV (complex weights)",
        f"STFT-FD MV (-6 dB, {len(spectral_bands[6]['bins'])} bins)",
        f"STFT-FD MV (-20 dB, {len(spectral_bands[20]['bins'])} bins)",
    )
    for ax, image, title in zip(axes, db, titles):
        panel = draw_bmode(ax, image, extent, args.dr)
        ax.set(title=title, xlabel="Lateral (mm)", ylabel="Depth (mm)")
        style_axes(ax)
    aperture_label = (
        f"dynamic aperture F/{args.f_number:g}" if dynamic else "full aperture"
    )
    fig.suptitle(
        f"{acquisition} | {aperture_label}, {np.degrees(angle):.2f} deg | {args.dr:g} dB"
    )
    reference_label = (
        "RF MV peak reference"
        if args.display_scale == "shared"
        else "per-image peak reference"
    )
    fig.colorbar(panel, ax=axes, label=f"dB ({reference_label})")
    output.figure("rf_iq_mv_comparison.png", fig, dpi=300)
    np.savez_compressed(
        output.path("data", "rf_iq_mv_data.npz"),
        rf_signed=rf_result,
        rf_envelope=rf_envelope,
        analytic_rf=analytic_rf_result,
        iq=iq_result,
        stft_fd=stft_results[20],
        stft_fd_6db=stft_results[6],
        stft_fd_20db=stft_results[20],
        x=x,
        z=z,
    )
    metadata = dict(
        acquisition=acquisition,
        region=region,
        source_rf=str(path),
        source_h5=str(h5_path),
        angle_rad=angle,
        channels=rf.shape[1],
        rf_sampling_frequency_hz=rf_fs,
        rf_time_origin_sec=rf_t0,
        iq_sampling_frequency_hz=iq_fs,
        iq_time_origin_sec=iq_t0,
        aperture="dynamic" if dynamic else "full",
        f_number=args.f_number,
        interpolation=args.interp,
        fbss=fbss,
        subarray_ratio=ratio,
        temporal_win=temporal_win,
        diagonal_loading=loading,
        loading_formula="loading*trace(R)/L",
        tgc=False,
        dynamic_range_db=args.dr,
        display_normalization=args.display_scale,
        iq_display_gain=args.iq_gain,
        display_reference=(
            "RF MV peak" if args.display_scale == "shared" else "peak of each image"
        ),
        rf_mv="ordinary MV on signed RF; dense envelope grid bisects native depth intervals and resamples to z_grid",
        analytic_rf_mv="Hilbert analytic RF covariance and complex weights",
        iq_mv="complex baseband IQ covariance and complex weights",
        stft_fd_mv="local STFT of analytic RF; per-bin complex MV; inverse spectral sum at window center",
        stft_window_samples=args.stft_window,
        rf_spectral_bands=spectral_bands,
        db_pearson_rf_iq=corr_rf_iq,
        db_mae_rf_iq=mae_rf_iq,
        db_pearson_rf_analytic=corr_rf_analytic,
        db_mae_rf_analytic=mae_rf_analytic,
        db_pearson_rf_stft_6db=corr_rf_stft_6db,
        db_mae_rf_stft_6db=mae_rf_stft_6db,
        db_pearson_rf_stft_20db=corr_rf_stft_20db,
        db_mae_rf_stft_20db=mae_rf_stft_20db,
    )
    output.config(
        {
            "tool": "compare_rf_iq",
            "parameters": {
                "sample_idx": args.sample_idx,
                "angle_rad": angle,
                "f_number": args.f_number,
                "dynamic_aperture": dynamic,
                "interpolation": args.interp,
                "fbss": fbss,
                "subarray_ratio": ratio,
                "temporal_win": temporal_win,
                "diagonal_loading": loading,
                "dynamic_range_db": args.dr,
                "display_normalization": args.display_scale,
                "iq_display_gain": args.iq_gain,
                "stft_window_samples": args.stft_window,
            },
            "inputs": {
                "h5_path": str(h5_path),
                "rf_path": str(path),
                "settings_dir": str(settings),
            },
            "details": metadata,
        },
    )
    output.csv(
        "metrics",
        "rf_iq_metrics.csv",
        [
            {"comparison": pair, "metric": metric, "value": value, "unit": unit}
            for pair, metric, value, unit in (
                ("RF vs IQ", "pearson_db", corr_rf_iq, "1"),
                ("RF vs IQ", "mae_db", mae_rf_iq, "dB"),
                ("RF vs analytic RF", "pearson_db", corr_rf_analytic, "1"),
                ("RF vs analytic RF", "mae_db", mae_rf_analytic, "dB"),
                ("RF vs STFT-FD -6 dB", "pearson_db", corr_rf_stft_6db, "1"),
                ("RF vs STFT-FD -6 dB", "mae_db", mae_rf_stft_6db, "dB"),
                ("RF vs STFT-FD -20 dB", "pearson_db", corr_rf_stft_20db, "1"),
                ("RF vs STFT-FD -20 dB", "mae_db", mae_rf_stft_20db, "dB"),
            )
        ],
    )
    output.log("done", f"[OUTPUT] images_data_and_metrics={output.root}")


if __name__ == "__main__":
    main()
