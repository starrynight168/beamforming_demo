"""Compare signal-domain, interpolation, and depth-grid beamforming outputs."""

import argparse
import gc
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms.shared_core.registry import (
    SUPPORTED_ALGORITHMS, algorithm_metadata, find_beamformer_class,
    import_traditional_algorithm, supported_signal_domains,
)
from shared_core.interpolation import INTERP_CHOICES
from shared_core.depth_grid import beamforming_depth_grid, depth_sampling_metadata, subdivide_depth_grid
from shared_core.images import beamformed_envelope
from algorithms.shared_core.runtime import build_beamformer, resolve_beamformer_parameters, run_beamformer
from shared_core.h5_metadata import embedded_config
from shared_core.scene_config import load_config
from shared_core.data import load_input_from_h5
from shared_core.depth_grid import format_depth_sampling, format_grid, grid_metadata
from shared_core.h5_metadata import require_h5_schema
from shared_core.images import apply_tgc, to_db
from shared_core.cli_logging import PromptCancelled, ask, choice, number
from tools.shared.interactive import output_input, path_input, sample_input
from tools.shared.run_output import RunOutput
from shared_core.cli_logging import emit


DEFAULT_FACTORS = (1.0, 1.5, 2.0, 3.0, 4.0)
DEFAULT_DOMAINS = ("iq", "rf", "analytic_rf")
TOOL_NAME = "compare_rf_iq_grid"


def parse_factors(value):
    parts = [part.strip() for part in value.split(",") if part.strip()]
    try:
        factors = tuple("auto" if part == "auto" else float(part) for part in parts)
    except ValueError as error:
        raise argparse.ArgumentTypeError("倍率请用逗号分隔的数字或 auto") from error
    numeric = [factor for factor in factors if factor != "auto"]
    if not factors or not np.isfinite(numeric).all() or any(factor < 1 for factor in numeric):
        raise argparse.ArgumentTypeError("倍率必须是有限数，且不小于 1")
    if len(set(factors)) != len(factors):
        raise argparse.ArgumentTypeError("倍率不能重复")
    return (*sorted(numeric), *(("auto",) if "auto" in factors else ()))


def subdivide_native_depth_grid(z_grid, factor):
    z_grid = np.asarray(z_grid, dtype=np.float64)
    if z_grid.ndim != 1 or z_grid.size < 2 or not np.isfinite(z_grid).all():
        raise ValueError("深度网格必须是至少包含两个点的有限一维数组")
    spacing = np.diff(z_grid)
    if not np.isfinite(factor) or factor < 1 or np.any(spacing <= 0):
        raise ValueError("倍率必须有限且不小于 1，深度网格必须严格递增")
    if float(factor).is_integer():
        return subdivide_depth_grid(z_grid, int(factor))

    base = int(np.floor(factor))
    target_intervals = int(np.ceil(spacing.size * factor))
    subdivisions = np.full(spacing.size, base, dtype=np.int64)
    extra = target_intervals - int(subdivisions.sum())
    if extra:
        if np.allclose(spacing, spacing[0], rtol=1e-6, atol=1e-12):
            indices = np.floor(
                (np.arange(extra, dtype=np.float64) + 0.5) * spacing.size / extra
            ).astype(np.int64)
        else:
            indices = np.argsort(spacing, kind="stable")[-extra:]
        subdivisions[indices] += 1

    parts = [z_grid[:1]]
    for start, end, count in zip(z_grid[:-1], z_grid[1:], subdivisions, strict=True):
        parts.append(np.linspace(start, end, int(count) + 1, dtype=np.float64)[1:])
    return np.concatenate(parts).astype(np.float32)


def parse_domains(value):
    domains = tuple(item.strip() for item in value.split(",") if item.strip())
    if not domains or set(domains) - set(DEFAULT_DOMAINS) or len(set(domains)) != len(domains):
        raise argparse.ArgumentTypeError("信号域请从 iq,rf,analytic_rf 中选择且不能重复")
    return domains


def parse_interps(value):
    interps = tuple(item.strip() for item in value.split(",") if item.strip())
    if not interps or set(interps) - set(INTERP_CHOICES) or len(set(interps)) != len(interps):
        raise argparse.ArgumentTypeError(f"插值方法请从 {','.join(INTERP_CHOICES)} 中选择且不能重复")
    return interps


def parse_depth_range(value):
    try:
        bounds = tuple(float(item.strip()) for item in value.replace(",", " ").split())
    except ValueError as error:
        raise argparse.ArgumentTypeError("深度范围请输入 MIN,MAX") from error
    if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[1] <= bounds[0]:
        raise argparse.ArgumentTypeError("深度范围必须是有限数，且 MAX 大于 MIN")
    return bounds


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="扫描信号域、插值和深度网格密度的包络差异。")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--algorithm", choices=SUPPORTED_ALGORITHMS)
    parser.add_argument("--h5-path", type=Path)
    parser.add_argument("--sample-idx", type=int)
    parser.add_argument("--domains", type=parse_domains)
    parser.add_argument("--interps", type=parse_interps,
                        help="所有所选信号域使用相同插值列表；省略时读取 H5 各域默认值")
    parser.add_argument(
        "--factors",
        type=parse_factors,
        help="内部深度倍率，支持 auto；保留所有原始深度点",
    )
    parser.add_argument("--x-mm", type=float)
    parser.add_argument("--depth-range-mm", type=float, nargs=2, metavar=("MIN", "MAX"))
    parser.add_argument("--iq-reference", choices=("recompute", "cached"), default="recompute")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args(argv)


def _ask_parsed(prompt, parser, default=""):
    while True:
        value = ask(prompt, default=default)
        if not value:
            return None
        try:
            return parser(value)
        except argparse.ArgumentTypeError as error:
            print(error)


def interactive_args(args):
    if args.h5_path is None:
        default = ROOT / "data/EPFL_all/volunteer_001.h5"
        args.h5_path = path_input("拖入 H5 文件", default if default.is_file() else None)
    if args.sample_idx is None:
        args.sample_idx = sample_input(args.h5_path)
    if args.domains is None:
        domains = supported_signal_domains(args.algorithm)
        options = [(tuple(domain for domain in DEFAULT_DOMAINS if domain in domains), "全部支持的信号域（默认）")]
        for subset, label in (
            (("iq", "rf"), "IQ、实 RF"), (("iq", "analytic_rf"), "IQ、解析 RF"), (("iq",), "仅 IQ 网格对比"),
        ):
            if set(subset) <= set(domains) and subset not in [value for value, _ in options]:
                options.append((subset, label))
        args.domains = choice(
            "信号域",
            options,
        )
    if args.interps is None:
        if choice("插值设置", [(False, "采用 H5 各信号域默认插值"), (True, "统一扫描插值方法")]):
            args.interps = _ask_parsed("插值方法", parse_interps, "linear,sinc")
    if args.factors is None:
        args.factors = _ask_parsed("内部深度倍率（支持 auto）", parse_factors, "1,2,3,4,auto")
    args.iq_reference = choice(
        "IQ 参考图来源",
        [("recompute", "使用所选算法重算（默认）"), ("cached", "使用 H5 已保存的 IQ 包络")],
    )
    if args.x_mm is None:
        args.x_mm = number("曲线横向位置 x（mm）", 11.91, float)
    if args.depth_range_mm is None:
        args.depth_range_mm = _ask_parsed("曲线深度显示范围（mm；留空显示全深度）", parse_depth_range)
    if args.output_dir is None:
        args.output_dir = output_input("rf_iq_grid_comparison")
    return args


def scalar(dataset):
    return float(np.asarray(dataset[()]).reshape(()))


def domain_input(hf, domain, sample_idx):
    frame = load_input_from_h5(hf, sample_idx, domain)
    scale = frame["scale"]
    return (
        frame["real"] * scale, frame["imag"] * scale, frame["fs"],
        frame["angles"], frame["t0"],
    )


def read_settings(hf, algorithm="mv"):
    config = embedded_config(hf)
    generation = config.get("generation", {})
    reconstruction_config = generation.get("reconstruction_config")
    if not isinstance(reconstruction_config, dict) or not isinstance(reconstruction_config.get("reconstruction"), dict):
        raise ValueError("H5 缺少 generation.reconstruction_config.reconstruction")
    reconstruction = reconstruction_config["reconstruction"]
    required = ("f_number", "dr", "dynamic_aperture", "tgc", "tgc_alpha", "window", "interp_by_domain")
    missing = [key for key in required if key not in reconstruction]
    if missing:
        raise ValueError(f"H5 重建配置缺少字段: {', '.join(missing)}")
    interpolation = reconstruction["interp_by_domain"]
    if not isinstance(interpolation, dict) or any(domain not in interpolation for domain in ("rf", "analytic_rf", "iq")):
        raise ValueError("H5 重建配置必须声明所有信号域插值")
    algorithm_params = reconstruction_config.get("algorithm_params", {}).get(algorithm, {}) or {}
    settings = {key: reconstruction[key] for key in required}
    settings.update({key: reconstruction[key] for key in (
        "aperture_mode", "cf_threshold", "arat_normalization", "row_block", "force_gpu_eigh",
        "depth_subdivisions_by_domain",
    ) if key in reconstruction})
    settings.update({key: value for key, value in algorithm_params.items()
                     if key in settings and key != "interp_by_domain"})
    settings["algorithm"] = algorithm
    settings["algorithm_params"] = dict(algorithm_params)
    return settings, config


def build_algorithm(domain, z_grid, x_grid, geometry, data, settings, device):
    real, imag, fs, angles, starts = data
    params = dict(settings)
    algorithm = params.pop("algorithm")
    module = import_traditional_algorithm(algorithm)
    algorithm_params = dict(params.pop("algorithm_params"))
    params["signal_domain"] = domain
    options = SimpleNamespace(**resolve_beamformer_parameters(
        algorithm, params, algorithm_params | {"signal_domain": domain}
    ))
    beamformer = build_beamformer(
        find_beamformer_class(module, algorithm),
        z_grid,
        x_grid,
        geometry["channels"],
        geometry["pitch"],
        geometry["c"],
        geometry["fc"],
        fs,
        starts,
        angles,
        options,
        device,
        method_name=algorithm,
    )
    return run_beamformer(beamformer, real, imag, angles, starts, fs, device)


def db_image(envelope, dynamic_range):
    return to_db(envelope, dr=dynamic_range)


def _profile_db(values, peak, dr):
    if not np.isfinite(peak) or not np.isfinite(values).all():
        raise ValueError("曲线幅值或参考峰值包含 NaN/Inf")
    if peak <= 0:
        return np.full_like(values, -dr, dtype=float)
    return np.maximum(20.0 * np.log10(np.maximum(values / peak, 10.0 ** (-dr / 20))), -dr)


def depth_spectrum(signal, z_grid):
    signal = np.asarray(signal, dtype=np.complex64).reshape(-1)
    z_mm = np.asarray(z_grid, dtype=np.float64) * 1000.0
    if signal.size < 3 or z_mm.shape != signal.shape:
        raise ValueError("频谱分析需要至少 3 个等间距深度样本")
    uniform_z = np.linspace(z_mm[0], z_mm[-1], signal.size, dtype=np.float64)
    spacing = float(uniform_z[1] - uniform_z[0])
    signal = np.interp(uniform_z, z_mm, signal.real) + 1j * np.interp(
        uniform_z, z_mm, signal.imag
    )
    window = np.hanning(signal.size)
    spectrum = np.abs(np.fft.fftshift(np.fft.fft(signal * window))) / window.sum()
    frequency = np.fft.fftshift(np.fft.fftfreq(signal.size, d=spacing))
    return frequency, spectrum.astype(np.float32)


def run_comparison(args):
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    output = RunOutput(TOOL_NAME, args.output_dir)
    with h5py.File(args.h5_path, "r") as hf:
        require_h5_schema(hf)
        required = ("x_grid", "z_grid", "c", "fc", "pitch", "num_channels", "acquisition_id")
        missing = [name for name in required if name not in hf]
        if missing:
            raise ValueError(f"H5 缺少必要字段：{', '.join(missing)}")
        sample_count = hf["acquisition_id"].shape[0]
        if not 0 <= args.sample_idx < sample_count:
            raise ValueError(f"样本序号须在 0–{sample_count - 1} 范围内")
        x_grid = np.asarray(hf["x_grid"][:], dtype=np.float32)
        z_grid = np.asarray(hf["z_grid"][:], dtype=np.float32)
        geometry = {
            "channels": int(hf["num_channels"][()]),
            "pitch": scalar(hf["pitch"]),
            "c": scalar(hf["c"]),
            "fc": scalar(hf["fc"]),
        }
        settings, embedded = read_settings(hf, args.algorithm)
        domain_inputs = {
            domain: domain_input(hf, domain, args.sample_idx)
            for domain in args.domains
        }
        targets = embedded.get("generation", {}).get("reference_targets", {}).get("domain_targets", {})
        iq_reference = targets.get("iq", {}).get(args.algorithm, {})
        iq_reference_interp = iq_reference.get(
            "interpolation",
            settings["algorithm_params"].get("interp", settings["interp_by_domain"]["iq"]),
        )
        iq_reference_settings = dict(settings)
        iq_reference_settings["algorithm_params"] = (
            settings["algorithm_params"] | iq_reference.get("parameters", {}) | {"interp": iq_reference_interp}
        )
        iq_sampling = iq_reference.get("depth_sampling") or {}
        iq_reference_rows = iq_sampling.get("beamforming_depth_rows")
        if args.iq_reference == "cached":
            envelope_path = iq_reference.get("envelope") or f"{args.algorithm}_iq_env"
            if not envelope_path or envelope_path not in hf:
                raise ValueError(f"H5 缺少 {args.algorithm} 的 IQ 包络缓存")
            cached = np.asarray(hf[envelope_path][args.sample_idx], dtype=np.float32)
            if cached.ndim == 3 and cached.shape[0] == 1:
                cached = cached[0]
            if cached.shape != (len(z_grid), len(x_grid)):
                raise ValueError("IQ 包络与 z_grid/x_grid 尺寸不匹配")
            if "linear_scale_ref" not in hf:
                raise ValueError("缓存 IQ 包络缺少 linear_scale_ref")
            scale = float(hf["linear_scale_ref"][args.sample_idx])
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("linear_scale_ref 必须为有限正数")
            iq_env = apply_tgc(
                cached * scale, z_grid, geometry["fc"],
                float(settings["tgc_alpha"]), bool(settings["tgc"]),
            )
            iq_source = envelope_path
        else:
            iq_data = domain_inputs.get("iq")
            if iq_data is None:
                iq_data = domain_input(hf, "iq", args.sample_idx)
            iq_mode = iq_sampling.get("subdivisions", 1)
            iq_z = beamforming_depth_grid(z_grid, "iq", subdivisions=iq_mode)
            iq_sampling = depth_sampling_metadata(z_grid, iq_z, iq_mode)
            iq_reference_rows = len(iq_z)
            iq_result, iq_imag, _ = build_algorithm(
                "iq", iq_z, x_grid, geometry, iq_data, iq_reference_settings, device
            )
            iq_env = beamformed_envelope(
                iq_result, iq_imag, iq_z, z_grid, geometry["fc"],
                bool(settings["tgc"]), float(settings["tgc_alpha"]), "iq",
            )
            iq_source = "recomputed_with_shared_mv" if args.algorithm == "mv" else f"recomputed_with_{args.algorithm}"
        acquisition = hf["acquisition_id"][args.sample_idx]
        if isinstance(acquisition, (bytes, np.bytes_)):
            acquisition = acquisition.decode("utf-8", errors="replace")

    output.log("prepare", f"[GRID SWEEP] h5={args.h5_path} | frame={args.sample_idx} | device={device}")
    grid = grid_metadata(x_grid, z_grid)
    output.log("info", f"[GRID] {format_grid(grid)}")
    output.log("info", f"[IQ REFERENCE] source={iq_source} | interpolation={iq_reference_interp} "
               f"| internal_depth={format_depth_sampling(iq_sampling)} | compared={', '.join(args.domains)}")
    dr = float(settings["dr"])
    iq_db = db_image(iq_env, dr)
    np.savez_compressed(
        output.path("data", "iq_reference.npz"),
        z_grid=z_grid,
        x_grid=x_grid,
        envelope=iq_env,
        db=iq_db,
        source=iq_source,
    )
    if not np.isfinite(args.x_mm):
        raise ValueError("曲线横向位置必须是有限数")
    if args.depth_range_mm is not None:
        depth_min, depth_max = args.depth_range_mm
        if not np.isfinite((depth_min, depth_max)).all() or depth_max <= depth_min:
            raise ValueError("曲线深度范围必须是有限数，且 MAX 大于 MIN")
        if depth_min < float(z_grid[0] * 1000.0) or depth_max > float(z_grid[-1] * 1000.0):
            raise ValueError("曲线深度范围超出 H5 的 z_grid")
    x_index = int(np.argmin(np.abs(x_grid * 1000.0 - args.x_mm)))
    x_selected = float(x_grid[x_index] * 1000.0)
    result_images = {}
    depth_profiles = {}
    timings = {}
    default_interps = {
        domain: settings["algorithm_params"].get("interp", settings["interp_by_domain"][domain])
        for domain in domain_inputs
    }
    for domain, data in domain_inputs.items():
        result_images[domain] = {}
        depth_profiles[domain] = {}
        domain_interps = args.interps or (default_interps[domain],)
        for interp in domain_interps:
            domain_settings = dict(settings)
            domain_settings["algorithm_params"] = settings["algorithm_params"] | {"interp": interp}
            for factor in args.factors:
                if factor == "auto":
                    compute_z = beamforming_depth_grid(z_grid, domain, subdivisions="auto", c=geometry["c"], fs=data[2])
                    subdivisions = (len(compute_z) - 1) // (len(z_grid) - 1)
                    tag = "auto"
                    label = f"{interp} · auto ({subdivisions}×)"
                else:
                    compute_z = subdivide_native_depth_grid(z_grid, factor)
                    tag = f"{factor:g}x"
                    label = f"{interp} · {factor:g}×"
                real, imag, elapsed = build_algorithm(domain, compute_z, x_grid, geometry, data, domain_settings, device)
                envelope = beamformed_envelope(
                    real, imag, compute_z, z_grid, geometry["fc"],
                    bool(settings["tgc"]), float(settings["tgc_alpha"]), domain,
                )
                envelope_compute = beamformed_envelope(
                    real, imag, compute_z, compute_z, geometry["fc"],
                    bool(settings["tgc"]), float(settings["tgc_alpha"]), domain,
                )
                image = db_image(envelope, dr)
                key = f"{interp}_{tag}"
                signal_real = np.asarray(real[:, x_index], dtype=np.float32)
                signal_imag = np.asarray(imag[:, x_index], dtype=np.float32)
                signal = signal_real.astype(np.complex64) + 1j * signal_imag
                frequency, spectrum = depth_spectrum(signal, compute_z)
                result_images[domain][label] = image
                depth_profiles[domain][label] = {
                    "z_mm": compute_z * 1000.0,
                    "envelope": envelope_compute[:, x_index],
                    "signal_real": signal_real,
                    "signal_imag": signal_imag,
                    "frequency": frequency,
                    "spectrum": spectrum,
                }
                effective_factor = float((len(compute_z) - 1) / (len(z_grid) - 1))
                timings.setdefault(domain, {})[label] = {
                    "interp": interp,
                    "factor": factor,
                    "effective_factor": effective_factor,
                    "rows": len(compute_z),
                    "dz_mm": float(np.mean(np.diff(compute_z)) * 1000.0),
                    "dz_max_mm": float(np.max(np.diff(compute_z)) * 1000.0),
                    "nyquist_cycles_per_mm": float(0.5 / (np.mean(np.diff(compute_z)) * 1000.0)),
                    "beamforming_sec": float(elapsed),
                    **({"mv_sec": float(elapsed)} if args.algorithm == "mv" else {}),
                }
                requested = f" | requested_depth={factor}" if factor != effective_factor else ""
                output.log(
                    "progress",
                    f"[GRID SWEEP] domain={domain} | interpolation={interp} "
                    f"| internal_depth={effective_factor:g}× ({len(compute_z)} rows){requested} "
                    f"| algorithm={args.algorithm} | elapsed={elapsed:.2f}s",
                )
                np.savez_compressed(
                    output.path("data", f"{domain}_{key}.npz"),
                    z_grid=compute_z,
                    output_real=real,
                    output_imag=imag,
                    envelope_on_image_grid=envelope,
                    db_on_image_grid=image,
                    depth_profile_envelope=envelope_compute[:, x_index],
                    depth_signal_real=signal_real,
                    depth_signal_imag=signal_imag,
                    spectrum_frequency_cycles_per_mm=frequency,
                    spectrum_magnitude=spectrum,
                )
                del real, imag, envelope, envelope_compute
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    extent = [float(x_grid[0] * 1000), float(x_grid[-1] * 1000),
              float(z_grid[-1] * 1000), float(z_grid[0] * 1000)]
    metrics = {}
    for domain, images in result_images.items():
        factors = list(images)
        fig, axes = plt.subplots(len(factors), 3, figsize=(15, 3.1 * len(factors)),
                                 squeeze=False, constrained_layout=True)
        diff_artist = None
        domain_metrics = {}
        for row, key in enumerate(factors):
            image = images[key]
            diff = image - iq_db
            visible = np.maximum(image, iq_db) > -40.0
            values = np.abs(diff[visible])
            correlation = float(np.corrcoef(image[visible], iq_db[visible])[0, 1]) if (
                np.std(image[visible]) > 0 and np.std(iq_db[visible]) > 0
            ) else None
            domain_metrics[key] = timings[domain][key] | {
                "visible_pixels": int(visible.sum()),
                "db_mae": float(np.mean(values)),
                "db_p95_abs": float(np.percentile(values, 95)),
                "display_correlation": correlation,
            }
            axes[row, 0].imshow(iq_db, extent=extent, aspect="auto", cmap="gray", vmin=-dr, vmax=0)
            axes[row, 1].imshow(image, extent=extent, aspect="auto", cmap="gray", vmin=-dr, vmax=0)
            diff_artist = axes[row, 2].imshow(diff, extent=extent, aspect="auto",
                                              cmap="coolwarm", vmin=-12, vmax=12)
            axes[row, 0].set_ylabel(f"{key}\nDepth (mm)")
            for col in range(3):
                axes[row, col].set_xlabel("Lateral (mm)")
                axes[row, col].set_xlim(extent[0], extent[1])
                axes[row, col].set_ylim(extent[2], extent[3])
                if row == 0:
                    axes[row, col].set_title(("IQ reference", f"{domain} envelope", f"{domain} − IQ · dB")[col])
                if col:
                    axes[row, col].set_yticklabels([])
        fig.colorbar(diff_artist, ax=axes[:, 2].tolist(), fraction=0.035, pad=0.025).set_label("dB")
        fig.suptitle(f"{acquisition} · sample {args.sample_idx} · {domain} grid comparison")
        fig.savefig(output.path("figures", f"{domain}_grid_error_maps.png"), dpi=180)
        plt.close(fig)

        profiles = depth_profiles[domain]
        shared_envelope_peak = max(float(np.max(item["envelope"])) for item in profiles.values())
        shared_spectrum_peak = max(float(np.max(item["spectrum"])) for item in profiles.values())
        fig, (profile_axis, spectrum_axis) = plt.subplots(
            1, 2, figsize=(15, 5.5), constrained_layout=True
        )
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        max_nyquist = 0.0
        for index, (label, profile) in enumerate(profiles.items()):
            color = colors[index % len(colors)]
            envelope_db = _profile_db(profile["envelope"], shared_envelope_peak, dr)
            rows = len(profile["z_mm"])
            profile_axis.plot(
                profile["z_mm"], envelope_db, color=color, linewidth=1.1,
                marker="o", markersize=2.8, label=f"{label} ({rows} rows)",
            )

            spectrum_db = _profile_db(profile["spectrum"], shared_spectrum_peak, dr)
            spacing_mm = float(np.mean(np.diff(profile["z_mm"])))
            nyquist = 0.5 / spacing_mm
            max_nyquist = max(max_nyquist, nyquist)
            spectrum_axis.plot(
                profile["frequency"], spectrum_db, color=color, linewidth=1.1,
                label=f"{label} · Nyquist ±{nyquist:.2f}",
            )
            spectrum_axis.axvline(-nyquist, color=color, linestyle=":", linewidth=0.9)
            spectrum_axis.axvline(nyquist, color=color, linestyle=":", linewidth=0.9)

        profile_axis.set(
            ylim=(-dr, 1), xlabel="Depth (mm)",
            ylabel="Envelope (dB, shared peak reference)",
            title=f"{domain} {args.algorithm} envelope at x={x_selected:.2f} mm",
        )
        if args.depth_range_mm is not None:
            profile_axis.set_xlim(*args.depth_range_mm)
        else:
            profile_axis.set_xlim(float(z_grid[0] * 1000.0), float(z_grid[-1] * 1000.0))
        profile_axis.grid(alpha=0.25)
        profile_axis.legend(loc="upper left", fontsize=8)
        spectrum_axis.set(
            xlim=(-max_nyquist, max_nyquist), ylim=(-dr, 1),
            xlabel="Axial spatial frequency (cycles/mm)",
            ylabel="Spectrum magnitude (dB, shared peak reference)",
            title=f"{args.algorithm} output spectrum; each grid shown to its Nyquist",
        )
        spectrum_axis.grid(alpha=0.25)
        spectrum_axis.legend(loc="lower left", fontsize=8)
        fig.savefig(output.path("figures", f"{domain}_depth_spectrum.png"), dpi=180)
        plt.close(fig)
        metrics[domain] = domain_metrics

    output.config({
        "algorithm": args.algorithm,
        "h5_path": str(args.h5_path),
        "sample_idx": args.sample_idx,
        "acquisition_id": acquisition,
        "factors": list(args.factors),
        "depth_grid_policy": (
            "subdivide each native depth interval; retain every native row; "
            "fractional-factor extra subdivisions go to widest intervals"
        ),
        "x_requested_mm": args.x_mm,
        "x_used_mm": x_selected,
        "depth_range_mm": args.depth_range_mm,
        "domains": list(args.domains),
        "interps": list(args.interps) if args.interps else default_interps,
        "device": str(device),
        "iq_reference_mode": args.iq_reference,
        "iq_reference_source": iq_source,
        "iq_reference_interp": iq_reference_interp,
        "iq_reference_beamforming_depth_rows": iq_reference_rows,
        "iq_reference_depth_sampling": iq_sampling,
        "depth_spectrum": {
            "signal": "beamformer output at selected x before envelope detection",
            "window": "hann",
            "spectrum_normalization": "window-sum; shared peak across plotted grids",
            "envelope_normalization": "shared peak across plotted grids",
        },
        "image_grid_shape": [len(z_grid), len(x_grid)],
        "grid": grid,
        "settings": settings,
        "input_config": embedded,
    })
    output.json("metrics", "grid_comparison.json", metrics)
    output.log("done", f"[OUTPUT] error_maps_profiles_and_metrics={output.root}")


def main(argv=None):
    args = parse_args(argv)
    config = load_config(args.config)
    args.algorithm = args.algorithm or (config.get("rf_iq_grid", {}) or {}).get("algorithm", "mv")
    if args.algorithm not in SUPPORTED_ALGORITHMS:
        raise ValueError(f"未注册算法: {args.algorithm}")
    domains = supported_signal_domains(args.algorithm)
    if "iq" not in domains:
        raise ValueError("网格比较需要支持 IQ 的算法")
    if argv is None and len(sys.argv) == 1:
        args = interactive_args(args)
    elif args.h5_path is None:
        raise SystemExit("请提供 --h5-path，或不带参数启动交互向导。")
    if args.domains is None:
        args.domains = tuple(domain for domain in DEFAULT_DOMAINS if domain in domains)
    if not set(args.domains) <= set(domains):
        raise ValueError(f"{args.algorithm} 支持的信号域为 {domains}")
    if "rf" in args.domains and algorithm_metadata(args.algorithm).get("rf_depth_grid_hook"):
        raise ValueError(f"{args.algorithm} 的 RF 网格由算法滤波要求决定，无法使用此倍率扫描")
    if args.sample_idx is None:
        args.sample_idx = 0
    if args.factors is None:
        args.factors = DEFAULT_FACTORS
    if args.x_mm is None:
        args.x_mm = 11.91
    if args.output_dir is not None:
        args.output_dir = Path(args.output_dir)
    run_comparison(args)


if __name__ == "__main__":
    try:
        main()
    except PromptCancelled:
        emit(None, "info", "status=cancelled")
