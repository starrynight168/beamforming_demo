"""Reconstruct full EPFL apertures and compare amplitudes on a common scale."""

import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from evaluation.metrics import local_ssim
from shared_core.images import to_db
from tools.shared.run_output import emit, write_csv, write_json


def complete_epfl_result(target, signature, shape, expected_options):
    try:
        params = json.loads((target / "params.json").read_text(encoding="utf-8"))
        if not isinstance(params, dict) or params.get("cache_signature") != signature:
            return False
        if any(params.get(name) != value for name, value in expected_options.items()):
            return False
        for name in ("das.npy", "das_envelope.npy"):
            array = np.load(target / name, mmap_mode="r", allow_pickle=False)
            if not isinstance(array, np.ndarray) or array.shape != shape or not np.isfinite(array).all():
                return False
            if name == "das_envelope.npy" and np.any(array < 0):
                return False
        return True
    except (OSError, ValueError, TypeError, EOFError):
        return False


def run_epfl_cases(scenes, domains, interps, run_root, config, resume):
    import torch

    from algorithms.shared_core.common import (
        beamformed_image, beamforming_depth_grid, configured_depth_subdivisions, depth_sampling_metadata,
        merge_common_params, resolve_device, result_cache_signature,
        run_beamformer, validate_db_output,
    )
    try:
        from data.scripts import pack_EPFL as pack
        from data.scripts.shared import common as pack_common
    except ModuleNotFoundError as exc:
        if not (exc.name == "data.scripts" or exc.name.startswith("data.scripts.")):
            raise
        raise RuntimeError("EPFL comparison requires the optional data.scripts package") from exc
    from shared_core.signals import ddc_lowpass_coefficients, rf_to_analytic, rf_to_iq

    c, fc, fs, pitch, channels, angles, _, t0, _ = pack.load_epfl_metadata(87)
    sample_count = len(np.load(pack.TIME_AXIS_PATH))
    if len(angles) != 87:
        raise ValueError(f"EPFL 设置必须包含 87 个角度，实际 {len(angles)}")
    pack_config = pack.load_pack_config(pack.DEFAULT_CONFIG_PATH)
    z, x = pack.build_image_grid(pack_config["params"]["grid"], c, fc, pitch, channels)
    params = merge_common_params(config)
    algorithm_params = config.get("algorithm_params") or {}
    dependencies = {
        **(algorithm_params.get("das") or {}),
        "depth_subdivisions_by_domain": params["depth_subdivisions_by_domain"],
        "epfl_settings_file": pack.YAML_PATH,
        "epfl_angles_file": pack.ANGLES_PATH,
        "epfl_time_axis_file": pack.TIME_AXIS_PATH,
        "epfl_pack_config": pack.DEFAULT_CONFIG_PATH,
        "epfl_pack_script_file": pack.__file__,
        "epfl_pack_common_file": pack_common.__file__,
        "epfl_pipeline_file": __file__,
    }
    device = resolve_device()
    rows = []
    for scene in scenes:
        signature = result_cache_signature(scene["npz_path"], "das", dependencies)
        rf = None
        for domain in domains:
            targets = [run_root / domain / scene["id"] / f"interp{interp}" for interp in interps]
            expected_options = [
                {**params, "signal_domain": domain, "select_angles": "all",
                 **(algorithm_params.get("das") or {}), "interp": interp}
                for interp in interps
            ]
            complete = [
                resume and complete_epfl_result(target, signature, (len(z), len(x)), options)
                for target, options in zip(targets, expected_options, strict=True)
            ]
            if not all(complete):
                if rf is None:
                    with np.load(scene["npz_path"], allow_pickle=False) as archive:
                        raw = archive["data"]
                    shape = (1, 87, channels, sample_count)
                    if raw.shape != shape or np.iscomplexobj(raw) or not np.isfinite(raw).all():
                        raise ValueError(f"{scene['npz_path']} 必须包含形状为 {shape} 的有限实数 RF")
                    rf = raw[0].transpose(0, 2, 1).astype(np.float32, copy=False)
                    del raw
                if domain == "iq":
                    components = rf_to_iq(rf, fs, fc, t0, ddc_lowpass_coefficients(fs, fc), device=device)
                elif domain == "analytic_rf":
                    components = rf_to_analytic(rf, device=device)
                else:
                    components = rf, np.zeros_like(rf)
                mode = configured_depth_subdivisions(params, domain)
                compute_z = beamforming_depth_grid(z, domain, subdivisions=mode, c=c, fs=fs)
                for interp, target, ready in zip(interps, targets, complete):
                    if ready:
                        continue
                    options = {**params, "signal_domain": domain, "interp": interp, "select_angles": "all"}
                    das_params = {**(algorithm_params.get("das") or {}), "interp": interp}
                    beamformer = pack_common.build_pack_beamformer(
                        "das", compute_z, x, channels, pitch, c, fs, t0, angles, fc,
                        options, das_params,
                    )
                    with torch.no_grad():
                        real, imag, elapsed = run_beamformer(
                            beamformer, *components, angles, t0, fs, device,
                        )
                    envelope, db = beamformed_image(
                        real, imag, compute_z, z, fc, params["tgc"], params["tgc_alpha"], domain,
                    )
                    target.mkdir(parents=True, exist_ok=True)
                    (target / "params.json").unlink(missing_ok=True)
                    np.save(target / "das.npy", validate_db_output(db, (len(z), len(x)), "das"))
                    np.save(target / "das_envelope.npy", envelope)
                    write_json(target / "params.json", {
                        **options, **das_params,
                        "method": "das", "angle_count": len(angles),
                        "cache_signature": signature,
                        "fs": fs, "t0": t0, "source_npz": scene["npz_path"],
                        "image_depth_rows": len(z), "beamforming_depth_rows": len(compute_z),
                        "depth_sampling": depth_sampling_metadata(z, compute_z, mode),
                        "runtime_sec": elapsed,
                    })
                    emit(run_root, "progress", f"[BEAMFORMING] algorithm=das | scene={scene['id']} | domain={domain} | interpolation={interp} | elapsed={elapsed:.2f}s")
                del components
            rows.extend(
                {
                    "signal_domain": domain, "scenario": scene["id"], "index": i,
                    "parameter": "interp", "value": interp, "scene_id": target.name,
                    "status": "ok", "result_dir": str(target),
                }
                for i, (interp, target) in enumerate(zip(interps, targets), 1)
            )
    return rows


def write_pairwise_metrics(rows, run_root, algorithm, dr):
    by_scene = defaultdict(dict)
    for row in rows:
        if row["status"] != "ok":
            continue
        result = Path(row["result_dir"]) / f"{algorithm}_envelope.npy"
        if result.is_file():
            by_scene[row["scenario"]][row["signal_domain"], row["value"]] = result

    records = []
    for scene, paths in by_scene.items():
        env = {key: np.load(path).astype(np.float64) for key, path in paths.items()}
        reference = max(float(image.max()) for image in env.values())
        db = {key: to_db(image, reference=reference, dr=dr) for key, image in env.items()}
        for a, b in combinations(env, 2):
            same_domain, same_interp = a[0] == b[0], a[1] == b[1]
            if not (same_domain or same_interp):
                continue
            if env[a].shape != env[b].shape:
                raise ValueError(f"{scene} 的包络成像网格不同，无法比较 {a} 与 {b}")
            rms_a = np.sqrt(np.mean(env[a] ** 2))
            rms_b = np.sqrt(np.mean(env[b] ** 2))
            records.append({
                "scenario": scene,
                "comparison": "interpolation" if same_domain else "signal_domain",
                "domain_a": a[0], "interp_a": a[1], "domain_b": b[0], "interp_b": b[1],
                "reference_peak": reference, "dynamic_range_db": dr,
                "amplitude_basis": "native_input_scale_no_tgc",
                "ssim_db_shared": local_ssim(db[a], db[b], data_range=dr),
                "mae_db_shared": float(np.mean(np.abs(db[a] - db[b]))),
                "envelope_nrmse_relative_to_a_pct": 100 * np.sqrt(np.mean((env[a] - env[b]) ** 2)) / rms_a,
                "envelope_rms_b_minus_a_db": 20 * np.log10(rms_b / rms_a),
            })
    if records:
        return write_csv(run_root / "metrics" / "pairwise_metrics.csv", records)
