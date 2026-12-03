"""Compare amplitudes on a common scale."""

from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from evaluation.metrics import local_ssim
from shared_core.images import to_db
from tools.shared.run_output import write_csv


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
    output_path = run_root / "metrics" / "pairwise_metrics.csv"
    if not records:
        output_path.unlink(missing_ok=True)
        return None
    return write_csv(output_path, records)
