import numpy as np


def _axis_metadata(values):
    coordinates = np.asarray(values, dtype=np.float64) * 1000.0
    if coordinates.ndim != 1 or not coordinates.size:
        return None
    axis = {"min_mm": float(coordinates[0]), "max_mm": float(coordinates[-1]), "points": coordinates.size}
    steps = np.diff(coordinates)
    if steps.size:
        mean = float(steps.mean())
        if np.allclose(steps, mean, rtol=1e-4, atol=1e-6):
            axis["spacing_mm"] = mean
        else:
            axis["spacing_range_mm"] = [float(steps.min()), float(steps.max())]
    return axis


def grid_metadata(x_grid, z_grid):
    return {"x": _axis_metadata(x_grid), "z": _axis_metadata(z_grid)}


def grid_coordinates_key(*axes):
    arrays = [np.asarray(axis) for axis in axes]
    return tuple((axis.shape, axis.dtype.str, axis.tobytes()) for axis in arrays)


def format_grid(grid):
    parts = []
    for name, axis in grid.items():
        if axis is None:
            parts.append(f"{name}=invalid")
            continue
        parts.append(f"{name}={axis['min_mm']:.3f}..{axis['max_mm']:.3f} mm ({axis['points']} points)")
        if "spacing_mm" in axis:
            parts.append(f"d{name}={axis['spacing_mm']:.6f} mm")
        elif "spacing_range_mm" in axis:
            lower, upper = axis["spacing_range_mm"]
            parts.append(f"d{name}={lower:.6f}..{upper:.6f} mm (nonuniform)")
    return " | ".join(parts)


def format_depth_sampling(sampling):
    if not isinstance(sampling, dict) or sampling.get("beamforming_depth_rows") is None:
        return "not_recorded"
    subdivisions = sampling.get("subdivisions")
    mode = sampling.get("configured_subdivisions") or "not_recorded"
    actual = f"{subdivisions}×" if subdivisions is not None else mode
    configured = " | configured=auto" if mode == "auto" else ""
    return f"{actual} ({sampling['beamforming_depth_rows']} rows){configured}"
