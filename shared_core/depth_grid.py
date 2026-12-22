import numpy as np

from shared_core.validation import positive_int

RF_IMAGING_GRID_SUBDIVISIONS = 2
DEFAULT_DEPTH_SUBDIVISIONS = {"rf": RF_IMAGING_GRID_SUBDIVISIONS, "analytic_rf": 1, "iq": 1}

def _validated_depth_axis(z_grid):
    z_grid = np.asarray(z_grid, dtype=np.float64)
    if z_grid.ndim != 1 or z_grid.size < 2 or not np.isfinite(z_grid).all():
        raise ValueError("RF imaging depth grid must be a finite 1D grid with at least two points")
    if np.any(np.diff(z_grid) <= 0):
        raise ValueError("RF imaging depth grid must be strictly increasing")
    return z_grid

def adaptive_rf_depth_subdivisions(z_grid, c, fs, *, minimum=RF_IMAGING_GRID_SUBDIVISIONS):
    z_grid = _validated_depth_axis(z_grid)
    if c is None or fs is None or not np.isfinite([c, fs]).all() or c <= 0 or fs <= 0:
        raise ValueError("RF imaging sampling parameters must be finite and positive")
    return max(minimum, int(np.ceil(np.diff(z_grid).max() * 2 * fs / c)))

def subdivide_depth_grid(z_grid, subdivisions):
    z_grid = _validated_depth_axis(z_grid)
    if type(subdivisions) is not int or subdivisions < 1:
        raise ValueError("深度细分倍率必须为正整数")
    dense = np.empty(subdivisions * (z_grid.size - 1) + 1, dtype=np.float64)
    dense[::subdivisions] = z_grid
    for offset in range(1, subdivisions):
        fraction = offset / subdivisions
        dense[offset::subdivisions] = (
            (1 - fraction) * z_grid[:-1] + fraction * z_grid[1:]
        )
    return dense.astype(np.float32)

def parse_depth_subdivisions(value):
    return "auto" if value == "auto" else positive_int(value)

def normalize_depth_subdivisions(values):
    if not isinstance(values, dict) or values.keys() - DEFAULT_DEPTH_SUBDIVISIONS.keys():
        raise ValueError("depth_subdivisions_by_domain 只支持 rf、analytic_rf 和 iq")
    for domain, mode in values.items():
        if mode != "auto" and (type(mode) is not int or mode < 1):
            raise ValueError(f"depth_subdivisions_by_domain.{domain} 必须是正整数或 auto")
    return DEFAULT_DEPTH_SUBDIVISIONS | values

def configured_depth_subdivisions(params, signal_domain):
    explicit = params.get("depth_subdivisions")
    if explicit is not None:
        return explicit
    return params.get("depth_subdivisions_by_domain", {}).get(
        signal_domain, DEFAULT_DEPTH_SUBDIVISIONS[signal_domain]
    )

def beamforming_depth_grid(z_grid, signal_domain, *, subdivisions=None, c=None, fs=None):
    if subdivisions is None:
        subdivisions = DEFAULT_DEPTH_SUBDIVISIONS[signal_domain]
    if subdivisions == "auto":
        subdivisions = adaptive_rf_depth_subdivisions(z_grid, c, fs, minimum=DEFAULT_DEPTH_SUBDIVISIONS[signal_domain])
    return z_grid if type(subdivisions) is int and subdivisions == 1 else subdivide_depth_grid(z_grid, subdivisions)

def depth_sampling_metadata(z_grid, compute_z, configured, *, has_subdivisions=True):
    actual = None
    if has_subdivisions:
        actual = 1 if len(z_grid) == len(compute_z) else (len(compute_z) - 1) // (len(z_grid) - 1)
    return {
        "configured_subdivisions": configured,
        "subdivisions": actual,
        "image_depth_rows": len(z_grid),
        "beamforming_depth_rows": len(compute_z),
    }

def resample_depth(values, computed_z, image_z):
    values = np.asarray(values, dtype=np.float32)
    computed_z = np.asarray(computed_z, dtype=np.float32)
    image_z = np.asarray(image_z, dtype=np.float32)
    if values.ndim != 2 or computed_z.shape != (values.shape[0],) or image_z.ndim != 1:
        raise ValueError("depth grids must match a 2D beamformer output")
    if values.shape[0] < 1 or image_z.size < 1:
        raise ValueError("depth resampling requires at least one source row and one target row")
    if not np.isfinite(values).all() or not np.isfinite(computed_z).all() or not np.isfinite(image_z).all():
        raise ValueError("depth resampling inputs must be finite")
    if np.any(np.diff(computed_z) <= 0):
        raise ValueError("computed_z must be strictly increasing")
    if computed_z.shape == image_z.shape and np.allclose(computed_z, image_z, rtol=0, atol=1e-9):
        return values
    if values.shape[0] < 2:
        raise ValueError("depth resampling requires at least two source rows and one target row")
    return np.column_stack([np.interp(image_z, computed_z, column) for column in values.T])

def nearest_row_indices(source_z, target_z):
    """Index of the nearest source depth for each target depth."""
    source_z = np.asarray(source_z, dtype=np.float64)
    target_z = np.asarray(target_z, dtype=np.float64)
    if source_z.ndim != 1 or target_z.ndim != 1 or source_z.size < 1 or target_z.size < 1:
        raise ValueError("nearest-row lookup requires nonempty one-dimensional depth grids")
    if not np.isfinite(source_z).all() or not np.isfinite(target_z).all():
        raise ValueError("nearest-row lookup requires finite depth grids")
    if source_z.size > 1 and np.any(np.diff(source_z) <= 0):
        raise ValueError("source_z must be strictly increasing")
    positions = np.searchsorted(source_z, target_z)
    left = np.clip(positions - 1, 0, source_z.size - 1)
    right = np.clip(positions, 0, source_z.size - 1)
    return np.where(
        np.abs(source_z[left] - target_z) <= np.abs(source_z[right] - target_z),
        left,
        right,
    )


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


def build_image_grid(grid, c, fc, pitch, channels):
    if channels < 2:
        raise ValueError("The image grid requires at least two probe elements")
    dz = grid["dz_mm"] * 1e-3 if grid["dz_mm"] is not None else c / (2 * fc * grid["oversample"])
    dx = grid["dx_mm"] * 1e-3 if grid["dx_mm"] is not None else dz * grid["lateral_to_axial_spacing"]
    depth_min, depth_max = grid["depth_min_mm"] * 1e-3, grid["depth_max_mm"] * 1e-3
    width = (channels - 1) * pitch
    align = grid["align"]
    rows = int(np.ceil((np.ceil((depth_max - depth_min) / dz) + 1) / align)) * align
    cols = int(np.ceil((np.ceil(width / dx) + 1) / align)) * align
    z_grid = np.linspace(depth_min, depth_max, rows, dtype=np.float32)
    x_grid = np.linspace(-width / 2, width / 2, cols, dtype=np.float32)
    return z_grid, x_grid

DEFAULT_GRID = {
    "oversample": 1.5,
    "lateral_to_axial_spacing": 1.5,
    "align": 32,
    "depth_min_mm": 1,
    "depth_max_mm": 55,
    "dx_mm": None,
    "dz_mm": None,
}

def normalize_image_grid(overrides):
    if not isinstance(overrides, dict) or set(overrides) - DEFAULT_GRID.keys():
        raise ValueError(f"grid supports only {sorted(DEFAULT_GRID)}")
    grid = {**DEFAULT_GRID, **overrides}
    for key in ("oversample", "lateral_to_axial_spacing", "depth_max_mm", "dx_mm", "dz_mm", "depth_min_mm"):
        value = grid[key]
        if value is None and key in {"dx_mm", "dz_mm"}:
            continue
        if type(value) not in (int, float) or not np.isfinite(value) or value < 0 or (value == 0 and key != "depth_min_mm"):
            raise ValueError(f"Invalid grid.{key} value")
    if grid["depth_max_mm"] <= grid["depth_min_mm"]:
        raise ValueError("grid.depth_max_mm must be greater than depth_min_mm")
    if type(grid["align"]) is not int or grid["align"] < 1:
        raise ValueError("grid.align must be a positive integer")
    return grid
