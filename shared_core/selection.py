"""Angle-selection primitives shared by generation and algorithms.

Every entry point resolves ``all``/``center``/count selections through
:func:`select_angle_indices` so that a change to the sampling rule (for example
the endpoint-inclusive ``linspace`` convention) applies everywhere at once.
"""

import numpy as np


def select_angle_indices(angles, selection):
    """Return angle indices for ``all``, ``center``, or a positive count.

    ``all`` keeps acquisition order. ``center`` and a count of one select the
    acquisition closest to zero. Larger counts sample the sorted angle axis
    uniformly with both endpoints included.
    """
    values = np.asarray(angles, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("angles 不能为空")
    if not np.isfinite(values).all():
        raise ValueError("angles 必须为有限值")
    if isinstance(selection, str):
        mode = selection.strip().lower()
        if mode == "all":
            return np.arange(values.size, dtype=np.int64)
        if mode == "center":
            return np.asarray([int(np.argmin(np.abs(values)))], dtype=np.int64)
        if not (mode.isascii() and mode.isdigit()):
            raise ValueError(f"不支持的角度选择: {selection!r}")
        selection = int(mode)
    if isinstance(selection, (bool, np.bool_)):
        raise ValueError(f"角度选择必须为正整数: {selection!r}")
    if not isinstance(selection, (int, np.integer)):
        raise ValueError(f"角度选择必须是 all、center 或正整数: {selection!r}")
    count = int(selection)
    if count < 1:
        raise ValueError(f"角度数必须是正整数: {count}")
    if count > values.size:
        raise ValueError(f"角度数 {count} 超出范围 [1, {values.size}]")
    if count == 1:
        return np.asarray([int(np.argmin(np.abs(values)))], dtype=np.int64)
    order = np.argsort(values)
    return order[np.linspace(0, values.size - 1, count, dtype=int)].astype(np.int64)


def parse_selected_angles(angles, select_str):
    angles = np.asarray(angles)
    if angles.ndim != 1 or len(angles) == 0:
        raise ValueError("angles must be a non-empty 1D array")
    select_str = str(select_str).strip().lower()
    if select_str in ("all", "center") or select_str.isdigit():
        pass

        indices = select_angle_indices(angles, select_str)
        return indices, angles[indices]
    try:
        indices = [int(item.strip()) for item in select_str.split(",") if item.strip()]
    except ValueError as exc:
        raise ValueError(f"Invalid angle selection: {select_str!r}") from exc
    if not indices:
        raise ValueError(
            f"Angle selection {select_str!r} contains no valid indices in [0,{len(angles) - 1}]",
        )
    invalid = [idx for idx in indices if not 0 <= idx < len(angles)]
    if invalid:
        raise ValueError(
            f"Angle selection {select_str!r} contains out-of-range indices {invalid}; valid range is [0,{len(angles) - 1}]",
        )
    if len(set(indices)) != len(indices):
        raise ValueError(f"Angle selection {select_str!r} contains duplicate indices")
    indices = np.asarray(indices, dtype=np.int64)
    return indices, angles[indices]
