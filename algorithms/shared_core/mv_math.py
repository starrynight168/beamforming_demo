from contextlib import contextmanager
from contextvars import ContextVar

import torch


_MV_SOLVE_FAILURES = ContextVar("mv_solve_failures", default=None)


@contextmanager
def defer_mv_solve_checks():
    failures = {}
    token = _MV_SOLVE_FAILURES.set(failures)
    try:
        yield
        for failed in failures.values():
            if failed.item():
                raise torch.linalg.LinAlgError("MV covariance solve failed for at least one pixel")
    finally:
        _MV_SOLVE_FAILURES.reset(token)


def normalized_mv_weights(covariance, steering):
    covariance = 0.5 * (covariance + covariance.mH)
    dtype = covariance.real.dtype
    scale = covariance.abs().amax(dim=(-2, -1), keepdim=True)
    normalized = covariance / scale.clamp_min(torch.finfo(dtype).tiny)
    size = covariance.shape[-1]
    eye = torch.eye(size, dtype=covariance.dtype, device=covariance.device)
    # A relative numerical floor also stabilizes zero user-specified loading.
    normalized = normalized + (10 * size * torch.finfo(dtype).eps) * eye
    failures = _MV_SOLVE_FAILURES.get()
    if normalized.is_cuda and failures is not None:
        solved, info = torch.linalg.solve_ex(normalized, steering, check_errors=False)
        failed = info.ne(0).any()
        if info.device in failures:
            failures[info.device].logical_or_(failed)
        else:
            failures[info.device] = failed
    else:
        solved = torch.linalg.solve(normalized, steering)
    denominator = (steering.mH @ solved).real
    nonzero = denominator.abs() > torch.finfo(dtype).tiny
    safe_denominator = torch.where(nonzero, denominator, torch.ones_like(denominator))
    weights = solved / safe_denominator
    return torch.where((scale > 0) & nonzero, weights, torch.zeros_like(weights))


def forward_backward_covariance(covariance, enabled):
    if enabled:
        return 0.5 * (covariance + covariance.conj().flip(-1, -2))
    return covariance


def spatial_temporal_covariance(
    x_active, subarray_size, temporal_win, use_fbss, spatial_weights=None, normalize=False,
):
    if x_active.shape[-1] != temporal_win:
        raise ValueError("temporal_win must match the snapshot time dimension")
    x_subarrays = x_active.unfold(1, subarray_size, 1).permute(0, 3, 1, 2)
    covariance_subarrays = x_subarrays
    if normalize:
        scale = x_active.abs().amax(dim=(-2, -1), keepdim=True)
        normalized = x_active / scale.clamp_min(torch.finfo(x_active.real.dtype).tiny)
        covariance_subarrays = normalized.unfold(1, subarray_size, 1).permute(0, 3, 1, 2).contiguous()
    snapshots = x_subarrays.shape[2] * temporal_win
    x_snapshots = covariance_subarrays.reshape(x_active.shape[0], subarray_size, snapshots)
    if spatial_weights is not None:
        snapshot_weights = spatial_weights.repeat_interleave(temporal_win)
        x_snapshots = x_snapshots * snapshot_weights.sqrt()
        snapshots = snapshot_weights.sum()
    covariance_forward = torch.matmul(x_snapshots, x_snapshots.mH) / snapshots
    covariance = forward_backward_covariance(covariance_forward, use_fbss)
    return x_subarrays, covariance
