"""Numerical interpolation for ultrasound beamforming and reconstruction."""

import torch

INTERP_CHOICES = ["nearest", "linear", "cubic", "catmull_rom", "quintic", "farrow", "sinc"]


def _lagrange_weight(frac, offset, offsets):
    weight = torch.ones_like(frac)
    for other in offsets:
        if other != offset:
            weight = weight * (frac - other) / (offset - other)
    return weight


def _sinc_weight(frac, offset, radius):
    x = frac - offset
    sinc = torch.sinc(x)
    window_arg = x / (radius + 1.0)
    window = 0.5 * (1.0 + torch.cos(torch.pi * window_arg))
    return sinc * window


def interpolation_coefficients(fraction, mode):
    if mode == "linear":
        return (1.0 - fraction, fraction)
    if mode == "catmull_rom":
        t2 = fraction.square()
        t3 = t2 * fraction
        return (-0.5 * fraction + t2 - 0.5 * t3,
                1.0 - 2.5 * t2 + 1.5 * t3,
                0.5 * fraction + 2.0 * t2 - 1.5 * t3,
                -0.5 * t2 + 0.5 * t3)
    raise ValueError(f"Unsupported interpolation coefficient mode: {mode}")


SAMPLE_INTERPOLATION_OFFSETS = {
    "nearest": (0,),
    "linear": (0, 1),
    "catmull_rom": (-1, 0, 1, 2),
    "cubic": (-1, 0, 1, 2),
    "quintic": (-2, -1, 0, 1, 2, 3),
    "farrow": tuple(range(-4, 5)),
    "sinc": tuple(range(-4, 5)),
}


def sample_interpolation_coordinates(sample, n_samples, interp):
    sample = sample.clamp(0.0, float(n_samples - 1))
    if interp == "nearest":
        return sample.round().long().clamp(0, n_samples - 1), None
    idx0 = sample.long()
    if interp == "catmull_rom":
        idx0 = idx0.clamp(0, n_samples - 2)
    return idx0, sample - idx0.float()


def sample_interpolation_weights(frac, interp):
    if interp in ("linear", "catmull_rom"):
        yield from interpolation_coefficients(frac, interp)
    elif interp == "sinc":
        for offset in SAMPLE_INTERPOLATION_OFFSETS[interp]:
            yield _sinc_weight(frac, offset, radius=4)
    else:
        offsets = SAMPLE_INTERPOLATION_OFFSETS[interp]
        for offset in offsets:
            yield _lagrange_weight(frac, offset, offsets)


def apply_sample_interpolation(idx0, n_samples, interp, gather, weights):
    if interp == "nearest":
        return gather(idx0)
    if interp == "linear":
        idx1 = (idx0 + 1).clamp_max(n_samples - 1)
        i0, q0 = gather(idx0)
        i1, q1 = gather(idx1)
        w0, w1 = weights
        i = torch.addcmul(i0 * w0, i1, w1)
        q = torch.addcmul(q0 * w0, q1, w1)
        return i, q

    offsets = SAMPLE_INTERPOLATION_OFFSETS[interp]
    if interp == "catmull_rom":
        weights = tuple(weights)
        pairs = [gather((idx0 + offset).clamp(0, n_samples - 1)) for offset in offsets]
        return tuple(sum(pair[part] * weight for pair, weight in zip(pairs, weights)) for part in (0, 1))

    weighted_offsets = iter(zip(offsets, weights, strict=True))
    first_offset, first_weight = next(weighted_offsets)
    i_part, q_part = gather((idx0 + first_offset).clamp(0, n_samples - 1))
    zero = torch.zeros_like(first_weight)
    i_out = torch.addcmul(zero, i_part, first_weight)
    q_out = torch.addcmul(zero, q_part, first_weight)
    norm = zero + first_weight if interp == "sinc" else None
    for offset, weight in weighted_offsets:
        idx = torch.clamp(idx0 + offset, 0, n_samples - 1)
        if norm is not None:
            norm = norm + weight
        i_part, q_part = gather(idx)
        i_out = torch.addcmul(i_out, i_part, weight)
        q_out = torch.addcmul(q_out, q_part, weight)

    if norm is not None:
        i_out = i_out / (norm + 1e-9)
        q_out = q_out / (norm + 1e-9)
    return i_out, q_out


def interpolate_samples(sample, n_samples, interp, gather):
    if interp not in SAMPLE_INTERPOLATION_OFFSETS:
        raise ValueError(f"Unsupported interpolation type: {interp}")
    idx0, frac = sample_interpolation_coordinates(sample, n_samples, interp)
    return apply_sample_interpolation(
        idx0, n_samples, interp, gather, sample_interpolation_weights(frac, interp)
    )


