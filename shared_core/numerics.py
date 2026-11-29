import numpy as np


def component_magnitude(real, imag):
    if not isinstance(real, np.ndarray):
        import torch

        if torch.is_tensor(real):
            return torch.hypot(real, imag)
    return np.hypot(np.asarray(real), np.asarray(imag))
