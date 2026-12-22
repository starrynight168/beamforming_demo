from unittest.mock import patch

import numpy as np
import torch

from algorithms import cmsaw
from algorithms.shared_core import runtime as algorithm_runtime
from evaluation import metrics


def test_geometric_cmsaw_matches_frame_normalization():
    generator = torch.Generator().manual_seed(12)
    data = torch.complex(torch.randn((1, 2, 3, 6), generator=generator),
                         torch.randn((1, 2, 3, 6), generator=generator))
    data *= torch.tensor([0.1, 1.0, 4.0])[None, None, :, None]
    valid = torch.ones_like(data, dtype=torch.bool)
    channels = torch.arange(1, 5).expand(3, -1)
    rows = [(4, channels, torch.ones(1, 4)) for _ in range(2)]
    args = (data, np.arange(2), np.arange(3), 1, 1, True, "rect", 0.5, 2, 0.5, 0.8, 80, True)
    expected = cmsaw.cmsaw_weight_from_delayed_data(*args, aperture_rows=rows, valid_mask=valid)
    geometry = (np.full((2, 3), 4), np.ones((2, 3), dtype=np.int64))
    actual = cmsaw.cmsaw_weight_from_delayed_data(*args, aperture_geometry=geometry, valid_mask=valid)
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])


def test_cmsaw_geometric_cli_state_is_available():
    options = cmsaw.build_parser().parse_args([])
    options.dynamic_aperture = True
    options.aperture_mode = "geometry"
    options.signal_domain = "iq"
    beamformer = algorithm_runtime.build_beamformer(
        cmsaw.CMSAWBeamformerIQ, np.array([0.005, 0.01], dtype=np.float32),
        np.array([-0.0005, 0, 0.0005], dtype=np.float32), 8, 0.0003,
        1540.0, 5e6, 20e6, np.zeros(1), np.zeros(1), options, "cpu",
    )
    signal = np.ones((1, 512, 8), dtype=np.float32)
    image, _ = beamformer(signal, np.zeros_like(signal), np.zeros(1), np.zeros(1), 20e6)
    assert image.shape == (2, 3)
    assert beamformer.last_weight.shape == (2, 3)
    assert beamformer.last_lengths.shape == (1, 2, 3)


def test_geometric_cmsaw_preserves_pixel_apertures_under_column_permutation():
    generator = torch.Generator().manual_seed(34)
    data = torch.complex(torch.randn((1, 2, 4, 6), generator=generator),
                         torch.randn((1, 2, 4, 6), generator=generator))
    counts = np.array([[2, 3, 4, 0], [4, 1, 3, 2]])
    starts = np.array([[0, 1, 2, 6], [0, 3, 0, 4]])
    args = (np.arange(2), np.arange(4), 1, 1, True, "rect", 0.5, 2, 0.5, 1, 100, True)
    weight, lengths = cmsaw.cmsaw_weight_from_delayed_data(data, *args, aperture_geometry=(counts, starts))
    order = [2, 0, 3, 1]
    reordered = cmsaw.cmsaw_weight_from_delayed_data(
        data[:, :, order], *args, aperture_geometry=(counts[:, order], starts[:, order]),
    )
    torch.testing.assert_close(reordered[0], weight[:, order])
    torch.testing.assert_close(reordered[1], lengths[:, :, order])
    assert weight[0, 3] == 0


def test_gcnr_resolves_low_envelopes_and_is_shift_invariant():
    rng = np.random.default_rng(7)
    values = np.concatenate([rng.normal(-80, 6, 10000), rng.normal(-40, 6, 10000)])[None, :]
    mask = np.zeros(values.shape, dtype=bool)
    mask[:, :10000] = True
    with patch.object(metrics, "_contrast_roi_masks", return_value=(mask, ~mask)):
        score = metrics.contrast_roi_metrics(values, None, None, None, None)["gCNR"]
        shifted = metrics.contrast_roi_metrics(values - 30, None, None, None, None)["gCNR"]
    assert score > 0.99
    assert score == shifted


