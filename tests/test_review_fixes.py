from unittest.mock import patch

import numpy as np
import torch

from algorithms import cmsaw
from algorithms.shared_core import runtime as algorithm_runtime
from evaluation import metrics


def test_ablation_cache_checks_removed_method_parameters(tmp_path):
    import json
    import h5py
    import yaml
    from algorithms.shared_core.runtime import result_cache_signature
    from tools.shared.ablation import can_reuse_flat_result

    h5_path = tmp_path / "input.h5"
    with h5py.File(h5_path, "w") as hf:
        hf["z_grid"], hf["x_grid"] = [1., 2.], [0., 1.]
    config = {"algorithms": ["mv"], "params": {}, "algorithm_params": {"mv": {}},
              "scenes": [{"id": "smoke", "h5_path": str(h5_path), "sample_idx": 0}]}
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf8")
    scene = tmp_path / "scene"
    scene.mkdir()
    np.save(scene / "mv.npy", [[0., -5.], [-10., -20.]])
    actual = {"h5_path": str(h5_path.resolve()), "h5_sample_idx": 0, "method": "mv",
              "depth_sampling": {"configured_subdivisions": 1}, "mv_dl": .9,
              "cache_signature": result_cache_signature(h5_path, "mv", {})}
    from algorithms.shared_core.runtime import merge_common_params
    actual.update(merge_common_params(config))
    actual["mv_dl"] = .9
    params_path = scene / "params.json"
    params_path.write_text(json.dumps(actual), encoding="utf8")
    assert not can_reuse_flat_result(config_path, scene, "mv")
    actual["mv_dl"] = 0.
    params_path.write_text(json.dumps(actual), encoding="utf8")
    assert can_reuse_flat_result(config_path, scene, "mv")


def test_input_normalization_excludes_invalid_channels():
    import pytest
    from types import SimpleNamespace
    from tools.code.compare_input_normalization import _normalize, _sample_vectors

    i = torch.tensor([[[2., 0.]], [[4., 8.]]])
    q = torch.zeros_like(i)
    mask = torch.tensor([[[True, False]], [[True, True]]])
    result = _normalize(i, q, mask, "rms", 1e-6)
    assert result["components"] == 6
    assert abs(result["normalized_component_max"] - 1.264911) < 1e-5
    with pytest.raises(ValueError, match="No valid aperture samples"):
        _normalize(i, q, torch.zeros_like(mask), "rms", 1e-6)
    sample = SimpleNamespace(
        x_grid=np.array([.0003]), z_grid=np.array([.001]), n_elem=4, pitch=.001,
        c=1540., fc=1e6, fs=20e6, angles=np.array([0.]), t0_vec=np.array([1.4e-6]),
        i_data=np.ones((1, 128, 4), np.float32), q_data=np.zeros((1, 128, 4), np.float32),
        signal_domain="rf",
    )
    _, _, valid = _sample_vectors(sample, 1, 0, .75, "cpu")
    assert valid.tolist() == [[[False, True, False, False]]]


def test_point_target_image_respects_tgc_config(monkeypatch):
    from collections import namedtuple
    from types import SimpleNamespace
    from tools.code import generate_point_target_images as tool

    Sample = namedtuple("Sample", "x_grid z_grid n_elem pitch c fc fs angles")
    Input = namedtuple("Input", "sample t0 i_data q_data selected_angles")
    sample = Sample(np.array([0., 1.]), np.array([1., 2.]), 2, .001, 1540., 1e6, 4e6, np.zeros(1))
    data = Input(sample, np.zeros(1), None, None, np.zeros(1))
    monkeypatch.setattr(tool, "common_load_config", lambda _: {"params": {"tgc": False, "tgc_alpha": 1.2}})
    monkeypatch.setattr(tool, "common_build_beamformer", lambda *a, **kw: object())
    monkeypatch.setattr(tool, "common_run_beamformer", lambda *a: (None, None, 0))
    captured = []
    monkeypatch.setattr(tool, "common_envelope_to_db", lambda *a: captured.append(a[-2:]))
    args = SimpleNamespace(config="unused", grid_factor=1, f_number=None, aperture_mode=None,
                           mv_dl=None, subarray_ratio=None, temporal_win=None)
    tool.beamform(data, "das", args, "cpu")
    assert captured == [(False, 1.2)]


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


