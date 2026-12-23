import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml
import pytest

from algorithms.shared_core import registry
from algorithms.shared_core.runtime import algorithm_compute_depth_grid, resolve_beamformer_parameters, validate_parameter_value
from run_one import build_algorithm_cmd, select_algorithms
from tools.code import compare_rf_iq_grid, rebeamform_invivo_grid


def test_aperture_capabilities_require_explicit_opt_in():
    assert registry.supported_aperture_modes("template_algorithm") == ("discrete",)
    assert registry.supported_aperture_modes("unregistered_method") == ("discrete",)
    for algorithm in ("das", "mv", "ccmv", "esbmv", "gcfmv"):
        assert registry.supported_aperture_modes(algorithm) == registry.APERTURE_MODES
    with pytest.raises(ValueError, match="does not support aperture_mode"):
        registry.validate_algorithm_options("template_algorithm", {"aperture_mode": "arat"})


def test_beamformer_discovery_prefers_local_subclass():
    from types import ModuleType
    from algorithms.mv import RowDynamicMVBeamformerIQ

    module = ModuleType("algorithms.example")
    module.BaseBeamformerIQ = RowDynamicMVBeamformerIQ
    module.ExampleBeamformerIQ = type("ExampleBeamformerIQ", (RowDynamicMVBeamformerIQ,), {
        "__module__": module.__name__,
    })
    module.AliasBeamformerIQ = module.ExampleBeamformerIQ
    assert registry.find_beamformer_class(module, "example") is module.ExampleBeamformerIQ


def test_registered_arat_algorithms_declare_a_strategy():
    for name in registry.list_algorithms():
        if "arat" in registry.supported_aperture_modes(name):
            module = registry.import_traditional_algorithm(name)
            cls = registry.find_beamformer_class(module, name)
            assert cls.__dict__.get("arat_strategy") in ("das", "mv"), name


def test_builder_validates_selected_algorithm_when_class_is_reused():
    from algorithms.das import DASBeamformerIQ
    from algorithms.shared_core.runtime import build_beamformer

    options = SimpleNamespace(aperture_mode="arat", signal_domain="iq", window="rect")
    with pytest.raises(ValueError, match="fdmas does not support aperture_mode"):
        build_beamformer(DASBeamformerIQ, None, None, 1, 1, 1, 1, 1, None, None,
                         options, method_name="fdmas")


def test_root_config_commands_match_algorithm_parsers():
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))
    args = SimpleNamespace(python_exe="python", extra_algorithm_args=[])
    for algorithm in config["algorithms"]:
        module = importlib.import_module(f"algorithms.{algorithm}")
        command = build_algorithm_cmd(args, config, config["scenes"][0], algorithm, "results")
        parsed = module.build_parser().parse_args(command[3:])
        for name, value in config.get("algorithm_params", {}).get(algorithm, {}).items():
            assert getattr(parsed, name) == value


def test_registered_algorithm_flows_without_downstream_edits(tmp_path, monkeypatch):
    import algorithms

    package = tmp_path / "algorithms"
    package.mkdir()
    source = package / "sample_method.py"
    source.write_text(
        'import argparse\n'
        'from algorithms import das\n'
        'ALGORITHM_METADATA = {"display_name": "Sample", "rf_envelope_depth_grid": "sample_grid", '
        '"rf_depth_grid_hook": "sample_depth", "rf_depth_sampling": "sample_grid"}\n'
        'def sample_depth(z, c, fc, fs, domain):\n'
        '    return z + 1\n'
        'def build_parser(params=None):\n'
        '    parser = das.build_parser(params)\n'
        '    parser.add_argument("--feature", action=argparse.BooleanOptionalAction, default=True)\n'
        '    return parser\n'
        'class SampleBeamformerIQ(das.DASBeamformerIQ):\n'
        '    pass\n',
        encoding="utf-8",
    )
    registered = (*registry.SUPPORTED_ALGORITHMS, "sample_method")
    monkeypatch.setattr(registry, "SUPPORTED_ALGORITHMS", registered)
    monkeypatch.setattr(registry, "__file__", str(package / "shared_core" / "registry.py"))
    monkeypatch.setattr(algorithms, "__path__", [str(package), *algorithms.__path__])
    monkeypatch.setattr(registry, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(rebeamform_invivo_grid, "SUPPORTED_ALGORITHMS", registered)
    config = {
        "algorithms": ["sample_method"],
        "params": {"signal_domain": "iq", "f_number": 2.0},
        "algorithm_params": {"sample_method": {"feature": False}},
        "invivo_grid": {"algorithm": "sample_method"},
    }
    try:
        assert select_algorithms(config, None) == ["sample_method"]
        module = importlib.import_module("algorithms.sample_method")
        assert registry.algorithm_spec("sample_method")["display_name"] == "Sample"
        assert registry.supported_aperture_modes("sample_method") == ("discrete",)
        assert registry.rf_envelope_grid("sample_method") == "sample_grid"
        assert validate_parameter_value("sample_method", "feature", False) is False
        assert algorithm_compute_depth_grid(
            "sample_method", 2, 1, 1, 1, SimpleNamespace(signal_domain="rf"), module
        ) == 3
        args = SimpleNamespace(python_exe="python", extra_algorithm_args=[])
        command = build_algorithm_cmd(args, config, {"h5_path": "data/test.h5", "sample_idx": 0}, "sample_method", "results")
        parsed = module.build_parser().parse_args(command[3:])
        assert parsed.feature is False
        assert parsed.f_number == 2.0
        resolved = resolve_beamformer_parameters("sample_method", config["params"], config["algorithm_params"]["sample_method"])
        assert resolved["feature"] is False
        config_path = tmp_path / "config.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        grid = rebeamform_invivo_grid.parse_args(["--config", str(config_path)])
        assert grid.algorithm == "sample_method"
        assert grid.algorithm_options.feature is False
        monkeypatch.setattr(compare_rf_iq_grid, "embedded_config", lambda _: {
            "generation": {"reconstruction_config": {
                "reconstruction": {
                    "f_number": 2.0, "dr": 60, "dynamic_aperture": True,
                    "tgc": True, "tgc_alpha": 0.5, "window": "rect",
                    "interp_by_domain": {"iq": "linear", "rf": "linear", "analytic_rf": "linear"},
                },
                "algorithm_params": config["algorithm_params"],
            }},
        })
        settings, _ = compare_rf_iq_grid.read_settings(None, "sample_method")
        captured = {}
        def build_beamformer(cls, *args, **kwargs):
            captured["class"] = cls
            captured["options"] = args[-2]
            captured["method"] = kwargs["method_name"]
            return object()
        monkeypatch.setattr(compare_rf_iq_grid, "build_beamformer", build_beamformer)
        monkeypatch.setattr(compare_rf_iq_grid, "run_beamformer", lambda *args: (1, 2, 3))
        result = compare_rf_iq_grid.build_algorithm(
            "iq", None, None, {"channels": 1, "pitch": 1, "c": 1, "fc": 1},
            (None, None, 1, None, None), settings, "cpu",
        )
        assert result == (1, 2, 3)
        assert captured["class"] is module.SampleBeamformerIQ
        assert captured["method"] == "sample_method"
        assert captured["options"].feature is False
    finally:
        sys.modules.pop("algorithms.sample_method", None)
