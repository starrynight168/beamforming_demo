import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

ALGORITHM = '''from algorithms import das
from algorithms.das import DASBeamformerIQ
from algorithms.shared_core.runtime import run_algorithm_cli

METHOD_NAME = "onboarding_das"
ALGORITHM_METADATA = {
    "display_name": "Onboarding DAS",
    "supported_aperture_modes": ("discrete", "geometry"),
    "supports_depth_subdivisions": True,
    "project_sources": ("algorithms/das.py",),
}

def build_parser(params=None):
    parser = das.build_parser(params)
    parser.add_argument("--gain", type=float, default=1.0)
    return parser

class OnboardingBeamformerIQ(DASBeamformerIQ):
    def __call__(self, *args):
        i, q = super().__call__(*args)
        return i * self.options.gain, q * self.options.gain

def main(argv=None):
    return run_algorithm_cli(
        argv, module=sys.modules[__name__], method_name=METHOD_NAME,
        beamformer_class=OnboardingBeamformerIQ,
        parameters_fn=lambda args, sample, grid: [("gain", args.gain)],
        title_fn=lambda args, angles: METHOD_NAME,
    )

if __name__ == "__main__":
    main()
'''


def copy_project(destination):
    for directory in ("algorithms", "algorithms/shared_core", "shared_core", "evaluation"):
        target = destination / directory
        target.mkdir(parents=True, exist_ok=True)
        for source in (ROOT / directory).glob("*.py"):
            shutil.copy2(source, target / source.name)
    for name in ("run_one.py",):
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    (destination / "config.yaml").write_text("params: {}\n", encoding="utf8")
    registry = destination / "algorithms/shared_core/registry.py"
    source = registry.read_text(encoding="utf8")
    marker = "SUPPORTED_ALGORITHMS = ("
    assert source.count(marker) == 1
    registry.write_text(source.replace(marker, marker + '"onboarding_das", ', 1), encoding="utf8")
    (destination / "algorithms/onboarding_das.py").write_text(ALGORITHM, encoding="utf8")


def test_new_algorithm_runs_without_data_package(tmp_path, monkeypatch):
    import importlib
    import numpy as np
    import algorithms
    from algorithms.shared_core import registry
    from algorithms.shared_core.runtime import build_beamformer, resolve_beamformer_parameters

    project = tmp_path / "project"
    project.mkdir()
    copy_project(project)
    monkeypatch.setattr(registry, "SUPPORTED_ALGORITHMS", (*registry.SUPPORTED_ALGORITHMS, "onboarding_das"))
    monkeypatch.setattr(registry, "PROJECT_ROOT", project)
    monkeypatch.setattr(algorithms, "__path__", [str(project / "algorithms"), *algorithms.__path__])
    try:
        module = importlib.import_module("algorithms.onboarding_das")
        assert registry.find_beamformer_class(module, "onboarding_das") is module.OnboardingBeamformerIQ
        params = resolve_beamformer_parameters("onboarding_das", {"signal_domain": "iq"}, {"gain": .75})
        options = module.build_parser().parse_args(["--gain", str(params["gain"]), "--no_tgc", "--no_dynamic_aperture"])
        z = np.linspace(.01, .02, 8, dtype=np.float32)
        x = np.linspace(-.002, .002, 5, dtype=np.float32)
        angles = np.zeros(1, dtype=np.float32)
        t0 = np.zeros(1, dtype=np.float32)
        beamformer = build_beamformer(module.OnboardingBeamformerIQ, z, x, 8, .0003, 1540., 5e6, 20e6,
                                     t0, angles, options, device="cpu", method_name="onboarding_das")
        data = np.ones((1, 1024, 8), dtype=np.float32)
        i, q = beamformer(data, data, angles, t0, 20e6)
        assert tuple(i.shape) == (8, 5)
        assert np.isfinite(np.asarray(i)).all() and np.isfinite(np.asarray(q)).all()
    finally:
        import sys
        sys.modules.pop("algorithms.onboarding_das", None)
