import argparse
import contextlib
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms import das
from algorithms.shared_core.beamforming import (
    aperture_window_1d,
    aperture_window_from_dx,
    dynamic_aperture_channel_count,
    interpolate_channel_samples,
)
from algorithms.shared_core.mv_math import normalized_mv_weights, spatial_temporal_covariance
from algorithms.shared_core.inputs import ground_truth_db
from shared_core.selection import parse_selected_angles
from algorithms.shared_core.runtime import (
    resolve_beamformer_parameters,
    merge_common_params,
    result_cache_signature,
    save_algorithm_result,
)
from run_one import can_reuse_existing
from shared_core.data import scene_has_gt
from run_one import main as run_scene
from shared_core.paths import resolve_picmus_path
from tools.code.ablate_sound_speed import method_c, parse_c_values
from tools.shared.ablation import (
    can_reuse_flat_result,
    collect_ablation_individual_images,
    flatten_ablation_result,
    method_output_path,
    preserve_ground_truth,
    run_ablation_evaluation,
    save_ablation_overview,
    validate_available_signal_domains,
)
from tools.code.run_ablation import (
    choose_values,
    find_matching_ablation_run,
    numeric_range_values,
    should_evaluate_ablation,
    validate_values,
)
from tools.code.compare_rf_iq import (
    main as compare_rf_iq_main,
    raw_rf_timing,
    validate_time_axis,
)
from tools.code.evaluate_point_targets import (
    parse_args as parse_point_target_args,
    point_profiles,
)
from tools.code.rebeamform_invivo_grid import parse_args as parse_rebeamform_args
from tools.code import (
    comparison_workbench,
    compare_rf_iq_grid,
    evaluate_mv_dl_sweep,
    generate_point_target_images,
    run_ablation,
)
from tools.shared.rf_beamforming import (
    estimate_stft_frequency_bands, prepare_analytic_rf, read_center_iq, rf_mv, stft_frequency_mv,
)
from tools.shared.workflow_common import ALGORITHMS, sample_can_be_evaluated
from tools.shared.interactive import ask_multi_choice, configured_choice_index
from shared_core.data import inspect_h5
from tools.shared.interactive import run as run_tool_process
from tools.shared.run_output import run_process
from tools.shared.interactive import run_registered_tool, run_tool
from tools.tools import main as tool_menu
from tools.code.run_wizard import (
    ask_algorithm_param,
    evaluation_enabled,
    reusable_scene_id,
    validate_select_angles,
)


class AlgorithmAuditTests(unittest.TestCase):
    def test_geometric_execution_declares_shared_source(self):
        from algorithms.shared_core.runtime import algorithm_source_paths

        expected = Path(__file__).resolve().parents[1] / "algorithms" / "shared_core" / "geometric.py"
        for name in ("das", "mv"):
            with self.subTest(name=name):
                self.assertIn(expected, algorithm_source_paths(name))

    def test_mv_family_declares_shared_source(self):
        from algorithms.shared_core.runtime import algorithm_source_paths

        expected = Path(__file__).resolve().parents[1] / "algorithms" / "mv.py"
        for name in ("ccmv", "esbmv", "gcfmv", "cmsaw"):
            with self.subTest(name=name):
                self.assertIn(expected, algorithm_source_paths(name))

    def test_mv_math_is_in_algorithm_source_fingerprint(self):
        from algorithms.shared_core.runtime import algorithm_source_paths

        expected = Path(__file__).resolve().parents[1] / "algorithms" / "shared_core" / "mv_math.py"
        for name in ("mv", "ccmv", "esbmv", "gcfmv", "cmsaw"):
            with self.subTest(name=name):
                self.assertIn(expected, algorithm_source_paths(name))

    def test_parameter_resolver_rejects_algorithms_without_a_parser(self):
        for alg in ("missing_beamformer_for_test", "missing_beamformer_for_test.variant", "shared_core"):
            with self.subTest(alg=alg), self.assertRaisesRegex(ValueError, "不支持算法"):
                resolve_beamformer_parameters(alg, {}, {})

    def test_parameter_resolver_preserves_missing_dependency_error(self):
        error = ModuleNotFoundError(name="beamformer_dependency_for_test")
        with patch("importlib.import_module", side_effect=error), self.assertRaises(ModuleNotFoundError) as caught:
            resolve_beamformer_parameters("das", {}, {})
        self.assertIs(caught.exception, error)

    def test_domain_interpolation_is_the_fallback_for_explicit_options(self):
        defaults = {"interp_by_domain": {"iq": "linear"}}
        domain = {"signal_domain": "iq"}
        self.assertEqual(resolve_beamformer_parameters("mv", defaults, domain)["interp"], "linear")
        common = {**defaults, "interp": "nearest"}
        self.assertEqual(resolve_beamformer_parameters("mv", common, domain)["interp"], "nearest")
        self.assertEqual(resolve_beamformer_parameters("mv", common, {**domain, "interp": "cubic"})["interp"], "cubic")

    def test_tool_wrapper_does_not_create_output_before_child_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "pending-output"
            with patch("tools.shared.interactive.run_process", return_value=0) as run_process:
                run_tool_process("compare_rf_iq.py", ["--output-dir", str(output)])
            self.assertFalse(output.exists())
            self.assertIsNone(run_process.call_args.args[2])

    def test_registered_tool_wizard_emits_kebab_case_options(self):
        spec = {
            "name": "test",
            "script": "tool.py",
            "output_name": "test",
            "basic": (("settings_dir", "", "text", None),),
            "advanced": (
                ("no_fbss", "", "flag", None),
                ("iq_gain", "", "positive", None),
            ),
        }
        with (
            patch("tools.shared.interactive.path_input", return_value=Path("input.h5")),
            patch("tools.shared.interactive.sample_input", return_value=2),
            patch("tools.shared.interactive.output_input", return_value=Path("output")),
            patch("tools.shared.interactive.choice", return_value=True),
            patch(
                "tools.shared.interactive.ask_field",
                side_effect=[("settings_dir", "settings"), ("no_fbss", True), ("iq_gain", 2.0)],
            ),
            patch("tools.shared.interactive.run") as run,
            patch("tools.shared.interactive.emit"),
        ):
            run_tool(spec)

        self.assertEqual(
            run.call_args.args[1],
            [
                "--h5-path", Path("input.h5"),
                "--sample-idx", 2,
                "--settings-dir", "settings",
                "--no-fbss",
                "--iq-gain", 2.0,
                "--output-dir", Path("output"),
            ],
        )

    def test_workbench_passes_kebab_case_domain_to_grid_tool(self):
        data_path = Path("input.h5")
        with (
            patch("tools.code.comparison_workbench.choice", side_effect=["file", "rf", "cpu"]),
            patch("tools.code.comparison_workbench.path_input", return_value=data_path),
            patch("shared_core.data.inspect_h5", return_value={"n": 1}),
            patch("tools.code.comparison_workbench.number", return_value=1),
            patch("tools.code.comparison_workbench.ask", return_value=""),
            patch("tools.code.rebeamform_invivo_grid.main") as scan_main,
        ):
            comparison_workbench._run_grid_scan()

        self.assertEqual(
            scan_main.call_args.args[0],
            ["--data", str(data_path), "--frame", "1", "--signal-domain", "rf", "--device", "cpu"],
        )

    def test_menu_native_tools_dispatch_to_their_entry_modules(self):
        for script, module in (
            ("run_wizard.py", "tools.code.run_wizard"),
            ("run_ablation.py", "tools.code.run_ablation"),
        ):
            with self.subTest(script=script), patch(f"{module}.main") as main:
                run_registered_tool(script)
                main.assert_called_once_with()

    def test_tool_menu_rejects_non_decimal_digit(self):
        with (
            patch("builtins.input", side_effect=["²", "q"]),
            patch("builtins.print"),
            patch("tools.tools.emit") as emit,
        ):
            tool_menu()
        emit.assert_called_once_with(None, "warning", "Invalid selection. Try again.")

    def test_tool_subprocess_streams_utf8_on_windows(self):
        with patch("tools.shared.run_output.emit") as emit:
            code = run_process([sys.executable, "-c", "print('测试')"], None, None)
        self.assertEqual(code, 0)
        emit.assert_called_once_with(None, "progress", "测试")

    def test_wizard_enables_evaluation_only_with_display_and_picmus_gt(self):
        self.assertTrue(evaluation_enabled(True, True))
        self.assertFalse(evaluation_enabled(True, False))
        self.assertFalse(evaluation_enabled(False, True))
        self.assertFalse(evaluation_enabled(False, False))

    def test_ablation_uses_only_flattened_method_outputs(self):
        scene_dir = Path("run") / "scene"
        self.assertEqual(
            method_output_path(scene_dir, "das", "npy"),
            scene_dir / "das.npy",
        )

    def test_wizard_rejects_unsupported_configured_choices(self):
        choices = [("rect", "rectangular"), ("hann", "Hann")]
        self.assertEqual(configured_choice_index(choices, "hann", "params.window"), 1)
        with self.assertRaisesRegex(ValueError, "params.window.*不受支持"):
            configured_choice_index(choices, "old_window", "params.window")
        with self.assertRaisesRegex(ValueError, "das.aperture_mode.*不受支持"):
            ask_algorithm_param("das", "aperture_mode", "unsupported")
        with self.assertRaisesRegex(ValueError, "config.algorithms"):
            ask_multi_choice("algorithms", list(ALGORITHMS.items()), ["das", "unknown"])
        with (
            patch("tools.shared.interactive.read_line", side_effect=["das,das", "das"]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(
                ask_multi_choice("algorithms", list(ALGORITHMS.items()), ["das"]),
                ["das"],
            )

    def test_wizard_numeric_parameter_types_follow_algorithm_cli(self):
        with patch("tools.code.run_wizard.ask_text", return_value="0.5"):
            self.assertEqual(ask_algorithm_param("mv", "mv_dl", 0), 0.5)
        with (
            patch("tools.code.run_wizard.ask_text", side_effect=["1.5", "3"]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(ask_algorithm_param("esbmv", "num_eig", 0.0), 3)

    def test_wizard_accepts_nullable_gcf_defaults_and_single_angle_index(self):
        with patch("tools.code.run_wizard.ask_text", return_value=""):
            self.assertIsNone(ask_algorithm_param("gcfmv", "tx_subarray_ratio", None))
            self.assertIsNone(ask_algorithm_param("gcfmv", "gcf_tx_low_bins", None))
        self.assertEqual(validate_select_angles("0,"), "0,")
        for malformed in ("0,,", ",", "0,1,"):
            with self.subTest(value=malformed), self.assertRaises(ValueError):
                validate_select_angles(malformed)

    def test_wizard_reusable_scene_id_tracks_effective_configuration(self):
        config = {
            "algorithms": ["das"],
            "scenes": [{"id": "old-id", "h5_path": "data/input.h5", "sample_idx": 0}],
            "params": {"select_angles": "1", "f_number": 1.5},
            "algorithm_params": {"das": {"aperture_mode": "discrete"}},
        }
        first = reusable_scene_id(config)
        config["scenes"][0]["id"] = "new-id"
        self.assertEqual(first, reusable_scene_id(config))
        config["params"]["f_number"] = 2.0
        self.assertNotEqual(first, reusable_scene_id(config))

    def test_scene_rejects_truncated_ground_truth(self):
        with tempfile.TemporaryDirectory() as directory:
            h5_path = Path(directory) / "input.h5"
            with h5py.File(h5_path, "w") as handle:
                handle["h5_schema_version"] = 3
                handle.create_dataset("iq_i", data=np.zeros((2, 1, 1, 1)))
                handle.create_dataset("mv_iq_db", data=np.zeros((1, 1, 2, 2)))
                handle.create_dataset("config_yaml", data=yaml.safe_dump({
                    "generation": {
                        "ground_truth": {"algorithm": "mv", "signal_domain": "iq"},
                        "reference_targets": {
                            "domain_targets": {"iq": {"mv": {"db": "/mv_iq_db"}}}
                        },
                    }
                }))
            with self.assertRaisesRegex(ValueError, "GT 样本索引超出范围"):
                scene_has_gt({"h5_path": str(h5_path), "sample_idx": 1})

    def test_rf_input_uses_declared_iq_image_reference_without_rf_reference_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.h5"
            image = np.array([[[[1.0, 0.5], [0.0, 0.25]]]], dtype=np.float32)
            with h5py.File(path, "w") as handle:
                handle["h5_schema_version"] = 3
                handle["reference_iq_db"] = image
                handle["config_yaml"] = yaml.safe_dump({"generation": {
                    "ground_truth": {"algorithm": "reference", "signal_domain": "iq", "dynamic_range_db": 60},
                    "reference_targets": {"domain_targets": {"rf": {"reference": {
                        "db": "/reference_iq_db", "kind": "image_reference", "source_domain": "iq",
                    }}}},
                }})
                np.testing.assert_array_equal(
                    ground_truth_db(handle, 0, "rf"), image[0] * 60 - 60,
                )

    def test_scene_detects_complex_reference_without_display_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            h5_path = Path(directory) / "input.h5"
            config = {
                "generation": {
                    "ground_truth": {"algorithm": "mv", "signal_domain": "iq"},
                    "reference_targets": {
                        "domain_targets": {
                            "iq": {"mv": {"signal": {"real": "/mv_iq_i", "imag": "/mv_iq_q"}}}
                        }
                    },
                }
            }
            with h5py.File(h5_path, "w") as handle:
                handle["h5_schema_version"] = 3
                handle.create_dataset("config_yaml", data=yaml.safe_dump(config))
                handle.create_dataset("mv_iq_i", data=np.zeros((1, 1, 2, 2)))
                handle.create_dataset("mv_iq_q", data=np.ones((1, 1, 2, 2)))
            self.assertTrue(scene_has_gt({"h5_path": str(h5_path), "sample_idx": 0}))

    def test_cache_signature_tracks_cli_file_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            h5_path = root / "input.h5"
            artifact_path = root / "dependency.bin"
            config = root / "model.yaml"
            h5_path.write_bytes(b"input")
            artifact_path.write_bytes(b"content")
            config.write_bytes(b"config")
            extra = ["--artifact_path", str(artifact_path), f"--eval-config={config}", "--no_fbss"]
            first = result_cache_signature(h5_path, "das", extra_args=extra)
            self.assertEqual(len(first["dependencies"]), 2)
            artifact_path.write_bytes(b"new content")
            second = result_cache_signature(h5_path, "das", extra_args=extra)
            self.assertNotEqual(first["dependencies"], second["dependencies"])

    def test_cache_signature_tracks_shared_signal_primitives(self):
        with tempfile.TemporaryDirectory() as directory:
            h5_path = Path(directory) / "input.h5"
            h5_path.write_bytes(b"input")
            before = result_cache_signature(h5_path, "das")
            path_open = Path.open
            for name in ("geometry.py", "selection.py", "signals.py", "plot_style.py", "interpolation.py"):
                def changed(path, *args, **kwargs):
                    stream = path_open(path, *args, **kwargs)
                    mode = args[0] if args else kwargs.get("mode", "r")
                    if path.name == name and path.parent.name == "shared_core" and mode == "rb":
                        with stream:
                            return io.BytesIO(stream.read() + b" changed")
                    return stream
                with self.subTest(name=name), patch.object(Path, "open", changed):
                    after = result_cache_signature(h5_path, "das")
                    self.assertNotEqual(before["sources"], after["sources"])

    def test_cache_signature_tracks_arat_and_its_das_implementation(self):
        with tempfile.TemporaryDirectory() as directory:
            h5_path = Path(directory) / "input.h5"
            h5_path.write_bytes(b"input")
            path_open = Path.open
            for method, source in (("das", "arat.py"), ("mv", "arat.py")):
                before = result_cache_signature(h5_path, method, {"aperture_mode": "arat"})

                def changed(path, *args, **kwargs):
                    stream = path_open(path, *args, **kwargs)
                    mode = args[0] if args else kwargs.get("mode", "r")
                    if path.name == source and mode == "rb":
                        with stream:
                            return io.BytesIO(stream.read() + b" changed")
                    return stream

                with self.subTest(method=method, source=source), patch.object(Path, "open", changed):
                    after = result_cache_signature(h5_path, method, {"aperture_mode": "arat"})
                    self.assertNotEqual(before["sources"], after["sources"])

    def test_ablation_refreshes_gt_after_reconstruction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = root / "scene"
            scene.mkdir()
            gt = np.array([[0.0, -30.0], [-60.0, -45.0]], dtype=np.float32)
            (root / "data").mkdir()
            np.save(root / "data" / "ground_truth.npy", np.zeros_like(gt))
            np.save(scene / "comparison.npy", np.stack([gt, gt - 1]))
            target = preserve_ground_truth(scene, root)
            np.testing.assert_array_equal(np.load(target), gt)
            np.save(scene / "comparison.npy", np.stack([gt - 1]))
            self.assertIsNone(preserve_ground_truth(scene, root))
            self.assertFalse(target.exists())

    def test_signal_domain_ablation_overview_does_not_share_one_gt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            outputs = []
            for index, domain in enumerate(("iq", "rf"), 1):
                scene_dir = root / domain
                scene_dir.mkdir()
                output = np.full((2, 2), -index, dtype=np.float32)
                np.save(scene_dir / "das.npy", output)
                outputs.append(output)
                rows.append(
                    {
                        "status": "ok",
                        "scene_id": domain,
                        "result_dir": str(scene_dir),
                        "parameter": "signal_domain",
                        "value": domain,
                    }
                )
            (root / "data").mkdir()
            np.save(root / "data" / "ground_truth.npy", np.zeros((2, 2), dtype=np.float32))
            save_ablation_overview(rows, root, "das", "signal_domain")
            comparison = np.load(root / "data" / "ablation_comparison.npy")
            self.assertEqual(comparison.shape, (2, 2, 2))
            np.testing.assert_array_equal(comparison, outputs)

    def test_flatten_removes_stale_ground_truth_image_after_reconstruction(self):
        with tempfile.TemporaryDirectory() as directory:
            scene = Path(directory)
            (scene / "das").mkdir()
            (scene / "individual_images").mkdir()
            (scene / "ground_truth.png").write_bytes(b"previous GT")
            flatten_ablation_result(scene, "das")
            self.assertFalse((scene / "ground_truth.png").exists())
            self.assertFalse((scene / "_flatten_backup").exists())

    def test_point_target_images_use_configured_angles(self):
        from tools.code import generate_point_target_images as tool

        scene = {"id": "sample", "h5_path": "sample.h5", "sample_idx": 0, "expected_source": "simulation"}
        meta = {"phantom_mode": "resolution_distortion", "phantom_source": "simulation"}
        with patch.object(tool, "read_sample_meta", return_value=meta), patch.object(
            tool, "load_picmus_context", return_value={"phantom": {"resolution_targets": [{}]}}
        ), patch.object(tool, "common_load_config", return_value={"params": {"select_angles": "1"}}), patch.object(
            tool, "common_prepare_beamforming_input", side_effect=RuntimeError("stop")
        ) as prepare:
            with self.assertRaisesRegex(RuntimeError, "stop"):
                tool.evaluate_scene(scene, SimpleNamespace(config="config.yaml"), "cpu", None)
        self.assertEqual(prepare.call_args.args[2], "1")

    def test_signal_domain_ablation_keeps_each_ground_truth_with_its_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for index, domain in enumerate(("iq", "rf"), 1):
                scene_dir = root / domain
                scene_dir.mkdir()
                (scene_dir / "das.png").write_bytes(b"result")
                (scene_dir / "ground_truth.png").write_bytes(domain.encode())
                rows.append(
                    {
                        "status": "ok",
                        "scene_id": domain,
                        "result_dir": str(scene_dir),
                        "parameter": "signal_domain",
                        "value": domain,
                        "index": index,
                    }
                )
            output_dir = collect_ablation_individual_images(
                rows, root, "das", "signal_domain"
            )
            self.assertEqual(
                (output_dir / "01_signal_domain_iq_ground_truth.png").read_bytes(),
                b"iq",
            )
            self.assertEqual(
                (output_dir / "02_signal_domain_rf_ground_truth.png").read_bytes(),
                b"rf",
            )

    def test_sound_speed_values_require_finite_unique_positive_values(self):
        self.assertEqual(parse_c_values("1430,1540,1620"), [1430.0, 1540.0, 1620.0])
        with self.assertRaisesRegex(ValueError, "至少需要两个取值"):
            parse_c_values("1540")
        with self.assertRaisesRegex(ValueError, "不能重复"):
            parse_c_values("1540.0001,1540.0002")
        with self.assertRaisesRegex(ValueError, "有限正数"):
            parse_c_values("-1,1540")
        with self.assertRaisesRegex(ValueError, "逗号分隔的数字"):
            parse_c_values("fast,1540")

    def test_sound_speed_metric_method_label(self):
        self.assertEqual(method_c("c=1540"), 1540.0)
        self.assertIsNone(method_c("c=invalid"))

    def test_runner_common_overrides_and_stored_gt_range(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            h5_path = root / "input.h5"
            gt = np.array([[1.0, 0.5], [0.0, 0.25]], dtype=np.float32)
            with h5py.File(h5_path, "w") as handle:
                handle["h5_schema_version"] = 3
                handle.create_dataset("iq_i", data=np.zeros((1, 1, 2, 1)))
                handle.create_dataset("x_grid", data=[-0.001, 0.001])
                handle.create_dataset("z_grid", data=[0.001, 0.002])
                handle.create_dataset("mv_iq_db", data=gt[None, None])
                handle.create_dataset("config_yaml", data=yaml.safe_dump({
                    "generation": {
                        "ground_truth": {
                            "algorithm": "mv",
                            "signal_domain": "iq",
                            "dynamic_range_db": 60,
                        },
                        "reference_targets": {
                            "domain_targets": {
                                "iq": {"mv": {"db": "/mv_iq_db"}}
                            }
                        },
                    }
                }))
            config = {
                "algorithms": ["das"], "params": {"dr": 60, "interp": "cubic", "window": "hann"},
                "scenes": [{"id": "sample", "h5_path": str(h5_path), "sample_idx": 0}],
            }
            config_path = root / "config.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            scene_dir = root / "output" / "sample"
            (scene_dir / "das").mkdir(parents=True)
            np.save(scene_dir / "das" / "das.npy", [[0.0, -10.0], [-20.0, -30.0]])
            args = argparse.Namespace(
                config=str(config_path), scene="sample", algorithms=None,
                output_root=str(root / "output"), python_exe=sys.executable,
                no_evaluate=True, no_individual_images=True, keep_existing=False,
                extra_algorithm_args=["--dr", "40", "--no_tgc", "--depth-subdivisions=3"],
            )
            def run_algorithm(*_args, **_kwargs):
                (scene_dir / "das").mkdir(exist_ok=True)
                np.save(scene_dir / "das" / "das.npy", [[0.0, -10.0], [-20.0, -30.0]])
                return SimpleNamespace(returncode=0)

            with patch("run_one.parse_args", return_value=args), patch(
                "run_one.subprocess.run", side_effect=run_algorithm
            ) as process, patch("run_one.save_comparison"):
                run_scene()
            self.assertFalse((scene_dir / "previous_runs").exists())
            command = process.call_args_list[0].args[0]
            self.assertEqual(command.count("--dr"), 1)
            self.assertEqual(float(command[command.index("--dr") + 1]), 40)
            self.assertIn("--no_tgc", command)
            self.assertEqual(command[command.index("--depth-subdivisions") + 1], "3")
            self.assertEqual(command[command.index("--interp") + 1], "cubic")
            self.assertEqual(command[command.index("--window") + 1], "hann")
            params = json.loads((scene_dir / "run_params.json").read_text(encoding="utf-8"))
            self.assertEqual(params["params"]["dr"], 40)
            self.assertFalse(params["params"]["tgc"])
            self.assertEqual(params["params"]["depth_subdivisions_by_domain"]["iq"], 3)
            comparison = np.load(scene_dir / "comparison.npy")
            np.testing.assert_array_equal(comparison[0], gt * 60 - 60)
            with patch("run_one.parse_args", return_value=args), patch(
                "run_one.subprocess.run", return_value=SimpleNamespace(returncode=0)
            ):
                with self.assertRaisesRegex(RuntimeError, "output missing"):
                    run_scene()
            self.assertFalse((scene_dir / "das" / "das.npy").exists())
            self.assertFalse((scene_dir / "previous_runs").exists())

    def test_runner_rejects_unsupported_algorithm_before_reading_scene(self):
        project_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp_dir:
            output_root = Path(temp_dir) / "output"
            args = argparse.Namespace(
                config=str(project_root / "config.yaml"),
                scene="simulation_contrast_speckle",
                algorithms="das,missing_algorithm",
                output_root=str(output_root),
                python_exe=sys.executable,
                no_evaluate=True,
                no_individual_images=True,
                keep_existing=False,
                extra_algorithm_args=[],
            )
            with patch("run_one.parse_args", return_value=args):
                with self.assertRaisesRegex(FileNotFoundError, "Algorithm module not found"):
                    run_scene()
            self.assertFalse(output_root.exists())

    def test_algorithm_entrypoints_support_direct_and_module_execution(self):
        project_root = Path(__file__).resolve().parents[1]
        child_env = os.environ.copy()
        child_env["PYTHONIOENCODING"] = "utf-8"
        algorithms = [
            "das", "mv", "ccmv", "esbmv", "gcfmv", "fdmas", "cmsaw", "template_algorithm",
        ]
        for name in algorithms:
            commands = (
                ([sys.executable, f"{name}.py", "--help"], project_root / "algorithms"),
                ([sys.executable, "-m", f"algorithms.{name}", "--help"], project_root),
            )
            for command, cwd in commands:
                with self.subTest(algorithm=name, command=command):
                    result = subprocess.run(
                        command,
                        cwd=cwd,
                        env=child_env,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn("--h5_path", result.stdout)

    def test_cache_signature_resolves_h5_relative_to_project_root(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            h5_path = root / "input.h5"
            h5_path.write_bytes(b"input")
            with patch("algorithms.shared_core.runtime.PROJECT_ROOT", root), patch(
                "algorithms.shared_core.runtime.algorithm_source_paths", return_value=()
            ):
                self.assertEqual(
                    result_cache_signature("input.h5", "das"),
                    result_cache_signature(h5_path, "das"),
                )

    def test_mv_weight_solver_matches_formula_and_handles_singular_covariance(self):
        covariance = torch.tensor(
            [[[2.0, 0.0], [0.0, 1.0]]], dtype=torch.complex64
        )
        steering = torch.ones((1, 2, 1), dtype=torch.complex64)
        expected_v = torch.linalg.solve(covariance, steering)
        expected = expected_v / (steering.mH @ expected_v + 1e-12)

        torch.testing.assert_close(
            normalized_mv_weights(covariance, steering), expected
        )
        singular = torch.zeros_like(covariance)
        result = normalized_mv_weights(singular, steering)
        self.assertTrue(torch.isfinite(result).all())
        torch.testing.assert_close(result, torch.zeros_like(result))

    def test_spatial_temporal_covariance_matches_forward_and_fbss_formulas(self):
        real = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
        x_active = torch.complex(real, real.flip(-1) / 3)
        x_subarrays = x_active.unfold(1, 3, 1).permute(0, 3, 1, 2)
        x_snapshots = x_subarrays.reshape(2, 3, x_subarrays.shape[2] * 3)
        forward = x_snapshots @ x_snapshots.mH / x_snapshots.shape[-1]

        actual_subarrays, actual_forward = spatial_temporal_covariance(
            x_active, 3, 3, False
        )
        actual_fbss_subarrays, actual_fbss = spatial_temporal_covariance(
            x_active, 3, 3, True
        )

        self.assertEqual(actual_subarrays.shape, (2, 3, 2, 3))
        torch.testing.assert_close(actual_subarrays, x_subarrays)
        torch.testing.assert_close(actual_fbss_subarrays, x_subarrays)
        torch.testing.assert_close(actual_forward, forward)
        torch.testing.assert_close(
            actual_fbss, 0.5 * (forward + forward.conj().flip(-1, -2))
        )

    def test_two_channel_aperture_windows_keep_active_channels(self):
        for window in ("tukey", "hann", "hamming", "blackman", "kaiser"):
            with self.subTest(window=window):
                np.testing.assert_array_equal(
                    aperture_window_1d(2, window, "cpu").numpy(), [1.0, 1.0]
                )
                geometry = aperture_window_from_dx(
                    torch.tensor([[[-1.0, 1.0]]]),
                    torch.tensor([[[1.0]]]),
                    window,
                )
                np.testing.assert_array_equal(geometry.numpy(), [[[1.0, 1.0]]])

    def test_dynamic_aperture_saturates_at_physical_channel_count(self):
        pitch = 0.00023
        self.assertEqual(dynamic_aperture_channel_count(pitch, 1.0, pitch, 192, True), 2)
        self.assertEqual(dynamic_aperture_channel_count(0.1, 1.0, pitch, 192, True), 192)
        self.assertEqual(dynamic_aperture_channel_count(0.1, 1.0, pitch, 192, False), 192)

    def test_cache_signature_tracks_input_and_dependency_changes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            h5_path = root / "input.h5"
            dependency = root / "weights.bin"
            h5_path.write_bytes(b"h5 input")
            dependency.write_bytes(b"content")
            params = {"weights_path": str(dependency)}

            first = result_cache_signature(h5_path, "das", params)
            self.assertEqual(first, result_cache_signature(h5_path, "das", params))
            h5_path.write_bytes(b"changed h5 input")
            second = result_cache_signature(h5_path, "das", params)
            self.assertNotEqual(first["input"], second["input"])
            dependency.write_bytes(b"changed weights")
            third = result_cache_signature(h5_path, "das", params)
            self.assertNotEqual(second["dependencies"], third["dependencies"])

    def test_clear_scene_outputs_removes_stale_results(self):
        from run_one import clear_scene_outputs

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "metrics").mkdir()
            (root / "metrics" / "summary_metrics.csv").write_text("old", encoding="utf-8")
            (root / "comparison.npy").write_bytes(b"old")
            (root / "previous_runs").mkdir()
            clear_scene_outputs(root)
            self.assertFalse((root / "metrics").exists())
            self.assertFalse((root / "comparison.npy").exists())
            self.assertTrue((root / "previous_runs").exists())
            clear_scene_outputs(root)

    def test_run_one_reuse_rejects_changed_input(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            h5_path = root / "input.h5"
            with h5py.File(h5_path, "w") as hf:
                hf["z_grid"] = [1.0, 2.0]
                hf["x_grid"] = [0.0, 1.0]
            scene = {"id": "smoke", "h5_path": str(h5_path), "sample_idx": 0}
            config = {
                "params": {},
                "algorithm_params": {"das": {}},
            }
            scene_dir = root / "scene"
            (scene_dir / "das").mkdir(parents=True)
            np.save(scene_dir / "das" / "das.npy", [[0, -5], [-10, -20]])
            from PIL import Image
            Image.new("L", (2, 2)).save(scene_dir / "das" / "das.png")
            signature = result_cache_signature(h5_path, "das", {})
            (scene_dir / "das" / "params.json").write_text(json.dumps({"method": "das", "depth_sampling": {}, "cache_signature": signature}), encoding="utf-8")
            (scene_dir / "run_params.json").write_text(
                json.dumps(
                    {
                        "scene": scene,
                        "params": merge_common_params(config),
                        "algorithm_params": {"das": {}},
                        "extra_algorithm_args": [],
                        "cache_signatures": {"das": signature},
                    }
                ),
                encoding="utf-8",
            )
            args = argparse.Namespace(extra_algorithm_args=[])

            self.assertTrue(
                can_reuse_existing(scene_dir, config, scene, "das", args)[0]
            )
            h5_path.write_bytes(b"changed input")
            self.assertFalse(
                can_reuse_existing(scene_dir, config, scene, "das", args)[0]
            )

    def test_algorithm_command_rejects_scene_overrides(self):
        from run_one import build_algorithm_cmd

        scene = {"id": "smoke", "h5_path": "input.h5", "sample_idx": 0}
        for extra in (["--h5-sample-idx", "1"], ["--h5_path=other.h5"], ["--output-d", "other"]):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "不能覆盖场景设置"):
                build_algorithm_cmd(SimpleNamespace(extra_algorithm_args=extra), {}, scene, "das", Path("out"))
        for option in ("h5_sample_idx", "output-dir", "signal_domain", "dr"):
            config = {"algorithm_params": {"das": {option: 1}}}
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, "不能覆盖场景设置"):
                build_algorithm_cmd(SimpleNamespace(extra_algorithm_args=[]), config, scene, "das", Path("out"))

    def test_runner_cache_requires_requested_envelope_and_valid_manifest(self):
        from algorithms.shared_core.runtime import merge_common_params

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            h5_path = root / "input.h5"
            with h5py.File(h5_path, "w") as hf:
                hf["z_grid"] = [1.0, 2.0]
                hf["x_grid"] = [0.0, 1.0]
            method_params = {}
            config = {"algorithm_params": {"das": method_params}}
            scene = {"id": "scene", "h5_path": str(h5_path), "sample_idx": 0}
            (root / "das").mkdir()
            np.save(root / "das" / "das.npy", [[0, -5], [-10, -20]])
            from PIL import Image
            Image.new("L", (2, 2)).save(root / "das" / "das.png")
            (root / "das" / "params.json").write_text(json.dumps({"method": "das", "depth_sampling": {}, "cache_signature": result_cache_signature(h5_path, "das", method_params)}), encoding="utf-8")
            args = argparse.Namespace(extra_algorithm_args=["--save-envelope"])
            manifest = root / "run_params.json"
            manifest.write_text(json.dumps({
                "scene": scene, "params": merge_common_params(config),
                "algorithm_params": {"das": method_params},
                "extra_algorithm_args": args.extra_algorithm_args,
                "cache_signatures": {"das": result_cache_signature(h5_path, "das", method_params)},
            }), encoding="utf-8")
            self.assertFalse(can_reuse_existing(root, config, scene, "das", args)[0])
            np.save(root / "das" / "das_envelope.npy", np.ones((2, 2)))
            self.assertTrue(can_reuse_existing(root, config, scene, "das", args)[0])
            (root / "das" / "params.json").write_text("{}", encoding="utf-8")
            self.assertFalse(can_reuse_existing(root, config, scene, "das", args)[0])
            (root / "das" / "params.json").write_text(json.dumps({"method": "das", "depth_sampling": {}, "cache_signature": result_cache_signature(h5_path, "das", method_params)}), encoding="utf-8")
            (root / "das" / "das.png").unlink()
            self.assertFalse(can_reuse_existing(root, config, scene, "das", args)[0])
            Image.new("L", (2, 2)).save(root / "das" / "das.png")
            args.extra_algorithm_args.append("--save-gt")
            manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
            manifest_data["extra_algorithm_args"] = args.extra_algorithm_args
            manifest.write_text(json.dumps(manifest_data), encoding="utf-8")
            self.assertFalse(can_reuse_existing(root, config, scene, "das", args, has_gt=True)[0])
            Image.new("L", (2, 2)).save(root / "das" / "das_comparison.png")
            self.assertTrue(can_reuse_existing(root, config, scene, "das", args, has_gt=True)[0])
            args.extra_algorithm_args.pop()
            manifest_data["extra_algorithm_args"] = args.extra_algorithm_args
            manifest.write_text(json.dumps(manifest_data), encoding="utf-8")
            np.save(root / "das" / "das_envelope.npy", np.full((2, 2), np.nan))
            self.assertFalse(can_reuse_existing(root, config, scene, "das", args)[0])
            np.save(root / "das" / "das_envelope.npy", np.ones((2, 2)))
            (root / "das" / "das.npy").write_bytes(b"broken")
            self.assertFalse(can_reuse_existing(root, config, scene, "das", args)[0])
            np.save(root / "das" / "das.npy", [[0, -5], [-10, -20]])
            manifest.write_text("[]", encoding="utf-8")
            self.assertFalse(can_reuse_existing(root, config, scene, "das", args)[0])

    def test_runner_rejects_missing_or_invalid_cmsaw_cache_arrays(self):
        from PIL import Image
        from algorithms.shared_core.runtime import merge_common_params

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            h5_path = root / "input.h5"
            with h5py.File(h5_path, "w") as hf:
                hf["z_grid"] = [1.0, 2.0]
                hf["x_grid"] = [0.0, 1.0]
            scene = {"id": "scene", "h5_path": str(h5_path), "sample_idx": 0}
            config = {"algorithm_params": {"cmsaw": {}}}
            method_dir = root / "cmsaw"
            method_dir.mkdir()
            np.save(method_dir / "cmsaw.npy", [[0, -5], [-10, -20]])
            Image.new("L", (2, 2)).save(method_dir / "cmsaw.png")
            signature = result_cache_signature(h5_path, "cmsaw", {})
            (method_dir / "params.json").write_text(json.dumps({
                "method": "cmsaw", "depth_sampling": {}, "cache_signature": signature,
            }), encoding="utf-8")
            (root / "run_params.json").write_text(json.dumps({
                "scene": scene, "params": merge_common_params(config),
                "algorithm_params": {"cmsaw": {}}, "extra_algorithm_args": [],
                "cache_signatures": {"cmsaw": signature},
            }), encoding="utf-8")
            args = argparse.Namespace(extra_algorithm_args=[])
            def reusable():
                return can_reuse_existing(root, config, scene, "cmsaw", args)[0]
            self.assertFalse(reusable())
            np.save(method_dir / "cmsaw_weight.npy", np.ones((2, 2), dtype=np.float32))
            self.assertFalse(reusable())
            np.save(method_dir / "cmsaw_subarray_length.npy", np.ones((2, 2), dtype=np.int16))
            self.assertFalse(reusable())
            np.save(method_dir / "cmsaw_subarray_length.npy", np.ones((1, 2, 2), dtype=np.int16))
            self.assertTrue(reusable())
            np.save(method_dir / "cmsaw_weight.npy", np.full((2, 2), np.nan, dtype=np.float32))
            self.assertFalse(reusable())
            np.save(method_dir / "cmsaw_weight.npy", np.ones((2, 2), dtype=np.float32))
            np.save(method_dir / "cmsaw_subarray_length.npy", np.full((1, 2, 2), -1, dtype=np.int16))
            self.assertFalse(reusable())

    def test_ablation_reuse_rejects_changed_input(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            h5_path = root / "input.h5"
            with h5py.File(h5_path, "w") as hf:
                hf["z_grid"] = [1.0, 2.0]
                hf["x_grid"] = [0.0, 1.0]
            config = {
                "algorithms": ["das"],
                "params": {
                    "select_angles": "1",
                    "f_number": 1.5,
                    "dr": 60.0,
                    "dynamic_aperture": True,
                    "tgc": True,
                    "tgc_alpha": 0.5,
                    "window": "rect",
                    "interp": "cubic",
                },
                "algorithm_params": {"das": {}},
                "scenes": [
                    {"id": "smoke", "h5_path": str(h5_path), "sample_idx": 0}
                ],
            }
            config_path = root / "config.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            scene_dir = root / "scene"
            scene_dir.mkdir()
            np.save(scene_dir / "das.npy", [[0, -5], [-10, -20]])
            (scene_dir / "params.json").write_text(
                json.dumps(
                    {
                        **config["params"],
                        "h5_path": str(h5_path.resolve()),
                        "h5_sample_idx": 0,
                        "method": "das",
                        "depth_sampling": {"configured_subdivisions": 1},
                        "cache_signature": result_cache_signature(h5_path, "das", {}),
                    }
                ),
                encoding="utf-8",
            )

            self.assertTrue(can_reuse_flat_result(config_path, scene_dir, "das"))
            h5_path.write_bytes(b"changed input")
            self.assertFalse(can_reuse_flat_result(config_path, scene_dir, "das"))

    def test_ablation_keep_existing_requires_a_matching_complete_run(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            expected = {"angles1": {"params": {"select_angles": "1"}}}
            matching = root / "ablation_20261025_120000" / "configs"
            matching.mkdir(parents=True)
            (matching / "angles1.yaml").write_text(
                yaml.safe_dump(expected["angles1"]), encoding="utf-8"
            )
            newer = root / "ablation_20261026_120000" / "configs"
            newer.mkdir(parents=True)
            (newer / "angles1.yaml").write_text(
                yaml.safe_dump({"params": {"select_angles": "all"}}),
                encoding="utf-8",
            )

            self.assertEqual(find_matching_ablation_run(root, expected), matching.parent)

            expected["angles3"] = {"params": {"select_angles": "3"}}
            self.assertIsNone(find_matching_ablation_run(root, expected))

    def test_rf_iq_time_axis_accepts_a_valid_prefix_only(self):
        full = np.arange(8, dtype=np.float64) / 20.0
        np.testing.assert_allclose(validate_time_axis(full, 5, 0.0, 20.0), full[:5])
        with self.assertRaisesRegex(ValueError, "时间轴"):
            validate_time_axis(full + 0.01, 5, 0.0, 20.0)

    def test_rf_iq_reads_independent_timing_and_only_valid_center_iq(self):
        raw_t0, raw_fs = -2e-6, 20e6
        measured_fs, measured_t0 = raw_rf_timing(raw_t0 + np.arange(32) / raw_fs, 30)
        self.assertAlmostEqual(measured_fs, raw_fs, places=6)
        self.assertEqual(measured_t0, raw_t0)
        with tempfile.TemporaryDirectory() as directory, h5py.File(Path(directory) / "iq.h5", "w") as hf:
            stored = np.full((1, 3, 16, 2), np.nan, dtype=np.float32)
            stored[0, 1, :12] = 3
            hf["iq_i"], hf["iq_q"] = stored, -stored
            hf["iq_angles"], hf["iq_length"] = [-0.2, 0.0, 0.1], [12]
            hf["iq_t0"], hf["iq_fs"] = [[0, 1e-6, 0]], 10e6
            hf["linear_scale_ref"] = [4.0]
            hf["h5_schema_version"] = 3
            inputs = {"iq": {"dtype": "float32", "normalization": "none"}}
            config = {"generation": {"storage": {"inputs": inputs}}}
            hf["config_yaml"] = yaml.safe_dump(config)
            real, imag, angle, iq_fs, iq_t0 = read_center_iq(hf, 0, 2)
            self.assertEqual(real.shape, (1, 12, 2))
            np.testing.assert_array_equal(real, 3)
            np.testing.assert_array_equal(imag, -3)
            self.assertEqual((angle, iq_fs, iq_t0), (0.0, 10e6, 1e-6))
            inputs["iq"]["normalization"] = "rms"
            hf["config_yaml"][()] = yaml.safe_dump(config)
            real, imag, *_ = read_center_iq(hf, 0, 2)
            np.testing.assert_array_equal(real, 12)
            np.testing.assert_array_equal(imag, -12)

    def test_grid_comparison_uses_physical_tgc_applied_cached_iq_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "rf.h5"
            z = np.linspace(0.01, 0.04, 5, dtype=np.float32)
            x = np.linspace(-0.001, 0.001, 3, dtype=np.float32)
            rf = np.cos(np.pi / 2 * np.arange(64, dtype=np.float32))[None, None, :, None]
            cached = np.ones((len(z), len(x)), dtype=np.float32)
            with h5py.File(path, "w") as hf:
                hf["h5_schema_version"] = 3
                hf["acquisition_id"] = np.array(["stored"], dtype=h5py.string_dtype())
                hf["x_grid"], hf["z_grid"] = x, z
                hf["c"], hf["fc"], hf["pitch"], hf["num_channels"] = 1540.0, 1e6, 0.0003, 1
                hf["rf"], hf["rf_t0"], hf["rf_length"] = rf, [[0.0]], [64]
                hf["rf_fs"], hf["rf_angles"], hf["linear_scale_ref"] = 4e6, [0.0], [4.0]
                hf["mv_iq_env"] = cached[None, None]
                hf["config_yaml"] = yaml.safe_dump({
                    "acquisition": {"fc_hz": 1e6},
                    "generation": {
                        "reconstruction_config": {"reconstruction": {
                            "f_number": 1.5, "dr": 60, "dynamic_aperture": True,
                            "tgc": True, "tgc_alpha": 0.5, "window": "rect",
                            "interp_by_domain": {"rf": "sinc", "analytic_rf": "sinc", "iq": "cubic"},
                        }, "algorithm_params": {}},
                        "storage": {"inputs": {"rf": {"dtype": "float32", "normalization": "none"}}},
                        "ground_truth": {"tgc": True, "tgc_alpha_db_cm_mhz": 0.5},
                        "input_iq": {
                            "decimation_factor": 2,
                            "source_sampling_frequency_hz": 4e6,
                            "packed_sampling_frequency_hz": 2e6,
                            "ddc": {
                                "phase_sign_q": -1,
                                "mixing_gain": 1.0,
                                "lowpass": "firwin_5_then_filtfilt",
                                "resampling": "scipy_resample_poly_kaiser_12",
                                "num_taps": 5,
                                "cutoff_hz": 0.8e6,
                            },
                            "normalization": {"mode": "none", "epsilon": 1e-12},
                        },
                    },
                })
                iq_real, iq_imag, fs, _, _ = compare_rf_iq_grid.domain_input(hf, "iq", 0)
                self.assertEqual(iq_real.shape, (1, 32, 1))
                self.assertEqual(fs, 2e6)
                self.assertTrue(np.isfinite(iq_imag).all())

            results = root / "results"
            with (
                patch.object(compare_rf_iq_grid, "build_beamformer") as beamform,
                patch.object(compare_rf_iq_grid, "run_beamformer", return_value=(
                    cached, np.zeros_like(cached), 0.0,
                )),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                compare_rf_iq_grid.main([
                    "--h5-path", str(path), "--output-dir", str(results),
                    "--iq-reference", "cached", "--domains", "rf", "--factors", "1",
                    "--interps", "nearest,cubic", "--device", "cpu",
                ])
            self.assertEqual(
                [(call.args[-2].signal_domain, call.args[-2].interp) for call in beamform.call_args_list],
                [("rf", "nearest"), ("rf", "cubic")],
            )
            with np.load(results / "data/iq_reference.npz") as reference:
                gain = 10.0 ** (z * 100.0 / 20.0)
                np.testing.assert_allclose(reference["envelope"], cached * 4.0 * gain[:, None])

    def test_ablation_values_reject_duplicates_after_normalization(self):
        with self.assertRaisesRegex(ValueError, "重复"):
            validate_values("fbss", True, [True, True])
        self.assertEqual(validate_values("fbss", True, [True, False]), [True, False])
        with self.assertRaisesRegex(ValueError, "重复"):
            validate_values("f_number", 1.5, [1, 1.0])
        with self.assertRaisesRegex(ValueError, "重复"):
            validate_values("window", "rect", ["hann", "HANN"])
        self.assertEqual(validate_values("f_number", 1.5, [1, 2]), [1, 2])

    def test_nullable_numeric_ablation_defaults_reject_booleans(self):
        with self.assertRaisesRegex(ValueError, "tx_subarray_ratio"):
            validate_values("tx_subarray_ratio", None, [True])
        with self.assertRaisesRegex(ValueError, "gcf_tx_low_bins"):
            validate_values("gcf_tx_low_bins", None, [False])

    def test_point_target_duplicate_methods_and_loadings_are_rejected(self):
        for option, values in (
            ("--methods", ("IQ MV", "IQ MV")),
            ("--loadings", ("0.1", "0.1")),
            ("--stft-bins", ("3", "3", "4")),
        ):
            with self.subTest(option=option), patch.object(
                sys, "argv", ["evaluate_point_targets.py", option, *values]
            ), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    parse_point_target_args()
                self.assertEqual(error.exception.code, 2)

    def test_tool_parsers_use_kebab_case_options(self):
        with patch(
            "sys.argv",
            [
                "evaluate_point_targets.py",
                "--h5-path", "sample.h5",
                "--sample-indices", "0", "1",
                "--stft-bins", "3", "4",
            ],
        ):
            args = parse_point_target_args()
        self.assertEqual(args.sample_indices, [0, 1])
        self.assertEqual(args.stft_bins, [3, 4])

        with patch("sys.argv", ["evaluate_point_targets.py", "--h5_path", "sample.h5"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_point_target_args()

        args = parse_rebeamform_args(
            [
                "--signal-domain", "rf",
                "--select-angles", "center",
                "--no-tgc",
                "--row-block", "2",
                "--aperture-mode", "geometry",
            ]
        )
        self.assertEqual(args.signal_domain, "rf")
        self.assertEqual(args.select_angles, "center")
        self.assertFalse(args.tgc)
        self.assertEqual(args.row_block, 2)
        self.assertEqual(args.aperture_mode, "geometry")

        for option, value in (("--signal_domain", "rf"), ("--row_block", "2")):
            with self.subTest(option=option), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_rebeamform_args([option, value])

    def test_grid_sweep_rejects_colliding_output_names_before_reconstruction(self):
        from tools.code import rebeamform_invivo_grid as grid_tool

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample = root / "sample.h5"
            sample.touch()
            output = root / "output"
            data = SimpleNamespace(sample=SimpleNamespace(
                x_grid=np.linspace(-0.01, 0.01, 9), z_grid=np.linspace(0.001, 0.02, 9),
            ))
            with (
                patch.object(grid_tool, "inspect_h5", return_value={"n": 1}),
                patch.object(grid_tool, "read_sample_meta", return_value={"phantom_source": "in_vivo"}),
                patch.object(grid_tool, "prepare_beamforming_input", return_value=data),
                patch.object(grid_tool, "run_algorithm") as run,
                self.assertRaisesRegex(FileExistsError, "网格输出目录冲突"),
            ):
                grid_tool.main(["--data", str(sample), "--output-dir", str(output), "--device", "cpu",
                                "--widths-mm", "4.0,4.00001", "--width-pixels", "5"])
            run.assert_not_called()
            self.assertFalse((output / "run_config.json").exists())

    def test_grid_sweep_can_retry_failed_reconstruction(self):
        from tools.code import rebeamform_invivo_grid as grid_tool

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample = root / "sample.h5"
            sample.touch()
            data = SimpleNamespace(sample=SimpleNamespace(
                x_grid=np.linspace(-0.01, 0.01, 9), z_grid=np.linspace(0.001, 0.02, 9), c=1540.0,
            ))
            argv = ["--data", str(sample), "--output-dir", str(root / "output"), "--device", "cpu"]
            with (
                patch.object(grid_tool, "inspect_h5", return_value={"n": 1}),
                patch.object(grid_tool, "read_sample_meta", return_value={"phantom_source": "in_vivo", "phantom_mode": "in_vivo"}),
                patch.object(grid_tool, "prepare_beamforming_input", return_value=data),
                patch.object(grid_tool, "run_algorithm", side_effect=RuntimeError("reconstruction failed")) as run,
            ):
                for _ in range(2):
                    with self.assertRaisesRegex(RuntimeError, "reconstruction failed"):
                        grid_tool.main(argv)
            self.assertEqual(run.call_count, 2)

    def test_stft_frequency_mv_matches_center_sample_with_full_spectrum(self):
        phase = 2 * np.pi * 3 * np.arange(128) / 16
        raw = np.cos(phase).astype(np.float32)[:, None]
        quadrature = np.sin(phase).astype(np.float32)[None, :, None]
        output, _ = stft_frequency_mv(
            raw, [0.], [48.], 0., 16., 3., 32., .3, 0., .01, .5, 1, "cpu",
            selected_bins=range(16), dynamic_aperture=False, interp="nearest",
            prepared_analytic=(None, quadrature),
        )
        np.testing.assert_allclose(output, [[1. + 0j]], atol=1e-6)

    def test_stft_default_bins_preserve_tone_amplitude_near_bin_center(self):
        offsets = np.arange(128) - 48
        for frequency, bounds in ((3., (.98, .99)), (3.5, (.91, .93))):
            with self.subTest(frequency=frequency):
                tone = np.exp(2j * np.pi * frequency * offsets / 16)
                output, bins = stft_frequency_mv(
                    tone.real.astype(np.float32)[:, None],
                    [0.], [48.], 0., 16., frequency, 32., .3, 0., .01, .5, 1, "cpu",
                    dynamic_aperture=False, interp="nearest",
                    prepared_analytic=(None, tone.imag.astype(np.float32)[None, :, None]),
                )
                self.assertEqual(len(bins), 3)
                self.assertTrue(bounds[0] < abs(output.item()) < bounds[1])

    def test_stft_selected_bands_measure_pulse_amplitude_against_time_domain(self):
        offsets = np.arange(128) - 48
        geometry = dict(
            x=np.array([0.], dtype=np.float32), z=np.array([48.], dtype=np.float32),
            angle=0., fs=16., c=32., pitch=.3, t0=0., loading=.01, ratio=.5,
            temporal_win=1, device="cpu", dynamic_aperture=False, interp="nearest",
        )
        for width, bounds in (
            (2.5, ((.76, .79), (.76, .79), (.95, .97))),
            (4., ((.87, .90), (.37, .40), (.87, .90))),
        ):
            with self.subTest(width=width):
                pulse = np.exp(-.5 * (offsets / width) ** 2) * np.cos(np.pi * offsets / 2)
                raw = pulse.astype(np.float32)[:, None]
                analytic = prepare_analytic_rf(raw)
                reference = rf_mv(raw, complex_weights=True, prepared_analytic=analytic, **geometry)
                np.testing.assert_allclose(reference, [[1. + 0j]], atol=1e-6)
                bands = estimate_stft_frequency_bands(raw, 16., 4., 16)
                for bins, (low, high) in zip((None, bands[6]["bins"], bands[20]["bins"]), bounds, strict=True):
                    result, _ = stft_frequency_mv(
                        raw, fc=4., selected_bins=bins, prepared_analytic=analytic, **geometry
                    )
                    self.assertTrue(low < abs(result.item() / reference.item()) < high)

    def test_rf_iq_grid_rejects_missing_reconstruction_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.h5"
            with h5py.File(path, "w") as handle:
                handle["h5_schema_version"] = 3
                handle["config_yaml"] = yaml.safe_dump({"generation": {}})
                with self.assertRaisesRegex(ValueError, "reconstruction_config"):
                    compare_rf_iq_grid.read_settings(handle)

    def test_rf_iq_grid_zero_peak_uses_floor_but_nonfinite_data_is_rejected(self):
        np.testing.assert_array_equal(
            compare_rf_iq_grid._profile_db(np.zeros(2), 0., 60.), [-60., -60.]
        )
        for values, peak in (([0.], np.nan), ([0.], np.inf), ([np.nan], 0.), ([np.inf], 1.)):
            with self.subTest(values=values, peak=peak), self.assertRaisesRegex(ValueError, "NaN/Inf"):
                compare_rf_iq_grid._profile_db(np.asarray(values), peak, 60.)

    def test_point_target_reuses_axial_profiles_and_analytic_rf(self):
        raw = np.random.default_rng(7).normal(size=(96, 4)).astype(np.float32)
        z_grid = np.array([0.0015, 0.002, 0.0025], dtype=np.float32)
        x_grids = [np.linspace(-0.001, 0.001, n, dtype=np.float32) for n in (3, 5)]
        geom = dict(c=1540.0, fs=20e6, fc=5e6, pitch=0.0003, t0=0.0, angles=[0.0], z_grid=z_grid)
        args = SimpleNamespace(axial_roi_mm=0.6, no_dynamic_aperture=True, no_fbss=False,
                               subarray_ratio=0.5, temporal_win=1, f_number=1.5,
                               interp="linear", stft_window=8, stft_bins=[1])
        analytic = prepare_analytic_rf(raw)
        for method, beam in (("Analytic RF MV", rf_mv), ("STFT-FD MV", stft_frequency_mv)):
            cache = {}
            function_name = f"tools.code.evaluate_point_targets.{beam.__name__}"
            with self.subTest(method=method), patch(function_name, wraps=beam) as mocked_beam:
                for xs in x_grids:
                    inputs = (method, raw, None, None, xs, 0.0, 0.002, geom, args, 0.01, "cpu")
                    expected = point_profiles(*inputs)
                    actual = point_profiles(*inputs, axial_cache=cache, prepared_analytic=analytic)
                    for result, reference in zip(actual, expected):
                        np.testing.assert_array_equal(result, reference)
                self.assertEqual(mocked_beam.call_count, 7)

    def test_mv_dl_sweep_reuses_geometry_and_preserves_csv_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            meta_path = root / "meta.json"
            targets = [{"x_mm": x, "z_mm": 10.0} for x in (-1.0, 1.0)]
            meta_path.write_text(json.dumps({"h5_sample_idx": 1, "resolution_targets": targets}))
            sample = SimpleNamespace(
                sample=SimpleNamespace(
                    x_grid=np.linspace(-0.003, 0.003, 7, dtype=np.float32),
                    z_grid=np.linspace(0.008, 0.012, 5, dtype=np.float32),
                    n_elem=4, pitch=0.0003, c=1540.0, fc=5e6, fs=20e6,
                ),
                selected_angles=np.array([0.0], dtype=np.float32), t0=np.array([0.0]),
                i_data=None, q_data=None,
            )
            calls = []

            def run_beamformer(beamformer, *_args):
                calls.append(beamformer.dl_factor)
                return None, None, 1.0

            metric = dict(target_response_detected=True, FWHM_lateral_mm=0.5,
                          pslr_lateral_db=-20.0, islr_lateral_db=-12.0, localization_error_mm=0.1)
            with (
                patch.object(evaluate_mv_dl_sweep, "prepare_beamforming_input", return_value=sample),
                patch.object(evaluate_mv_dl_sweep, "build_beamformer", side_effect=lambda *_: SimpleNamespace()) as build,
                patch.object(evaluate_mv_dl_sweep, "run_beamformer", side_effect=run_beamformer),
                patch.object(evaluate_mv_dl_sweep, "beamformed_image_db", return_value=None),
                patch.object(evaluate_mv_dl_sweep, "target_resolution", return_value=metric),
                patch.object(evaluate_mv_dl_sweep, "save_figure"),
            ):
                evaluate_mv_dl_sweep.main([
                    "--data", str(root / "test.h5"), "--meta", str(meta_path), "--output-dir", str(root),
                    "--dls", "0.01,0.001", "--device", "cpu",
                ])
            evaluate_mv_dl_sweep.plt.close("all")
            self.assertEqual(build.call_count, 2)
            self.assertEqual(calls, [0.01, 0.001, 0.01, 0.001])
            with (root / "metrics" / "mv_dl_target_metrics.csv").open(encoding="utf-8-sig") as handle:
                row_order = [(float(row["mv_dl"]), int(row["target_idx"])) for row in csv.DictReader(handle)]
            self.assertEqual(row_order, [(0.01, 1), (0.01, 2), (0.001, 1), (0.001, 2)])

    def test_point_target_iq_reconstruction_uses_its_own_sampling(self):
        device = torch.device("cpu")
        raw = np.zeros((96, 4), dtype=np.float32)
        iq = np.zeros((1, 40, 4), dtype=np.float32)
        geom = dict(c=1540.0, fs=20e6, fc=5e6, pitch=0.0003, channels=4,
                    t0=0.0, angles=[0.0], z_grid=np.array([0.0015, 0.002, 0.0025]))
        args = SimpleNamespace(axial_roi_mm=0.6, no_dynamic_aperture=True, no_fbss=False,
                               subarray_ratio=0.5, temporal_win=1, f_number=1.5, interp="linear")

        def build(_kind, z, x, *_rest):
            def beam(_i, _q, _angles, t0, fs):
                self.assertEqual((fs, t0), (10e6, 1e-6))
                result = np.ones((len(z), len(x)))
                return result, result
            return beam

        with patch("tools.code.evaluate_point_targets.build_beamformer", side_effect=build) as build_beam:
            point_profiles("IQ MV", raw, iq, iq, np.array([-0.001, 0.0, 0.001]),
                           0.0, 0.002, geom, args, 0.01, device, iq_timing=(10e6, 1e-6))
        for call in build_beam.call_args_list:
            self.assertEqual(call.args[7:9], (10e6, 1e-6))

    def test_saved_cache_signature_cannot_be_overridden_by_extra_params(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            h5_path = root / "input.h5"
            h5_path.write_bytes(b"input")
            args = argparse.Namespace(
                h5_path=str(h5_path), output_dir=str(root), dr=60.0, save_gt=False
            )
            input_data = SimpleNamespace(
                extent_mm=(0, 1, 1, 0), sample=SimpleNamespace(has_gt=False)
            )
            with patch("algorithms.shared_core.runtime.save_figure"):
                output = save_algorithm_result(
                    np.zeros((2, 2)), input_data, args, "das", "DAS", 0.0,
                    extra_params={"cache_signature": "stale"},
                )
            params = json.loads((output / "params.json").read_text(encoding="utf-8"))
            self.assertEqual(
                params["cache_signature"], result_cache_signature(h5_path, "das", vars(args))
            )

    def test_das_keeps_last_sample_and_zeros_out_of_range_output(self):
        angles = np.array([0.0], dtype=np.float32)
        i_data = np.zeros((1, 5, 1), dtype=np.float32)
        i_data[0, -1, 0] = 7.0
        q_data = np.zeros_like(i_data)
        for aperture in ("geometry", "centered"):
            for interpolation in (
                "nearest",
                "linear",
                "cubic",
                "catmull_rom",
                "quintic",
                "farrow",
                "sinc",
            ):
                with self.subTest(aperture=aperture, interpolation=interpolation):
                    args = argparse.Namespace(
                        signal_domain="iq", aperture_mode=aperture, dynamic_aperture=False, f_number=1.5,
                        window="rect", row_block=1, interp=interpolation,
                    )
                    with (
                        patch.object(das, "args", args, create=True),
                        patch("algorithms.shared_core.runtime.resolve_device", return_value=torch.device("cpu")),
                    ):
                        beamformer = das.DASBeamformerIQ(
                            np.array([1.5, 2.0, 2.5]), np.array([0.0]),
                            1, 1.0, 1.0, 0.0, 1.0, np.zeros(1), angles, options=args, device="cpu",
                        )
                        i_output, q_output = beamformer(
                            i_data, q_data, angles, np.zeros(1), 1.0
                        )
                    np.testing.assert_allclose(i_output[:, 0], [0.0, 7.0, 0.0], atol=1e-6)
                    np.testing.assert_allclose(q_output, 0.0, atol=1e-6)

    def test_non_comparable_ablation_skips_metric_subprocesses(self):
        for parameter in ("dr", "signal_domain"):
            with self.subTest(parameter=parameter), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                np.save(root / "ablation_comparison.npy", np.zeros((2, 2, 2)))
                rows = [{"status": "ok", "parameter": parameter, "value": 40, "index": 1}]
                with patch("tools.shared.ablation.run_process") as run:
                    result = run_ablation_evaluation(
                        rows, root, root / "input.h5", 0, "das", True, 60, "iq"
                    )
                self.assertIsNone(result)
                run.assert_not_called()
                self.assertFalse((root / "metrics").exists())

    def test_numeric_range_rejects_nonfinite_and_nonadvancing_steps(self):
        with patch("tools.code.run_ablation.ask_text", side_effect=["0", "1", "inf"]):
            with self.assertRaisesRegex(ValueError, "有限数"):
                numeric_range_values()
        with patch(
            "tools.code.run_ablation.ask_text",
            side_effect=["1e308", "1e308", "1"],
        ):
            with self.assertRaisesRegex(ValueError, "无法推进"):
                numeric_range_values()

    def test_integer_ablation_range_returns_integers_and_categorical_values_are_checked(self):
        with patch("tools.code.run_ablation.ask_text", side_effect=["1", "5", "2"]):
            self.assertEqual(numeric_range_values(integer=True), [1, 3, 5])
        with (
            patch("tools.code.run_ablation.ask_choice", return_value="range"),
            patch("tools.code.run_ablation.ask_text", side_effect=["1", "5", "2"]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            values = choose_values("temporal_win", 3)
        self.assertEqual(values, [1, 3, 5])
        self.assertTrue(all(isinstance(value, int) for value in values))
        self.assertEqual(validate_values("signal_domain", "iq", ["rf", "iq"]), ["rf", "iq"])
        self.assertFalse(should_evaluate_ablation("signal_domain", True))
        self.assertFalse(should_evaluate_ablation("dr", True))
        self.assertTrue(should_evaluate_ablation("mv_dl", True))
        self.assertFalse(should_evaluate_ablation("mv_dl", False))
        self.assertEqual(validate_available_signal_domains(["iq"], ["iq"]), ["iq"])
        with self.assertRaisesRegex(ValueError, "当前 H5 不支持 signal_domain"):
            validate_available_signal_domains(["rf", "iq"], ["iq"])
        with self.assertRaisesRegex(ValueError, "mv_axis"):
            validate_values("mv_axis", "rx", ["invalid"])

    def test_compare_rf_iq_rejects_nonfinite_continuous_arguments(self):
        for option, value in (("--mv-dl", "nan"), ("--subarray-ratio", "inf"),
                              ("--f-number", "nan"), ("--dr", "inf"),
                              ("--iq-gain", "nan")):
            with self.subTest(option=option), patch(
                "sys.argv", ["compare_rf_iq", "--h5-path", "sample.h5", "--rf-root", "raw", option, value]
            ), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                compare_rf_iq_main()

        with patch(
            "sys.argv", ["compare_rf_iq", "--h5_path", "sample.h5", "--rf-root", "raw"]
        ), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            compare_rf_iq_main()

    def test_ablation_uses_supported_domain_when_configured_iq_is_unavailable(self):
        info = {"domains": ["rf", "analytic_rf"], "default_domain": "analytic_rf"}
        base = {"params": {"signal_domain": "iq", "f_number": 1.5}}

        def through_sample_selection(steps):
            for step in steps[:4]:
                step()
            raise run_ablation.ExitCommandError

        with (
            patch.object(run_ablation, "parse_args"),
            patch.object(run_ablation, "load_base_config", return_value=base),
            patch.object(run_ablation, "choose_h5", return_value=Path("rf_only.h5")),
            patch.object(run_ablation, "choose_sample", return_value=2),
            patch.object(run_ablation, "inspect_h5", return_value=info) as inspect,
            patch.object(run_ablation, "choose_algorithm", return_value="das"),
            patch.object(run_ablation, "choose_param", return_value=("global", "f_number", 1.5, "")) as choose,
            patch.object(run_ablation, "run_steps", side_effect=through_sample_selection),
        ):
            run_ablation.main()
        inspect.assert_called_once_with(Path("rf_only.h5"), sample_idx=2)
        self.assertEqual(choose.call_args.args[0]["params"]["signal_domain"], "analytic_rf")
        self.assertEqual(base["params"]["signal_domain"], "iq")

    def test_select_angles_count_one_selects_nearest_zero(self):
        angles = np.array([-0.2, -0.05, 0.1, 0.3])
        indices, selected = parse_selected_angles(angles, "1")
        np.testing.assert_array_equal(indices, [1])
        np.testing.assert_array_equal(selected, [-0.05])

    def test_interpolation_kernels_preserve_and_clamp_endpoint_samples(self):
        i_data = torch.arange(5, dtype=torch.float32).view(5, 1)
        q_data = -i_data
        samples = torch.tensor([-1.0, 4.0, 5.0])
        expected = torch.tensor([0.0, 4.0, 4.0])

        interpolations = (
            "nearest",
            "linear",
            "cubic",
            "catmull_rom",
            "quintic",
            "farrow",
            "sinc",
        )
        for interpolation in interpolations:
            with self.subTest(interpolation=interpolation):
                i_values, q_values = interpolate_channel_samples(
                    i_data,
                    q_data,
                    samples,
                    torch.zeros_like(samples, dtype=torch.long),
                    interpolation,
                )
                torch.testing.assert_close(i_values, expected)
                torch.testing.assert_close(q_values, -expected)

    def test_wizard_accepts_single_channel_ground_truth(self):
        for gt_shape in ((1, 1, 2, 2), (1, 2, 2)):
            with (
                self.subTest(gt_shape=gt_shape),
                tempfile.TemporaryDirectory() as temp_dir,
            ):
                h5_path = Path(temp_dir) / "sample.h5"
                embedded_config = {
                    "schema_version": 3,
                    "dataset": {"id": "simulation"},
                    "generation": {
                        "reconstruction_config": {
                            "reconstruction": {},
                            "algorithm_params": {},
                            "outputs": {},
                            "storage": {},
                            "compression": {},
                        },
                        "storage": {
                            "inputs": {"iq": {"dtype": "float32", "normalization": "none"}},
                            "outputs": {"dtype": "float32"},
                        },
                        "ground_truth": {"algorithm": "mv", "signal_domain": "iq"},
                        "reference_targets": {
                            "domain_targets": {
                                "iq": {"mv": {"db": "/mv_iq_db"}}
                            }
                        },
                    },
                    "source_samples": {
                        "encoding": "root_labels",
                        "count": 1,
                        "acquisition_id_dataset": "/acquisition_id",
                        "records": [{
                            "acquisition_id": "simulation_contrast_speckle",
                            "phantom_mode": "in_vitro",
                            "phantom_source": "in_vitro",
                        }],
                    },
                }
                with h5py.File(h5_path, "w") as hf:
                    hf.create_dataset("h5_schema_version", data=3)
                    hf.create_dataset("iq_i", data=np.zeros((1, 3, 8, 4)))
                    hf.create_dataset("iq_q", data=np.zeros((1, 3, 8, 4)))
                    hf.create_dataset("acquisition_id", data=["simulation_contrast_speckle"])
                    hf.create_dataset("iq_length", data=[8])
                    hf.create_dataset("iq_t0", data=np.zeros((1, 3)))
                    hf.create_dataset("iq_angles", data=[-0.1, 0.0, 0.1])
                    hf.create_dataset("z_grid", data=[0.001, 0.002])
                    hf.create_dataset("x_grid", data=[-0.001, 0.001])
                    hf.create_dataset("iq_fs", data=20e6)
                    hf.create_dataset("c", data=1540.0)
                    hf.create_dataset("fc", data=5e6)
                    hf.create_dataset("pitch", data=0.0003)
                    hf.create_dataset("num_channels", data=4)
                    hf.create_dataset("mv_iq_db", data=np.zeros(gt_shape))
                    hf.create_dataset(
                        "config_yaml",
                        data=yaml.safe_dump(embedded_config),
                    )

                info = inspect_h5(h5_path)
                self.assertEqual(info["gt"], "有")
                self.assertEqual(info["names"], ["simulation_contrast_speckle"])
                self.assertFalse(sample_can_be_evaluated(h5_path, 0))

                with h5py.File(h5_path, "r+") as hf:
                    del hf["config_yaml"]
                    hf.create_dataset(
                        "config_yaml",
                        data=yaml.safe_dump({**embedded_config, "source_samples": [{}]}),
                    )
                with self.assertRaisesRegex(ValueError, "schema v3 来源映射"):
                    inspect_h5(h5_path)

    def test_wizard_lists_derived_domains_for_rf_input(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            h5_path = Path(temp_dir) / "rf-only.h5"
            config = {
                "schema_version": 3,
                "dataset": {"id": "rf_sample"},
                "generation": {
                    "storage": {
                        "inputs": {"rf": {"dtype": "float32", "normalization": "none"}},
                        "outputs": {"dtype": "float32"},
                    },
                    "input_iq": {"decimation_factor": 1},
                    "ground_truth": {"algorithm": "mv", "signal_domain": "rf"},
                    "reference_targets": {"domain_targets": {}},
                },
                "source_samples": {
                    "encoding": "root_labels",
                    "count": 1,
                    "acquisition_id_dataset": "/acquisition_id",
                    "phantom_mode": "in_vivo",
                    "phantom_source": "in_vivo",
                },
            }
            with h5py.File(h5_path, "w") as hf:
                hf.create_dataset("h5_schema_version", data=3)
                hf.create_dataset("config_yaml", data=yaml.safe_dump(config))
                hf.create_dataset("acquisition_id", data=["rf_sample"])
                hf.create_dataset("body_region", data=["region"])
                hf.create_dataset("rf", data=np.zeros((1, 1, 32, 4), dtype=np.float32))
                hf.create_dataset("rf_fs", data=20e6)
                hf.create_dataset("rf_angles", data=[0.0])
                hf.create_dataset("rf_t0", data=np.zeros((1, 1)))
                hf.create_dataset("rf_length", data=[32])
                hf.create_dataset("z_grid", data=[0.001, 0.002])
                hf.create_dataset("x_grid", data=[-0.001, 0.001])
                hf.create_dataset("c", data=1540.0)
                hf.create_dataset("fc", data=5e6)
                hf.create_dataset("pitch", data=0.0003)
                hf.create_dataset("num_channels", data=4)

            info = inspect_h5(h5_path)
            self.assertEqual(info["domains"], ["rf", "analytic_rf"])
            self.assertEqual(info["default_domain"], "analytic_rf")
            config["acquisition"] = {"fc_hz": 5e6}
            config["generation"]["input_iq"] = {
                "decimation_factor": 2,
                "source_sampling_frequency_hz": 20e6,
                "packed_sampling_frequency_hz": 10e6,
                "normalization": {"mode": "none", "epsilon": 1e-8},
                "ddc": {
                    "phase_sign_q": -1,
                    "mixing_gain": 1.0,
                    "lowpass": "firwin_8_then_filtfilt",
                    "resampling": "scipy_resample_poly_kaiser_12",
                    "num_taps": 8,
                    "cutoff_hz": 4e6,
                },
            }
            with h5py.File(h5_path, "r+") as hf:
                hf["config_yaml"][()] = yaml.safe_dump(config)
                hf["rf_length"][0] = 24
            self.assertNotIn("iq", inspect_h5(h5_path, sample_idx=0)["domains"])
            with h5py.File(h5_path, "r+") as hf:
                hf["rf_length"][0] = 32
            info = inspect_h5(h5_path, sample_idx=0)
            self.assertEqual(info["domains"], ["rf", "analytic_rf", "iq"])
            self.assertEqual(info["default_domain"], "iq")
            for encoding in ("root_labels", "root_labels_with_path_template"):
                config["source_samples"] = {
                    "encoding": encoding, "count": 1,
                    "acquisition_id_dataset": "/acquisition_id",
                    "phantom_mode": "in_vivo", "phantom_source": "in_vivo",
                }
                with h5py.File(h5_path, "r+") as hf:
                    hf["config_yaml"][()] = yaml.safe_dump(config)
                info = inspect_h5(h5_path)
                self.assertEqual(info["in_vivo"], [True])
                self.assertEqual(info["names"], ["rf_sample"])
            config["source_samples"]["encoding"] = "unsupported"
            with h5py.File(h5_path, "r+") as hf:
                hf["config_yaml"][()] = yaml.safe_dump(config)
            with self.assertRaisesRegex(ValueError, "encoding"):
                inspect_h5(h5_path)


class PointTargetSceneConfigTests(unittest.TestCase):
    def test_resolution_scenes_resolve_phantoms_under_picmus_root(self):
        root = Path(__file__).resolve().parents[1]
        picmus_root = root / "data" / "PICMUS"
        try:
            scenes = generate_point_target_images.load_scenes(root / "config.yaml")
        except FileNotFoundError as exc:
            self.skipTest(str(exc))
        if not picmus_root.is_dir():
            self.skipTest("PICMUS database unavailable")

        self.assertEqual(
            [scene["id"] for scene in scenes],
            [
                "simulation_resolution_distortion",
                "experiments_resolution_distortion",
            ],
        )
        expected_targets = {
            "simulation_resolution_distortion": 20,
            "experiments_resolution_distortion": 7,
        }
        expected_phantoms = {}
        for scene in scenes:
            meta = generate_point_target_images.read_sample_meta(
                scene["h5_path"], scene["sample_idx"]
            )
            expected = resolve_picmus_path(picmus_root / meta["phantom_path"]).resolve()
            expected_phantoms[scene["id"]] = expected

        for scene in scenes:
            context = generate_point_target_images.load_picmus_context(
                scene["h5_path"], scene["sample_idx"]
            )
            self.assertEqual(context["mode"], "resolution_distortion")
            self.assertEqual(context["source"], scene["expected_source"])
            self.assertEqual(
                Path(context["phantom_path"]).resolve(),
                expected_phantoms[scene["id"]],
            )
            self.assertEqual(
                len(context["phantom"]["resolution_targets"]),
                expected_targets[scene["id"]],
            )


if __name__ == "__main__":
    unittest.main()
