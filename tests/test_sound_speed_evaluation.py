if __package__ in (None, ""):
    import sys as _project_sys
    from pathlib import Path as _project_Path

    _project_root = next(
        parent
        for parent in _project_Path(__file__).resolve().parents
        if (parent / "README.md").is_file()
    )
    _project_sys.path.insert(0, str(_project_root))

import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from tools.code import ablate_sound_speed as tool
from tools.code import compare_input_normalization as normalization_tool
from tools.code import compare_interpolation as interp_tool
from tools.shared.workflow_common import load_scenes
from evaluation.evaluate import resolve_signal_domain


class SoundSpeedEvaluationTest(unittest.TestCase):
    def test_resume_refreshes_reference_after_reconstruction(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "run"
            run.mkdir()
            scene = {"id": "scene", "h5_path": root / "input.h5", "sample_idx": 0,
                     "role": "picmus", "nominal_c": 1540.0}
            args = argparse.Namespace(config="unused", c_values="1520,1540", output_dir=root,
                                      run_dir=run, metrics=False)
            protocol = {
                "parameter": "MV sound speed c (m/s)", "c_values_mps": [1520.0, 1540.0],
                "metrics_enabled": False,
                "scenes": [{"id": "scene", "role": "picmus", "h5_path": str(scene["h5_path"]),
                            "sample_idx": 0, "nominal_c_mps": 1540.0}],
                "in_vivo_metrics": "image comparison only; no independent ground truth",
            }
            (run / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
            reference = run / "scene" / "data" / "ground_truth.npy"
            reference.parent.mkdir(parents=True)
            np.save(reference, np.ones((2, 2)))

            def run_one(_config, scene_id, output, _reuse):
                target = Path(output) / scene_id
                target.mkdir(parents=True, exist_ok=True)
                np.save(target / "comparison.npy", np.stack([np.full((2, 2), 2), np.zeros((2, 2))]))
                return 0, ["run_one.py"]

            with (patch.object(tool, "parse_args", return_value=args),
                  patch.object(tool, "load_config", return_value={"params": {}}),
                  patch.object(tool, "select_scenes", return_value=[scene]),
                  patch.object(tool.workflow, "run_one", side_effect=run_one),
                  patch.object(tool.workflow, "save_ablation_overview"),
                  patch.object(tool.workflow, "collect_ablation_individual_images"),
                  patch.object(tool, "append_run_log"),
                  patch.object(tool, "emit")):
                tool.main()
            np.testing.assert_array_equal(np.load(reference), np.full((2, 2), 2))

    def test_failed_sweeps_report_failure_and_keep_summary(self):
        for module, prefix in ((tool, "ablation_"), (interp_tool, "matrix_")):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                scene = {"id": "scene", "h5_path": root / "input.h5", "sample_idx": 0,
                         "role": "generic", "nominal_c": 1540.0}
                args = argparse.Namespace(config="unused", c_values="1520,1540", output_dir=root,
                                          run_dir=None, metrics=False, algorithm="mv", domains="iq",
                                          interps="linear,sinc")
                with (patch.object(module, "parse_args", return_value=args),
                      patch.object(module, "load_config", return_value={"params": {}}),
                      patch.object(module, "select_scenes", return_value=[scene]),
                      patch.object(module.workflow, "run_one", return_value=(7, ["run_one.py"])),
                      patch.object(module.workflow, "save_ablation_overview"),
                      patch.object(module.workflow, "collect_ablation_individual_images"),
                      patch.object(module, "append_run_log"),
                      patch.object(module, "emit") as emit):
                    with self.assertRaisesRegex(RuntimeError, "任务失败"):
                        module.main()
                self.assertTrue(any(call.args[1] == "error" for call in emit.call_args_list))
                self.assertFalse(any(call.args[1] == "done" for call in emit.call_args_list))
                summary = next(root.glob(f"{prefix}*")) / "metrics" / "all_scene_runs.csv"
                with summary.open(encoding="utf-8-sig", newline="") as stream:
                    self.assertEqual([row["status"] for row in csv.DictReader(stream)],
                                     ["failed(7)", "failed(7)"])

    def test_signal_domain_resolution(self):
        self.assertEqual(resolve_signal_domain(None, ["rf"]), "rf")
        self.assertEqual(resolve_signal_domain("iq", ["rf"]), "iq")
        with self.assertRaises(ValueError):
            resolve_signal_domain(None, ["rf", "iq"])
        with self.assertRaises(ValueError):
            resolve_signal_domain(None, [])

    def test_metrics_passes_configured_signal_domain_to_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene = {"id": "test", "h5_path": root / "input.h5", "sample_idx": 0,
                     "role": "picmus", "nominal_c": 1540.0}
            args = argparse.Namespace(config="unused", c_values="1520,1540", output_dir=root,
                                      run_dir=None, metrics=True)
            config = {"params": {"signal_domain": "rf", "dr": 55}}

            def overview(_rows, scene_root, *_):
                data = scene_root / "data"
                data.mkdir(parents=True, exist_ok=True)
                np.save(data / "ablation_comparison.npy", np.zeros((2, 2, 2)))

            with (patch.object(tool, "parse_args", return_value=args),
                  patch.object(tool, "load_config", return_value=config),
                  patch.object(tool, "select_scenes", return_value=[scene]),
                  patch.object(tool.workflow, "run_one", return_value=(0, None)),
                  patch.object(tool.workflow, "preserve_ground_truth"),
                  patch.object(tool.workflow, "flatten_ablation_result"),
                  patch.object(tool.workflow, "save_ablation_overview", side_effect=overview),
                  patch.object(tool.workflow, "collect_ablation_individual_images"),
                  patch.object(tool.workflow, "method_output_path", return_value=Path(__file__)),
                  patch.object(tool.workflow, "load_picmus_context", return_value={}),
                  patch.object(tool.workflow, "run_process", return_value=0) as run_process,
                  patch.object(tool, "append_run_log"),
                  patch.object(tool, "collect_metrics", return_value=None) as collect):
                tool.main()

            self.assertEqual(run_process.call_count, 2)
            [(evaluated_scene, metrics_dir)] = collect.call_args.args[0]
            self.assertEqual(evaluated_scene, scene)
            self.assertEqual(metrics_dir.name, "metrics")
            command = run_process.call_args_list[0].args[0]
            self.assertEqual(command[command.index("--signal_domain") + 1], "rf")
            self.assertEqual(command[command.index("--dr") + 1], "55.0")


class InterpolationMatrixEvaluationTest(unittest.TestCase):
    def test_matrix_omits_failed_runs_and_removes_stale_overview(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene = {"id": "scene"}
            for interp, value in (("linear", -10), ("sinc", -20)):
                result = root / "iq" / "scene" / interp_tool.workflow.value_scene_id("interp", interp)
                result.mkdir(parents=True)
                np.save(result / "mv.npy", np.full((2, 2), value))
            rows = [
                {"scenario": "scene", "signal_domain": "iq", "value": "linear", "status": "failed(7)"},
                {"scenario": "scene", "signal_domain": "iq", "value": "sinc", "status": "ok"},
            ]
            with patch.object(interp_tool, "draw_bmode", wraps=interp_tool.draw_bmode) as draw:
                outputs = interp_tool.save_scene_matrix_overviews([scene], ["iq"], ["linear", "sinc"], root, "mv", 60, rows)
            self.assertEqual(len(outputs), 1)
            self.assertEqual(draw.call_count, 1)
            np.testing.assert_array_equal(draw.call_args.args[1], np.full((2, 2), -20))
            rows[1]["status"] = "failed(7)"
            self.assertEqual(interp_tool.save_scene_matrix_overviews([scene], ["iq"], ["linear", "sinc"], root, "mv", 60, rows), [])
            self.assertFalse(outputs[0].exists())

    def test_interpolation_cli_uses_kebab_case_options(self):
        args = interp_tool.parse_args(["--output-dir", "results", "--run-dir", "run"])
        self.assertEqual(args.output_dir, "results")
        self.assertEqual(args.run_dir, "run")
        for option in ("--output_dir", "--run_dir"):
            with self.subTest(option=option), self.assertRaises(SystemExit):
                interp_tool.parse_args([option, "results"])

    def test_normalization_tool_rejects_negative_seed_before_loading_scenes(self):
        with patch.object(normalization_tool, "load_scenes") as load_scenes:
            with self.assertRaises(SystemExit):
                normalization_tool.main(["--seed", "-1"])
        load_scenes.assert_not_called()

    def test_scene_selectors_reject_duplicate_ids(self):
        scenes = [{"id": "same"}, {"id": "same"}]
        for select in (tool.select_scenes, interp_tool.select_scenes):
            with self.subTest(select=select.__module__), self.assertRaisesRegex(
                ValueError, "scene ids must be nonempty and unique"
            ):
                select({"scenes": scenes})

        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.yaml"
            config.write_text("scenes:\n  - id: same\n  - id: same\n", encoding="utf-8")
            with self.assertRaisesRegex(
                ValueError, "scene ids must be nonempty and unique"
            ):
                load_scenes(config, ["same"])

    def test_scene_sample_indices_must_be_nonnegative_integers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            h5_path = root / "missing.h5"
            config = root / "config.yaml"
            for sample_idx in (1.5, True, -1, "1"):
                with self.subTest(sample_idx=sample_idx):
                    config.write_text(
                        yaml.safe_dump({"scenes": [{
                            "id": "sample", "h5_path": str(h5_path), "sample_idx": sample_idx,
                        }]}),
                        encoding="utf-8",
                    )
                    with self.assertRaisesRegex(ValueError, "sample_idx"):
                        load_scenes(config, ["sample"])

            config.write_text(
                yaml.safe_dump({"scenes": [{
                    "id": "sample", "h5_path": str(h5_path), "sample_idx": 1,
                }]}),
                encoding="utf-8",
            )
            h5_path.touch()
            self.assertEqual(load_scenes(config, ["sample"])[0]["sample_idx"], 1)

    def test_parse_domains_and_interps_validation(self):
        self.assertEqual(
            interp_tool.parse_domains("rf,analytic_rf,iq"),
            ["rf", "analytic_rf", "iq"],
        )
        self.assertEqual(
            interp_tool.parse_interps("linear,sinc"),
            ["linear", "sinc"],
        )
        with self.assertRaises(ValueError):
            interp_tool.parse_domains("")
        with self.assertRaises(ValueError):
            interp_tool.parse_domains("unknown")
        with self.assertRaises(ValueError):
            interp_tool.parse_domains("iq,iq")
        with self.assertRaises(ValueError):
            interp_tool.parse_interps("linear")
        with self.assertRaises(ValueError):
            interp_tool.parse_interps("linear,unknown")
        with self.assertRaises(ValueError):
            interp_tool.parse_interps("linear,linear")

    def test_matrix_dispatches_signal_domains_to_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scene = {
                "id": "simulation_contrast_speckle",
                "h5_path": root / "input.h5",
                "sample_idx": 0,
                "role": "picmus",
            }
            args = argparse.Namespace(
                config="unused",
                algorithm="mv",
                domains="rf,iq",
                interps="linear,sinc",
                output_dir=root,
                run_dir=None,
                metrics=True,
            )
            config = {"params": {"signal_domain": "iq", "dr": 60}}

            def overview(_rows, scene_root, *_):
                data = scene_root / "data"
                data.mkdir(parents=True, exist_ok=True)
                np.save(data / "ablation_comparison.npy", np.zeros((2, 2, 2)))

            with (
                patch.object(interp_tool, "parse_args", return_value=args),
                patch.object(interp_tool, "load_config", return_value=config),
                patch.object(interp_tool, "select_scenes", return_value=[scene, {**scene, "id": "invivo", "role": "generic"}]),
                patch.object(
                    interp_tool.workflow, "run_one", return_value=(0, None)
                ) as run_one,
                patch.object(interp_tool.workflow, "preserve_ground_truth"),
                patch.object(interp_tool.workflow, "flatten_ablation_result"),
                patch.object(
                    interp_tool.workflow, "save_ablation_overview", side_effect=overview
                ),
                patch.object(
                    interp_tool.workflow, "collect_ablation_individual_images"
                ),
                patch.object(
                    interp_tool.workflow, "method_output_path", return_value=Path(__file__)
                ),
                patch.object(
                    interp_tool.workflow, "load_picmus_context", return_value={}
                ),
                patch.object(
                    interp_tool.workflow, "run_process", return_value=0
                ) as run_process,
                patch.object(interp_tool, "append_run_log"),
                patch.object(interp_tool, "collect_metrics", return_value=None) as collect,
            ):
                interp_tool.main()

            self.assertEqual(run_one.call_count, 8)
            self.assertEqual(collect.call_args.args[-1], {("rf", scene["id"]), ("iq", scene["id"])})
            # 2 domains x 2 commands (evaluate + plot_metrics)
            self.assertEqual(run_process.call_count, 4)
            eval_domains = [
                call.args[0][call.args[0].index("--signal_domain") + 1]
                for call in run_process.call_args_list
                if "evaluation.evaluate" in call.args[0]
            ]
            self.assertEqual(eval_domains, ["rf", "iq"])

    def test_save_interp_sweep_curve_renders_dot_plot(self):
        with tempfile.TemporaryDirectory() as temp:
            out_dir = Path(temp)
            scenes = [
                {"id": "simulation_contrast_speckle", "role": "picmus"},
                {"id": "simulation_resolution_distortion", "role": "picmus"},
            ]
            domains = ["rf", "iq"]
            interps = ["linear", "cubic", "sinc"]
            records = []
            for domain in domains:
                for idx, interp in enumerate(interps):
                    records.append(
                        {
                            "signal_domain": domain,
                            "scenario": "simulation_contrast_speckle",
                            "method": f"interp={interp}",
                            "CR_dB": str(15.0 + idx * 2.0),
                            "ROI2_CR_dB": str(18.0 + idx * 2.0),
                            "runtime_sec": str(1.0 + idx),
                        }
                    )
                    records.append(
                        {
                            "signal_domain": domain,
                            "scenario": "simulation_resolution_distortion",
                            "method": f"interp={interp}",
                            "FWHM_lateral_mm": str(0.5 - idx * 0.05),
                            "runtime_sec": str(1.0 + idx),
                        }
                    )
            path = interp_tool.save_interp_sweep_curve(
                records, scenes, domains, interps, out_dir
            )
            self.assertIsNotNone(path)
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)

    def test_select_scenes_includes_configured_generic_h5(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sim_h5 = root / "sim.h5"
            exp_h5 = root / "exp.h5"
            invivo_h5 = root / "invivo.h5"
            config = {
                "scenes": [
                    {"id": "simulation_contrast_speckle", "h5_path": str(sim_h5), "sample_idx": 0},
                    {"id": "simulation_resolution_distortion", "h5_path": str(sim_h5), "sample_idx": 1},
                    {"id": "experiments_contrast_speckle", "h5_path": str(exp_h5), "sample_idx": 0},
                    {"id": "experiments_resolution_distortion", "h5_path": str(exp_h5), "sample_idx": 1},
                    {"id": "invivo_15002", "h5_path": str(invivo_h5), "sample_idx": 0, "role": "generic"},
                ]
            }
            inspected = []

            def fake_inspect(path):
                inspected.append(Path(path))
                return {"n": 2, "domains": ["iq", "rf", "analytic_rf"]}

            with (
                patch.object(interp_tool, "inspect_h5", side_effect=fake_inspect),
                patch.object(interp_tool.common, "load_picmus_context", return_value={}),
            ):
                selected = interp_tool.select_scenes(
                    config, domains=["rf", "analytic_rf", "iq"]
                )

            self.assertEqual(
                [scene["id"] for scene in selected],
                [scene["id"] for scene in config["scenes"]],
            )
            self.assertIn(invivo_h5.resolve(), inspected)
            self.assertEqual([scene["role"] for scene in selected], ["picmus"] * 4 + ["generic"])

            with (
                patch.object(
                    interp_tool,
                    "inspect_h5",
                    return_value={"n": 2, "domains": ["iq"]},
                ),
                patch.object(interp_tool.common, "load_picmus_context", return_value={}),
            ):
                with self.assertRaises(ValueError):
                    interp_tool.select_scenes(config, domains=["rf", "iq"])

    def test_collect_metrics_keeps_roi2_cr_when_speckle_rows_follow(self):
        with tempfile.TemporaryDirectory() as temp:
            run_root = Path(temp)
            metrics_dir = run_root / "iq" / "simulation_contrast_speckle" / "metrics"
            metrics_dir.mkdir(parents=True)
            (metrics_dir / "summary_metrics.csv").write_text(
                "method,CR_dB\nMV (linear),12.3\n",
                encoding="utf-8-sig",
            )
            (metrics_dir / "contrast_roi_metrics.csv").write_text(
                "method,roi_idx,CR_dB,KS_pvalue\n"
                "MV (linear),0,4.0,\n"
                "MV (linear),1,5.0,\n"
                "MV (linear),0,,0.8\n"
                "MV (linear),1,,0.9\n",
                encoding="utf-8-sig",
            )
            scenes = [
                {
                    "id": "simulation_contrast_speckle",
                    "role": "picmus",
                    "h5_path": str(run_root / "input.h5"),
                    "sample_idx": 0,
                }
            ]
            stale_metrics = run_root / "rf" / scenes[0]["id"] / "metrics"
            stale_metrics.mkdir(parents=True)
            (stale_metrics / "summary_metrics.csv").write_text("method,CR_dB\nold,99\n", encoding="utf-8")
            _, records = interp_tool.collect_metrics(scenes, ["rf", "iq"], run_root, {("iq", scenes[0]["id"])})
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["ROI2_CR_dB"], "5.0")

    def test_empty_ablation_rerun_removes_stale_aggregate_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            metrics = root / "metrics"
            figures = root / "figures"
            metrics.mkdir()
            figures.mkdir()
            summary = metrics / "four_scene_metrics.csv"
            sound_curve = figures / "c_sweep_metrics.png"
            interp_curve = figures / "interp_sweep_metrics.png"
            pairwise = metrics / "pairwise_metrics.csv"

            summary.touch()
            sound_curve.touch()
            self.assertIsNone(tool.collect_metrics([], root))
            self.assertIsNone(tool.save_c_sweep_curve([], [], figures))
            self.assertFalse(summary.exists())
            self.assertFalse(sound_curve.exists())

            summary.touch()
            interp_curve.touch()
            pairwise.touch()
            self.assertIsNone(interp_tool.collect_metrics([], ["iq"], root, set()))
            self.assertIsNone(interp_tool.save_interp_sweep_curve([], [], ["iq"], ["linear"], figures))
            self.assertIsNone(interp_tool.write_pairwise_metrics([], root, "das", 60.0))
            for output in (summary, interp_curve, pairwise):
                self.assertFalse(output.exists(), output)


if __name__ == "__main__":
    unittest.main()
