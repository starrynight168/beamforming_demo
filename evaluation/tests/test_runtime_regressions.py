import json
import tempfile
import unittest
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from algorithms.shared_core.beamforming import aperture_window_1d
from algorithms.shared_core.runtime import merge_common_params, result_cache_signature
from evaluation.tests.picmus_fixtures import (
    update_sample_metadata,
    write_picmus_sample,
)
from evaluation.evaluate import load_method_names
from evaluation.plot_metrics import build_page_method_colors
from run_one import (
    algorithm_params,
    can_reuse_existing,
    run_evaluation,
    select_algorithms,
    validate_algorithm_labels,
)
from tools.shared.ablation import (
    can_reuse_flat_result,
    run_ablation_evaluation,
)
from tools.code.run_wizard import build_config
from shared_core.data import inspect_h5
from shared_core.scene_config import scene_ids
from tools.shared.workflow_common import sample_can_be_evaluated


class ResultCacheTests(unittest.TestCase):
    def test_mv_variants_cache_tracks_shared_mv_implementation(self):
        with tempfile.TemporaryDirectory() as directory:
            h5_path = Path(directory) / "input.h5"
            h5_path.write_bytes(b"input")
            for algorithm in ("ccmv", "esbmv", "gcfmv", "cmsaw"):
                with self.subTest(algorithm=algorithm):
                    sources = result_cache_signature(h5_path, algorithm)["sources"]
                    self.assertTrue(any(Path(path).name == "mv.py" for path in sources))

    def test_common_boolean_params_reject_string_values(self):
        with self.assertRaisesRegex(ValueError, "dynamic_aperture must be a boolean"):
            merge_common_params({"params": {"dynamic_aperture": "false"}})

    def test_common_params_reject_unknown_fields(self):
        with self.assertRaisesRegex(ValueError, "unsupported fields"):
            merge_common_params({"params": {"f_nubmer": 1.5}})

    def test_run_one_cache_requires_matching_input_signature(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            h5_path = root / "input.h5"
            with h5py.File(h5_path, "w") as hf:
                hf["z_grid"] = [1.0, 2.0]
                hf["x_grid"] = [0.0, 1.0]
            artifact_path = root / "dependency.bin"
            artifact_path.write_bytes(b"data-v1")
            scene = {"id": "custom", "h5_path": str(h5_path), "sample_idx": 0}
            config = {
                "params": {"select_angles": "1"},
                "algorithm_params": {
                    "das": {
                        "aperture_mode": "discrete",
                        "artifact_path": str(artifact_path),
                    }
                },
            }
            method_params = algorithm_params(config, "das")
            previous = {
                "scene": scene,
                "params": merge_common_params(config),
                "algorithm_params": {"das": method_params},
                "extra_algorithm_args": [],
                "cache_signatures": {
                    "das": result_cache_signature(
                        h5_path, "das", method_params
                    )
                },
            }
            (root / "run_params.json").write_text(json.dumps(previous), encoding="utf-8")
            args = SimpleNamespace(extra_algorithm_args=[])
            (root / "das").mkdir()
            np.save(root / "das" / "das.npy", [[0, -5], [-10, -20]])
            from PIL import Image
            Image.new("L", (2, 2)).save(root / "das" / "das.png")
            record = {"method": "das", "depth_sampling": {}, "cache_signature": previous["cache_signatures"]["das"]}
            (root / "das" / "params.json").write_text(json.dumps(record), encoding="utf-8")

            self.assertTrue(
                can_reuse_existing(root, config, scene, "das", args)[0]
            )
            artifact_path.write_bytes(b"weights-v2")
            self.assertFalse(
                can_reuse_existing(root, config, scene, "das", args)[0]
            )
            previous["cache_signatures"]["das"] = result_cache_signature(
                h5_path, "das", method_params
            )
            (root / "run_params.json").write_text(json.dumps(previous), encoding="utf-8")
            record["cache_signature"] = previous["cache_signatures"]["das"]
            (root / "das" / "params.json").write_text(json.dumps(record), encoding="utf-8")
            h5_path.write_bytes(b"replacement with same path")
            self.assertFalse(
                can_reuse_existing(root, config, scene, "das", args)[0]
            )

    def test_empty_algorithm_override_does_not_fall_back_to_config(self):
        config = {"algorithms": ["das", "mv"]}
        with self.assertRaisesRegex(ValueError, "至少需要选择一个算法"):
            select_algorithms(config, "")
        self.assertEqual(select_algorithms(config, None), ["das", "mv"])

    def test_algorithm_labels_validate_before_execution_and_allow_commas(self):
        self.assertEqual(
            validate_algorithm_labels(
                {"algorithm_labels": {"das": "DAS, reference"}},
                ["das"],
                True,
            ),
            ["DAS, reference"],
        )
        with self.assertRaisesRegex(ValueError, "必须唯一"):
            validate_algorithm_labels(
                {"algorithm_labels": {"das": "same", "mv": "same"}},
                ["das", "mv"],
                True,
            )
        with self.assertRaisesRegex(ValueError, "必须唯一"):
            validate_algorithm_labels(
                {"algorithm_labels": {"das": "GT"}}, ["das"], True
            )

    def test_ablation_flat_cache_requires_algorithm_and_input_signature(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            h5_path = root / "input.h5"
            with h5py.File(h5_path, "w") as hf:
                hf["z_grid"] = [1.0, 2.0]
                hf["x_grid"] = [0.0, 1.0]
            scene = {"id": "case", "h5_path": str(h5_path), "sample_idx": 0}
            config = {
                "algorithms": ["das"],
                "params": {"select_angles": "1"},
                "algorithm_params": {"das": {"aperture_mode": "discrete"}},
                "scenes": [scene],
            }
            config_path = root / "config.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            np.save(root / "das.npy", [[0, -5], [-10, -20]])
            params = {
                **{key: value for key, value in merge_common_params(config).items()
                   if key != "depth_subdivisions_by_domain"},
                **config["algorithm_params"]["das"],
                "h5_path": str(h5_path.resolve()),
                "h5_sample_idx": 0,
                "method": "das",
                "depth_sampling": {"configured_subdivisions": 1},
                "cache_signature": result_cache_signature(
                    h5_path, "das", config["algorithm_params"]["das"]
                ),
            }
            params_path = root / "params.json"
            params_path.write_text(json.dumps(params), encoding="utf-8")

            self.assertTrue(can_reuse_flat_result(config_path, root, "das"))
            np.save(root / "das.npy", np.zeros((3, 3)))
            self.assertFalse(can_reuse_flat_result(config_path, root, "das"))
            np.save(root / "das.npy", [[0, -5], [-10, -20]])
            params.pop("cache_signature")
            params_path.write_text(json.dumps(params), encoding="utf-8")
            self.assertFalse(can_reuse_flat_result(config_path, root, "das"))


class WizardFlowTests(unittest.TestCase):
    def test_removed_evaluation_switch_is_not_silently_ignored(self):
        for value in (True, False, "false"):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "已移除"),
            ):
                scene_ids({"scenes": [{"id": "custom", "allow_evaluation": value}]})

    def test_generated_wizard_config_needs_no_evaluation_switch(self):
        path = Path("data/custom.h5")
        config, _ = build_config({}, path, 0, ["das"], {})
        self.assertEqual(scene_ids(config), ["custom_sample0"])
        self.assertNotIn("allow_evaluation", config["scenes"][0])

    def test_evaluation_commands_use_selected_h5_without_root_yaml(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            h5_path = write_picmus_sample(root)
            scene = {"id": "custom", "h5_path": str(h5_path), "sample_idx": 0}
            config = {"scenes": [scene]}
            (root / "run_params.json").write_text(
                json.dumps(
                    {
                        "algorithms": ["das"],
                        "algorithm_labels": {"das": "DAS, reference"},
                    }
                ),
                encoding="utf-8",
            )
            args = SimpleNamespace(python_exe="python")
            with patch(
                "run_one.subprocess.run", return_value=SimpleNamespace(returncode=0)
            ) as run:
                run_evaluation(
                    args, config, scene, root, root / "comparison.npy"
                )
            command = run.call_args.args[0]
            self.assertNotIn("--config", command)
            self.assertNotIn("--methods", command)
            self.assertNotIn("--method_labels", command)
            self.assertEqual(command[command.index("--h5_path") + 1], str(h5_path))
            self.assertEqual(command[command.index("--signal_domain") + 1], "iq")
            self.assertEqual(
                load_method_names(
                    SimpleNamespace(methods=None, method_labels=None),
                    str(root / "comparison.npy"),
                    2,
                    True,
                ),
                ["GT", "DAS, reference"],
            )
            data_dir = root / "data"
            data_dir.mkdir()
            np.save(data_dir / "ablation_comparison.npy", np.zeros((2, 201, 201)))
            np.save(data_dir / "ground_truth.npy", np.zeros((201, 201)))
            result_dir = root / "scene"
            result_dir.mkdir()
            np.save(result_dir / "das.npy", np.zeros((201, 201)))
            rows = [{"status": "ok", "parameter": "f_number", "value": 1.5, "index": 1}]
            rows[0]["result_dir"] = str(result_dir)
            with patch(
                "tools.shared.ablation.run_process",
                return_value=0,
            ) as run:
                run_ablation_evaluation(
                    rows, root, h5_path, 0, "das", True, 60, "iq"
                )
            command = run.call_args_list[0].args[0]
            self.assertNotIn("--config", command)
            self.assertEqual(command[command.index("--h5_path") + 1], str(h5_path))
            self.assertEqual(command[command.index("--signal_domain") + 1], "iq")

    def test_wizard_requires_valid_picmus_metadata_and_gt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = write_picmus_sample(root)
            self.assertTrue(sample_can_be_evaluated(path, 0))
            update_sample_metadata(
                path,
                id="simulation_contrast_speckle",
                phantom_mode="in_vivo",
                phantom_source="in_vivo",
            )
            self.assertFalse(sample_can_be_evaluated(path, 0))
            path = write_picmus_sample(root, has_gt=False)
            self.assertFalse(sample_can_be_evaluated(path, 0))
            update_sample_metadata(path, phantom_path="")
            with self.assertRaisesRegex(ValueError, "phantom_path"):
                sample_can_be_evaluated(path, 0)

    def test_inspect_h5_accepts_single_image_channel_with_multiple_input_angles(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "packed.h5"
            with h5py.File(path, "w") as handle:
                handle["iq_i"] = np.zeros((1, 3, 8, 4), dtype=np.float32)
                handle["iq_q"] = np.zeros((1, 3, 8, 4), dtype=np.float32)
                handle["acquisition_id"] = ["sample"]
                handle["body_region"] = ["simulation"]
                handle["iq_length"] = np.array([8], dtype=np.int32)
                handle["iq_t0"] = np.zeros((1, 3), dtype=np.float32)
                handle["h5_schema_version"] = 3
                handle["iq_angles"] = np.array([-0.2, 0.0, 0.2], dtype=np.float32)
                handle["z_grid"] = np.array([0.01, 0.02], dtype=np.float32)
                handle["x_grid"] = np.linspace(-0.01, 0.01, 5, dtype=np.float32)
                for name, value in {
                    "iq_fs": 20e6,
                    "c": 1540.0,
                    "fc": 5e6,
                    "pitch": 0.0003,
                    "num_channels": 4,
                }.items():
                    handle[name] = value
                handle["mv_iq_db"] = np.zeros((1, 1, 2, 5), dtype=np.float32)
                handle["config_yaml"] = yaml.safe_dump(
                    {
                        "dataset": {
                            "phantom_mode": "in_vitro",
                            "phantom_source": "in_vitro",
                        },
                        "generation": {
                            "storage": {
                                "inputs": {"iq": {"dtype": "float32", "normalization": "none"}},
                                "outputs": {"dtype": "float32"},
                            },
                            "ground_truth": {"algorithm": "mv", "signal_domain": "iq"},
                            "reference_targets": {
                                "domain_targets": {"iq": {"mv": {"db": "/mv_iq_db"}}}
                            },
                        },
                        "source_samples": {
                            "encoding": "root_labels",
                            "count": 1,
                            "acquisition_id_dataset": "/acquisition_id",
                            "records": [{"acquisition_id": "sample", "phantom_mode": "in_vitro"}],
                        }
                    }
                )

            info = inspect_h5(path)

        self.assertEqual(info["a"], 3)
        self.assertEqual(info["gt"], "有")


class BeamformingEdgeTests(unittest.TestCase):
    def test_two_channel_windows_keep_nonzero_aperture(self):
        for window in ("tukey", "hann", "hamming", "blackman", "kaiser"):
            values = aperture_window_1d(2, window, torch.device("cpu"))
            self.assertTrue(torch.equal(values, torch.ones_like(values)), window)

    def test_build_page_method_colors_avoids_duplicate_colors(self):
        for methods in (
            ["method A", "method B4", "method B8"],
            ["method A", "method B"],
            ["method A", "method B", "m0", "m1"],
        ):
            with self.subTest(methods=methods):
                colors = build_page_method_colors(methods)
                normalized = [color.lower() for color in colors.values()]
                self.assertEqual(len(normalized), len(set(normalized)))


if __name__ == "__main__":
    unittest.main()
