import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.evaluate import (
    build_resolution_group_rows,
    load_method_names,
    resolve_signal_domain,
)
from evaluation.context import (
    is_reference_only,
    load_picmus_context,
    picmus_distortion_z_offset_mm,
    picmus_reference_path,
    read_phantom,
    read_sample_meta,
    validate_picmus_geometry,
)
from evaluation.metrics import build_square_label_map, picmus_distortion_pass, target_resolution
from shared_core.io_utils import sha256_file
from shared_core.depth_grid import RF_IMAGING_GRID_SUBDIVISIONS
from shared_core.h5_metadata import RF_ENVELOPE_OPERATION
from shared_core.paths import resolve_picmus_path
from evaluation.evaluate import (
    main as evaluate_main,
)
from evaluation.plot_metrics import (
    build_page_method_colors,
    is_reference_method,
    method_sort_key,
    read_rows,
    save_lateral_profile_plot,
)
from evaluation.plot_metrics import (
    main as plot_main,
)
from evaluation.tests.picmus_fixtures import (
    update_sample_metadata,
    write_picmus_sample,
)






class EvaluationInputTests(unittest.TestCase):
    def test_reference_only_uses_h5_phantom_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = write_picmus_sample(root)
            self.assertFalse(is_reference_only(path, 0))
            path = write_picmus_sample(root, mode="in_vivo", source="in_vivo")
            self.assertTrue(is_reference_only(path, 0))
            update_sample_metadata(path, phantom_mode="contrast_speckle", phantom_source="invalid")
            with self.assertRaises(ValueError):
                is_reference_only(path, 0)

    def test_csv_rejects_rows_with_fields_outside_an_empty_schema(self):
        from evaluation.evaluate import write_csv

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                write_csv(Path(directory) / "report.csv", [{"unexpected": 1}], [])

    def test_picmus_path_prefers_canonical_spelling_and_requires_a_file(self):
        with tempfile.TemporaryDirectory() as directory:
            preferred = Path(directory) / "resolution_distortion.hdf5"
            alternate = Path(directory) / "resolution_distorsion.hdf5"
            alternate.touch()
            self.assertEqual(resolve_picmus_path(preferred), alternate)
            preferred.touch()
            self.assertEqual(resolve_picmus_path(alternate), preferred)
            preferred.unlink()
            alternate.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "distortion.*distorsion"):
                resolve_picmus_path(preferred)

    def test_picmus_path_resolves_mixed_directory_and_filename_spelling(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "resolution_distortion_archive" / "resolution_distortion"
            folder.mkdir(parents=True)
            mixed = folder / "resolution_distorsion_simu_phantom.hdf5"
            mixed.touch()

            self.assertEqual(resolve_picmus_path(mixed), mixed)
            self.assertEqual(resolve_picmus_path(folder / "resolution_distortion_simu_phantom.hdf5"), mixed)

    def test_distortion_geometry_rejects_unsampled_inner_windows(self):
        phantom = read_phantom(picmus_reference_path("resolution_distortion", "simulation"))
        x_mm = np.arange(-25.0, 26.0)
        z_mm = np.arange(5.5, 56.0)

        with self.assertRaisesRegex(ValueError, "distortion_inner:1"):
            validate_picmus_geometry(
                phantom, "resolution_distortion", "simulation", x_mm, z_mm, 1.8, 0.2
            )

    def test_resolution_geometry_rejects_target_windows_without_samples(self):
        targets = [
            {"x_mm": -45.0 + 5.0 * index, "z_mm": 0.0}
            for index in range(20)
        ]
        phantom = {
            "lateral_resolution_mm": 0.1,
            "axial_resolution_mm": 0.1,
            "resolution_targets": targets,
        }
        grid = np.array([-1000.0, 1000.0])

        with self.assertRaisesRegex(ValueError, "缺少 PICMUS 分辨率目标采样点"):
            validate_picmus_geometry(
                phantom,
                "resolution_distortion",
                "simulation",
                grid,
                grid,
                1.8,
                0.2,
            )

    def test_method_loader_uses_root_algorithm_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = {
                "algorithms": ["das", "mv"],
                "algorithm_labels": {"das": "DAS", "mv": "MV"},
            }
            (root / "run_params.json").write_text(json.dumps(metadata), encoding="utf-8")
            args = SimpleNamespace(methods=None, method_labels=None)
            self.assertEqual(
                load_method_names(args, str(root / "comparison.npy"), 3, True),
                ["GT", "DAS", "MV"],
            )

    def test_methods_auto_uses_run_params_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "run_params.json").write_text(
                json.dumps(
                    {
                        "algorithms": ["das", "mv"],
                        "algorithm_labels": {"das": "DAS", "mv": "MV"},
                    }
                ),
                encoding="utf-8",
            )
            args = SimpleNamespace(methods="auto", method_labels=None)
            self.assertEqual(
                load_method_names(args, str(root / "comparison.npy"), 2, False),
                ["DAS", "MV"],
            )

    def test_resolution_peak_stays_inside_target_roi(self):
        image = np.full((3, 3), -60.0)
        image[0, 0] = 0.0
        image[1, 1] = -5.0
        x_mm = np.array([0.0, 1.0, 2.0])
        z_mm = np.array([0.0, 1.0, 2.0])
        target = {"x_mm": 2.0, "z_mm": 2.0}

        resolution = target_resolution(
            image, x_mm, z_mm, target, 1.1, target_idx=1
        )
        self.assertEqual((resolution["peak_x_mm"], resolution["peak_z_mm"]), (1.0, 1.0))

    def test_overlapping_windows_cannot_become_another_target(self):
        x_mm = np.linspace(-2, 12, 141)
        z_mm = np.linspace(-2, 2, 41)
        targets = [{"x_mm": value, "z_mm": 0.0} for value in (0.0, 0.9, 10.0)]
        image = np.full((z_mm.size, x_mm.size), -40.0)
        image[20, 24] = 0.0
        image[20, 120] = -5.0
        labels = build_square_label_map(x_mm, z_mm, targets, 1.0)
        self.assertEqual(labels[20, 24], -1)
        result = target_resolution(image, x_mm, z_mm, targets[2], 1.0, target_idx=3, label_map=labels)
        self.assertAlmostEqual(result["peak_x_mm"], 10.0)
        self.assertAlmostEqual(result["localization_error_mm"], 0.0)

    def test_distortion_peak_stays_inside_target_roi(self):
        image = np.full((3, 3), -60.0)
        image[0, 0] = 0.0
        image[1, 1] = -5.0
        target_mask = np.zeros((3, 3), dtype=np.int32)
        target_mask[1:, 1:] = 1
        inside_mask = np.zeros_like(target_mask)
        inside_mask[1, 1] = 1
        self.assertEqual(
            picmus_distortion_pass(
                image,
                1,
                "simulation",
                roi_label_map=target_mask,
                inside_label_map=inside_mask,
            ),
            1.0,
        )

    def test_undetectable_target_has_na_metrics_and_fails_distortion(self):
        image = np.full((3, 3), -60.0)
        image[0, 0] = 0.0
        x_mm = np.array([0.0, 1.0, 2.0])
        z_mm = np.array([0.0, 1.0, 2.0])
        target = {"x_mm": 2.0, "z_mm": 2.0}
        target_mask = np.zeros((3, 3), dtype=np.int32)
        target_mask[1:, 1:] = 1
        inside_mask = np.zeros_like(target_mask)
        inside_mask[1, 1] = 1

        resolution = target_resolution(
            image,
            x_mm,
            z_mm,
            target,
            1.1,
            target_idx=1,
            label_map=target_mask,
        )
        self.assertFalse(resolution["target_response_detected"])
        for metric in (
            "peak_x_mm",
            "peak_z_mm",
            "FWHM_axial_mm",
            "FWHM_lateral_mm",
            "pslr_db",
            "islr_db",
            "localization_error_mm",
        ):
            self.assertTrue(np.isnan(resolution[metric]), metric)
        self.assertEqual(
            picmus_distortion_pass(
                image,
                1,
                "simulation",
                roi_label_map=target_mask,
                inside_label_map=inside_mask,
            ),
            0.0,
        )

        group = build_resolution_group_rows(
            [
                {
                    "method": "DAS",
                    "target_idx": 1,
                    **resolution,
                    "distortion_pass": 0.0,
                }
            ],
            "simulation",
            1,
            ["DAS"],
        )[0]
        self.assertEqual(group["n_targets"], 1)
        self.assertEqual(group["n_detected"], 0)
        self.assertEqual(group["target_response_detection_rate"], 0.0)
        self.assertEqual(group["distortion_pass_rate"], 0.0)

    def test_target_detection_threshold_is_six_db_over_window_median(self):
        x_mm = np.array([0.0, 1.0, 2.0])
        z_mm = np.array([0.0, 1.0, 2.0])
        target = {"x_mm": 2.0, "z_mm": 2.0}
        for peak, expected in ((-4.0, True), (-4.01, False)):
            with self.subTest(peak=peak):
                image = np.full((3, 3), -10.0)
                image[2, 2] = peak
                resolution = target_resolution(
                    image, x_mm, z_mm, target, 1.1, target_idx=1
                )
                self.assertEqual(resolution["target_response_detected"], expected)

    def test_method_labels_must_match_explicit_method_count(self):
        args = SimpleNamespace(methods="das,mv", method_labels="DAS")
        with self.assertRaisesRegex(ValueError, "method_labels.*数量"):
            load_method_names(args, "comparison.npy", n_panels=2, has_gt=True)
        args = SimpleNamespace(methods=None, method_labels="DAS")
        with self.assertRaisesRegex(ValueError, "method_labels.*必须与 --methods"):
            load_method_names(args, "comparison.npy", n_panels=2, has_gt=True)

    def test_signal_domain_resolution_never_defaults_to_iq(self):
        self.assertEqual(resolve_signal_domain(None, ["iq"]), "iq")
        self.assertEqual(resolve_signal_domain(None, ["rf"]), "rf")
        self.assertEqual(resolve_signal_domain("rf", ["iq", "rf"]), "rf")
        # 处理域可以是存储 RF 的派生域；显式值优先，不强行要求等于存储域。
        self.assertEqual(resolve_signal_domain("iq", ["rf"]), "iq")
        with self.assertRaisesRegex(ValueError, "多个.*signal_domain"):
            resolve_signal_domain(None, ["iq", "rf"])
        with self.assertRaisesRegex(ValueError, "未声明.*signal_domain"):
            resolve_signal_domain(None, [])

    def test_rf_sample_metadata_reports_rf_domain(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_picmus_sample(Path(directory), domain="rf")

            meta = read_sample_meta(path, sample_idx=0)

            self.assertEqual(meta["signal_domain"], "rf")
            self.assertEqual(meta["signal_domains"], ["rf"])
            self.assertEqual(resolve_signal_domain(None, meta["signal_domains"]), "rf")

    def test_metrics_use_target_for_requested_signal_domain(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = write_picmus_sample(root)
            with h5py.File(path, "r+") as handle:
                config = yaml.safe_load(handle["config_yaml"][()])
                targets = config["generation"]["reference_targets"]["domain_targets"]
                targets["analytic_rf"] = {"mv": {"signal": {"real": "/partial"}}}
                targets["rf"] = {"mv": {"db": "/mv_iq_db", "kind": "image_reference"}}
                handle["config_yaml"][()] = yaml.safe_dump(config)
                handle["partial"] = np.zeros((1, 1, 201, 201))

            cases = (("analytic_rf", False), ("rf", True))
            for domain, has_gt in cases:
                with self.subTest(domain=domain):
                    context = load_picmus_context(path, 0, signal_domain=domain)
                    self.assertNotIn("signal_domain", context)
                    self.assertEqual(context["meta"]["signal_domain"], "iq")
                    self.assertEqual(context["meta"]["has_gt"], has_gt)
                    comparison = root / "comparison.npy"
                    np.save(comparison, np.zeros((1 + has_gt, 201, 201)))
                    output = root / domain
                    argv = [
                        "evaluate.py", "--h5_path", str(path), "--comparison_npy", str(comparison),
                        "--signal_domain", domain, "--methods", "DAS", "--out_dir", str(output),
                    ]
                    with patch.object(sys, "argv", argv):
                        evaluate_main()
                    report = json.loads((output / "evaluation_meta.json").read_text(encoding="utf-8"))
                    self.assertEqual(report["has_gt"], has_gt)
                    self.assertEqual(report["methods"], ["GT", "DAS"] if has_gt else ["DAS"])

    def test_run_one_checks_picmus_and_gt_in_the_requested_rf_domain(self):
        import run_one

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = write_picmus_sample(root, domain="iq")
            with h5py.File(path, "r+") as handle:
                config = yaml.safe_load(handle["config_yaml"][()])
                targets = config["generation"]["reference_targets"]["domain_targets"]
                del handle["mv_iq_db"]
                handle["mv_iq_db"] = np.zeros((0, 1, 201, 201))
                handle["rf_reference"] = np.zeros((1, 1, 201, 201))
                targets["rf"] = {"mv": {"db": "/rf_reference", "kind": "image_reference"}}
                handle["config_yaml"][()] = yaml.safe_dump(config)
            scene = {"id": "requested", "h5_path": str(path), "sample_idx": 0}
            config_path = root / "scene.yaml"
            config_path.write_text(yaml.safe_dump({
                "algorithms": ["das"],
                "params": {"signal_domain": "rf"},
                "scenes": [scene],
            }), encoding="utf-8")
            args = SimpleNamespace(
                config=str(config_path), scene="requested", algorithms=None,
                output_root=str(root / "reconstruction"), python_exe=sys.executable,
                no_evaluate=False, no_individual_images=True, keep_existing=False,
                extra_algorithm_args=[],
            )
            with (
                patch.object(run_one, "parse_args", return_value=args),
                patch.object(run_one, "load_picmus_context", wraps=load_picmus_context) as context,
                patch.object(run_one, "scene_has_gt", wraps=run_one.scene_has_gt) as has_gt,
                patch.object(run_one, "run_subprocess", return_value=SimpleNamespace(returncode=1)) as process,
                self.assertRaisesRegex(RuntimeError, "Algorithm failed or output missing"),
            ):
                run_one.main()
            context.assert_called_once_with(path, 0, signal_domain="rf")
            has_gt.assert_called_once_with(scene, "rf")
            process.assert_called_once()

    def test_metrics_default_to_stored_rf_before_validating_primary_iq_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = write_picmus_sample(root, domain="rf")
            with h5py.File(path, "r+") as handle:
                config = yaml.safe_load(handle["config_yaml"][()])
                generation = config["generation"]
                generation["ground_truth"]["signal_domain"] = "iq"
                generation["reference_targets"]["domain_targets"]["iq"] = {"mv": {"db": "/truncated"}}
                handle["truncated"] = np.zeros((0, 1, 201, 201))
                handle["config_yaml"][()] = yaml.safe_dump(config)
            comparison = root / "comparison.npy"
            np.save(comparison, np.zeros((2, 201, 201)))
            output = root / "metrics"
            argv = ["evaluate.py", "--h5_path", str(path), "--comparison_npy", str(comparison),
                    "--methods", "DAS", "--out_dir", str(output)]
            with patch.object(sys, "argv", argv):
                evaluate_main()
            report = json.loads((output / "evaluation_meta.json").read_text(encoding="utf-8"))
            self.assertEqual((report["signal_domain"], report["has_gt"]), ("rf", True))

    def test_page_model_colors_distinguish_same_prefix_models(self):
        colors = build_page_method_colors(["method W4", "method W8", "method", "method8"])

        self.assertNotEqual(colors["method W4"], colors["method W8"])
        self.assertNotEqual(colors["method"], colors["method8"])

    def test_reference_methods_share_matching_and_sort_order(self):
        methods = ["FDMAS", "gcfmv", "MV", "DAS", "method"]

        self.assertEqual(
            sorted(methods, key=method_sort_key),
            ["DAS", "MV", "gcfmv", "FDMAS", "method"],
        )
        self.assertTrue(is_reference_method("F-DMAS"))
        self.assertFalse(is_reference_method("method"))

    def test_non_picmus_sample_skips_without_reading_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = write_picmus_sample(root, mode="in_vivo", source="in_vivo")
            argv = [
                "evaluate.py",
                "--h5_path",
                str(path),
                "--comparison_npy",
                str(root / "missing.npy"),
                "--out_dir",
                str(root / "metrics"),
            ]
            with patch.object(sys, "argv", argv):
                evaluate_main()
            output = root / "metrics"
            self.assertFalse(output.exists())

            output.mkdir()
            stale = ("summary_metrics.csv", "evaluation_meta.json", "standard_metrics_page2.png", "point_profile.png")
            for name in (*stale, "notes.txt"):
                (output / name).write_text("old", encoding="utf-8")
            evaluate_main(argv=argv[1:])
            self.assertTrue(all(not (output / name).exists() for name in stale))
            self.assertEqual((output / "notes.txt").read_text(encoding="utf-8"), "old")

    def test_unknown_protocol_fails_instead_of_skipping(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = write_picmus_sample(
                root, mode="unrecognized", source="unrecognized"
            )
            argv = [
                "evaluate.py",
                "--h5_path",
                str(path),
                "--comparison_npy",
                str(root / "missing.npy"),
                "--out_dir",
                str(root / "metrics"),
            ]
            with patch.object(sys, "argv", argv):
                with self.assertRaisesRegex(ValueError, "不支持的 PICMUS 模体组合"):
                    evaluate_main()
            self.assertFalse((root / "metrics").exists())

    def test_metadata_must_define_a_consistent_protocol(self):
        for mode, source in (
            ("unknown", "simulation"),
            ("contrast_speckle", "unknown"),
            ("unrecognized", "unrecognized"),
            ("", "simulation"),
            ("contrast_speckle", ""),
        ):
            with (
                self.subTest(mode=mode, source=source),
                tempfile.TemporaryDirectory() as directory,
            ):
                path = write_picmus_sample(Path(directory))
                update_sample_metadata(path, phantom_mode=mode, phantom_source=source)
                with self.assertRaisesRegex(ValueError, "不支持|缺少"):
                    load_picmus_context(path, 0)
        with tempfile.TemporaryDirectory() as directory:
            path = write_picmus_sample(
                Path(directory), mode="in_vivo", source="in_vivo"
            )
            with self.assertRaisesRegex(ValueError, "不一致"):
                load_picmus_context(
                    path,
                    0,
                    phantom_mode="contrast_speckle",
                    phantom_source="simulation",
                )

    def test_all_four_protocols_use_metadata_independent_of_sample_name(self):
        for mode in ("contrast_speckle", "resolution_distortion"):
            for source in ("simulation", "experiments"):
                with (
                    self.subTest(mode=mode, source=source),
                    tempfile.TemporaryDirectory() as directory,
                ):
                    path = write_picmus_sample(
                        Path(directory), mode=mode, source=source
                    )
                    context = load_picmus_context(path, 0)
                    self.assertEqual(
                        (context["mode"], context["source"]), (mode, source)
                    )
                    self.assertEqual(context["meta"]["sample_name"], "renamed_sample")
                    self.assertTrue(context["meta"]["has_gt"])
        for mode, source in (
            ("in_vivo", "in_vivo"),
            ("in_vitro", "in_vitro"),
            ("in_silico", "random_point_scattering"),
            ("unknown", "unknown"),
        ):
            with (
                self.subTest(mode=mode, source=source),
                tempfile.TemporaryDirectory() as directory,
            ):
                path = write_picmus_sample(Path(directory), mode=mode, source=source)
                self.assertIsNone(load_picmus_context(path, 0))

    def test_missing_phantom_never_uses_defaults_or_gt_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = write_picmus_sample(root)
            update_sample_metadata(path, phantom_path="")
            with self.assertRaisesRegex(ValueError, "缺少 phantom_path"):
                load_picmus_context(path, 0)
            update_sample_metadata(path, phantom_path=str(root / "missing.h5"))
            with self.assertRaises(FileNotFoundError):
                load_picmus_context(path, 0)
            with self.assertRaisesRegex(ValueError, "必须提供"):
                load_picmus_context(path, 0, phantom_path="none")

    def test_misspelled_resolution_protocol_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_picmus_sample(Path(directory), mode="resolution_distorsion")
            with self.assertRaisesRegex(ValueError, "不支持的 PICMUS 模体组合"):
                load_picmus_context(path, 0)

    def test_phantom_parameters_and_target_order_must_match_official_definition(self):
        for mode, dataset, operation in (
            ("contrast_speckle", "phantom_occlusionDiameter", "change"),
            ("contrast_speckle", "phantom_lateralResolution", "delete"),
            ("resolution_distortion", "phantom_xPts", "reverse"),
        ):
            with (
                self.subTest(dataset=dataset),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                path = write_picmus_sample(root, mode=mode)
                phantom = root / "modified_phantom.h5"
                shutil.copyfile(picmus_reference_path(mode, "simulation"), phantom)
                with h5py.File(phantom, "r+") as handle:
                    key = "US/US_DATASET0000/" + dataset
                    if operation == "delete":
                        del handle[key]
                    elif operation == "reverse":
                        handle[key][...] = handle[key][:][::-1]
                    else:
                        handle[key][...] = handle[key][:] * 2
                update_sample_metadata(path, phantom_path=str(phantom))
                with self.assertRaisesRegex(ValueError, "模体定义"):
                    load_picmus_context(path, 0)

    def test_grid_must_cover_complete_evaluation_regions(self):
        for mode in ("contrast_speckle", "resolution_distortion"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                path = write_picmus_sample(Path(directory), mode=mode)
                with h5py.File(path, "r+") as handle:
                    handle["x_grid"][...] = np.linspace(-0.002, 0.002, 201)
                with self.assertRaisesRegex(ValueError, "未完整覆盖"):
                    load_picmus_context(path, 0)

    def test_distortion_correction_must_keep_targets_inside_grid(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_picmus_sample(Path(directory), mode="resolution_distortion")
            with h5py.File(path, "r+") as handle:
                config = yaml.safe_load(handle["config_yaml"][()])
                config["evaluation"] = {"picmus_distortion_z_offset_mm": 100.0}
                del handle["config_yaml"]
                handle["config_yaml"] = yaml.safe_dump(config)
            with self.assertRaisesRegex(ValueError, "未完整覆盖"):
                load_picmus_context(path, 0)

    def test_bad_picmus_input_fails_before_reconstruction_or_output_creation(self):
        from run_one import main as run_main

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = write_picmus_sample(root)
            update_sample_metadata(path, phantom_path="")
            config = root / "config.yaml"
            config.write_text(
                yaml.safe_dump(
                    {
                        "algorithms": ["das"],
                        "scenes": [
                            {"id": "renamed", "h5_path": str(path), "sample_idx": 0}
                        ]
                    }
                ),
                encoding="utf-8",
            )
            args = SimpleNamespace(
                config=str(config), scene="renamed", algorithms=None,
                output_root=str(root / "output"), python_exe=sys.executable,
                no_evaluate=False, no_individual_images=True, keep_existing=False,
                extra_algorithm_args=[],
            )
            with (
                patch("run_one.parse_args", return_value=args),
                patch("run_one.subprocess.run") as process,
            ):
                with self.assertRaisesRegex(ValueError, "phantom_path"):
                    run_main()
            process.assert_not_called()
            self.assertEqual(
                sorted(p.name for p in root.iterdir()), ["config.yaml", "sample.h5"]
            )

    def test_method_loader_rejects_non_object_run_params(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            comparison = Path(directory) / "comparison.npy"
            params = comparison.parent / "run_params.json"
            params.write_text("[]", encoding="utf-8")
            args = SimpleNamespace(methods=None, method_labels=None)

            with self.assertRaisesRegex(ValueError, "顶层必须是对象"):
                load_method_names(args, str(comparison), n_panels=1, has_gt=False)

    def test_sample_metadata_rejects_non_object_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.h5"
            with h5py.File(path, "w") as handle:
                handle["h5_schema_version"] = 3
                handle.create_dataset("iq_i", data=np.zeros((1, 1, 1, 1)))
                handle.create_dataset(
                    "config_yaml",
                    data=yaml.safe_dump({
                        "dataset": [],
                        "schema_version": 3,
                        "generation": {
                            "reconstruction_config": {
                                "reconstruction": {}, "algorithm_params": {},
                                "outputs": {}, "storage": {}, "compression": {},
                            },
                            "storage": {"inputs": {"iq": {"dtype": "float32", "normalization": "none"}}},
                            "ground_truth": {"signal_domain": "iq", "algorithm": "mv"},
                            "reference_targets": {"domain_targets": {"iq": {"mv": {}}}},
                        },
                        "source_samples": {
                            "encoding": "root_labels", "count": 1,
                            "acquisition_id_dataset": "/acquisition_id", "records": [{"id": "sample"}],
                        },
                    }),
                )

            with self.assertRaisesRegex(ValueError, "dataset must be a mapping"):
                read_sample_meta(path, sample_idx=0)

    def test_sample_metadata_rejects_legacy_list_and_metadata_v2(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = write_picmus_sample(Path(directory))
            with h5py.File(path, "r+") as handle:
                config = yaml.safe_load(handle["config_yaml"][()])
                config["schema_version"] = 2
                config["source_samples"] = [{"id": "renamed_sample"}]
                del handle["config_yaml"]
                handle["config_yaml"] = yaml.safe_dump(config)
            with self.assertRaisesRegex(ValueError, "schema_version=3"):
                read_sample_meta(path, sample_idx=0)

            with h5py.File(path, "r+") as handle:
                config = yaml.safe_load(handle["config_yaml"][()])
                config["schema_version"] = 3
                del handle["config_yaml"]
                handle["config_yaml"] = yaml.safe_dump(config)
            with self.assertRaisesRegex(ValueError, "schema v3 mapping"):
                read_sample_meta(path, sample_idx=0)

    def test_sample_metadata_rejects_truncated_ground_truth(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.h5"
            sample_meta = {
                "id": "sample",
                "phantom_mode": "contrast_speckle",
                "phantom_source": "simulation",
                "phantom_path": "phantom.h5",
            }
            with h5py.File(path, "w") as handle:
                handle["h5_schema_version"] = 3
                handle["acquisition_id"] = np.array([b"sample0", b"sample1"])
                handle.create_dataset("iq_i", data=np.zeros((2, 1, 1, 1)))
                handle.create_dataset("iq_fs", data=20e6)
                handle.create_dataset("mv_iq_db", data=np.zeros((1, 1, 2, 2)))
                handle.create_dataset(
                    "config_yaml",
                    data=yaml.safe_dump({
                        "schema_version": 3,
                        "generation": {
                            "reconstruction_config": {
                                "reconstruction": {}, "algorithm_params": {},
                                "outputs": {}, "storage": {}, "compression": {},
                            },
                            "storage": {"inputs": {"iq": {"dtype": "float32", "normalization": "none"}}},
                            "ground_truth": {"signal_domain": "iq", "algorithm": "mv"},
                            "reference_targets": {"domain_targets": {"iq": {"mv": {"db": "/mv_iq_db"}}}},
                        },
                        "source_samples": {
                            "encoding": "root_labels", "count": 2,
                            "acquisition_id_dataset": "/acquisition_id",
                            "records": [sample_meta, sample_meta],
                        },
                    }),
                )
            with self.assertRaisesRegex(ValueError, "样本数必须与 acquisition_id 一致"):
                read_sample_meta(path, sample_idx=1)
            with h5py.File(path, "r+") as handle:
                del handle["mv_iq_db"]
                handle["mv_iq_db"] = 0.0
            with self.assertRaisesRegex(ValueError, "样本数必须与 acquisition_id 一致"):
                read_sample_meta(path, sample_idx=1)

    def test_sample_metadata_supports_rf_only_h5_and_rf_display_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rf_only.h5"
            config = {
                "schema_version": 3,
                "dataset": {"phantom_mode": "in_vivo", "phantom_source": "in_vivo"},
                "source_samples": {"encoding": "root_labels_with_path_template", "count": 1,
                                   "acquisition_id_dataset": "/acquisition_id",
                                   "phantom_mode": "in_vivo", "phantom_source": "in_vivo"},
                "generation": {
                    "reconstruction_config": {
                        "reconstruction": {}, "algorithm_params": {}, "outputs": {},
                        "storage": {}, "compression": {},
                    },
                    "storage": {"inputs": {"rf": {"dtype": "float32", "normalization": "none"}}},
                    "ground_truth": {"algorithm": "mv", "signal_domain": "rf"},
                    "reference_targets": {
                        "domain_targets": {"rf": {"mv": {"db": "/mv_rf_db"}}},
                        "rf_envelope_method": {
                            "operation": RF_ENVELOPE_OPERATION,
                            "non_fdmas_min_native_interval_subdivisions": RF_IMAGING_GRID_SUBDIVISIONS,
                        },
                    },
                },
            }
            with h5py.File(path, "w") as handle:
                handle["h5_schema_version"] = 3
                handle["acquisition_id"] = np.array([b"rf_sample"])
                handle["rf"] = np.zeros((1, 1, 8, 2), np.float32)
                handle["mv_rf_db"] = np.zeros((1, 1, 2, 2), np.float16)
                handle["config_yaml"] = yaml.safe_dump(config)
            meta = read_sample_meta(path, sample_idx=0)
            self.assertEqual(meta["sample_name"], "rf_sample")
            self.assertTrue(meta["has_gt"])
            self.assertIsNone(load_picmus_context(path, sample_idx=0))
            config["source_samples"]["encoding"] = "root_labels"
            with h5py.File(path, "r+") as handle:
                handle["config_yaml"][()] = yaml.safe_dump(config)
            self.assertEqual(read_sample_meta(path, sample_idx=0)["sample_name"], "rf_sample")

    def test_picmus_config_rejects_non_object_evaluation_settings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.h5"
            with h5py.File(path, "w") as handle:
                handle["h5_schema_version"] = 3
                handle.create_dataset("config_yaml", data=b"evaluation: []\n")

            with self.assertRaisesRegex(ValueError, "config_yaml.evaluation must be a mapping"):
                picmus_distortion_z_offset_mm(path, "simulation")

            with h5py.File(path, "r+") as handle:
                del handle["config_yaml"]
                handle.create_dataset(
                    "config_yaml", data=b"evaluation:\n  picmus_distortion_z_offset_mm: 1.25\n"
                )
            self.assertEqual(picmus_distortion_z_offset_mm(path, "simulation"), 1.25)

    def test_evaluation_rejects_conflicting_comparison_source_and_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            h5_path = write_picmus_sample(root)
            comparison = root / "comparison.npy"
            output = root / "metrics"
            argv = [
                "--comparison_npy", str(comparison), "--h5_path", str(h5_path),
                "--out_dir", str(output), "--methods", "DAS",
            ]
            image = np.zeros((2, 201, 201))
            np.save(comparison, image)
            scene = {"h5_path": str(h5_path), "sample_idx": 0}
            record = {
                "scene": scene,
                "params": {"signal_domain": "iq"},
                "algorithms": ["das"],
                "comparison_sha256": sha256_file(comparison),
            }
            metadata = root / "run_params.json"
            cases = (
                ("H5 路径或帧号", {"scene": {**scene, "h5_path": str(root / "other.h5")}}),
                ("H5 路径或帧号", {"scene": {**scene, "sample_idx": 99}}),
                ("信号域", {"params": {"signal_domain": "rf"}}),
                ("SHA-256", {"comparison_sha256": "wrong"}),
                ("--methods 顺序", {"algorithms": ["mv"]}),
            )
            for message, changes in cases:
                with self.subTest(changes=changes):
                    metadata.write_text(json.dumps({**record, **changes}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        evaluate_main(argv=argv)
                    self.assertFalse(output.exists())
            image[0, 100, 100] = -10.0
            np.save(comparison, image)
            metadata.write_text(json.dumps({**record, "comparison_sha256": sha256_file(comparison)}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "首个面板"):
                evaluate_main(argv=argv)
            self.assertFalse(output.exists())

    def test_evaluation_and_plotting_smoke(self):
        project_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(dir=project_root) as directory:
            root = Path(directory)
            h5_path = write_picmus_sample(root)
            comparison_path = root / "alternate.npy"
            metrics_dir = root / "metrics"
            original = root / "comparison.npy"
            np.save(original, np.zeros((2, 201, 201)))
            (root / "run_params.json").write_text(
                json.dumps({"algorithms": ["das"], "comparison_sha256": sha256_file(original)}),
                encoding="utf-8",
            )
            image = np.linspace(-50.0, -5.0, 201 * 201).reshape(201, 201)
            with h5py.File(h5_path, "r+") as handle:
                handle["mv_iq_db"][0, 0] = (image + 60.0) / 60.0
            np.save(comparison_path, np.stack((image, image - 1.0)))
            command = [
                sys.executable,
                "-m",
                "evaluation.evaluate",
                "--comparison_npy",
                str(comparison_path),
                "--h5_path",
                str(h5_path),
                "--methods",
                "candidate",
                "--out_dir",
                str(metrics_dir),
            ]
            subprocess.run(
                command,
                cwd=project_root,
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    str(project_root / "evaluation/plot_metrics.py"),
                    "--metrics_dir",
                    str(metrics_dir),
                ],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            )
            for name in (
                "summary_metrics.csv",
                "evaluation_meta.json",
                "auxiliary_metrics.png",
                "roi_targets.png",
                "cyst_profile.png",
            ):
                self.assertTrue((metrics_dir / name).is_file(), name)
            with (metrics_dir / "summary_metrics.csv").open(
                encoding="utf-8-sig"
            ) as file:
                rows = list(csv.DictReader(file))
            model_row = next(row for row in rows if row["method"] != "GT")
            self.assertEqual(float(model_row["PSNR_dB_vs_GT"]), float("inf"))
            metadata = json.loads((metrics_dir / "evaluation_meta.json").read_text())
            self.assertTrue(metadata["comparison_peak_normalized"])
            self.assertEqual(metadata["input_peak_db"], [-5.0, -6.0])
            np.testing.assert_array_equal(np.load(comparison_path), np.stack((image, image - 1.0)))
            self.assertEqual(
                metadata["comparison_npy"], comparison_path.relative_to(project_root).as_posix()
            )
            self.assertEqual(
                metadata["h5_path"], h5_path.relative_to(project_root).as_posix()
            )
            self.assertTrue(metadata["phantom_path"].startswith("data/PICMUS/"))
            self.assertEqual(metadata["sample_name"], "renamed_sample")
            self.assertEqual(metadata["evaluation_protocol"], "picmus")
            self.assertEqual(len(metadata["contrast_rois"]), 9)

    def test_resolution_scene_smoke(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            h5_path = write_picmus_sample(root, mode="resolution_distortion")
            comparison_path = root / "comparison.npy"
            metrics_dir = root / "metrics"
            (root / "run_params.json").write_text(
                json.dumps({"algorithms": ["candidate"], "algorithm_labels": {"candidate": "CANDIDATE"}}), encoding="utf-8"
            )
            with h5py.File(h5_path, "r") as handle:
                x = handle["x_grid"][:] * 1000
                z = handle["z_grid"][:] * 1000
            phantom = read_phantom(
                picmus_reference_path("resolution_distortion", "simulation")
            )
            image = np.full((len(z), len(x)), -50.0)
            for target in phantom["resolution_targets"]:
                dx = (x[None, :] - target["x_mm"]) / 0.4
                dz = (z[:, None] - target["z_mm"]) / 0.2
                image = np.maximum(image, -3.0 - 6.0 * (dx**2 + dz**2))
            with h5py.File(h5_path, "r+") as handle:
                handle["mv_iq_db"][0, 0] = (image + 60.0) / 60.0
            np.save(comparison_path, np.stack((image, image - 1.0)))
            args = SimpleNamespace(
                comparison_npy=str(comparison_path),
                methods="candidate",
                method_labels=None,
                h5_path=str(h5_path),
                h5_sample_idx=0,
                dr=60.0,
                out_dir=str(metrics_dir),
                phantom_path="auto",
                phantom_mode="auto",
                phantom_source="auto",
                fwhm_window_mm=1.8,
            )
            with patch("evaluation.evaluate.parse_args", return_value=args):
                evaluate_main()
            plot_args = SimpleNamespace(
                metrics_dir=str(metrics_dir),
                dr=None,
                repeat_references=False,
                profile_roi_index=None,
                profile_target_index=None,
            )
            with patch("evaluation.plot_metrics.parse_args", return_value=plot_args):
                plot_main()
            for name in (
                "resolution_target_metrics.csv",
                "resolution_group_metrics.csv",
                "point_profile.png",
            ):
                self.assertTrue((metrics_dir / name).is_file(), name)
            metadata = json.loads((metrics_dir / "evaluation_meta.json").read_text())
            self.assertEqual(len(metadata["resolution_targets"]), 20)
            self.assertEqual(metadata["signal_domain"], "iq")
            with (metrics_dir / "resolution_target_metrics.csv").open(
                encoding="utf-8-sig"
            ) as file:
                targets = list(csv.DictReader(file))
            self.assertEqual(len(targets), 40)
            self.assertEqual(targets[0]["target_response_detected"], "True")
            with (metrics_dir / "summary_metrics.csv").open(
                encoding="utf-8-sig"
            ) as file:
                summary = list(csv.DictReader(file))
            model_row = next(row for row in summary if row["method"] != "GT")
            self.assertEqual(float(model_row["target_response_detection_rate"]), 1.0)
            self.assertEqual(metadata["target_min_prominence_db"], 6.0)
            # 15 个采样点重采样至 150 点，-6 dB 区间分别跨 13 和 31 个间隔。
            interval = 3.5 / 149
            self.assertAlmostEqual(float(targets[0]["FWHM_axial_mm"]), 13 * interval)
            self.assertAlmostEqual(float(targets[0]["FWHM_lateral_mm"]), 31 * interval)

    def test_plot_reader_rejects_non_object_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            metrics = Path(directory)
            (metrics / "evaluation_meta.json").write_text("[]", encoding="utf-8")
            args = SimpleNamespace(
                metrics_dir=str(metrics),
                dr=None,
                repeat_references=False,
                profile_roi_index=None,
                profile_target_index=None,
            )
            with patch("evaluation.plot_metrics.parse_args", return_value=args):
                with self.assertRaisesRegex(ValueError, "evaluation_meta.json 顶层"):
                    plot_main()


class PlotOutputTests(unittest.TestCase):
    def test_plot_reader_preserves_numeric_method_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary_metrics.csv"
            path.write_text("method,SSIM_dB_vs_GT\n001,0.5\n1,0.8\n", encoding="utf-8")

            self.assertEqual(read_rows(path), [
                {"method": "001", "SSIM_dB_vs_GT": 0.5},
                {"method": "1", "SSIM_dB_vs_GT": 0.8},
            ])

    def test_missing_required_summary_metrics_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metrics = root / "metrics"
            metrics.mkdir()
            (root / "run_params.json").write_text(
                json.dumps({"algorithms": ["candidate"], "algorithm_labels": {"candidate": "CANDIDATE"}}), encoding="utf-8"
            )
            args = SimpleNamespace(
                metrics_dir=str(metrics), dr=None, repeat_references=False,
                profile_roi_index=None, profile_target_index=None,
            )
            with patch("evaluation.plot_metrics.parse_args", return_value=args):
                with self.assertRaisesRegex(FileNotFoundError, "summary_metrics.csv"):
                    plot_main()

    def test_no_ground_truth_cleans_stale_roi_plot(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metrics = root / "metrics"
            metrics.mkdir()
            h5_path = write_picmus_sample(root)
            comparison_path = root / "comparison.npy"
            np.save(comparison_path, np.zeros((1, 201, 201)))
            (root / "run_params.json").write_text(
                json.dumps({"algorithms": ["candidate"], "algorithm_labels": {"candidate": "CANDIDATE"}}), encoding="utf-8"
            )
            (metrics / "summary_metrics.csv").write_text(
                "status\nnot_applicable\n", encoding="utf-8"
            )
            roi_path = metrics / "roi_targets.png"
            roi_path.write_bytes(b"stale")
            (metrics / "evaluation_meta.json").write_text(
                json.dumps(
                    {
                        "comparison_npy": str(comparison_path),
                        "h5_path": str(h5_path),
                        "methods": ["DAS"],
                        "has_gt": False,
                    }
                ),
                encoding="utf-8",
            )
            args = SimpleNamespace(
                metrics_dir=str(metrics), dr=None, repeat_references=False,
                profile_roi_index=None, profile_target_index=None,
            )
            with patch("evaluation.plot_metrics.parse_args", return_value=args):
                plot_main()
            self.assertFalse(roi_path.exists())

    def test_profile_render_failure_keeps_published_pages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            existing = root / "point_profile.png"
            existing.write_bytes(b"previous figure")
            grid = np.linspace(-5.0, 5.0, 21)
            with (
                patch("evaluation.plot_metrics.save_figure", side_effect=OSError("render failed")),
                self.assertRaisesRegex(OSError, "render failed"),
            ):
                save_lateral_profile_plot(
                    root, np.zeros((1, 21, 21)), grid, grid, rois=[],
                    targets=[{"x_mm": 0.0, "z_mm": 0.0}], methods=["DAS"],
                )
            self.assertEqual(existing.read_bytes(), b"previous figure")

    def test_point_profile_uses_peak_inside_target_window_as_reference(self) -> None:
        from matplotlib.axes import Axes

        with tempfile.TemporaryDirectory() as directory:
            grid = np.linspace(-5.0, 5.0, 21)
            comparison = np.full((1, len(grid), len(grid)), -30.0)
            comparison[0, 10, 10] = -1.0
            comparison[0, 10, 16] = 0.0
            plotted = []
            limits = []
            original_plot = Axes.plot
            original_set_ylim = Axes.set_ylim

            def capture_plot(axis, x, y, *args, **kwargs):
                plotted.append((np.asarray(x), np.asarray(y)))
                return original_plot(axis, x, y, *args, **kwargs)

            def capture_ylim(axis, *args, **kwargs):
                limits.append(args)
                return original_set_ylim(axis, *args, **kwargs)

            with patch.object(Axes, "plot", new=capture_plot), patch.object(
                Axes, "set_ylim", new=capture_ylim
            ):
                save_lateral_profile_plot(
                    directory,
                    comparison,
                    grid,
                    grid,
                    rois=[],
                    targets=[{"x_mm": 0.0, "z_mm": 0.0}],
                    methods=["DAS"],
                )

            offsets, profile = plotted[0]
            self.assertAlmostEqual(profile[np.flatnonzero(offsets == 0.0)[0]], 0.0)
            self.assertAlmostEqual(profile[np.flatnonzero(offsets == 3.0)[0]], 1.0)
            self.assertEqual(limits[-1], (-60.0, 1.0))

    def test_missing_comparison_cleans_stale_profile_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metrics = root / "metrics"
            metrics.mkdir()
            (root / "run_params.json").write_text(
                json.dumps({"algorithms": ["candidate"], "algorithm_labels": {"candidate": "CANDIDATE"}}), encoding="utf-8"
            )
            (metrics / "evaluation_meta.json").write_text(
                json.dumps({"comparison_npy": "missing.npy", "h5_path": "missing.h5"}),
                encoding="utf-8",
            )
            (metrics / "summary_metrics.csv").write_text(
                "status\nnot_applicable\n", encoding="utf-8"
            )
            stale_paths = [
                metrics / "roi_targets.png",
                metrics / "cyst_profile.png",
                metrics / "cyst_profile_page2.png",
                metrics / "point_profile.png",
                metrics / "profile_selection.json",
            ]
            for path in stale_paths:
                path.write_bytes(b"stale")
            args = SimpleNamespace(
                metrics_dir=str(metrics),
                dr=None,
                repeat_references=False,
                profile_roi_index=None,
                profile_target_index=None,
            )

            with patch("evaluation.plot_metrics.parse_args", return_value=args):
                plot_main()

            self.assertFalse(any(path.exists() for path in stale_paths))

    def test_invalid_profile_selection_preserves_existing_plots(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            existing = [
                output / "cyst_profile.png",
                output / "cyst_profile_page2.png",
                output / "point_profile.png",
            ]
            for path in existing:
                path.write_bytes(b"keep")

            with self.assertRaisesRegex(ValueError, "Cyst ROI为空"):
                save_lateral_profile_plot(
                    output,
                    np.zeros((1, 2, 2)),
                    np.array([0.0, 1.0]),
                    np.array([0.0, 1.0]),
                    rois=[],
                    targets=[],
                    methods=["DAS"],
                    profile_roi_index=1,
                )

            self.assertEqual([path.read_bytes() for path in existing], [b"keep"] * 3)

    def test_load_picmus_context_serializes_resolved_distortion_phantom_path(self):
        with tempfile.TemporaryDirectory() as directory:
            h5_path = write_picmus_sample(
                Path(directory),
                mode="resolution_distortion",
                source="simulation",
            )
            update_sample_metadata(
                h5_path,
                phantom_path="database/simulation/resolution_distortion/resolution_distortion_simu_phantom.hdf5",
            )
            context = load_picmus_context(h5_path, 0, phantom_path="auto")
        self.assertIsNotNone(context)
        self.assertTrue(Path(context["phantom_path"]).is_file())
        self.assertTrue(
            "resolution_distorsion" in context["phantom_path"]
            or "resolution_distortion" in context["phantom_path"]
        )


if __name__ == "__main__":
    unittest.main()
