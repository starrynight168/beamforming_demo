import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from data.check_data import (
    decode_compact_sequence,
    display_width,
    inspect_file,
    run_checks,
    shorten_text,
)
from data.pack_data import (
    BASE,
    compact_sequence_config,
    das_reference_from_iq,
    pack_dataset,
    pad_and_concat,
    process_scene,
    read_gt,
    parse_args,
    validate_grid,
)


class DataUtilityTests(unittest.TestCase):
    def test_read_gt_uses_last_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gt.h5"
            real = np.array([[[9., 9.], [9., 9.]], [[1., 0.], [0., 2.]]])
            with h5py.File(path, "w") as handle:
                handle.create_dataset(f"{BASE}/data/real", data=real)
                handle.create_dataset(f"{BASE}/data/imag", data=np.zeros_like(real))
            image, peak = read_gt(path)
            self.assertEqual(peak, 2.)
            self.assertEqual(image.shape, (1, 1, 2, 2))
            self.assertEqual(image[0, 0, 1, 1], 1.)

    def test_checker_reports_iq_shape_mismatch_without_indexing_past_q(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mismatched.h5"
            with h5py.File(path, "w") as handle:
                handle.create_dataset("iq_i", data=np.zeros((2, 1, 4, 1)))
                handle.create_dataset("iq_q", data=np.zeros((1, 1, 4, 1)))
                handle.create_dataset("iq_length", data=np.array([2, 2]))

                status, problems = run_checks(handle)

            self.assertEqual(status, "失败")
            self.assertIn("iq_i / iq_q 形状不一致", problems)

    def test_compact_sequence_round_trip(self) -> None:
        values = np.arange(12, dtype=np.int32)
        encoded = compact_sequence_config(values)

        np.testing.assert_array_equal(decode_compact_sequence(encoded), values)
        np.testing.assert_array_equal(decode_compact_sequence([1, 3]), [1, 3])
        for count in ("12", True, 12.0, 0):
            with self.subTest(count=count), self.assertRaises(ValueError):
                decode_compact_sequence(
                    {
                        "encoding": "arithmetic_sequence",
                        "start": 0,
                        "step": 1,
                        "count": count,
                    }
                )

    def test_short_text_respects_display_width(self) -> None:
        result = shorten_text("数据" * 80, limit=24)

        self.assertLessEqual(display_width(result), 24)
        self.assertTrue(result.endswith(" ..."))

    def test_grid_requires_finite_increasing_coordinates(self) -> None:
        np.testing.assert_array_equal(validate_grid([0, 1], "x"), [0.0, 1.0])
        for values in ([0, 0], [0, np.nan], [[0, 1]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                validate_grid(values, "x")

    def test_pad_and_concat_pads_only_time_axis(self) -> None:
        first = np.ones((1, 2, 3, 4), dtype=np.float32)
        second = np.full((1, 2, 5, 4), 2.0, dtype=np.float32)

        result = pad_and_concat([{"I": first}, {"I": second}], "I")

        self.assertEqual(result.shape, (2, 2, 5, 4))
        self.assertTrue(np.all(result[0, :, :3, :] == 1.0))
        self.assertTrue(np.all(result[0, :, 3:, :] == 0.0))
        self.assertTrue(np.all(result[1] == 2.0))

    def test_das_interpolation_branches(self) -> None:
        rng = np.random.default_rng(7)
        i_data = rng.normal(size=(2, 128, 4)).astype(np.float32)
        q_data = rng.normal(size=(2, 128, 4)).astype(np.float32)
        grids = ([-0.001, 0.0, 0.001], [0.001, 0.002, 0.003])

        for interpolation in ("nearest", "linear", "cubic"):
            with self.subTest(interpolation=interpolation):
                image, peak = das_reference_from_iq(
                    i_data,
                    q_data,
                    20e6,
                    1540.0,
                    5e6,
                    0.0003,
                    [0.0, 0.0],
                    [-0.1, 0.1],
                    *grids,
                    interp=interpolation,
                    row_block=0,
                )
                self.assertEqual(image.shape, (1, 1, 3, 3))
                self.assertTrue(np.isfinite(image).all())
                self.assertGreater(peak, 0.0)

        with self.assertRaisesRegex(ValueError, "不支持的 DAS 插值方式"):
            das_reference_from_iq(
                i_data,
                q_data,
                20e6,
                1540.0,
                5e6,
                0.0003,
                [0.0, 0.0],
                [-0.1, 0.1],
                *grids,
                interp="quadratic",
            )

    def test_das_interpolation_keeps_last_input_sample(self) -> None:
        i_data = np.zeros((1, 20, 1), dtype=np.float32)
        q_data = np.zeros_like(i_data)
        i_data[0, -1, 0] = 1.0
        z_grid = np.array([17.5, 19.0]) * 1540.0 / (2.0 * 20e6)

        for interpolation in ("nearest", "linear", "cubic"):
            with self.subTest(interpolation=interpolation):
                image, _ = das_reference_from_iq(
                    i_data,
                    q_data,
                    20e6,
                    1540.0,
                    5e6,
                    0.0003,
                    [0.0],
                    [0.0],
                    [0.0, 1e-4],
                    z_grid,
                    interp=interpolation,
                )
                self.assertAlmostEqual(float(image[0, 0, 1, 0]), 1.0, places=5)
                self.assertAlmostEqual(float(image[0, 0, 1, 1]), 0.0, places=5)


class DataPipelineTests(unittest.TestCase):
    def test_checker_uses_declared_reference_and_validates_sample_labels(self):
        with tempfile.TemporaryDirectory() as directory, patch("data.check_data.DATA_DIR", Path(directory)):
            root = Path(directory)
            output = root / "packed.h5"
            pack_dataset(self._write_sources(root), output, root, save_gt_images_enabled=False)
            with h5py.File(output, "r+") as handle:
                self.assertEqual(handle["iq_fs"].dtype, np.dtype("float64"))
                self.assertEqual(handle["iq_t0"].dtype, np.dtype("float64"))
                labels = handle["acquisition_id"].asstr()[:].tolist()
                metadata = yaml.safe_load(handle["config_yaml"][()])
                self.assertEqual(metadata["acquisition"]["num_channels"], handle["num_channels"][()])
                self.assertEqual(metadata["generation"]["input_iq"]["datasets"], {"real": "/iq_i", "imag": "/iq_q"})
                self.assertEqual(metadata["generation"]["input_iq"]["sampling_frequency_dataset"], "/iq_fs")
                self.assertEqual(metadata["h5_schema"]["compression"], "gzip-4")
                handle.move("reference_iq_db", "mv_iq_db")
                config = yaml.safe_load(handle["config_yaml"][()])
                generation = config["generation"]
                generation["ground_truth"]["algorithm"] = "mv"
                entries = generation["reference_targets"]["domain_targets"]["iq"]
                entries["mv"] = entries.pop("reference")
                entries["mv"]["db"] = "/mv_iq_db"
                handle["config_yaml"][()] = yaml.safe_dump(config)
                self.assertEqual(run_checks(handle), ("通过", []))
                for broken in (None, [1, 2], ["", labels[1]], [labels[0]] * 2,
                               labels[::-1], [b"\xff", labels[1]]):
                    with self.subTest(labels=broken):
                        del handle["acquisition_id"]
                        if broken is not None:
                            dtype = None if isinstance(broken[0], int) else h5py.string_dtype("utf-8")
                            handle.create_dataset("acquisition_id", data=broken, dtype=dtype)
                        status, problems = run_checks(handle)
                        self.assertEqual(status, "失败")
                        self.assertTrue(any("acquisition_id" in problem for problem in problems))
                        if broken is None:
                            handle.create_dataset("acquisition_id", data=labels, dtype=h5py.string_dtype("utf-8"))
                del handle["mv_iq_db"]
                status, problems = run_checks(handle)
                self.assertEqual(status, "失败")
                self.assertIn("缺少声明的参考字段 /mv_iq_db", problems)

    def test_storage_rejects_unsupported_options(self):
        from data.pack_data import validate_storage
        for storage in ({}, {"unknown": {}}, {"rf": {}}, {"iq": {"dtype": "int16", "normalization": "rms"}},
                        {"rf": {"dtype": "float32", "normalization": "false"}}):
            with self.subTest(storage=storage), self.assertRaises(ValueError):
                validate_storage(storage)

    def test_normalization_modes_and_reference_precision(self):
        for mode in ("none", "rms", "env_std"):
            for dtype in ("float16", "float32"):
                with self.subTest(mode=mode, dtype=dtype), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    scenes = self._write_sources(root)
                    output = root / "packed.h5"
                    pack_dataset(scenes, output, root, save_gt_images_enabled=False,
                                 storage={"iq": {"dtype": dtype, "normalization": mode}}, output_dtype=dtype)
                    with h5py.File(output) as handle, h5py.File(root / scenes[0]["iq"]) as source, patch("data.check_data.DATA_DIR", root):
                        real, imag = (source[f"US/US_DATASET0000/data/{key}"][:] for key in ("real", "imag"))
                        expected_scale = {"none": 1., "rms": np.sqrt(np.mean(real**2 + imag**2) + 1e-12),
                                          "env_std": np.std(np.hypot(real, imag)) + 1e-12}[mode]
                        self.assertAlmostEqual(float(handle["linear_scale_ref"][0]), expected_scale, places=5)
                        np.testing.assert_allclose(handle["iq_i"][0], real.transpose(0, 2, 1) / expected_scale, rtol=5e-4, atol=5e-4)
                        self.assertEqual(handle["reference_iq_db"].dtype, np.dtype(dtype))
                        self.assertEqual(run_checks(handle), ("通过", []))

    def test_configurable_signal_domains_round_trip(self):
        from itertools import combinations
        from scipy.signal import hilbert
        from algorithms.shared_core.inputs import ground_truth_db, load_from_h5
        from shared_core.data import load_input_from_h5
        from run_one import scene_has_gt
        from evaluation.context import read_sample_meta

        cases = [(domains, False) for size in (1, 2, 3)
                 for domains in combinations(("rf", "analytic_rf", "iq"), size)]
        cases.append((("rf", "analytic_rf", "iq"), True))
        for domains, reverse_storage in cases:
            with self.subTest(domains=domains), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                scenes = self._write_sources(root)
                raw = []
                for index, scene in enumerate(scenes):
                    scene["rf"] = f"rf_{index}.h5"
                    values = np.random.default_rng(index).normal(size=(2, 4, 512 + index * 4)).astype("f4")
                    raw.append(values.transpose(0, 2, 1))
                    with h5py.File(root / scene["iq"], "r") as iq, h5py.File(root / scene["rf"], "w") as rf:
                        iq.copy("US", rf)
                        base = rf["US/US_DATASET0000"]
                        del base["data"]
                        base.create_dataset("data/real", data=values)
                        base.create_dataset("data/imag", data=np.zeros_like(values))
                        base["sampling_frequency"][()] = 80e6
                        if "probe_geometry" in base:
                            del base["probe_geometry"]
                        base.create_dataset("probe_geometry", data=[[-0.00045, -0.00015, 0.00015, 0.00045], [0]*4, [0]*4])
                storage = {domain: {"dtype": "float32" if (domain == "rf") != reverse_storage else "float16", "normalization": "rms" if ((domain != "rf") != reverse_storage) else "none"} for domain in domains}
                output = root / "packed.h5"
                pack_dataset(scenes, output, root, save_gt_images_enabled=False, storage=storage)
                with h5py.File(output, "r") as handle, patch("data.check_data.DATA_DIR", root):
                    status, problems = run_checks(handle)
                    self.assertEqual(status, "通过", problems)
                    self.assertEqual("iq_i" in handle, "iq" in domains)
                    if "rf" not in domains:
                        with self.assertRaises(KeyError):
                            load_input_from_h5(handle, 0, "rf")
                    for domain in set(domains) | ({"iq", "analytic_rf"} if "rf" in domains else set()):
                        sample = load_input_from_h5(handle, 1, domain)
                        self.assertTrue(np.isfinite(sample["real"]).all())
                        self.assertTrue(np.isfinite(sample["imag"]).all())
                        if domain == "iq" and "iq" in domains:
                            scale = float(handle["linear_scale_ref"][1])
                            with h5py.File(root / scenes[1]["iq"], "r") as source:
                                expected_i = source["US/US_DATASET0000/data/real"][:].transpose(0, 2, 1) / scale
                                expected_q = source["US/US_DATASET0000/data/imag"][:].transpose(0, 2, 1) / scale
                            np.testing.assert_allclose(sample["real"], expected_i, rtol=5e-4, atol=5e-4)
                            np.testing.assert_allclose(sample["imag"], expected_q, rtol=5e-4, atol=5e-4)
                        if domain in ("rf", "analytic_rf"):
                            scale = float(handle["linear_scale_ref"][1])
                            np.testing.assert_allclose(sample["real"], raw[1]/scale, rtol=5e-4, atol=5e-4)
                            expected_q = hilbert(raw[1], axis=1).imag/scale if domain == "analytic_rf" else np.zeros_like(raw[1])
                            np.testing.assert_allclose(sample["imag"], expected_q, rtol=5e-4, atol=5e-4)
                        np.testing.assert_array_equal(ground_truth_db(handle, 1, domain), ground_truth_db(handle, 1, "iq"))
                self.assertTrue(read_sample_meta(output, 1)["has_gt"])
                for domain in domains:
                    self.assertTrue(load_from_h5(output, 1, domain).has_gt)
                    self.assertTrue(scene_has_gt({"h5_path": str(output), "sample_idx": 1}, domain))
                if domains == ("rf",):
                    with h5py.File(root / scenes[0]["rf"], "r+") as source:
                        source["US/US_DATASET0000/data/imag"][0, 0, 0] = 1
                    failed_output = root / "invalid.h5"
                    with self.assertRaisesRegex(ValueError, "虚部必须为零"):
                        pack_dataset(scenes, failed_output, root, storage=storage, save_gt_images_enabled=False)
                    self.assertFalse(failed_output.exists())

    def _write_sources(self, root: Path) -> list[dict]:
        rng = np.random.default_rng(11)
        iq_names = ("iq_direct.h5", "iq_geometry.h5")
        for index, iq_name in enumerate(iq_names):
            with h5py.File(root / iq_name, "w") as handle:
                acquisition = handle.create_group("US/US_DATASET0000")
                data = acquisition.create_group("data")
                data.create_dataset(
                    "real",
                    data=rng.normal(size=(2, 4, 128)).astype(np.float32),
                )
                data.create_dataset(
                    "imag",
                    data=rng.normal(size=(2, 4, 128)).astype(np.float32),
                )
                acquisition.create_dataset("sampling_frequency", data=np.float32(20e6))
                acquisition.create_dataset("sound_speed", data=np.float32(1540.0))
                acquisition.create_dataset("initial_time", data=np.zeros(2, np.float32))
                acquisition.create_dataset("angles", data=np.array([-0.1, 0.1], np.float32))
                if index == 0:
                    acquisition.create_dataset("fc", data=np.float32(5e6))
                    acquisition.create_dataset("pitch", data=np.float32(0.0003))
                else:
                    acquisition.create_dataset("modulation_frequency", data=np.float32(5e6))
                    acquisition.create_dataset(
                        "probe_geometry",
                        data=np.array([[-0.00045, -0.00015, 0.00015, 0.00045]]),
                    )

        with h5py.File(root / "scan.h5", "w") as handle:
            scan = handle.create_group("US/US_DATASET0000")
            scan.create_dataset("x_axis", data=np.array([-0.001, 0.0, 0.001]))
            scan.create_dataset("z_axis", data=np.array([0.001, 0.002, 0.003]))

        with h5py.File(root / "gt.h5", "w") as handle:
            data = handle.create_group("US/US_DATASET0000/data")
            data.create_dataset("real", data=rng.normal(size=(1, 3, 3)))
            data.create_dataset("imag", data=rng.normal(size=(1, 3, 3)))

        common = {"scan": "scan.h5", "phantom": ""}
        (root / "PICMUS").mkdir()
        with h5py.File(root / "PICMUS" / "phantom.h5", "w"):
            pass
        return [
            {
                **common,
                "iq": iq_names[0],
                "name": "simulation_contrast_speckle",
                "mode": "contrast_speckle",
                "source": "simulation",
                "phantom": "phantom.h5",
                "gt": "gt.h5",
            },
            {
                **common,
                "iq": iq_names[1],
                "name": "carotid_cross",
                "mode": "in_vivo",
                "source": "in_vivo",
                "gt": "generated:multi_angle_das",
            },
        ]

    def test_pack_and_check_both_ground_truth_sources(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "data.check_data.DATA_DIR", Path(directory)
        ):
            root = Path(directory)
            scenes = self._write_sources(root)
            output = root / "packed.h5"

            pack_dataset(scenes, output, root, row_block=2)
            self.assertTrue((root / "gt_preview" / "simulation_contrast_speckle.png").is_file())
            self.assertTrue((root / "gt_preview" / "carotid_cross.png").is_file())

            with h5py.File(output, "r") as handle:
                status, problems = run_checks(handle)
                self.assertEqual(status, "通过", problems)
                self.assertEqual(handle["iq_i"].shape, (2, 2, 128, 4))
                config = yaml.safe_load(handle["config_yaml"][()])
                generation = config["generation"]
                self.assertEqual(generation["ground_truth"]["algorithm"], "reference")
                self.assertEqual(generation["ground_truth"]["signal_domain"], "iq")
                self.assertEqual(
                    generation["reference_targets"]["domain_targets"]["iq"]["reference"]["db"],
                    "/reference_iq_db",
                )
                self.assertIn(
                    "generated_multi_angle_das",
                    generation["ground_truth"],
                )

            from algorithms.shared_core.inputs import load_from_h5
            from evaluation.context import read_sample_meta
            from run_one import scene_has_gt

            sample = load_from_h5(output, 0)
            self.assertTrue(sample.has_gt)
            with h5py.File(output, "r") as handle:
                expected_gt = handle["reference_iq_db"][0]
            np.testing.assert_allclose(sample.gt_data, expected_gt)
            self.assertTrue(read_sample_meta(output, 0)["has_gt"])
            self.assertTrue(scene_has_gt({"h5_path": str(output), "sample_idx": 0}))

            with h5py.File(output, "r+") as handle:
                for key in (
                    "source_sampling_frequency_hz",
                    "packed_sampling_frequency_hz",
                ):
                    for invalid_value in ("20000000", True):
                        with self.subTest(field=key, value=invalid_value):
                            bad_config = yaml.safe_load(yaml.safe_dump(config))
                            bad_config["generation"]["input_iq"][key] = invalid_value
                            handle["config_yaml"][()] = yaml.safe_dump(
                                bad_config,
                                sort_keys=False,
                            )
                            status, problems = run_checks(handle)
                            self.assertEqual(status, "失败")
                            self.assertIn(
                                "input_iq 的 source/packed sampling frequency 必须是数值",
                                problems,
                            )

                config["dataset"] = []
                config["h5_schema"]["units"]["c"] = "cm/s"
                handle["config_yaml"][()] = yaml.safe_dump(config, sort_keys=False)
                status, problems = run_checks(handle)
                self.assertEqual(status, "失败")
                self.assertIn("config_yaml.dataset 必须是字典", problems)
                self.assertIn("config_yaml.h5_schema.units.c 应为 m/s", problems)

                del handle["iq_length"]
                handle.create_dataset("iq_length", data=np.array([64.5, 64.5]))
                status, problems = run_checks(handle)
                self.assertEqual(status, "失败")
                self.assertIn(
                    "iq_length 必须是长度 2 的一维整数数组",
                    problems,
                )

                handle["reference_iq_db"][0, 0, 0, 0] = 1.5
                status, problems = run_checks(handle)
                self.assertTrue(
                    any("reference_iq_db 必须位于 [0,1]" in problem for problem in problems),
                    problems,
                )

                del handle["config_yaml"]
                handle.create_dataset("config_yaml", data=np.float32(1.0))
                status, problems = run_checks(handle)
                self.assertEqual(status, "失败")
                self.assertTrue(
                    any("config_yaml 不是合法 YAML" in problem for problem in problems),
                    problems,
                )

            with h5py.File(root / "iq_geometry.h5", "r+") as handle:
                handle["US/US_DATASET0000/probe_geometry"][0] = [
                    -0.00045,
                    -0.00015,
                    -0.00045,
                    -0.00015,
                ]
            with self.assertRaisesRegex(ValueError, "不是均匀线阵"):
                process_scene(scenes[1], root)

    def test_pack_write_failure_does_not_publish_partial_h5(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "packed.h5"
            with patch(
                "data.pack_data.build_embedded_config",
                side_effect=RuntimeError("metadata write failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, "metadata write failed"):
                    pack_dataset(
                        self._write_sources(root),
                        output,
                        root,
                        row_block=2,
                        save_gt_images_enabled=False,
                    )
            self.assertFalse(output.exists())
            self.assertEqual(list(root.glob(".packed.h5.*")), [])

    def test_pack_cli_rejects_alternate_source_root(self) -> None:
        stream = StringIO()
        with patch("sys.argv", ["pack_data.py", "--source_root", "alternate"]):
            with redirect_stderr(stream), self.assertRaises(SystemExit):
                parse_args()
        self.assertIn("--source_root", stream.getvalue())

    def test_invalid_scene_metadata_fails_before_reading_inputs(self) -> None:
        scene = {
            "name": "bad",
            "mode": "in_vivo",
            "source": "in_vivo",
            "iq": "missing.h5",
            "scan": "missing.h5",
            "phantom": "",
            "gt": "generated:unknown",
        }

        with self.assertRaisesRegex(ValueError, "不支持的生成式 GT"):
            process_scene(scene, Path("missing"))

        scene["mode"] = "unknown"
        with self.assertRaisesRegex(ValueError, "不支持的模体组合"):
            process_scene(scene, Path("missing"))

    def test_inspect_file_keeps_diagnostics_for_invalid_config_summary_values(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "data.check_data.DATA_DIR", Path(directory)
        ):
            root = Path(directory)
            output = root / "packed.h5"
            pack_dataset(
                self._write_sources(root),
                output,
                root,
                row_block=2,
                save_gt_images_enabled=False,
            )
            invalid_values = (
                ("ground_truth", "reference_sampling_frequency_hz", "bad"),
                ("input_iq", "decimation_factor", "bad"),
            )
            for section, key, value in invalid_values:
                with self.subTest(field=key):
                    with h5py.File(output, "r+") as handle:
                        config = yaml.safe_load(handle["config_yaml"][()])
                        config["generation"][section][key] = value
                        handle["config_yaml"][()] = yaml.safe_dump(
                            config, sort_keys=False
                        )

                    stream = StringIO()
                    with redirect_stdout(stream):
                        self.assertFalse(inspect_file(output))
                    self.assertIn(f"[FAIL] {output.name}", stream.getvalue())
                    self.assertIn("[FIELDS]", stream.getvalue())
                    self.assertIn("[ISSUES]", stream.getvalue())

    def test_check_phantom_combinations_and_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "data.check_data.DATA_DIR", Path(directory)
        ):
            root = Path(directory)
            output = root / "packed.h5"
            (root / "outside.h5").write_bytes(b"outside PICMUS")
            pack_dataset(
                self._write_sources(root),
                output,
                root,
                row_block=2,
                save_gt_images_enabled=False,
            )
            with h5py.File(output, "r+") as handle:
                config = yaml.safe_load(handle["config_yaml"][()])
                sample = config["source_samples"]["records"][0]
                for source in ("simulation", "experiments"):
                    for mode in ("contrast_speckle", "resolution_distortion"):
                        with self.subTest(mode=mode, source=source):
                            sample.update(phantom_mode=mode, phantom_source=source)
                            handle["config_yaml"][()] = yaml.safe_dump(
                                config, sort_keys=False
                            )
                            status, problems = run_checks(handle)
                            self.assertEqual(status, "通过", problems)

                sample.update(
                    phantom_mode="contrast_speckle", phantom_source="simulation"
                )
                valid_sample = sample.copy()
                cases = (
                    ("phantom_mode", "", "不支持的模体组合"),
                    ("phantom_mode", "in_vivo", "不支持的模体组合"),
                    ("phantom_mode", "unknown", "不支持的模体组合"),
                    ("phantom_source", "", "不支持的模体组合"),
                    ("phantom_source", "in_vivo", "不支持的模体组合"),
                    ("phantom_path", "", "phantom_path 必须是非空字符串"),
                    ("phantom_path", None, "phantom_path 必须是非空字符串"),
                    ("phantom_path", " ", "phantom_path 必须是非空字符串"),
                    ("phantom_path", "missing.h5", "模体文件不存在"),
                    ("phantom_path", ".", "模体文件不存在"),
                    ("phantom_path", "../outside.h5", "必须指向 PICMUS 目录内文件"),
                    (
                        "phantom_path",
                        str(root / "PICMUS" / "phantom.h5"),
                        "必须是相对路径",
                    ),
                )
                for field, value, message in cases:
                    with self.subTest(field=field, value=value):
                        config["source_samples"]["records"][0] = {**valid_sample, field: value}
                        handle["config_yaml"][()] = yaml.safe_dump(
                            config, sort_keys=False
                        )
                        status, problems = run_checks(handle)
                        self.assertEqual(status, "失败")
                        self.assertTrue(
                            any(message in problem for problem in problems), problems
                        )

    def test_all_available_angle_selection_must_include_every_angle(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "data.check_data.DATA_DIR", Path(directory)
        ):
            root = Path(directory)
            output = root / "packed.h5"
            pack_dataset(
                self._write_sources(root),
                output,
                root,
                row_block=2,
                save_gt_images_enabled=False,
            )
            with h5py.File(output, "r+") as handle:
                config = yaml.safe_load(handle["config_yaml"][()])
                input_iq = config["generation"]["input_iq"]
                input_iq["all_steering_angles_rad"] = [-0.1, 0.0, 0.1]
                input_iq["selected_angle_indices"] = [0, 2]
                handle["config_yaml"][()] = yaml.safe_dump(config, sort_keys=False)
                status, problems = run_checks(handle)
            self.assertEqual(status, "失败")
            self.assertTrue(
                any("all_available 必须选择全部" in item for item in problems),
                problems,
            )

    def test_pack_supports_custom_input_angles_and_compression(self) -> None:
        from data.pack_data import normalize_compression_config, select_angle_indices

        indices, label = select_angle_indices(np.array([-0.1, 0.0, 0.1], dtype=np.float32), "center")
        self.assertEqual(indices.tolist(), [1])
        self.assertEqual(label, 1)
        self.assertEqual(
            normalize_compression_config({"codec": "lzf", "shuffle": True}),
            {"codec": "lzf", "level": None, "shuffle": True},
        )
        with tempfile.TemporaryDirectory() as directory, patch(
            "data.check_data.DATA_DIR", Path(directory)
        ):
            root = Path(directory)
            output = root / "packed_single.h5"
            pack_dataset(
                self._write_sources(root),
                output,
                root,
                row_block=2,
                save_gt_images_enabled=False,
                storage={"iq": {"dtype": "float16", "normalization": "none"}},
                input_angles=1,
                compression={"codec": "lzf", "shuffle": True},
            )
            with h5py.File(output, "r") as handle:
                status, problems = run_checks(handle)
                self.assertEqual(status, "通过", problems)
                self.assertEqual(handle["iq_i"].shape[1], 1)
                self.assertEqual(handle["iq_i"].compression, "lzf")
                self.assertTrue(handle["iq_i"].shuffle)
                cfg = yaml.safe_load(handle["config_yaml"][()])
                self.assertEqual(cfg["generation"]["input_iq"]["input_angle_selection"], 1)
                self.assertEqual(cfg["h5_schema"]["compression"], "lzf + shuffle")


if __name__ == "__main__":
    unittest.main()
