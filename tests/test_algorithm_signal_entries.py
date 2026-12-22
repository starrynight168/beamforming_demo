if __package__ in (None, ""):
    import sys as _project_sys
    from pathlib import Path as _project_Path

    _project_root = next(
        parent
        for parent in _project_Path(__file__).resolve().parents
        if (parent / "README.md").is_file()
    )
    _project_sys.path.insert(0, str(_project_root))

import contextlib
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import yaml

from shared_core.depth_grid import beamforming_depth_grid
from shared_core.images import beamformed_image_db
from shared_core.h5_metadata import write_h5_schema


class AlgorithmSignalEntryTests(unittest.TestCase):
    def test_analytic_cache_only_cli_runs_joint_mv_without_rf_conversion(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "analytic.h5"
            source = np.random.default_rng(83).normal(size=(1, 3, 256, 4)).astype(np.float32)
            with h5py.File(path, "w") as h:
                write_h5_schema(h)
                for name, value in {
                        'ar_i': source,
                        'ar_q': source*.2,
                        'ar_fs': 20e6,
                        'ar_t0': np.zeros((1,3)),
                        'ar_length': [256],
                        'ar_angles': [-.1,0.,.1],
                        "linear_scale_ref": [1.], "c": 1540., "fc": 5e6, "pitch": .0003,
                        "num_channels": 4, "z_grid": np.linspace(.003,.006,4),
                        "x_grid": np.linspace(-.0003,.0003,3)}.items():
                    h[name] = value
                h["config_yaml"] = yaml.safe_dump({"generation": {"storage": {"inputs": {
                    "analytic_rf": {"dtype": "float32", "normalization": "rms"}}},
                    "ground_truth": {}, "reference_targets": {}}})
            module = importlib.import_module("algorithms.mv")
            argv = ["mv", "--h5_path", str(path), "--output_dir", str(root),
                    "--signal_domain", "analytic_rf", "--mv_axis", "joint", "--select_angles", "all", "--no_tgc"]
            with patch.object(sys, "argv", argv), patch("shared_core.data.rf_to_analytic", side_effect=AssertionError("cache must be used")), contextlib.redirect_stdout(io.StringIO()):
                module.main()
            image = np.load(root / "mv/mv.npy")
            self.assertEqual(image.shape, (4, 3))
            self.assertTrue(np.isfinite(image).all())

    def test_mv_variants_support_complex_domains_on_each_adaptive_axis(self):
        rng = np.random.default_rng(67)
        source = rng.normal(size=(3, 256, 4)).astype(np.float32)
        angles = np.array([-.1, 0., .1], np.float32)
        z = np.array([.004, .005], np.float32)
        x = np.array([-.0001, .0001], np.float32)
        for name in ("mv", "ccmv", "esbmv", "gcfmv", "cmsaw"):
            module = importlib.import_module("algorithms." + name)
            cls = (module.RowDynamicCCMVBeamformerIQ if name == "ccmv" else
                   module.CMSAWBeamformerIQ if name == "cmsaw" else module.RowDynamicMVBeamformerIQ)
            for axis in ("rx", "tx", "joint"):
                for domain in ("rf", "analytic_rf"):
                    settings = module.build_parser().parse_args(["--signal_domain", domain, "--mv_axis", axis, "--interp", "linear"])
                    bf = cls(z, x, 4, .0003, 1540., 5e6, 20e6, 0., angles,
                             mv_dl=.1, temporal_win=3, subarray_ratio=.5, options=settings)
                    imag = np.zeros_like(source) if domain == "rf" else source * .2
                    with self.subTest(method=name, axis=axis, domain=domain):
                        real_out, imag_out = bf(source, imag, angles, 0., 20e6)
                        self.assertEqual(real_out.shape, (2, 2))
                        self.assertTrue(np.isfinite(real_out).all() and np.isfinite(imag_out).all())
                        if domain == "rf":
                            np.testing.assert_allclose(imag_out, 0., atol=1e-6)
                        else:
                            np.testing.assert_allclose(imag_out, real_out * .2, atol=2e-5, rtol=2e-4)

    def test_rf_only_h5_runs_supported_algorithm_domains_and_records_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / 'rf.h5'
            fs, fc, c = 20e6, 5e6, 1540.
            time = np.arange(512)/fs
            rf = np.exp(-((time-6e-6)/1e-6)**2)*np.cos(2*np.pi*fc*time)
            z = np.linspace(.003, .006, 5, dtype=np.float32)
            with h5py.File(path,'w') as h:
                write_h5_schema(h)
                for key,value in {
                        'rf': np.broadcast_to(rf[None,None,:,None],(1,1,512,4)),
                        'rf_fs': fs, 'rf_t0': np.zeros((1,1)),
                        'rf_length': [512], 'rf_angles': [0.],
                        "linear_scale_ref": [1.], "c": c, "fc": fc, "pitch": .0003,
                        "num_channels": 4, "z_grid": z,
                        "x_grid": np.linspace(-.0003,.0003,3)}.items():
                    h[key]=value
                h['config_yaml']=yaml.safe_dump({'acquisition':{'fc_hz':fc},'generation':{'storage':{'inputs':{'rf':{'dtype':'float32','normalization':'none'}}},'input_iq':{'source_sampling_frequency_hz':fs,'packed_sampling_frequency_hz':fs,'decimation_factor':1,'ddc':{'phase_sign_q':-1,'mixing_gain':1.,'cutoff_hz':4e6,'num_taps':64,'lowpass':'firwin_64_then_filtfilt','resampling':'scipy_resample_poly_kaiser_12'},'normalization':{'mode':'complex_rms','epsilon':1e-12}},'ground_truth':{},'reference_targets':{}}})
            for method in ('das','mv','ccmv','esbmv','gcfmv','cmsaw','fdmas'):
                module=importlib.import_module('algorithms.'+method)
                for domain in ('iq','analytic_rf','rf'):
                    mode = {"iq": 2, "analytic_rf": 3, "rf": "auto"}[domain]
                    argv=[method,'--h5_path',str(path),'--output_dir',str(root/domain),'--signal_domain',domain,'--no_tgc','--interp','linear']
                    argv += ['--depth-subdivisions', str(mode)]
                    if method!='das' and method!='fdmas':
                        argv+=['--temporal_win','3','--subarray_ratio','0.5']
                    with self.subTest(method=method,domain=domain), patch.object(sys,'argv',argv), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        module.main()
                        image=np.load(root/domain/method/(method+'.npy'))
                        self.assertEqual(image.shape,(5,3))
                        self.assertTrue(np.isfinite(image).all())
                        params=json.loads((root/domain/method/'params.json').read_text())
                        self.assertEqual(params['signal_domain'],domain)
                        if domain == "rf" and method == "fdmas":
                            compute_z = module.fdmas_depth_grid(z, c, fc, fs, domain)
                            actual = None
                            expected_mode = "fdmas_filter"
                            self.assertEqual(compute_z[0], z[0])
                            self.assertGreater(compute_z[-1], z[-1])
                        else:
                            compute_z = beamforming_depth_grid(z, domain, subdivisions=mode, c=c, fs=fs)
                            actual = (len(compute_z) - 1) // (len(z) - 1)
                            expected_mode = mode
                        self.assertEqual(params["beamforming_depth_rows"], len(compute_z))
                        self.assertEqual(params["depth_sampling"], {
                            "configured_subdivisions": expected_mode, "subdivisions": actual,
                            "image_depth_rows": len(z), "beamforming_depth_rows": len(compute_z),
                        })

    def test_rf_display_requires_real_output_and_dense_hilbert(self):
        z=np.linspace(.001,.002,5,dtype=np.float32)
        dense=beamforming_depth_grid(z,'rf')
        self.assertGreater(len(dense),len(z))
        real=np.cos(2*np.pi*5e6*2*dense/1540)[:,None]*np.ones((1,3))
        with self.assertRaisesRegex(ValueError,'虚部'):
            beamformed_image_db(real,np.ones_like(real),dense,z,5e6,False,.5,'rf')
        db=beamformed_image_db(real,np.zeros_like(real),dense,z,5e6,False,.5,'rf')
        self.assertEqual(db.shape,(5,3))
        self.assertTrue(np.isfinite(db).all())

if __name__ == "__main__":
    unittest.main()
