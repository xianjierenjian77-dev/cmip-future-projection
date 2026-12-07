"""Dedicated daily-grid configuration, preflight, CLI and execution contracts."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import xarray as xr
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
from cmipkit.config import ConfigError, load_config, plan_stages  # noqa: E402
from cmipkit.pipeline import Pipeline  # noqa: E402
from cmipkit.preflight import inspect_config  # noqa: E402

CLI = HERE.parent / "scripts" / "run.py"


def configuration(root: Path, name="daily_grid", workers=1):
    return {
        "project": {"name": name, "outdir": str(root / name)},
        "variable": {"name": "tas", "units": "degC"},
        "data": {
            "reference": {"kind": "grid", "paths": [str(root / "obs.nc")], "variable": "tas"},
            "models": {"kind": "grid", "root": str(root),
                       "pattern": "{root}/{model}_{experiment}.nc", "variable": "tas",
                       "models": ["MODEL-A", "MODEL-B"], "scenarios": ["ssp245"]},
        },
        "periods": {"historical": [2000, 2000], "reference_climate": [2000, 2000],
                    "future": [2030, 2030]},
        "correction": {"method": "mean", "multiplicative": False, "apply_to": ["historical", "future"]},
        "daily_grid": {"enabled": True, "tile_shape": [2, 2], "time_chunk": 45,
                       "memory_budget_mb": 2048, "io_workers": 2, "min_samples": 5,
                       "output_dtype": "float64"},
        "runtime": {"workers": workers, "worker_threads": 1, "verbose": False},
        "quality": {"coverage": "error", "require_units": True},
        "plots": {"figures": []},
    }


def save_config(root, data, filename="config.yaml"):
    path = Path(root) / filename
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def build_inputs(root):
    lat = np.array([-10.0, 0.0, 10.0])
    lon = np.array([20.0, 30.0, 40.0, 50.0])

    def write(path, year, bias, model=None, experiment=None):
        dates = np.arange(np.datetime64(f"{year}-01-01"), np.datetime64(f"{year + 1}-01-01"))
        wave = np.sin(np.arange(dates.size) * 2.0 * np.pi / 365.0)
        values = (10.0 + wave[:, None, None] + lat[None, :, None] * 0.05
                  + lon[None, None, :] * 0.01 + bias)
        dataset = xr.Dataset({"tas": (("time", "latitude", "longitude"), values)},
                             coords={"time": dates, "latitude": lat, "longitude": lon},
                             attrs={"frequency": "day", "table_id": "day"})
        dataset.tas.attrs["units"] = "degC"
        if model:
            dataset.attrs.update(source_id=model, experiment_id=experiment, variant_label="r1i1p1f1")
        dataset.to_netcdf(root / path)

    write("obs.nc", 2000, 0.0)
    for model, bias in (("MODEL-A", 2.0), ("MODEL-B", 3.0)):
        write(f"{model}_historical.nc", 2000, bias, model, "historical")
        write(f"{model}_ssp245.nc", 2030, 5.0 + bias, model, "ssp245")


class DailyGridConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="cmip_daily_grid_config_")
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_route_and_explicit_stage_contract(self):
        cfg = load_config(str(save_config(self.root, configuration(self.root))))
        self.assertIsNone(cfg.get_path("index.region"))
        self.assertIsNone(cfg.get_path("data.reference.bbox"))
        self.assertEqual(plan_stages(cfg), ["daily_grid", "report"])
        self.assertEqual(plan_stages(cfg, ["report"]), ["daily_grid", "report"])
        self.assertEqual(plan_stages(cfg, ["daily_grid"]), ["daily_grid"])
        for stage in ("prepare", "correct", "ensemble", "daily", "events", "extremes", "figures"):
            with self.subTest(stage=stage), self.assertRaisesRegex(ConfigError, "dedicated workflow"):
                plan_stages(cfg, [stage])
        with self.assertRaisesRegex(ConfigError, "incompatible stages"):
            plan_stages(cfg, ["all", "correct"])
        cfg.set_path("daily_grid.enabled", False)
        self.assertNotIn("daily_grid", plan_stages(cfg))
        with self.assertRaisesRegex(ConfigError, "daily_grid.enabled"):
            plan_stages(cfg, ["daily_grid"])

    def test_template_and_strict_option_validation(self):
        template = HERE.parent / "templates" / "config_daily_grid.yaml"
        self.assertEqual(plan_stages(load_config(str(template))), ["daily_grid", "report"])
        invalid = [
            ("daily_grid.tile_shape", [1, True]), ("daily_grid.tile_shape", [1]),
            ("daily_grid.tile_shape", [1, 1.5]), ("daily_grid.time_chunk", 0),
            ("daily_grid.time_chunk", 12.0), ("daily_grid.io_workers", False),
            ("daily_grid.memory_budget_mb", -1), ("daily_grid.memory_budget_mb", True),
            ("daily_grid.compression", 10), ("daily_grid.grouping", "day"),
            ("daily_grid.min_samples", 4), ("daily_grid.min_samples", 30.0),
            ("daily_grid.min_valid_fraction", 1.1), ("daily_grid.min_valid_fraction", True),
            ("daily_grid.resume", "true"), ("daily_grid.output_dtype", "int16"),
            ("daily_grid.enabled", "true"), ("daily_grid.months", [0]),
            ("daily.enabled", True), ("events.enabled", True), ("extremes.enabled", True),
            ("correction.trend_correction.enabled", True), ("data.models.member_combine", "mean"),
            ("correction.params_period", [1990, 2000]),
        ]
        for dotted, value in invalid:
            with self.subTest(dotted=dotted, value=value):
                data = configuration(self.root)
                target = data
                parts = dotted.split(".")
                for part in parts[:-1]:
                    target = target.setdefault(part, {})
                target[parts[-1]] = value
                with self.assertRaises(ConfigError):
                    load_config(str(save_config(self.root, data)))

    def test_incompatible_cli_stage_fails_before_input_discovery(self):
        path = save_config(self.root, configuration(self.root))
        response = subprocess.run([sys.executable, str(CLI), "run", str(path), "--dry-run",
                                   "--json", "--stages", "correct"], capture_output=True, text=True)
        self.assertEqual(response.returncode, 2, response.stderr)
        result = json.loads(response.stdout)
        self.assertFalse(result["inputs_checked"])
        self.assertTrue(any("incompatible stages" in error for error in result["errors"]))
        self.assertFalse((self.root / "daily_grid").exists())


class DailyGridPreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="cmip_daily_grid_preflight_")
        self.root = Path(self.tmp.name)
        build_inputs(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_daily_scopes_member_locks_and_no_ensemble_minimum(self):
        data = configuration(self.root)
        data["data"]["models"]["models"] = ["MODEL-A"]
        data["correction"]["apply_to"] = ["historical"]
        cfg = load_config(str(save_config(self.root, data)))
        result = inspect_config(cfg, check_inputs=True)
        self.assertTrue(result["ok"], result["errors"])
        self.assertEqual(result["model_members"], {"MODEL-A": ["r1i1p1f1"]})
        self.assertEqual({row["label"] for row in result["datasets"]},
                         {"reference", "MODEL-A/historical", "MODEL-A/ssp245"})
        self.assertTrue(all(row["uses"] == ["daily_grid"] for row in result["quality"]["datasets"]))
        self.assertFalse(any("insufficient_models" in warning for warning in result["warnings"]))
        self.assertFalse(Path(cfg.outdir).exists())

    def test_cli_read_only_tile_memory_plan(self):
        data = configuration(self.root, workers=160)
        path = save_config(self.root, data)
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.root.glob("*.nc")}
        for command in (["validate", str(path), "--check-inputs", "--json"],
                        ["run", str(path), "--dry-run", "--json"]):
            response = subprocess.run([sys.executable, str(CLI), *command], capture_output=True, text=True)
            self.assertEqual(response.returncode, 0, response.stderr + response.stdout)
            result = json.loads(response.stdout)
            self.assertEqual(result["stages"], ["daily_grid", "report"])
            plan = result["daily_grid_plan"]
            self.assertEqual(plan["task_count"], 8)
            self.assertEqual(plan["tile_count"], 4)
            self.assertEqual(plan["requested_workers"], 160)
            self.assertLessEqual(plan["estimated_total_mb"], plan["memory_budget_mb"])
            self.assertEqual(result["parallel"]["effective_workers"], plan["effective_workers"])
        self.assertFalse((self.root / "daily_grid").exists())
        self.assertEqual(before, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.root.glob("*.nc")})

    def test_no_overlap_and_partial_target_policy(self):
        data = configuration(self.root)
        data["grid"] = {"lat": [50.0, 60.0], "lon": [20.0, 30.0]}
        result = inspect_config(load_config(str(save_config(self.root, data))), check_inputs=True)
        self.assertFalse(result["ok"])
        self.assertTrue(any("spatial_grid_no_overlap" in error for error in result["errors"]))
        data["grid"]["lat"] = [-10.0, 0.0, 10.0, 20.0]
        data["quality"]["coverage"] = "warn"
        result = inspect_config(load_config(str(save_config(self.root, data))), check_inputs=True)
        self.assertTrue(result["ok"], result["errors"])
        self.assertTrue(any("partial_coverage" in warning for warning in result["warnings"]))

    def test_platform_cap_is_planned_without_changing_scientific_fingerprint(self):
        from cmipkit import parallel
        from cmipkit.grid_daily import build_plan
        data = configuration(self.root, workers=160)
        data["daily_grid"]["memory_budget_mb"] = 8192
        cfg = load_config(str(save_config(self.root, data)))
        with patch.object(parallel, "platform_worker_limit", return_value=None):
            unlimited = build_plan(cfg)
        with patch.object(parallel, "platform_worker_limit", return_value=2):
            limited = build_plan(cfg)
        self.assertEqual(unlimited["public"]["effective_workers"], 8)
        self.assertEqual(limited["public"]["requested_workers"], 160)
        self.assertEqual(limited["public"]["platform_worker_limit"], 2)
        self.assertEqual(limited["public"]["effective_workers"], 2)
        self.assertEqual(limited["public"]["io_workers"], 2)
        self.assertTrue(any("Windows process-wait limit" in item for item in limited["public"]["warnings"]))
        self.assertEqual(unlimited["fingerprint"], limited["fingerprint"])
        self.assertLess(limited["public"]["estimated_total_mb"], unlimited["public"]["estimated_total_mb"])
        self.assertFalse(Path(cfg.outdir).exists())

    def test_target_coverage_uses_centers_for_coarse_and_single_cell_grids(self):
        for lat, lon in (([-10.0, 10.0], [20.0, 50.0]), ([0.0], [30.0])):
            with self.subTest(lat=lat, lon=lon):
                data = configuration(self.root)
                data["grid"] = {"lat": lat, "lon": lon}
                result = inspect_config(load_config(str(save_config(self.root, data))), check_inputs=True)
                self.assertTrue(result["ok"], result["errors"])
                self.assertTrue(all(item["coverage_fraction"] == 1.0 for item in result["spatial"]["checks"]))
                self.assertTrue(all(item["coverage_kind"] == "target_cell_centers" for item in result["spatial"]["checks"]))

    def test_grib_is_rejected_before_decoder_entry(self):
        fake = self.root / "obs.grib"
        fake.write_bytes(b"GRIB input must be converted before bounded daily-grid processing")
        data = configuration(self.root)
        data["data"]["reference"]["paths"] = [str(fake)]
        result = inspect_config(load_config(str(save_config(self.root, data))), check_inputs=True)
        self.assertFalse(result["ok"])
        self.assertTrue(any("daily_grid_netcdf_required" in error for error in result["errors"]))
        self.assertFalse(any("unreadable_input" in error for error in result["errors"]))

    def test_cli_memory_cap_and_insufficient_budget(self):
        from cmipkit.grid_daily import build_plan
        data = configuration(self.root, workers=160)
        cfg = load_config(str(save_config(self.root, data)))
        base_plan = build_plan(cfg)["public"]
        one_worker_budget = base_plan["coordinator_reserve_mb"] + base_plan["estimated_worker_mb"]
        for budget, exit_code in ((one_worker_budget, 0), (one_worker_budget - 1, 2)):
            with self.subTest(budget=budget):
                data["daily_grid"]["memory_budget_mb"] = budget
                path = save_config(self.root, data)
                response = subprocess.run([sys.executable, str(CLI), "run", str(path), "--dry-run", "--json"],
                                          capture_output=True, text=True)
                self.assertEqual(response.returncode, exit_code, response.stderr + response.stdout)
                result = json.loads(response.stdout)
                if exit_code == 0:
                    self.assertEqual(result["daily_grid_plan"]["effective_workers"], 1)
                else:
                    self.assertTrue(any("cannot fit one tile worker" in error for error in result["errors"]))
        self.assertFalse((self.root / "daily_grid").exists())

    def test_resume_fingerprint_tracks_numerical_environment_not_runtime_tuning(self):
        from cmipkit import grid_daily
        cfg = load_config(str(save_config(self.root, configuration(self.root))))
        original = grid_daily.build_plan(cfg)
        versions = original["public"]["numerical_environment"]
        self.assertEqual(versions["numpy"], np.__version__)
        self.assertTrue(versions["python"])
        self.assertTrue(versions["netCDF4"])
        self.assertEqual(json.loads(json.dumps(versions)), versions)

        for name, value in (("runtime.workers", 3), ("runtime.worker_threads", 2),
                            ("daily_grid.time_chunk", 10), ("daily_grid.io_workers", 1),
                            ("daily_grid.memory_budget_mb", 4096), ("daily_grid.resume", False)):
            cfg.set_path(name, value)
        tuned = grid_daily.build_plan(cfg)
        self.assertEqual(original["fingerprint"], tuned["fingerprint"])

        installed_version = grid_daily.metadata.version

        def changed_version(package):
            version = installed_version(package)
            return version + ".changed" if package == "numpy" else version

        with patch.object(grid_daily.metadata, "version", side_effect=changed_version):
            upgraded = grid_daily.build_plan(cfg)
        self.assertNotEqual(original["fingerprint"], upgraded["fingerprint"])
        self.assertNotEqual(versions["numpy"], upgraded["public"]["numerical_environment"]["numpy"])
        self.assertFalse(Path(cfg.outdir).exists())


class DailyGridExecutionTests(unittest.TestCase):
    def test_serial_spawn_resume_and_per_cell_numerical_result(self):
        with tempfile.TemporaryDirectory(prefix="cmip_daily_grid_execution_") as temporary:
            root = Path(temporary)
            build_inputs(root)
            before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob("*.nc")}
            results = {}
            for name, workers in (("serial", 1), ("parallel", 2)):
                data = configuration(root, name, workers)
                cfg = load_config(str(save_config(root, data, name + ".yaml")))
                pipe = Pipeline(cfg)
                finished = pipe.run()
                self.assertEqual(set(finished), {"daily_grid", "report"})
                self.assertIsNone(pipe.obs_field)
                self.assertEqual(pipe.series, {})
                self.assertEqual(pipe.ens, {})
                self.assertFalse((Path(cfg.outdir) / "cache").exists())
                result = finished["daily_grid"]
                self.assertEqual(result["status"], "completed")
                self.assertEqual(result["numerical_environment"], result["plan"]["numerical_environment"])
                self.assertEqual(result["numerical_environment"]["numpy"], np.__version__)
                self.assertEqual(result["tiles_completed"], 8)
                self.assertEqual(result["tiles_reused"], 0)
                self.assertEqual(result["parallel"]["effective_workers"], workers)
                self.assertEqual(pipe.parallel["start_method"], result["parallel"]["start_method"])
                if workers == 2:
                    self.assertTrue(result["parallel"]["worker_pids"])
                arrays = {}
                for artifact in result["artifacts"]:
                    if artifact["kind"] != "corrected":
                        continue
                    field = xr.load_dataset(artifact["path"])["tas"]
                    raw = xr.load_dataset(root / f"{artifact['model']}_{artifact['experiment']}.nc")["tas"]
                    bias = 2.0 if artifact["model"] == "MODEL-A" else 3.0
                    np.testing.assert_allclose(field.values, raw.values - bias, rtol=0, atol=1e-10)
                    np.testing.assert_array_equal(field.time.values, raw.time.values)
                    self.assertEqual(field.dims, ("time", "latitude", "longitude"))
                    arrays[(artifact["model"], artifact["experiment"])] = field.values
                self.assertEqual(len(arrays), 4)
                results[name] = arrays
                report = Path(finished["report"]).read_text(encoding="utf-8")
                self.assertIn("daily grid correction", report)
                self.assertIn("estimated_uncompressed_output_gib", report)
                self.assertIn("estimated_workspace_uncompressed_gib", report)
                self.assertIn("categories outside correction.apply_to", report)
                self.assertNotIn("Ensemble", report)
                if name == "parallel":
                    cfg.set_path("runtime.workers", 3)
                    cfg.set_path("daily_grid.time_chunk", 60)
                    cfg.set_path("daily_grid.io_workers", 1)
                    resumed = Pipeline(cfg).run()["daily_grid"]
                    self.assertEqual(resumed["tiles_reused"], 8)
                    self.assertEqual(resumed["tiles_computed"], 0)
            for key, values in results["serial"].items():
                np.testing.assert_array_equal(values, results["parallel"][key])
            self.assertEqual(before, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob("*.nc")})

    def test_apply_to_preserves_unselected_output_and_explicit_stage(self):
        with tempfile.TemporaryDirectory(prefix="cmip_daily_grid_apply_") as temporary:
            root = Path(temporary)
            build_inputs(root)
            data = configuration(root)
            data["data"]["models"]["models"] = ["MODEL-A"]
            data["correction"]["apply_to"] = ["future"]
            cfg = load_config(str(save_config(root, data)))
            finished = Pipeline(cfg).run(["daily_grid"])
            self.assertEqual(set(finished), {"daily_grid"})
            arrays = {item["experiment"]: xr.load_dataset(item["path"])["tas"].values
                      for item in finished["daily_grid"]["artifacts"] if item["kind"] == "corrected"}
            historical = xr.load_dataset(root / "MODEL-A_historical.nc")["tas"].values
            future = xr.load_dataset(root / "MODEL-A_ssp245.nc")["tas"].values
            np.testing.assert_allclose(arrays["historical"], historical, rtol=0, atol=1e-10)
            np.testing.assert_allclose(arrays["ssp245"], future - 2.0, rtol=0, atol=1e-10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
