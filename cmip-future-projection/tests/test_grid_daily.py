"""Whole-grid reference and failure/restart contracts for daily tiled correction.

Expected values call the existing correction.fit/apply on complete fields and
complete application groups. They do not reuse the tiled worker's fitting,
masking, date selection, interpolation or assembly implementation.
"""
from __future__ import annotations

import calendar
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import warnings

import numpy as np
import xarray as xr

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))

from benchmark_daily_grid import make_fixture, write_config, input_hashes, sha256_file  # noqa: E402
from cmipkit import correction  # noqa: E402
from cmipkit.config import ConfigError, load_config, resolve_months  # noqa: E402


def _select(field, years, months):
    wanted = resolve_months(months)
    mm = field.time.dt.month.values
    yy = field.time.dt.year.values
    # Fixtures exercise ANN and DJF; write the ending-year logic independently
    # of the production reader rather than inheriting its selection mistakes.
    if wanted == [12, 1, 2]:
        yy = yy + (mm == 12)
    return field.isel(time=np.flatnonzero(np.isin(mm, wanted) & (yy >= years[0]) & (yy <= years[1])))


def _expected_days(years, months, cal, group):
    wanted = resolve_months(months)
    selected = wanted if group == 0 else [group]
    total = 0
    for label in range(years[0], years[1] + 1):
        for month in selected:
            year = label - 1 if wanted == [12, 1, 2] and month == 12 else label
            if cal == "360_day":
                total += 30
            elif cal in ("noleap", "365_day") and month == 2:
                total += 28
            else:
                total += calendar.monthrange(year, month)[1]
    return total


def _calendar_of(field):
    first = field.time.values[0]
    return getattr(first, "calendar", "standard")


def _read_source(config, role, model=None):
    if role == "reference":
        spec = config["data"]["reference"]
        paths = spec["paths"]
    else:
        spec = config["data"]["models"]
        paths = sorted(Path(spec["root"]).glob(f"{model}_{role}_part*.nc"))
    pieces = []
    for path in paths:
        with xr.open_dataset(path) as ds:
            pieces.append(ds[spec["variable"]].load())
    data = xr.concat(pieces, dim="time").sortby("time").sortby("latitude").sortby("longitude")
    transform = spec.get("units_transform", {})
    data = data * transform.get("scale", 1.0) + transform.get("offset", 0.0)
    grid = config["grid"]
    lat, lon = np.asarray(grid["lat"]), np.asarray(grid["lon"])
    if not (np.array_equal(data.latitude, lat) and np.array_equal(data.longitude, lon)):
        data = data.interp(latitude=lat, longitude=lon, method=grid.get("method", "linear"))
    return data


def monolithic_reference(config, model, experiment):
    """Apply exactly the existing scientific correction to whole test fields."""
    options = config["daily_grid"]
    months, grouping = options["months"], options["grouping"]
    corr = config["correction"]
    baseline = corr.get("params_period") or config["periods"]["reference_climate"]
    obs = _select(_read_source(config, "reference"), baseline, months)
    hist_all = _read_source(config, "historical", model)
    hist = _select(hist_all, baseline, months)
    raw = _read_source(config, experiment, model)
    period_kind = "historical" if experiment == "historical" else "future"
    field = _select(raw, config["periods"][period_kind], months)
    if period_kind not in corr.get("apply_to", ["historical", "future"]) or corr["method"] == "none":
        return field.astype(options["output_dtype"])
    output = field.copy(data=np.full(field.shape, np.nan))
    groups = resolve_months(months) if grouping == "month" else [0]
    for group in groups:
        oi = np.flatnonzero(obs.time.dt.month.values == group) if group else np.arange(obs.sizes["time"])
        hi = np.flatnonzero(hist.time.dt.month.values == group) if group else np.arange(hist.sizes["time"])
        ai = np.flatnonzero(field.time.dt.month.values == group) if group else np.arange(field.sizes["time"])
        o, h, app = obs.isel(time=oi), hist.isel(time=hi), field.isel(time=ai)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered")
            params = correction.fit(o, h, method=corr["method"], multiplicative=corr["multiplicative"],
                                    n_quantiles=corr.get("n_quantiles", 100), lower_bound=corr.get("lower_bound"))
        corrected = correction.apply(params, app, multiplicative=corr["multiplicative"],
                                     lower_bound=corr.get("lower_bound"), upper_bound=corr.get("upper_bound"))
        no, nh = np.isfinite(o).sum(axis=0), np.isfinite(h).sum(axis=0)
        adequate = ((no >= options["min_samples"]) & (nh >= options["min_samples"])
                    & (no >= options["min_valid_fraction"] * _expected_days(baseline, months, _calendar_of(obs), group))
                    & (nh >= options["min_valid_fraction"] * _expected_days(baseline, months, _calendar_of(hist), group)))
        output.values[ai] = np.where(np.asarray(adequate)[None, :, :], corrected.values, np.nan)
    return output.astype(options["output_dtype"])


class DailyGridTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="cmip_grid_daily_")
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def fixture(self, name="fixture", **kwargs):
        return make_fixture(self.root / name, **kwargs)

    def configured(self, config, name="run", workers=None, **options):
        config = copy.deepcopy(config)
        config["project"]["outdir"] = str(self.root / "outputs" / name)
        if workers is not None:
            config["runtime"]["workers"] = workers
        config["daily_grid"].update(options)
        loaded = load_config(str(write_config(config, self.root / "configs" / f"{name}.yaml")))
        return config, loaded

    def run_engine(self, config, name="run", workers=None, **options):
        from cmipkit.grid_daily import run_grid_daily
        actual, loaded = self.configured(config, name, workers, **options)
        result = run_grid_daily(loaded)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["tiles_completed"], result["plan"]["task_count"])
        self.assertTrue(all(Path(a["path"]).is_file() and sha256_file(a["path"]) == a["sha256"]
                            for a in result["artifacts"]))
        return actual, result

    def artifact(self, result, model="MODEL-1", experiment="ssp585", kind="corrected"):
        return next(a for a in result["artifacts"] if a["kind"] == kind and a["model"] == model
                    and a.get("experiment") == experiment)

    def read_field(self, config, result, model="MODEL-1", experiment="ssp585"):
        with xr.open_dataset(self.artifact(result, model, experiment)["path"]) as ds:
            self.assertIn(config["variable"]["name"], ds)
            field = ds[config["variable"]["name"]].load()
            self.assertEqual(field.dims, ("time", "latitude", "longitude"))
            self.assertEqual(field.attrs.get("units"), config["variable"]["units"])
            return field

    def assert_reference(self, config, result, model="MODEL-1", experiment="ssp585"):
        actual = self.read_field(config, result, model, experiment)
        expected = monolithic_reference(config, model, experiment)
        np.testing.assert_array_equal(actual.time.values, expected.time.values)
        np.testing.assert_array_equal(actual.latitude.values, expected.latitude.values)
        np.testing.assert_array_equal(actual.longitude.values, expected.longitude.values)
        np.testing.assert_allclose(actual.values, expected.values, rtol=2e-12, atol=2e-12, equal_nan=True)
        self.assertEqual(actual.dtype, np.dtype(config["daily_grid"]["output_dtype"]))
        return actual

    def test_all_corrections_match_complete_monthly_grid(self):
        config = self.fixture(models=1)
        hashes = input_hashes(self.root / "fixture")
        for method in ("none", "mean", "mean_std", "quantile_mapping", "quantile_delta_mapping"):
            with self.subTest(method=method):
                config["correction"]["method"] = method
                actual, result = self.run_engine(config, method, tile_shape=[2, 3])
                self.assert_reference(actual, result)
                self.assert_reference(actual, result, experiment="historical")
        self.assertEqual(input_hashes(self.root / "fixture"), hashes)

    def test_qdm_full_application_window_and_real_spawn_are_tile_invariant(self):
        config = self.fixture(models=2, with_missing=False)
        first_config, first = self.run_engine(config, "qdm-whole", grouping="all", tile_shape=[4, 5], time_chunk=366)
        second_config, second = self.run_engine(config, "qdm-small", workers=2, grouping="all", tile_shape=[1, 2], time_chunk=7)
        self.assertEqual(second["parallel"]["effective_workers"], 2)
        self.assertGreaterEqual(len(set(second["parallel"]["worker_pids"])), 2)
        self.assertNotIn(os.getpid(), second["parallel"]["worker_pids"])
        for model in ("MODEL-1", "MODEL-2"):
            first_field = self.assert_reference(first_config, first, model)
            second_field = self.assert_reference(second_config, second, model)
            np.testing.assert_array_equal(first_field.values, second_field.values)
        # Confirm this fixture would catch the scientific error of fitting
        # future ranks separately in temporal chunks.
        obs = _select(_read_source(config, "reference"), [2000, 2001], "ANN")
        hist = _select(_read_source(config, "historical", "MODEL-1"), [2000, 2001], "ANN")
        future = _select(_read_source(config, "ssp585", "MODEL-1"), [2030, 2031], "ANN")
        params = correction.fit(obs, hist, method="quantile_delta_mapping", multiplicative=False, n_quantiles=31)
        split = future.sizes["time"] // 2
        incorrect = xr.concat([correction.apply(params, future.isel(time=slice(0, split))),
                               correction.apply(params, future.isel(time=slice(split, None)))], dim="time")
        expected = monolithic_reference(first_config, "MODEL-1", "ssp585")
        self.assertGreater(float(np.nanmax(np.abs(expected.values - incorrect.values))), 0.01)

    def test_apply_to_and_float32_output_preserve_uncorrected_history(self):
        config = self.fixture(models=1)
        config["correction"].update(method="mean", apply_to=["future"])
        actual, result = self.run_engine(config, "float32", output_dtype="float32", compression=4)
        self.assert_reference(actual, result, experiment="historical")
        self.assert_reference(actual, result)
        import netCDF4
        with netCDF4.Dataset(self.artifact(result)["path"]) as ds:
            self.assertEqual(ds.variables["tas"].dtype, np.dtype("float32"))
            self.assertEqual(ds.variables["tas"].filters()["complevel"], 4)

    def test_cf_calendars_and_djf_ending_years(self):
        for cal in ("noleap", "360_day"):
            with self.subTest(calendar=cal):
                config = self.fixture(cal, models=1, calendar=cal, reference_calendar="standard", with_missing=False)
                actual, result = self.run_engine(config, cal, months="DJF", grouping="month", tile_shape=[2, 2])
                field = self.assert_reference(actual, result)
                self.assertEqual(field.time.values[0].year, 2029)
                self.assertEqual(field.time.values[0].month, 12)
                self.assertEqual(field.time.values[-1].year, 2031)
                self.assertEqual(field.time.values[-1].month, 2)
                self.assertEqual(field.sizes["time"], 180)
                self.assertEqual(getattr(field.time.values[0], "calendar"), cal)
                with xr.open_dataset(self.artifact(result, experiment=None, kind="parameters")["path"]) as ds:
                    self.assertEqual(set(ds.group.values), {12, 1, 2})
                    self.assertEqual(int(ds.expected_n_obs.sel(group=2)), 57)
                    self.assertEqual(int(ds.expected_n_mod.sel(group=2)), 60 if cal == "360_day" else 56)

    def test_custom_historical_experiment_is_preserved_in_product_metadata(self):
        config = self.fixture(models=1, with_missing=False)
        experiment = "hist-alt"
        config["data"]["models"]["historical_experiment"] = experiment
        for original in Path(config["data"]["models"]["root"]).glob("*_historical_part*.nc"):
            with xr.open_dataset(original) as ds:
                changed = ds.load()
            changed.attrs["experiment_id"] = experiment
            replacement = original.with_name(original.name.replace("_historical_", f"_{experiment}_"))
            changed.to_netcdf(replacement, engine="netcdf4")
            original.unlink()
        _, result = self.run_engine(config, "custom-experiment", tile_shape=[4, 5])
        corrected = [item for item in result["artifacts"] if item["kind"] == "corrected"]
        self.assertEqual({item["experiment"] for item in corrected}, {experiment, "ssp585"})
        with xr.open_dataset(self.artifact(result, experiment=experiment)["path"]) as ds:
            self.assertEqual(ds.attrs["experiment"], experiment)
            self.assertEqual(ds.attrs["source_experiment"], experiment)
            self.assertEqual(ds.tas.attrs["_cmip_experiment_id"], experiment)
            self.assertTrue(np.isfinite(ds.tas.values).all())
        diagnostics = [json.loads(line) for line in Path(result["diagnostics"]["file"]).read_text().splitlines()]
        self.assertEqual({item["experiment"] for item in diagnostics[0]["diagnostics"]["products"]},
                         {experiment, "ssp585"})

    def test_custom_baseline_and_scenario_experiment_collision_fails_before_outputs(self):
        config = self.fixture(models=1, with_missing=False)
        config["data"]["models"]["historical_experiment"] = "ssp585"
        destination = self.root / "outputs" / "experiment-collision"
        with self.assertRaisesRegex(ConfigError, "configured historical_experiment"):
            self.configured(config, "experiment-collision")
        self.assertFalse(destination.exists())

    def test_regridding_uses_neighbor_support_before_tiling(self):
        config = self.fixture(models=1, with_missing=False)
        before = input_hashes(self.root / "fixture")
        config["grid"].update(lat=[30.5, 32.0, 34.5, 35.5], lon=[100.5, 102.0, 104.5, 107.5])
        actual, result = self.run_engine(config, "regrid", tile_shape=[1, 2], time_chunk=11)
        self.assert_reference(actual, result)
        self.assertEqual(before, input_hashes(self.root / "fixture"))

    def test_absent_dates_count_against_expected_calendar_exposure(self):
        config = self.fixture(models=1, with_missing=False)
        reference = Path(config["data"]["reference"]["paths"][1])
        with xr.open_dataset(reference) as ds:
            altered = ds.load()
        chosen = ~((altered.time.dt.month == 1) & (altered.time.dt.day <= 15))
        altered = altered.isel(time=np.flatnonzero(chosen.values))
        temporary = reference.with_suffix(".replacement.nc")
        altered.to_netcdf(temporary, engine="netcdf4")
        temporary.replace(reference)
        actual, result = self.run_engine(config, "absent-day")
        field = self.assert_reference(actual, result)
        self.assertTrue(bool(field.where(field.time.dt.month == 1, drop=True).isnull().all()))
        self.assertTrue(bool(field.where(field.time.dt.month == 2, drop=True).notnull().any()))
        with xr.open_dataset(self.artifact(result, experiment=None, kind="parameters")["path"]) as ds:
            self.assertEqual(int(ds.expected_n_obs.sel(group=1)), 62)
            np.testing.assert_array_equal(ds.n_obs.sel(group=1), np.full((4, 5), 47))
            np.testing.assert_allclose(ds.valid_fraction_obs.sel(group=1), 47 / 62)

    def test_resume_reuse_corruption_and_invalidation(self):
        from cmipkit.grid_daily import build_plan, run_grid_daily
        config = self.fixture(models=1, with_missing=False)
        _, first = self.run_engine(config, "resume")
        total = first["plan"]["task_count"]
        config2, loaded = self.configured(config, "resume", workers=2, io_workers=1, memory_budget_mb=1536)
        second = run_grid_daily(loaded)
        self.assertEqual(second["tiles_reused"], total)
        self.assertEqual(second["tiles_computed"], 0)
        self.assertTrue(all(a.get("reused") for a in second["artifacts"]))
        self.assertEqual(first["fingerprint"], second["fingerprint"])
        plan = build_plan(loaded)
        checkpoint = Path(plan["tasks"][0]["directory"])
        shard = next(checkpoint.glob("*.nc"))
        with shard.open("ab") as stream:
            stream.write(b"deliberate corrupt checkpoint suffix")
        third = run_grid_daily(loaded)
        self.assertEqual(third["tiles_reused"], total - 1)
        self.assertEqual(third["tiles_computed"], 1)
        self.assert_reference(config2, third)
        final_path = Path(self.artifact(third)["path"])
        final_path.write_bytes(b"deliberately truncated final output")
        fourth = run_grid_daily(loaded)
        self.assertEqual(fourth["tiles_reused"], total)
        self.assertFalse(self.artifact(fourth)["reused"])
        self.assert_reference(config2, fourth)
        raw_path = Path(plan["sources"]["reference"]["files"][0]["path"])
        stamp = raw_path.stat()
        os.utime(raw_path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1000000))
        fifth = run_grid_daily(loaded)
        self.assertNotEqual(fourth["fingerprint"], fifth["fingerprint"])
        self.assertEqual(fifth["tiles_reused"], 0)
        config2["correction"]["n_quantiles"] = 17
        _, changed = self.configured(config2, "resume")
        sixth = run_grid_daily(changed)
        self.assertNotEqual(fifth["fingerprint"], sixth["fingerprint"])
        self.assertEqual(sixth["tiles_reused"], 0)

    def test_budget_planning_is_bounded_and_low_budget_fails_before_outputs(self):
        from cmipkit.grid_daily import build_plan
        config = self.fixture(models=2, with_missing=False)
        _, loaded = self.configured(config, "planning", workers=160, memory_budget_mb=10000)
        initial = build_plan(loaded)["public"]
        budget = initial["coordinator_reserve_mb"] + 2 * initial["estimated_worker_mb"]
        _, loaded2 = self.configured(config, "planning", workers=160, memory_budget_mb=budget, io_workers=1)
        public = build_plan(loaded2)["public"]
        self.assertEqual(public["effective_workers"], 2)
        self.assertEqual(public["io_workers"], 1)
        self.assertLessEqual(public["estimated_total_mb"], public["memory_budget_mb"])
        self.assertFalse(Path(loaded2.outdir).exists())
        low = initial["coordinator_reserve_mb"] + initial["estimated_worker_mb"] - 1
        _, loaded3 = self.configured(config, "too-small", memory_budget_mb=low)
        with self.assertRaisesRegex(ConfigError, "memory_budget"):
            build_plan(loaded3)
        self.assertFalse(Path(loaded3.outdir).exists())

    def test_failed_merge_publishes_no_partial_final_and_resume_keeps_tiles(self):
        from cmipkit import grid_daily
        config = self.fixture(models=1, with_missing=False)
        actual, loaded = self.configured(config, "interrupted-merge")
        real_chunks = grid_daily._chunk_slices
        def fail_after_write(shape, max_values, limits=None):
            for slices in real_chunks(shape, max_values, limits):
                yield slices
                raise RuntimeError("synthetic interrupted NetCDF assembly")
        with mock.patch.object(grid_daily, "_chunk_slices", fail_after_write):
            with self.assertRaisesRegex(RuntimeError, "synthetic interrupted"):
                grid_daily.run_grid_daily(loaded)
        root = Path(loaded.outdir) / "daily_grid"
        failed = json.loads((root / "manifest.json").read_text())
        self.assertEqual(failed["status"], "failed")
        self.assertFalse(list((root / "parameters").glob("*.nc")))
        self.assertFalse(list((root / "corrected").glob("*.nc")))
        self.assertFalse(list(root.rglob("*.partial")))
        recovered = grid_daily.run_grid_daily(loaded)
        self.assertEqual(recovered["tiles_reused"], recovered["plan"]["task_count"])
        self.assertEqual(recovered["tiles_computed"], 0)
        self.assert_reference(actual, recovered)

    def test_conflicting_daily_axis_and_negative_ratio_input_are_rejected(self):
        from cmipkit.grid_daily import build_plan, run_grid_daily
        config = self.fixture(models=1, with_missing=False, variable="pr")
        config["correction"]["multiplicative"] = "auto"
        source_path = Path(config["data"]["reference"]["paths"][1])
        with xr.open_dataset(source_path) as ds:
            altered = ds.load()
        altered["pr"].values[0, 0, 0] = -1.0
        temporary = source_path.with_suffix(".replacement.nc")
        altered.to_netcdf(temporary, engine="netcdf4")
        temporary.replace(source_path)
        _, loaded = self.configured(config, "negative")
        self.assertTrue(build_plan(loaded)["public"]["multiplicative_resolved"])
        with self.assertRaises((ValueError, ConfigError)):
            run_grid_daily(loaded)
        self.assertFalse(list((Path(loaded.outdir) / "daily_grid" / "corrected").glob("*.nc")))
        duplicated = xr.concat([altered, altered.isel(time=[0])], dim="time").sortby("time")
        duplicated.to_netcdf(temporary, engine="netcdf4")
        temporary.replace(source_path)
        _, duplicate_cfg = self.configured(config, "duplicate")
        with self.assertRaises((ValueError, ConfigError)):
            build_plan(duplicate_cfg)
        self.assertFalse(Path(duplicate_cfg.outdir).exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
