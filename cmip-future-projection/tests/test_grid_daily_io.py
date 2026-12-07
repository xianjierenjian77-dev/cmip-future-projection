"""Focused bounded-I/O and per-cell statistical contracts for daily grids."""
from pathlib import Path
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cmipkit import grid_daily, grid_daily_worker, io
from cmipkit.config import Config, ConfigError
from cmipkit.grid_daily_io import inspect_source, load_tile
from cmipkit.grid_daily_worker import apply_groups, execute_tile, fit_groups, initialize_worker


def field(dates, lat=(0., 1.), lon=(0., 1.), values=None):
    shape = (len(dates), len(lat), len(lon))
    if values is None:
        values = np.arange(len(dates), dtype=float)[:, None, None] + np.zeros(shape)
    return xr.DataArray(np.broadcast_to(values, shape).copy(),
                        dims=("time", "latitude", "longitude"),
                        coords={"time": dates, "latitude": list(lat), "longitude": list(lon)},
                        name="tas", attrs={"units": "K"})


class TiledDailyIO(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="cmip_daily_io_")
        self.root = Path(self.temp.name)
        self.spec = {"kind": "grid", "variable": "tas"}
        self.dates = np.arange(np.datetime64("2000-01-01"), np.datetime64("2000-01-15"))

    def tearDown(self):
        self.temp.cleanup()

    def write(self, name, data):
        path = self.root / name
        data.to_netcdf(path)
        return str(path)

    def netcdf_publishers(self):
        data = field(self.dates)
        shard = self.root / "shard.nc"
        config = Config({"daily_grid": {"tile_shape": [2, 2], "time_chunk": 3, "compression": 1}})
        plan = {"target_grid": {axis: data[axis].values for axis in ("latitude", "longitude")},
                "fingerprint": "flush-contract"}

        def write_shard(destination):
            grid_daily_worker._atomic_netcdf(data.to_dataset(), destination,
                                            compression=1, time_chunk=3)

        def merge(destination):
            grid_daily._merge_artifact([{"path": str(shard), "bounds": [0, 2, 0, 2]}],
                                      destination, plan, config, kind="corrected",
                                      model="M", experiment="historical")

        return data, shard, write_shard, merge

    def test_netcdf_publishers_sync_writable_descriptors_before_replacement(self):
        data, shard, write_shard, merge = self.netcdf_publishers()
        real_sync, real_replace = os.fsync, os.replace
        calls = []

        def writable_sync(descriptor):
            # A zero-byte write changes no contents, but rejects read-only
            # descriptors on POSIX, reproducing Windows' stricter fsync need.
            os.write(descriptor, b"")
            real_sync(descriptor)
            calls.append("sync")

        def replace_after_sync(source, destination):
            self.assertEqual(calls[-1], "sync")
            real_replace(source, destination)
            calls.append("replace")

        with mock.patch.object(os, "fsync", side_effect=writable_sync), \
                mock.patch.object(os, "replace", side_effect=replace_after_sync):
            write_shard(shard)
            merge(self.root / "merged.nc")
        self.assertEqual(calls, ["sync", "replace", "sync", "replace"])
        for path in (shard, self.root / "merged.nc"):
            with xr.open_dataset(path) as output:
                np.testing.assert_array_equal(output.tas.values, data.values)

    def test_failed_netcdf_sync_preserves_destinations_and_removes_temporary_files(self):
        _, shard, write_shard, merge = self.netcdf_publishers()
        write_shard(shard)
        for name, publish in (("tile", write_shard), ("assembled", merge)):
            with self.subTest(publisher=name):
                destination = self.root / f"{name}.nc"
                publish(destination)
                original = destination.read_bytes()
                with mock.patch.object(os, "fsync", side_effect=OSError("synthetic flush failure")):
                    with self.assertRaisesRegex(OSError, "synthetic flush failure"):
                        publish(destination)
                self.assertEqual(destination.read_bytes(), original)
                destination.unlink()
                with mock.patch.object(os, "fsync", side_effect=OSError("synthetic flush failure")):
                    with self.assertRaisesRegex(OSError, "synthetic flush failure"):
                        publish(destination)
                self.assertFalse(destination.exists())
                self.assertFalse(list(self.root.glob(".daily-grid-*")))
                self.assertFalse(list(self.root.glob("*.partial")))

    def test_headers_are_value_free_and_multifile_times_sort_once(self):
        data = field(self.dates)
        paths = [self.write("late.nc", data.isel(time=slice(7, None))),
                 self.write("early.nc", data.isel(time=slice(0, 7)))]
        with mock.patch.object(xr.DataArray, "load", side_effect=AssertionError("data read in inspection")):
            source = inspect_source(paths, self.spec, [2000, 2000], [1])
        np.testing.assert_array_equal(source["time"], self.dates)
        self.assertEqual(source["expected_counts"], {1: 31})
        result = load_tile(source, {"latitude": np.array([0., 1.]), "longitude": np.array([0., 1.])},
                           (0, 2, 0, 2), 1000, time_chunk=3)
        np.testing.assert_array_equal(result, data)

    def test_raw_reads_select_spatial_support_before_load_and_guard(self):
        data = field(self.dates, lat=np.arange(20.), lon=np.arange(0., 360., 10.))
        source = inspect_source([self.write("global.nc", data)], self.spec, [2000, 2000], [1])
        grid = {"latitude": np.array([2.5, 3.5]), "longitude": np.array([-5., 5.])}
        shapes, original = [], xr.DataArray.load

        def traced(array, *args, **kwargs):
            if array.name == "tas":
                shapes.append(array.shape)
            return original(array, *args, **kwargs)

        with mock.patch.object(xr.DataArray, "load", traced):
            result = load_tile(source, grid, (0, 2, 0, 2), 1000, time_chunk=2)
        self.assertTrue(shapes)
        self.assertTrue(all(t <= 2 and y <= 3 and x <= 3 for t, y, x in shapes), shapes)
        np.testing.assert_allclose(result, io.regrid(data, grid))
        with mock.patch.object(xr.DataArray, "load", side_effect=AssertionError("guard read values")):
            with self.assertRaisesRegex(ConfigError, "memory guard"):
                load_tile(source, grid, (0, 2, 0, 2), 20)

    def test_global_seam_and_regional_crossing_match_full_regrid(self):
        for longitude in ((0., 90., 180., 270.), (350., 0., 10.)):
            values = (np.arange(len(self.dates))[:, None, None]
                      + np.array([0., 2.])[None, :, None]
                      + np.cos(np.deg2rad(longitude))[None, None, :])
            data = field(self.dates, lon=longitude, values=values)
            source = inspect_source([self.write("seam.nc", data)], self.spec, [2000, 2000], [1])
            grid = {"latitude": np.array([.25, .75]), "longitude": np.array([-5., 0., 5.])}
            for method in ("linear", "nearest"):
                with self.subTest(lon=longitude, method=method):
                    result = load_tile(source, grid, (0, 2, 0, 3), 1000, time_chunk=3, method=method)
                    np.testing.assert_allclose(result, io.regrid(data, grid, method), atol=1e-12)

    def test_no_extrapolation_and_exact_grid_nan_preservation(self):
        data = field(self.dates, lat=(0., 1., 2.), lon=(0., 1., 2.))
        data.values[:, 1, 1] = np.nan
        source = inspect_source([self.write("nan.nc", data)], self.spec, [2000, 2000], [1])
        exact = {"latitude": np.arange(3.), "longitude": np.arange(3.)}
        result = load_tile(source, exact, (0, 3, 0, 3), 1000)
        np.testing.assert_array_equal(result, data)
        outside = {"latitude": np.array([-1., 1.]), "longitude": np.array([-1., 1.])}
        result = load_tile(source, outside, (0, 2, 0, 2), 1000)
        self.assertTrue(np.isnan(result.values).all())

    def test_duplicate_days_and_conflicting_cyclic_columns_are_rejected(self):
        data = field(self.dates)
        path = self.write("dates.nc", data)
        duplicate = self.write("duplicate.nc", data.isel(time=[0, 1]))
        with self.assertRaisesRegex(ConfigError, "unique daily timestamps"):
            inspect_source([path, duplicate], self.spec, [2000, 2000], [1])
        cyclic = field(self.dates, lon=(0., 120., 240., 360.))
        cyclic.values[:, :, -1] += 1
        source = inspect_source([self.write("cyclic.nc", cyclic)], self.spec, [2000, 2000], [1])
        with self.assertRaisesRegex(ConfigError, "conflicting duplicate cyclic"):
            load_tile(source, {"latitude": np.array([0.]), "longitude": np.array([0.])},
                      (0, 1, 0, 1), 1000)

    def test_infinity_and_changed_inputs_cannot_silently_pass(self):
        data = field(self.dates)
        data.values[0, 0, 0] = np.inf
        path = self.write("inf.nc", data)
        source = inspect_source([path], self.spec, [2000, 2000], [1])
        grid = {"latitude": np.array([0.]), "longitude": np.array([0.])}
        with self.assertRaisesRegex(ConfigError, "infinite daily input"):
            load_tile(source, grid, (0, 1, 0, 1), 1000)
        Path(path).touch()
        with self.assertRaisesRegex(ConfigError, "changed after planning"):
            load_tile(source, grid, (0, 1, 0, 1), 1000)

    def test_cf_djf_uses_ending_year_and_calendar_exposure(self):
        dates = xr.date_range("1999-12-01", periods=90, freq="D", calendar="360_day", use_cftime=True)
        data = field(dates, lat=(0.,), lon=(0.,))
        path = self.write("360.nc", data)
        source = inspect_source([path], self.spec, [2000, 2000], [12, 1, 2])
        self.assertEqual(source["calendar"], "360_day")
        self.assertEqual(source["expected_counts"], {12: 30, 1: 30, 2: 30})
        grid = {"latitude": np.array([0.]), "longitude": np.array([0.])}
        result = load_tile(source, grid, (0, 1, 0, 1), 1000, time_chunk=11)
        np.testing.assert_array_equal(result.time, dates)
        self.assertEqual(result.time.encoding["calendar"], "360_day")

    def test_missing_dates_reduce_coverage_against_each_own_calendar(self):
        obs_dates = np.arange(np.datetime64("2000-02-01"), np.datetime64("2000-03-01"))[:20]
        mod_dates = xr.date_range("2000-02-01", periods=28, freq="D", calendar="noleap", use_cftime=True)
        obs, mod = field(obs_dates, lat=(0.,), lon=(0.,)), field(mod_dates, lat=(0.,), lon=(0.,))
        params, diagnostic = fit_groups(obs, mod, baseline=[2000, 2000], months=[2],
                                       method="mean", min_samples=5, min_valid_fraction=.8)
        self.assertEqual(params.expected_n_obs.item(), 29)
        self.assertEqual(params.expected_n_mod.item(), 28)
        self.assertAlmostEqual(params.valid_fraction_obs.item(), 20 / 29)
        self.assertEqual(params.valid.item(), 0)
        self.assertEqual(diagnostic["invalid_cell_groups"], 1)
        permissive, _ = fit_groups(obs, mod, baseline=[2000, 2000], months=[2],
                                  method="mean", min_samples=5, min_valid_fraction=0)
        self.assertEqual(permissive.valid.item(), 1)

    def test_all_missing_calibration_masks_correction_but_not_none(self):
        obs, hist = field(self.dates, values=np.nan), field(self.dates)
        for method in ("none", "quantile_delta_mapping"):
            params, _ = fit_groups(obs, hist, baseline=[2000, 2000], months=[1],
                                   method=method, min_samples=5, min_valid_fraction=0)
            result = apply_groups(params, hist, months=[1])
            if method == "none":
                np.testing.assert_array_equal(result, hist)
                self.assertTrue(params.valid.values.all())
            else:
                self.assertTrue(np.isnan(result.values).all())
                self.assertFalse(params.valid.values.any())

    def test_wet_dry_qdm_conflict_is_persisted_as_invalid(self):
        hist = field(self.dates, values=np.zeros((14, 1, 1)))
        obs = hist + 1
        params, diagnostic = fit_groups(obs, hist, baseline=[2000, 2000], months=[1],
                                       method="quantile_delta_mapping", multiplicative=True,
                                       min_samples=5, min_valid_fraction=0)
        self.assertFalse(params.valid.values.any())
        self.assertEqual(diagnostic["transfer_invalid_cell_groups"], 4)
        self.assertTrue(np.isnan(apply_groups(params, hist, months=[1], multiplicative=True)).all())

    def test_grib_is_rejected_before_opening_or_claiming_bounded_reads(self):
        with mock.patch.object(io, "_field_headers", side_effect=AssertionError("GRIB was inspected")):
            with self.assertRaisesRegex(ConfigError, "requires NetCDF"):
                inspect_source([str(self.root / "global.grib")], self.spec, [2000, 2000], [1])

    def test_float32_overflow_does_not_commit_a_tile(self):
        data = field(self.dates, lat=(0.,), lon=(0.,), values=1e40)
        source = inspect_source([self.write("large.nc", data)], self.spec, [2000, 2000], [1])
        context = {
            "config": {"variable": {"name": "tas"}, "daily_grid": {"months": [1],
                        "min_samples": 5, "min_valid_fraction": 0, "output_dtype": "float32"},
                       "correction": {"method": "none"},
                       "periods": {"reference_climate": [2000, 2000]}},
            "sources": {"reference": source, "models": {"M": {"historical": source, "scenarios": {}}}},
            "target_grid": {"latitude": np.array([0.]), "longitude": np.array([0.])},
            "fingerprint": "overflow-test", "multiplicative": False,
        }
        initialize_worker(context)
        import netCDF4
        self.assertEqual(netCDF4.get_chunk_cache()[0], 4 * 1024 * 1024)
        task = {"id": "tile", "model": "M", "bounds": [0, 1, 0, 1],
                "directory": str(self.root / "overflow")}
        with self.assertRaisesRegex(ConfigError, "exceed float32 range"):
            execute_tile(task)
        self.assertFalse((self.root / "overflow" / "complete.json").exists())
        self.assertFalse((self.root / "overflow" / "historical.nc").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
