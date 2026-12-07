"""Regression tests for v1.3.2 spatial configuration preflight.

These tests intentionally exercise the configuration-level contract rather
than a particular map projection.  They use tiny annual NetCDF fields so that
the checks remain fast and deterministic on every CI platform.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import xarray as xr
import yaml

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))

from cmipkit.config import ConfigError, DEFAULTS, load_config, validate_config
from cmipkit.preflight import inspect_config


def _codes(value):
    """Collect finding codes from any nested preflight result."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            if isinstance(node.get("code"), str):
                found.append(node["code"])
            for item in node.values():
                walk(item)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(value)
    return found


class SpatialPreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="cmip_spatial_")
        self.root = Path(self.tmp.name)
        self.data = self.root / "data"
        self.data.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def _write_field(self, filename, lon, lat=(0.0, 10.0), years=(2000, 2001), value=1.0):
        values = np.full((len(years), len(lat), len(lon)), float(value))
        da = xr.DataArray(
            values,
            dims=("time", "latitude", "longitude"),
            coords={"time": np.asarray(years, dtype="int64"),
                    "latitude": np.asarray(lat, dtype=float),
                    "longitude": np.asarray(lon, dtype=float)},
            name="tas",
            attrs={"units": "K", "source_id": "A"},
        )
        da.to_netcdf(self.data / filename)

    def _config(self, *, bbox, region, target_lon=None, target_lat=None,
                coverage="warn", reference_lon=None, model_lon=None):
        """Create a minimal grid configuration and matching annual files."""
        reference_lon = list(reference_lon if reference_lon is not None else [80., 100., 120., 140.])
        model_lon = list(model_lon if model_lon is not None else reference_lon)
        target_lon = list(target_lon if target_lon is not None else reference_lon)
        target_lat = list(target_lat if target_lat is not None else [0., 10.])
        self._write_field("reference.nc", reference_lon)
        self._write_field("A_historical.nc", model_lon, value=2.)
        self._write_field("A_ssp245.nc", model_lon, years=(2002, 2003), value=3.)

        cfg = copy.deepcopy(DEFAULTS)
        cfg.update({
            "project": {"name": "spatial", "outdir": str(self.root / "output")},
            "variable": {"name": "tas", "units": "K"},
            "data": {
                "reference": {
                    "kind": "grid", "paths": [str(self.data / "reference.nc")],
                    "years": [2000, 2001], "variable": "tas", "bbox": dict(bbox),
                    "aggregate": {"months": "ANN", "frequency": "annual",
                                   "stat": "mean", "require_complete": True,
                                   "min_valid_fraction": 1.0},
                },
                "models": {
                    "kind": "grid", "root": str(self.data),
                    "pattern": "{root}/{model}_{experiment}.nc",
                    "variable": "tas", "models": ["A"],
                    "scenarios": ["ssp245"], "members": ["r1i1p1f1"],
                    "member_combine": "first", "bbox": dict(bbox),
                    "aggregate": {"months": "ANN", "frequency": "annual",
                                   "stat": "mean", "require_complete": True,
                                   "min_valid_fraction": 1.0},
                },
            },
            "grid": {"lat": target_lat, "lon": target_lon,
                     "method": "linear", "lon_360": True},
            "periods": {"historical": [2000, 2001], "future": [2002, 2003],
                         "reference_climate": [2000, 2001],
                         "future_windows": [[2002, 2003]]},
            "index": {"type": "region_mean", "region": dict(region)},
            "correction": {"method": "none"},
            "ensemble": {"min_models": 1},
            "extremes": {"enabled": False},
            "plots": {"figures": []},
            "quality": {"coverage": coverage, "scan": "headers"},
            "runtime": {"verbose": False},
        })
        path = self.root / "config.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        return load_config(str(path))

    def _inspect(self, cfg):
        result = inspect_config(cfg, check_inputs=True)
        # Keep this diagnostic useful when a platform-specific backend fails.
        if not result["ok"]:
            result["_debug_codes"] = _codes(result)
        return result

    def test_matching_region_and_target_grid_pass(self):
        cfg = self._config(
            bbox={"lat": [0., 10.], "lon": [80., 140.]},
            region={"lat": [0., 10.], "lon": [100., 120.]},
            target_lon=[80., 100., 120., 140.],
        )
        result = self._inspect(cfg)
        self.assertTrue(result["ok"], result)
        self.assertFalse(any(code.startswith("spatial_") for code in _codes(result)), result)

    def test_negative_and_zero_to_360_longitudes_are_equivalent(self):
        # The file and bbox use -180..180, while the index and target grid use
        # 0..360.  The same physical box must be accepted after normalization.
        cfg = self._config(
            bbox={"lat": [0., 10.], "lon": [-150., -90.]},
            region={"lat": [0., 10.], "lon": [210., 270.]},
            reference_lon=[-150., -120., -90.],
            model_lon=[-150., -120., -90.],
            target_lon=[210., 240., 270.],
        )
        result = self._inspect(cfg)
        self.assertTrue(result["ok"], result)

    def test_dateline_crossing_region_is_supported(self):
        # [170, -170] means the 20-degree sector crossing 180E, rather than an
        # empty interval.  Both input bboxes and the index may use this form.
        cfg = self._config(
            bbox={"lat": [0., 10.], "lon": [170., -170.]},
            region={"lat": [0., 10.], "lon": [175., -175.]},
            reference_lon=[170., 175., 180., 185., 190.],
            model_lon=[170., 175., 180., 185., 190.],
            target_lon=[170., 180., 190.],
        )
        result = self._inspect(cfg)
        self.assertTrue(result["ok"], result)

    def test_no_spatial_overlap_is_a_hard_error(self):
        cfg = self._config(
            bbox={"lat": [0., 10.], "lon": [80., 140.]},
            region={"lat": [0., 10.], "lon": [-125., -100.]},
        )
        result = self._inspect(cfg)
        self.assertFalse(result["ok"], result)
        self.assertTrue(any(code == "spatial_no_overlap" for code in _codes(result)), result)

    def test_short_reversed_region_is_rejected_during_config_load(self):
        """A west/east typo must fail before any NetCDF is opened."""
        with self.assertRaisesRegex(ConfigError, "reversed"):
            self._config(
                bbox={"lat": [0., 10.], "lon": [80., 140.]},
                region={"lat": [0., 10.], "lon": [-100., -125.]},
            )

    def test_partial_spatial_overlap_warns_by_default(self):
        cfg = self._config(
            bbox={"lat": [0., 10.], "lon": [80., 140.]},
            region={"lat": [0., 10.], "lon": [120., 150.]},
            coverage="warn",
        )
        result = self._inspect(cfg)
        self.assertTrue(result["ok"], result)
        self.assertTrue(any(code == "spatial_partial_coverage" for code in _codes(result)), result)

    def test_partial_spatial_overlap_is_error_when_coverage_policy_is_error(self):
        cfg = self._config(
            bbox={"lat": [0., 10.], "lon": [80., 140.]},
            region={"lat": [0., 10.], "lon": [120., 150.]},
            coverage="error",
        )
        result = self._inspect(cfg)
        self.assertFalse(result["ok"], result)
        self.assertTrue(any(code == "spatial_partial_coverage" for code in _codes(result)), result)

    def test_target_grid_outside_selected_bbox_is_rejected(self):
        cfg = self._config(
            bbox={"lat": [0., 10.], "lon": [80., 140.]},
            region={"lat": [0., 10.], "lon": [100., 120.]},
            target_lon=[0., 10., 20.],
        )
        result = self._inspect(cfg)
        self.assertFalse(result["ok"], result)
        self.assertTrue(any("spatial" in code and "grid" in code for code in _codes(result)), result)

    def test_actual_header_coordinates_cannot_hide_behind_a_broad_bbox(self):
        """Header coordinates are checked after the cheap config-level audit."""
        cfg = self._config(
            # The metadata bbox claims the requested domain is available, but
            # the actual files contain a disjoint coordinate range.
            bbox={"lat": [0., 10.], "lon": [80., 140.]},
            region={"lat": [0., 10.], "lon": [100., 120.]},
            reference_lon=[0., 20., 40.],
            model_lon=[0., 20., 40.],
        )
        result = self._inspect(cfg)
        self.assertFalse(result["ok"], result)
        self.assertTrue(any(code == "spatial_grid_no_overlap" for code in _codes(result)), result)

    def test_result_is_json_serializable(self):
        cfg = self._config(
            bbox={"lat": [0., 10.], "lon": [80., 140.]},
            region={"lat": [0., 10.], "lon": [100., 120.]},
        )
        result = self._inspect(cfg)
        json.dumps(result, allow_nan=False)

    def test_events_template_is_present_and_config_validates(self):
        """The released event template must itself be a valid starting point."""
        template = SKILL / "templates" / "config_events.yaml"
        self.assertTrue(template.is_file(), template)
        cfg = load_config(str(template))
        errors, _warnings = validate_config(cfg)
        self.assertEqual(errors, [], errors)


if __name__ == "__main__":
    unittest.main(verbosity=2)
