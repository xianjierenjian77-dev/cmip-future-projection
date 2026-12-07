"""Configuration and spawned-pipeline regression tests for event-rate intervals.

Run with the project's scientific Python environment::

    python cmip-future-projection/tests/test_event_ci_pipeline.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import xarray as xr
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / ".." / "scripts"))
sys.path.insert(0, str(HERE))

from cmipkit.config import ConfigError, load_config  # noqa: E402
from cmipkit.pipeline import Pipeline, _event_bootstrap_seed  # noqa: E402
from test_daily import build  # noqa: E402
from test_events import _event_config  # noqa: E402


def _set(mapping, dotted, value):
    parts = dotted.split(".")
    node = mapping
    for name in parts[:-1]:
        node = node.setdefault(name, {})
    node[parts[-1]] = value


def _strict_json(path):
    def reject(value):
        raise AssertionError(f"non-standard JSON constant: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject)


class EventCIConfigTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cmip_event_ci_config_")
        self.root = Path(self.temporary.name)
        self.path = _event_config(str(self.root), 1, "ci_config")
        self.original = yaml.safe_load(self.path.read_text(encoding="utf-8"))

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, data):
        self.path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    def test_legacy_config_keeps_poisson_defaults(self):
        self.assertNotIn("ci_method", self.original["events"]["correction"])
        cfg = load_config(str(self.path))
        self.assertEqual(cfg.get_path("events.correction.ci_method"), "conditional_poisson")
        self.assertEqual(cfg.get_path("events.correction.confidence"), 0.95)
        self.assertEqual(cfg.get_path("events.correction.bootstrap.n_resamples"), 2000)
        self.assertEqual(cfg.get_path("events.correction.bootstrap.block_length"), 1)
        self.assertEqual(cfg.get_path("events.correction.bootstrap.resampling"), "independent")
        self.assertEqual(cfg.get_path("events.correction.bootstrap.seed"), 0)

    def test_bootstrap_options_and_template_load(self):
        _set(self.original, "events.correction.ci_method", "season_block_bootstrap")
        _set(self.original, "events.correction.confidence", 0.90)
        _set(self.original, "events.correction.bootstrap", {
            "n_resamples": 399, "block_length": 3, "seed": 37,
            "resampling": "paired", "min_seasons": 8,
        })
        self.write(self.original)
        cfg = load_config(str(self.path))
        self.assertEqual(cfg.get_path("events.correction.bootstrap.block_length"), 3)
        self.assertEqual(cfg.get_path("events.correction.bootstrap.resampling"), "paired")
        self.assertEqual(cfg.get_path("events.correction.confidence"), 0.9)
        template = HERE.parent / "templates" / "config_events.yaml"
        self.assertEqual(load_config(str(template)).get_path("events.correction.ci_method"),
                         "conditional_poisson")

    def test_rejects_invalid_ci_configuration(self):
        cases = [
            ("ci_method", "bootstrap"),
            ("confidence", 0), ("confidence", 1), ("confidence", True),
            ("confidence", "0.95"), ("confidence", None),
            ("confidence", float("nan")), ("confidence", float("inf")),
            ("bootstrap.n_resamples", 199), ("bootstrap.n_resamples", True),
            ("bootstrap.n_resamples", 200.0),
            ("bootstrap.block_length", 0), ("bootstrap.block_length", 2.5),
            ("bootstrap.block_length", True),
            ("bootstrap.seed", -1), ("bootstrap.seed", 1.0), ("bootstrap.seed", False),
            ("bootstrap.min_seasons", 1), ("bootstrap.min_seasons", 2.0),
            ("bootstrap.resampling", "auto"),
            ("bootstrap", None),
            ("bootstrap.n_resample", 200),
        ]
        for key, value in cases:
            with self.subTest(key=key, value=value):
                data = yaml.safe_load(yaml.safe_dump(self.original))
                _set(data, "events.correction.ci_method", "season_block_bootstrap")
                _set(data, f"events.correction.{key}", value)
                self.write(data)
                with self.assertRaisesRegex(ConfigError, "events.correction"):
                    load_config(str(self.path))

    def test_unused_bootstrap_does_not_require_season_count(self):
        # There is no reason to reject a Poisson run because an unused
        # bootstrap needs more seasons than this run's historical window.
        _set(self.original, "events.correction.bootstrap.min_seasons", 1000)
        self.write(self.original)
        self.assertEqual(load_config(str(self.path)).get_path("events.correction.ci_method"),
                         "conditional_poisson")


class EventCIPipelineTests(unittest.TestCase):
    def test_seed_stream_identity_is_stable_and_model_specific(self):
        first = _event_bootstrap_seed(123, "MODEL-A")
        self.assertEqual(first, _event_bootstrap_seed(123, "MODEL-A"))
        self.assertNotEqual(first, _event_bootstrap_seed(124, "MODEL-A"))
        self.assertNotEqual(first, _event_bootstrap_seed(123, "MODEL-B"))

    def test_bootstrap_serial_spawn_and_model_order(self):
        with tempfile.TemporaryDirectory(prefix="cmip_event_ci_pipeline_") as temporary:
            root = Path(temporary)
            build(str(root))
            inputs = sorted(root.glob("*.nc"))
            before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
            results = {}
            for name, workers, models in (
                ("serial", 1, ["MODEL-A", "MODEL-B", "MODEL-C"]),
                ("spawn", 2, ["MODEL-A", "MODEL-B", "MODEL-C"]),
                ("reordered", 2, ["MODEL-C", "MODEL-A", "MODEL-B"]),
            ):
                path = _event_config(str(root), workers, name)
                data = yaml.safe_load(path.read_text(encoding="utf-8"))
                data["data"]["models"]["models"] = models
                data["runtime"]["verbose"] = False
                data["events"]["correction"].update(
                    ci_method="season_block_bootstrap", confidence=0.90,
                    bootstrap={"n_resamples": 399, "block_length": 3,
                               "seed": 20261207, "resampling": "independent", "min_seasons": 5},
                )
                path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
                cfg = load_config(str(path))
                pipe = Pipeline(cfg)
                pipe.run(stages=["events", "report"])
                event_dir = Path(cfg.outdir) / "events"
                summary = _strict_json(event_dir / "summary.json")
                json.dumps(summary, allow_nan=False)
                self.assertEqual(summary["ci_method"], "season_block_bootstrap")
                self.assertEqual(summary["confidence_level"], 0.9)
                self.assertEqual(len(summary["models"]), 3)
                self.assertEqual(summary["bootstrap"]["seed"], 20261207)
                for item in summary["models"]:
                    self.assertEqual(item["confidence_level"], 0.9)
                    self.assertEqual(item["factor_ci_low"], item["factor_ci95_low"])
                    self.assertEqual(item["factor_ci_high"], item["factor_ci95_high"])
                    self.assertEqual(item["bootstrap_seed"], _event_bootstrap_seed(20261207, item["model"]))
                    self.assertEqual(item["bootstrap_seed_configured"], 20261207)
                    self.assertIsInstance(item["ci_diagnostics"], list)
                metadata = pipe.parallel["stages"]["events"]
                self.assertEqual(metadata["effective_workers"], workers)
                self.assertEqual(metadata["start_method"], "spawn" if workers > 1 else "serial")
                self.assertEqual(len(metadata["tasks"]), 3)
                if workers > 1:
                    self.assertTrue(metadata["worker_pids"])
                    self.assertNotIn(os.getpid(), metadata["worker_pids"])
                else:
                    self.assertEqual(metadata["worker_pids"], [os.getpid()])
                report = (Path(cfg.outdir) / "report.md").read_text(encoding="utf-8")
                self.assertIn("90% CI", report)
                self.assertIn("season_block_bootstrap", report)
                self.assertIn("block_length=3", report)
                self.assertIn("fixed event threshold", report)
                self.assertNotIn("95% Poisson CI", report)
                with (event_dir / "frequency_factors.csv").open(newline="", encoding="utf-8") as stream:
                    factor_rows = list(csv.DictReader(stream))
                self.assertEqual(len(factor_rows), 3)
                for item in factor_rows:
                    self.assertIsInstance(json.loads(item["ci_diagnostics"]), list)
                with (event_dir / "future_event_counts.csv").open(newline="", encoding="utf-8") as stream:
                    future_rows = list(csv.DictReader(stream))
                factors = {item["model"]: item["factor_applied"] for item in summary["models"]}
                for item in future_rows:
                    self.assertEqual(float(item["frequency_factor"]), factors[item["model"]])
                results[name] = (event_dir, summary)
            for filename in ("frequency_factors.csv", "future_event_counts.csv",
                             "observed_event_counts.csv", "event_catalog.csv", "summary.json"):
                self.assertEqual((results["serial"][0] / filename).read_bytes(),
                                 (results["spawn"][0] / filename).read_bytes(), filename)
            by_model = lambda summary: {item["model"]: item for item in summary["models"]}
            self.assertEqual(by_model(results["serial"][1]), by_model(results["reordered"][1]))
            self.assertEqual(before, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})

    def test_unbounded_interval_is_strict_json_and_reported(self):
        with tempfile.TemporaryDirectory(prefix="cmip_event_ci_sparse_") as temporary:
            root = Path(temporary)
            build(str(root))
            # Two observed episodes in every season, but only four modeled
            # episodes, all in one historical season. Resampling whole years
            # must retain zero-denominator draws and an unbounded upper tail.
            for filename, observed in (("obs.nc", True), ("MODEL-A_historical.nc", False)):
                path = root / filename
                dataset = xr.load_dataset(path)
                dataset["tas"].values.fill(0.0)
                years = dataset.time.dt.year.values
                for year in np.unique(years):
                    positions = [1, 4] if observed else ([1, 4, 7, 10] if year == 1985 else [])
                    locations = np.flatnonzero(years == year)
                    for offset in positions:
                        dataset["tas"].values[locations[offset]] = 2.0
                dataset.to_netcdf(path)
                dataset.close()
            path = _event_config(str(root), 1, "unbounded")
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            data["data"]["models"]["models"] = ["MODEL-A"]
            data.setdefault("ensemble", {})["min_models"] = 1
            data["correction"]["method"] = "none"
            data["runtime"]["verbose"] = False
            data["events"].update(threshold={"mode": "absolute", "value": 1.0, "operator": ">"},
                                   min_duration_days=1, gap_tolerance_days=0)
            data["events"]["correction"].update(
                ci_method="season_block_bootstrap",
                bootstrap={"n_resamples": 399, "block_length": 1, "seed": 4,
                           "resampling": "independent", "min_seasons": 5},
            )
            path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
            cfg = load_config(str(path))
            pipe = Pipeline(cfg)
            pipe.run(stages=["events", "report"])
            summary = _strict_json(Path(cfg.outdir) / "events" / "summary.json")
            item = summary["models"][0]
            self.assertEqual(item["ci_status"], "unbounded")
            self.assertIsNone(item["factor_ci_high"])
            self.assertTrue(item["factor_ci_high_unbounded"])
            self.assertGreater(item["bootstrap_zero_model_replicates"], 0)
            self.assertIn("+infinity", (Path(cfg.outdir) / "report.md").read_text(encoding="utf-8"))
            json.dumps(summary, allow_nan=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
