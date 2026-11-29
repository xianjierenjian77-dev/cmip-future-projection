"""Synthetic tests for generic daily event-frequency correction."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / ".." / "scripts"))
sys.path.insert(0, str(HERE))

from cmipkit import events as event_mod  # noqa: E402
from cmipkit.config import ConfigError, load_config, plan_stages  # noqa: E402
from cmipkit.pipeline import Pipeline  # noqa: E402
from test_daily import build, config as daily_config  # noqa: E402


def test_detection_and_calendar():
    dates = np.datetime64("2000-06-01") + np.arange(12)
    values = np.array([0, 2, 2, 0, 2, 2, 2, 0, 0, 2, 0, 0], dtype=float)
    merged = event_mod.detect_events(dates, values, 1.0, operator=">", months=[6],
                                     min_duration_days=2, gap_tolerance_days=1)
    split = event_mod.detect_events(dates, values, 1.0, operator=">", months=[6],
                                    min_duration_days=2, gap_tolerance_days=0)
    assert len(merged) == 1
    assert merged[0]["duration_days"] == 6
    assert merged[0]["qualifying_days"] == 5
    assert len(split) == 2

    # A missing timestamp must break an episode even when the configured gap
    # tolerance would otherwise bridge one non-event day.
    sparse_dates = dates[[0, 1, 3, 4]]
    sparse_values = np.array([2, 2, 2, 2], dtype=float)
    sparse = event_mod.detect_events(sparse_dates, sparse_values, 1.0, months=[6],
                                     min_duration_days=2, gap_tolerance_days=1)
    assert len(sparse) == 2

    # A wrapping season is labeled by its ending year, including December.
    djf_dates = np.array(["2000-12-30", "2000-12-31", "2001-01-01", "2001-01-02"],
                         dtype="datetime64[D]")
    djf = event_mod.detect_events(djf_dates, [0, 2, 2, 0], 1.0, months=[12, 1, 2],
                                  min_duration_days=2)
    assert len(djf) == 1 and djf[0]["season_year"] == 2001


def test_exposure_and_rate_ratio():
    dates = np.datetime64("2001-06-01") + np.arange(10)
    values = np.ones(10, dtype=float)
    catalog = [{"season_year": 2001}, {"season_year": 2001}]
    rows = event_mod.seasonal_counts(dates, values, [6], [2001], catalog, min_coverage=0.3)
    assert rows[0]["event_count"] == 2
    assert np.isclose(rows[0]["exposure_fraction"], 10 / 30)

    # Two historical rates: 20/10 seasons versus 10/10 seasons -> factor 2.
    obs = [{"event_count": 2, "exposure_fraction": 1.0} for _ in range(10)]
    mod = [{"event_count": 1, "exposure_fraction": 1.0} for _ in range(10)]
    fit = event_mod.fit_rate_ratio(obs, mod, min_events=5)
    assert np.isclose(fit["observed_rate_per_season"], 2.0)
    assert np.isclose(fit["model_rate_per_season"], 1.0)
    assert np.isclose(fit["factor_applied"], 2.0)
    assert fit["factor_ci95_low"] < fit["factor_applied"] < fit["factor_ci95_high"]

    future = event_mod.future_expected_counts(
        [{"season_year": 2030, "event_count": 3, "exposure_fraction": 0.75}], 2.0)
    assert np.isclose(future[0]["frequency_adjusted_expected_count"], 8.0)
    incomplete = event_mod.future_expected_counts(
        [{"season_year": 2031, "event_count": None, "exposure_fraction": 0.2}], 2.0)
    assert incomplete[0]["frequency_adjusted_expected_count"] is None


def _event_config(root, workers, name):
    path = daily_config(root, "pot")
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    config["project"]["name"] = name
    config["project"]["outdir"] = str(Path(root) / f"run_{name}")
    config["daily"]["enabled"] = False
    config["extremes"]["enabled"] = False
    config["plots"]["figures"] = []
    config["events"] = {
        "enabled": True,
        "months": [6, 7, 8],
        "index": "region_mean",
        "baseline": [1985, 2014],
        "threshold": {"mode": "reference_quantile", "quantile": 0.90, "operator": ">"},
        "min_duration_days": 2,
        "gap_tolerance_days": 1,
        "min_coverage": 0.90,
        "min_events": 1,
        "correction": {"method": "rate_ratio", "max_factor": None},
    }
    config.setdefault("runtime", {}).update(workers=workers, worker_threads=1, strict=True)
    target = Path(root) / f"{name}.yaml"
    target.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return target


def test_pipeline_serial_parallel_equivalence():
    root = tempfile.mkdtemp(prefix="cmipkit_events_")
    try:
        build(root)
        inputs = sorted(Path(root).glob("*.nc"))
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
        results = {}
        for workers, name in ((1, "events_serial"), (2, "events_parallel")):
            cfg_path = _event_config(root, workers, name)
            cfg = load_config(str(cfg_path))
            assert "events" in plan_stages(cfg, ["events"])
            pipe = Pipeline(cfg)
            pipe.run()
            assert pipe._finished["events"]["models_done"] == 3
            assert os.path.isfile(os.path.join(cfg.outdir, "events", "frequency_factors.csv"))
            assert os.path.isfile(os.path.join(cfg.outdir, "events", "future_event_counts.csv"))
            assert os.path.isfile(os.path.join(cfg.outdir, "events", "event_catalog.csv"))
            report = Path(cfg.outdir, "report.md").read_text(encoding="utf-8")
            assert "Event frequency correction" in report
            results[workers] = Path(cfg.outdir, "events")
        for filename in ("frequency_factors.csv", "future_event_counts.csv",
                        "observed_event_counts.csv", "event_catalog.csv"):
            assert (results[1] / filename).read_text(encoding="utf-8") == \
                   (results[2] / filename).read_text(encoding="utf-8")
        assert before == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_config_rejects_ambiguous_event_definitions():
    root = tempfile.mkdtemp(prefix="cmipkit_events_config_")
    try:
        build(root)
        path = _event_config(root, 1, "bad_events")
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        data["events"]["threshold"]["operator"] = "approximately"
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
        try:
            load_config(str(path))
        except ConfigError as exc:
            assert "events.threshold.operator" in str(exc)
        else:
            raise AssertionError("invalid event operator was accepted")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    test_detection_and_calendar()
    test_exposure_and_rate_ratio()
    test_config_rejects_ambiguous_event_definitions()
    test_pipeline_serial_parallel_equivalence()
    print("event frequency tests passed")
