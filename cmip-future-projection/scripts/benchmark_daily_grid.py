#!/usr/bin/env python3
"""Reproducible synthetic daily-grid correctness and resource benchmark.

Builds its own clearly labeled synthetic daily NetCDF input. Runs the actual
daily_grid engine in separate coordinating processes for each worker count,
compares every numerical output with the serial output, checks raw input
hashes, and records measured wall time. Linux process-tree RSS is sampled and
is an approximate aggregate, not a hard memory bound or server speed forecast.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
from importlib.metadata import version as distribution_version
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import xarray as xr
import yaml


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _daily_dates(first, last, calendar):
    if calendar in ("standard", "gregorian", "proleptic_gregorian"):
        return np.arange(np.datetime64(first), np.datetime64(last) + np.timedelta64(1, "D"))
    return np.asarray(xr.date_range(first, last, freq="D", calendar=calendar, use_cftime=True), dtype=object)


def make_fixture(directory, *, nlat=4, nlon=5, years=2, models=2,
                 calendar="standard", reference_calendar=None, with_missing=True,
                 split_files=True, variable="tas", seed=1701):
    """Write deterministic synthetic inputs and return an ordinary config dict.

    All dates include the preceding December so DJF ending-year selection can
    be tested without inventing missing boundary data. Test fixtures and the
    standalone benchmark share only this data writer, not the correction or
    expected-output implementation.
    """
    root = Path(directory).resolve()
    inputs = root / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    reference_calendar = reference_calendar or calendar
    lat = np.linspace(30.0, 36.0, nlat)
    lon = np.linspace(100.0, 108.0, nlon)
    base_year, future_year = 2000, 2030
    precipitation = variable in ("pr", "prsn")

    def last_date(year, cal):
        return f"{year}-12-{30 if cal == '360_day' else 31}"

    def field(role, model_index=0):
        cal = reference_calendar if role == "reference" else calendar
        first_year = future_year if role == "future" else base_year
        dates = _daily_dates(f"{first_year-1}-12-01", last_date(first_year + years - 1, cal), cal)
        time_coord = xr.DataArray(dates, dims="time")
        yy = time_coord.dt.year.values.astype(int)
        mm = time_coord.dt.month.values.astype(int)
        dd = time_coord.dt.day.values.astype(int)
        rng = np.random.default_rng([seed, {"reference": 1, "historical": 2, "future": 3}[role], model_index])
        noise = rng.gamma(2.0, 1.0, (len(dates), nlat, nlon))
        spatial = (lat[:, None] - lat.min()) / 4.0 + (lon[None, :] - lon.min()) / 7.0
        seasonal = np.sin(2 * np.pi * (mm - 1) / 12.0)
        intra_month = dd / 31.0
        if precipitation:
            values = (0.3 + 0.15 * spatial[None, :, :] + 0.5 * noise
                      + 0.1 * intra_month[:, None, None])
            if role == "reference":
                values = 0.2 + 0.6 * values + 0.08 * values ** 2
            else:
                values *= 1.3 + 0.1 * model_index
            if role == "future":
                values *= (1.0 + 0.12 * (yy - first_year))[:, None, None]
        else:
            values = (276.0 + 5.0 * seasonal[:, None, None] + spatial[None, :, :]
                      + noise + 0.3 * intra_month[:, None, None])
            if role == "reference":
                values += -2.0 + 0.09 * noise ** 2
            else:
                values += 0.6 * model_index + 0.2 * mm[:, None, None]
            if role == "future":
                # Different future years have different distributional ranks;
                # fitting QDM independently in time chunks changes the answer.
                values += (1.0 + 2.5 * (yy - first_year))[:, None, None]
                values += 0.05 * noise ** 2
        if with_missing:
            values[:, -1, -1] = np.nan
            if nlat > 1 and nlon > 1:
                values[::97, 1, 1] = np.nan
            if role == "reference":
                values[:, 0, 0] = np.nan
                eligible = np.flatnonzero(yy >= base_year)[:8]
                values[eligible, 0, 0] = 1.0 if precipitation else 278.0
        units = "mm/day" if precipitation else "K"
        return xr.DataArray(values, dims=("time", "latitude", "longitude"),
                            coords={"time": dates, "latitude": lat, "longitude": lon},
                            name=variable, attrs={"units": units, "long_name": "SYNTHETIC benchmark input"})

    def write(da, stem, source_id, experiment):
        years_present = da.time.dt.year.values
        selections = [np.flatnonzero(years_present == year) for year in np.unique(years_present)] if split_files else [np.arange(da.sizes["time"])]
        paths = []
        for index, selection in enumerate(selections):
            path = inputs / f"{stem}_part{index:02d}.nc"
            ds = da.isel(time=selection).to_dataset()
            ds.attrs.update(source_id=source_id, experiment_id=experiment, variant_label="r1i1p1f1",
                            frequency="day", grid_label="gn", synthetic_data="true")
            ds.to_netcdf(path, engine="netcdf4", encoding={variable: {"zlib": True, "complevel": 1, "dtype": "float64"}})
            paths.append(str(path))
        return paths

    reference_paths = write(field("reference"), "reference", "SYNTHETIC-OBS", "reference")
    model_names = [f"MODEL-{i+1}" for i in range(models)]
    for i, model in enumerate(model_names):
        write(field("historical", i), f"{model}_historical", model, "historical")
        write(field("future", i), f"{model}_ssp585", model, "ssp585")
    transform = {"scale": 1.0, "offset": 0.0 if precipitation else -273.15,
                 "units": "mm/day" if precipitation else "degC"}
    source = {"kind": "grid", "variable": variable, "units_in": "mm/day" if precipitation else "K",
              "units_transform": transform,
              "aggregate": {"frequency": "daily", "months": "ANN", "stat": "mean"}}
    return {
        "project": {"name": "synthetic-daily-grid", "outdir": str(root / "run")},
        "variable": {"name": variable, "units": transform["units"], "long_name": "SYNTHETIC daily field"},
        "data": {
            "reference": {**copy.deepcopy(source), "paths": reference_paths,
                          "years": [base_year, base_year + years - 1]},
            "models": {**copy.deepcopy(source), "root": str(inputs),
                       "patterns": ["{root}/{model}_{experiment}_part*.nc"],
                       "models": model_names, "scenarios": ["ssp585"], "members": ["r1i1p1f1"],
                       "member_combine": "first", "historical_experiment": "historical"},
        },
        "periods": {"historical": [base_year, base_year + years - 1],
                    "reference_climate": [base_year, base_year + years - 1],
                    "future": [future_year, future_year + years - 1],
                    "future_windows": [[future_year, future_year + years - 1]]},
        "grid": {"lat": lat.tolist(), "lon": lon.tolist(), "method": "linear", "lon_360": True},
        "index": {"type": "region_mean", "region": None, "anomaly": False},
        "correction": {"method": "quantile_delta_mapping", "multiplicative": precipitation,
                       "n_quantiles": 31, "apply_to": ["historical", "future"]},
        "daily_grid": {"enabled": True, "months": "ANN", "grouping": "month", "tile_shape": [2, 3],
                       "time_chunk": 90, "memory_budget_mb": 1024, "io_workers": 4,
                       "resume": True, "output_dtype": "float64", "compression": 1,
                       "min_samples": 30, "min_valid_fraction": 0.8},
        "runtime": {"workers": 1, "worker_threads": 1, "strict": True},
        "quality": {"coverage": "warn", "scan": "headers"},
        "plots": {"figures": []},
    }


def write_config(config, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def input_hashes(directory):
    return {str(path): sha256_file(path) for path in sorted(Path(directory).glob("inputs/*.nc"))}


def _proc_tree_snapshot(root_pid):
    if not Path("/proc").is_dir():
        return None
    entries = {}
    try:
        page_size, ticks = os.sysconf("SC_PAGE_SIZE"), os.sysconf("SC_CLK_TCK")
        for file in Path("/proc").glob("[0-9]*/stat"):
            try:
                tail = file.read_text().rsplit(")", 1)[1].split()
                entries[int(file.parent.name)] = {
                    "ppid": int(tail[1]), "rss": max(0, int(tail[21])) * page_size,
                    "cpu": (int(tail[11]) + int(tail[12])) / ticks,
                }
            except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError, IndexError):
                continue
        selected = {root_pid}
        while True:
            expanded = selected | {pid for pid, data in entries.items() if data["ppid"] in selected}
            if expanded == selected:
                break
            selected = expanded
        return {pid: entries[pid] for pid in selected if pid in entries}
    except (OSError, ValueError):
        return None


def _run_one(config_path, summary_path):
    from cmipkit.config import load_config
    from cmipkit.grid_daily import run_grid_daily
    result = run_grid_daily(load_config(str(config_path)))
    Path(summary_path).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_measured(config_path, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    summary_path = destination / "engine_summary.json"
    command = [sys.executable, str(Path(__file__).resolve()), "--run-one", str(config_path),
               "--summary-out", str(summary_path)]
    started = time.perf_counter()
    cpu_by_pid, observed_pids = {}, set()
    peak_rss, peak_processes, samples = 0, 0, 0
    with (destination / "engine.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        while process.poll() is None:
            snapshot = _proc_tree_snapshot(process.pid)
            if snapshot is not None:
                samples += 1
                peak_rss = max(peak_rss, sum(item["rss"] for item in snapshot.values()))
                peak_processes = max(peak_processes, len(snapshot))
                for pid, item in snapshot.items():
                    observed_pids.add(pid)
                    cpu_by_pid[pid] = max(cpu_by_pid.get(pid, 0.0), item["cpu"])
            time.sleep(0.05)
        status = process.wait()
    measured = {"command": command, "exit_code": status, "wall_seconds": time.perf_counter() - started,
                "sampled_process_tree_peak_rss_mb": peak_rss / 1024 ** 2 if samples else None,
                "sampled_process_tree_cpu_seconds_lower_bound": sum(cpu_by_pid.values()) if samples else None,
                "observed_process_pids": sorted(observed_pids), "peak_observed_process_count": peak_processes,
                "resource_samples": samples}
    if status:
        raise RuntimeError(f"daily_grid exited {status}; see {destination / 'engine.log'}")
    summary = json.loads(summary_path.read_text())
    return measured, summary


def compare_artifacts(serial, candidate):
    def index(summary):
        return {(entry["kind"], entry["model"], entry.get("experiment", "")): entry
                for entry in summary["artifacts"]}
    first, second = index(serial), index(candidate)
    if set(first) != set(second):
        raise AssertionError("parallel artifact inventory differs from serial")
    largest_error = 0.0
    checked_variables = 0
    for key in first:
        with xr.open_dataset(first[key]["path"]) as a, xr.open_dataset(second[key]["path"]) as b:
            xr.testing.assert_allclose(a, b, rtol=0.0, atol=0.0)
            for name in a.data_vars:
                aa, bb = np.asarray(a[name]), np.asarray(b[name])
                if aa.dtype.kind in "fciu":
                    good = np.isfinite(aa) & np.isfinite(bb)
                    if np.any(good):
                        largest_error = max(largest_error, float(np.max(np.abs(aa[good] - bb[good]))))
                    if not np.array_equal(aa, bb, equal_nan=True):
                        raise AssertionError(f"numerical mismatch: {key}, {name}")
                    checked_variables += 1
    return {"numerical_equivalence": True, "max_absolute_difference": largest_error,
            "artifacts_checked": len(first), "variables_checked": checked_variables}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--years", type=int, default=3)
    parser.add_argument("--nlat", type=int, default=24)
    parser.add_argument("--nlon", type=int, default=32)
    parser.add_argument("--models", type=int, default=2)
    parser.add_argument("--tile-shape", type=int, nargs=2, default=[8, 8])
    parser.add_argument("--time-chunk", type=int, default=90)
    parser.add_argument("--memory-budget-mb", type=int, default=2048)
    parser.add_argument("--io-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--run-one", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--summary-out", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.run_one:
        if args.summary_out is None:
            parser.error("--run-one needs --summary-out")
        _run_one(args.run_one, args.summary_out)
        return 0
    if args.output is None:
        parser.error("--output is required")
    if min([args.years, args.nlat, args.nlon, args.models, *args.workers, *args.tile_shape,
            args.time_chunk, args.io_workers, args.memory_budget_mb]) <= 0:
        parser.error("sizes, workers and resource settings must be positive")
    destination = args.output.resolve()
    if (destination / "benchmark.json").exists() or (destination / "inputs").exists():
        parser.error("use a new output directory to avoid replacing previous evidence")
    destination.mkdir(parents=True, exist_ok=True)
    config = make_fixture(destination, nlat=args.nlat, nlon=args.nlon, years=args.years,
                          models=args.models, with_missing=False, seed=args.seed)
    config["daily_grid"].update(tile_shape=args.tile_shape, time_chunk=args.time_chunk,
                                memory_budget_mb=args.memory_budget_mb, io_workers=args.io_workers,
                                output_dtype="float32", compression=4)
    before = input_hashes(destination)
    results, serial_summary = [], None
    # Include a serial reference even if the user only requests parallel sizes.
    for workers in sorted(set([1, *args.workers])):
        run_config = copy.deepcopy(config)
        run_config["project"]["outdir"] = str(destination / f"workers_{workers}" / "run")
        run_config["runtime"]["workers"] = workers
        path = write_config(run_config, destination / f"workers_{workers}" / "config.yaml")
        measured, summary = run_measured(path, path.parent)
        if serial_summary is None:
            serial_summary = summary
        check = compare_artifacts(serial_summary, summary)
        results.append({"requested_workers": workers, **measured, **check,
                        "parallel": summary.get("parallel"), "plan": summary.get("plan"),
                        "tiles_completed": summary.get("tiles_completed"),
                        "tiles_reused": summary.get("tiles_reused")})
        print(f"workers={workers}: {measured['wall_seconds']:.3f}s; equivalent={check['numerical_equivalence']}", flush=True)
    after = input_hashes(destination)
    if before != after:
        raise AssertionError("benchmark changed a raw input file")
    scripts = Path(__file__).resolve().parent
    evidence = {
        "kind": "synthetic_daily_grid_benchmark", "status": "complete", "runs": results,
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
                     if key not in {"run_one", "summary_out"}},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "xarray": xr.__version__, "netCDF4": distribution_version("netCDF4"),
                        "scipy": distribution_version("scipy"), "cftime": distribution_version("cftime"),
                        "threadpoolctl": distribution_version("threadpoolctl"),
                        "platform": platform.platform(), "logical_cpus": os.cpu_count()},
        "source_sha256": {str(path.relative_to(scripts)): sha256_file(path)
                          for path in [Path(__file__).resolve(), *sorted((scripts / "cmipkit").glob("*.py"))]},
        "input_sha256_before": before, "input_sha256_after": after, "raw_inputs_unchanged": True,
        "limitations": [
            "Synthetic small-grid measurement on this host, not a prediction for a 160-core server or a CMIP archive.",
            "RSS is sampled over the process tree; shared pages can be counted more than once and short peaks can be missed.",
            "CPU seconds are sampled lower bounds, including coordinators and observed descendants, not a speedup guarantee.",
            "Separate run directories prevent cache reuse; runs occur in order so operating-system file cache may be warmer later.",
            "QDM ranks use each complete supplied future window within each group; time_chunk is an I/O setting only.",
        ],
    }
    (destination / "benchmark.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"saved {destination / 'benchmark.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
