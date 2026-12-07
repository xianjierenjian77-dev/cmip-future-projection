"""Independent spatial-tile workers for full-field daily bias correction.

A worker holds complete daily calibration/application groups for one tile and
writes only its private artifacts. The coordinating process owns validation,
resume decisions and streaming assembly of full-domain products.
"""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict
import warnings

import numpy as np
import xarray as xr

from . import correction, io
from .config import Config, ConfigError, resolve_months
from .grid_daily_io import expected_group_days, load_tile

_CONTEXT = None
_IO_SEMAPHORE = None


def initialize_worker(context, io_semaphore=None):
    """Install pickleable planning state; never inherit open NetCDF handles."""
    global _CONTEXT, _IO_SEMAPHORE
    import netCDF4
    # The netCDF4/HDF5 default cache can otherwise multiply across variables,
    # open files and hundreds of processes independently of the tile budget.
    netCDF4.set_chunk_cache(size=4 * 1024 * 1024, nelems=1009, preemption=0.75)
    _CONTEXT = context
    _IO_SEMAPHORE = io_semaphore


def _month_labels(field):
    return np.asarray(field.time.dt.month.values, dtype=int)


def _empty_fit_input(field):
    template = field.isel(time=slice(0, 1)).copy(deep=True)
    template.data = np.full(template.shape, np.nan, dtype=float)
    return template


def fit_groups(observed, historical, *, baseline, months, grouping="month",
               method="mean_std", multiplicative=False, n_quantiles=100,
               min_samples=30, min_valid_fraction=0.8, lower_bound=None):
    """Fit one existing correction transfer function per group and grid cell.

    Coverage denominators use requested calendar days, including absent daily
    timestamps. Each source retains its own calendar and number of samples.
    The samples are distributional, not paired by observed/model date.
    """
    wanted = resolve_months(months)
    if grouping not in ("month", "all"):
        raise ConfigError("daily_grid.grouping must be month or all")
    if int(min_samples) < 5 or int(min_samples) != min_samples or isinstance(min_samples, bool):
        raise ConfigError("daily_grid.min_samples must be an integer >= 5")
    if isinstance(min_valid_fraction, bool) or not 0 <= float(min_valid_fraction) <= 1:
        raise ConfigError("daily_grid.min_valid_fraction must be in [0, 1]")
    method = str(method).lower()
    if method not in correction.METHODS:
        raise ConfigError(f"unsupported daily grid correction method {method!r}")
    observed, historical = (value.transpose("time", "latitude", "longitude")
                            for value in (observed, historical))
    correction._require_same_grid(observed, historical)
    if not observed.time.size or not historical.time.size:
        raise ConfigError("daily calibration sources must contain some requested dates")
    for label, field in (("reference", observed), ("historical", historical)):
        if np.isinf(field.values).any():
            raise ConfigError(f"infinite {label} daily tile values")
    obs_years = io._season_year(observed.time.values, wanted)
    hist_years = io._season_year(historical.time.values, wanted)
    obs_months, hist_months = _month_labels(observed), _month_labels(historical)
    obs_base = (obs_years >= int(baseline[0])) & (obs_years <= int(baseline[1])) & np.isin(obs_months, wanted)
    hist_base = (hist_years >= int(baseline[0])) & (hist_years <= int(baseline[1])) & np.isin(hist_months, wanted)
    expected_obs = expected_group_days(observed.time.values, baseline, wanted, grouping)
    expected_mod = expected_group_days(historical.time.values, baseline, wanted, grouping)
    groups = sorted(wanted) if grouping == "month" else [0]
    datasets, summaries = [], []
    for group in groups:
        oi = np.flatnonzero(obs_base & ((obs_months == group) if group else True))
        mi = np.flatnonzero(hist_base & ((hist_months == group) if group else True))
        obs_fit, mod_fit = observed.isel(time=oi), historical.isel(time=mi)
        no = np.isfinite(obs_fit.values).sum(axis=0)
        nm = np.isfinite(mod_fit.values).sum(axis=0)
        eo, em = expected_obs[group], expected_mod[group]
        fo, fm = no / float(eo), nm / float(em)
        eligible = ((no >= int(min_samples)) & (nm >= int(min_samples))
                    & (fo + 1e-12 >= float(min_valid_fraction))
                    & (fm + 1e-12 >= float(min_valid_fraction)))
        if method == "none":
            params = xr.Dataset(coords={"latitude": observed.latitude, "longitude": observed.longitude},
                                attrs={"method": "none", "multiplicative": int(multiplicative)})
            valid = np.ones(eligible.shape, dtype=bool)
        else:
            if multiplicative and (np.any(obs_fit.values[np.isfinite(obs_fit.values)] < 0)
                                   or np.any(mod_fit.values[np.isfinite(mod_fit.values)] < 0)):
                raise ConfigError("multiplicative daily correction requires nonnegative calibration data")
            # Empty/all-missing cells remain invalid. A NaN-only placeholder
            # lets the existing quantile fitter retain its normal output schema.
            obs_for_fit = obs_fit if oi.size else _empty_fit_input(observed)
            mod_for_fit = mod_fit if mi.size else _empty_fit_input(historical)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
                params = correction.fit(obs_for_fit, mod_for_fit, method=method,
                                        multiplicative=bool(multiplicative), n_quantiles=int(n_quantiles),
                                        lower_bound=lower_bound)
            valid = eligible & np.asarray(params["valid"].values, dtype=bool)
            if method == "quantile_delta_mapping" and multiplicative:
                # Mirror the existing applicator's undefined wet/dry policy
                # explicitly, so persisted validity and diagnostics agree
                # even if an older fitter reports only its sample-size mask.
                q_mod, q_obs = params["q_mod"].values, params["q_obs"].values
                zero_conflict = np.any((np.abs(q_mod) <= 1e-12)
                                       & (np.abs(q_obs) > 1e-12), axis=0)
                valid &= ~zero_conflict
            mask = xr.DataArray(valid, dims=("latitude", "longitude"),
                                coords={"latitude": observed.latitude, "longitude": observed.longitude})
            for name in list(params.data_vars):
                if name not in ("n_obs", "n_mod", "valid"):
                    params[name] = params[name].where(mask)
        params["n_obs"] = (("latitude", "longitude"), no.astype(np.int64))
        params["n_mod"] = (("latitude", "longitude"), nm.astype(np.int64))
        params["valid"] = (("latitude", "longitude"), valid.astype(np.int8))
        params["sample_eligible"] = (("latitude", "longitude"), eligible.astype(np.int8))
        params["valid_fraction_obs"] = (("latitude", "longitude"), fo)
        params["valid_fraction_mod"] = (("latitude", "longitude"), fm)
        params["expected_n_obs"] = xr.DataArray(np.int64(eo))
        params["expected_n_mod"] = xr.DataArray(np.int64(em))
        params = params.expand_dims(group=[int(group)])
        datasets.append(params)
        summaries.append({
            "group": int(group), "cells": int(valid.size), "valid_cells": int(valid.sum()),
            "invalid_cells": int((~valid).sum()), "sample_ineligible_cells": int((~eligible).sum()),
            "transfer_invalid_cells": int((eligible & ~valid).sum()),
            "expected_n_obs": int(eo), "expected_n_mod": int(em),
            "available_obs_dates": int(oi.size), "available_mod_dates": int(mi.size),
        })
    fitted = xr.concat(datasets, dim="group", join="exact", combine_attrs="override")
    fitted.attrs.pop("n_years", None)  # Different calendar-month groups have different sample lengths.
    fitted.attrs.update(grouping=grouping, months=json.dumps(wanted),
                        baseline_season_year_start=int(baseline[0]), baseline_season_year_end=int(baseline[1]),
                        min_samples=int(min_samples), min_valid_fraction=float(min_valid_fraction),
                        coverage_denominator="expected calendar days, including missing timestamps",
                        sample_dimension="time", threshold_scope="daily values at each grid cell")
    fitted.group.attrs.update(long_name="calendar month (1..12), or 0 for all selected months")
    diagnostics = {
        "groups": summaries, "cell_groups": int(sum(item["cells"] for item in summaries)),
        "valid_cell_groups": int(sum(item["valid_cells"] for item in summaries)),
        "invalid_cell_groups": int(sum(item["invalid_cells"] for item in summaries)),
        "sample_ineligible_cell_groups": int(sum(item["sample_ineligible_cells"] for item in summaries)),
        "transfer_invalid_cell_groups": int(sum(item["transfer_invalid_cells"] for item in summaries)),
    }
    return fitted, diagnostics


def apply_groups(params, field, *, months, grouping="month", multiplicative=False,
                 lower_bound=None, upper_bound=None):
    """Apply each transfer function to its complete supplied application group.

    In particular, QDM ranks use every finite day in that month's entire
    historical or future application window. I/O time chunks never enter here.
    """
    wanted = resolve_months(months)
    field = field.transpose("time", "latitude", "longitude")
    labels = _month_labels(field)
    if not np.isin(labels, wanted).all():
        raise ConfigError("daily application field contains months outside the configured sample")
    if np.isinf(field.values).any():
        raise ConfigError("infinite values in daily application tile")
    method = str(params.attrs.get("method", "none"))
    if method != "none" and multiplicative and np.any(field.values[np.isfinite(field.values)] < 0):
        raise ConfigError("multiplicative daily correction requires nonnegative application data")
    values = np.full(field.shape, np.nan, dtype=np.float64)
    for group in np.asarray(params.group.values, dtype=int):
        positions = np.flatnonzero(labels == group) if grouping == "month" else np.arange(field.time.size)
        if not positions.size:
            continue
        subset = field.isel(time=positions)
        group_params = params.sel(group=int(group), drop=True)
        adjusted = correction.apply(group_params, subset, multiplicative=bool(multiplicative),
                                    lower_bound=lower_bound, upper_bound=upper_bound)
        output = np.asarray(adjusted.values, dtype=float)
        # Existing correction.apply deliberately returns a raw copy for 'none'.
        # Explicit physical bounds still follow the pipeline's clipping policy.
        if lower_bound is not None:
            output = np.maximum(output, float(lower_bound))
        if upper_bound is not None:
            output = np.minimum(output, float(upper_bound))
        output[~np.isfinite(subset.values)] = np.nan
        values[positions] = output
    out = field.copy(data=values)
    out.attrs.update(correction=method, multiplicative=int(bool(multiplicative)), grouping=grouping,
                     qdm_application_window="complete supplied experiment window within each group")
    return out


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_netcdf(dataset, path, *, compression, time_chunk, output_dtype=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".daily-grid-", suffix=".nc", dir=path.parent)
    os.close(fd)
    try:
        encoding = {}
        for name, variable in dataset.data_vars.items():
            options = {"zlib": bool(compression), "complevel": int(compression), "shuffle": True}
            if variable.ndim:
                options["chunksizes"] = tuple(
                    min(variable.sizes[dim], int(time_chunk)) if dim == "time"
                    else 1 if dim == "group" else variable.sizes[dim] for dim in variable.dims)
            if output_dtype is not None and np.issubdtype(variable.dtype, np.floating):
                options["dtype"] = output_dtype
            encoding[name] = options
        with _IO_SEMAPHORE if _IO_SEMAPHORE is not None else nullcontext():
            dataset.to_netcdf(temporary, engine="netcdf4", format="NETCDF4", encoding=encoding)
            # Windows fsync/_commit requires a writable descriptor even after
            # the NetCDF writer has closed and flushed its own handle.
            with open(temporary, "r+b") as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_json(path, value):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=".daily-grid-", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _artifact(path, kind, experiment):
    with _IO_SEMAPHORE if _IO_SEMAPHORE is not None else nullcontext():
        digest = _sha256(path)
        size = os.path.getsize(path)
    return {"kind": kind, "experiment": experiment, "path": str(Path(path).resolve()),
            "sha256": digest, "size_bytes": int(size)}


def _peak_rss_mb():
    try:
        import resource
        peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return peak / (1024.0 ** 2 if sys.platform == "darwin" else 1024.0)
    except (ImportError, AttributeError):
        return None


def execute_tile(task):
    """Compute one model/tile and atomically commit its private receipt last."""
    if _CONTEXT is None:
        raise RuntimeError("initialize_worker must be called before execute_tile")
    started = time.perf_counter()
    context, cfg = _CONTEXT, Config(_CONTEXT["config"])
    settings = cfg.get_path("daily_grid", {})
    correct = cfg.get_path("correction", {})
    wanted = resolve_months(settings.get("months", "ANN"))
    baseline = correct.get("params_period") or cfg.get_path("periods.reference_climate")
    grouping = settings.get("grouping", "month")
    method = correct.get("method", "none")
    multiplicative = bool(context.get("multiplicative", False))
    bounds = [int(value) for value in task["bounds"]]
    root = Path(task["directory"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    complete = root / "complete.json"
    complete.unlink(missing_ok=True)
    time_chunk = int(settings.get("time_chunk", 366))
    compression = int(settings.get("compression", 4))
    max_values = cfg.get_path("runtime.max_input_values", 30000000)
    interpolation = cfg.get_path("grid.method", "linear")
    source = context["sources"]["models"][task["model"]]
    load_options = dict(target_grid=context["target_grid"], bounds=bounds,
                        max_values=max_values, io_semaphore=_IO_SEMAPHORE,
                        time_chunk=time_chunk, method=interpolation)
    reference = load_tile(context["sources"]["reference"], **load_options)
    historical = load_tile(source["historical"], **load_options)
    params, diagnostics = fit_groups(
        reference, historical, baseline=baseline, months=wanted, grouping=grouping,
        method=method, multiplicative=multiplicative,
        n_quantiles=int(correct.get("n_quantiles", 100)),
        min_samples=int(settings.get("min_samples", 30)),
        min_valid_fraction=float(settings.get("min_valid_fraction", 0.8)),
        lower_bound=correct.get("lower_bound"),
    )
    del reference
    params.attrs.update(model=str(task["model"]), run_fingerprint=str(context["fingerprint"]))
    parameter_path = root / "params.nc"
    _atomic_netcdf(params, parameter_path, compression=compression, time_chunk=time_chunk)
    artifacts = [_artifact(parameter_path, "parameters", None)]
    apply_to = correct.get("apply_to", ["historical", "future"])
    variable = cfg.varname
    products = []

    def write_corrected(field, experiment, category, path, inventory):
        # The receipt uses the stable internal "historical" category, while
        # scientific metadata must retain the configured source experiment.
        experiment_label = (cfg.get_path("data.models.historical_experiment", "historical")
                            if category == "historical" else experiment)
        if category in apply_to:
            output = apply_groups(params, field, months=wanted, grouping=grouping,
                                  multiplicative=multiplicative,
                                  lower_bound=correct.get("lower_bound"),
                                  upper_bound=correct.get("upper_bound"))
        else:
            output = field.copy(deep=False)
        output = output.rename(variable)
        values = np.asarray(output.values)
        if np.isinf(values).any():
            raise ConfigError(f"daily correction produced infinite values for {experiment}")
        output_dtype = settings.get("output_dtype", "float32")
        if np.dtype(output_dtype) == np.dtype("float32"):
            limit = np.finfo(np.float32).max
            if np.any(values > limit) or np.any(values < -limit):
                raise ConfigError(f"daily corrected values exceed float32 range for {experiment}; use float64")
        if cfg.get_path("variable.units"):
            output.attrs["units"] = str(cfg.get_path("variable.units"))
        output.time.encoding["calendar"] = inventory["calendar"]
        dataset = output.to_dataset()
        dataset.attrs.update(
            model=str(task["model"]), experiment=str(experiment_label),
            run_fingerprint=str(context["fingerprint"]),
            correction_method=str(method if category in apply_to else "none"),
            correction_grouping=grouping, correction_applied=int(category in apply_to),
            baseline_season_year_start=int(baseline[0]), baseline_season_year_end=int(baseline[1]),
            application_season_year_start=int(inventory["years"][0]),
            application_season_year_end=int(inventory["years"][1]),
            interpolation_method=interpolation,
            application_window="complete selected experiment window; grouped by calendar month" if grouping == "month"
                               else "complete selected experiment window; all selected days",
        )
        _atomic_netcdf(dataset, path, compression=compression, time_chunk=time_chunk,
                       output_dtype=output_dtype)
        products.append({"experiment": str(experiment_label), "days": int(field.time.size),
                         "raw_finite_values": int(np.isfinite(field.values).sum()),
                         "corrected_finite_values": int(np.isfinite(output.values).sum())})
        artifacts.append(_artifact(path, "corrected", str(experiment)))

    write_corrected(historical, "historical", "historical", root / "historical.nc", source["historical"])
    del historical
    for experiment, inventory in source.get("scenarios", {}).items():
        field = load_tile(inventory, **load_options)
        filename = "scenario_" + hashlib.sha256(str(experiment).encode("utf-8")).hexdigest()[:16] + ".nc"
        write_corrected(field, experiment, "future", root / filename, inventory)
        del field
    diagnostics["products"] = products
    receipt = {
        "schema_version": 1, "fingerprint": str(context["fingerprint"]),
        "task_id": str(task["id"]), "model": str(task["model"]), "bounds": bounds,
        "artifacts": artifacts, "diagnostics": diagnostics, "pid": int(os.getpid()),
        "worker_pid": int(os.getpid()), "elapsed_seconds": float(time.perf_counter() - started),
        "peak_rss_mb": _peak_rss_mb(),
    }
    _atomic_json(complete, receipt)
    return receipt
