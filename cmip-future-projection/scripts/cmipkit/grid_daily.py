"""Bounded, resumable daily grid correction on a single multicore host.

The scheduling unit is (model, spatial tile), never a temporal fragment.  Each
worker owns its NetCDF shards; the parent copies bounded hyperslabs into final
files.  The parent transports metadata, not daily arrays, through process pipes.
No MPI-enabled NetCDF build, Dask scheduler or shared writable HDF5 file is
required.  Resource estimates are planning bounds, not an OS memory limiter.
"""
from __future__ import annotations

from contextlib import closing, contextmanager
import copy
import hashlib
from importlib import metadata
import itertools
import json
import logging
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import re
import socket
import tempfile
import time
from typing import Any, Dict, Optional

import numpy as np
import xarray as xr

from . import __version__, io
from .config import Config, ConfigError, resolve_months, validate_config, write_json_atomic

log = logging.getLogger("cmipkit.grid_daily")
MIB = 1024 ** 2
GIB = 1024 ** 3
SCHEMA_VERSION = 1


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 * MIB), b""):
            digest.update(block)
    return digest.hexdigest()


def _slug(value):
    label = re.sub(r"[^a-zA-Z0-9_.-]", "_", str(value)).strip("._")[:64] or "dataset"
    return label + "-" + hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:8]


def _file_metadata(paths):
    result = []
    for name in sorted(set(map(str, paths))):
        path = Path(name).resolve()
        stamp = path.stat()
        result.append({"path": str(path), "size_bytes": stamp.st_size,
                       "mtime_ns": stamp.st_mtime_ns})
    return result


def _unchanged_inputs(records):
    for record in records:
        try:
            stamp = os.stat(record["path"])
        except OSError as exc:
            raise ConfigError(f"daily_grid input disappeared during execution: {record['path']}") from exc
        if stamp.st_size != record["size_bytes"] or stamp.st_mtime_ns != record["mtime_ns"]:
            raise ConfigError(f"daily_grid input changed during execution: {record['path']}; rerun after inputs are stable")


def _implementation_digest():
    # Changes to numerical, input, configuration or scheduling code invalidate
    # checkpoints even when the public package version was not bumped yet.
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode("utf-8") + b"\0" + path.read_bytes())
    return digest.hexdigest()


def _numerical_environment():
    """Identify the numerical stack used to create reusable tile artifacts.

    An interrupted run must not silently combine old and newly computed tiles
    after a dependency upgrade. Keep this metadata small and JSON serializable;
    execution tuning such as worker/thread counts is deliberately separate.
    """
    versions = {"python": platform.python_version(),
                "python_implementation": platform.python_implementation()}
    for package in ("numpy", "scipy", "pandas", "xarray", "netCDF4", "cftime",
                    "PyYAML", "threadpoolctl"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _multiplicative(cfg):
    configured = cfg.get_path("correction.multiplicative", "auto")
    if isinstance(configured, bool):
        return configured
    # This new workflow must make a single, tile-independent choice without
    # loading a complete global baseline just to inspect its minimum.  Ratio
    # data are validated as nonnegative by the worker, never switched by tile.
    label = " ".join(str(cfg.get_path(key, "") or "") for key in
                     ("variable.name", "variable.long_name", "data.models.variable")).lower()
    prefixes = ("precip", "rain", "snow", "convective", "shower", "runoff", "discharge")
    return any(token in {"pr", "prc", "prsn"} or token.startswith(prefixes)
               for token in re.findall(r"[a-z0-9]+", label))


def _source_files(source):
    return [str(item["path"] if isinstance(item, dict) else item) for item in source["files"]]


def _check_model_identity(historical, future, model, experiment):
    from .quality import canonical_units
    for key in ("_cmip_source_id", "_cmip_variant_label", "_cmip_grid_label",
                "_cmip_calendar", "_cmip_raw_units", "_cmip_sampling_frequency"):
        left, right = historical["attrs"].get(key), future["attrs"].get(key)
        if key == "_cmip_raw_units":
            left, right = canonical_units(left), canonical_units(right)
        if left and right and left != right:
            raise ConfigError(f"daily_grid {model}/{experiment}: {key} differs from historical ({left!r} vs {right!r})")
    for axis in ("latitude", "longitude"):
        if not np.array_equal(historical[axis], future[axis]):
            raise ConfigError(f"daily_grid {model}/{experiment}: native {axis} differs from historical")


def _output_units(source):
    transform = source["spec"].get("units_transform") or {}
    if transform.get("units"):
        return transform["units"]
    if float(transform.get("scale", 1.0)) != 1.0 or float(transform.get("offset", 0.0)) != 0.0:
        return None
    return source["attrs"].get("units") or source["spec"].get("units_in")


def _coverage(source, grid):
    """Count target centers inside the actual interpolation domain, not edges."""
    lat = np.asarray(source["latitude"], dtype=float)
    lon = np.sort(np.unique(np.mod(source["longitude"], 360.0)))
    lat_t = np.asarray(grid["latitude"], dtype=float)
    lon_t = np.mod(grid["longitude"], 360.0)
    lat_ok = (lat_t >= min(lat)) & (lat_t <= max(lat))
    if lon.size == 1:
        lon_ok = np.isclose(lon_t, lon[0], rtol=0, atol=1e-10)
    else:
        gaps = np.diff(np.r_[lon, lon[0] + 360.0])
        if np.allclose(gaps, np.median(gaps), rtol=0.05, atol=1e-6):
            lon_ok = np.ones(lon_t.shape, dtype=bool)
        else:
            start = lon[(int(np.argmax(gaps)) + 1) % lon.size]
            unwrapped = np.mod(lon - start, 360.0) + start
            query = np.mod(lon_t - start, 360.0) + start
            lon_ok = (query >= min(unwrapped)) & (query <= max(unwrapped))
    return int(lat_ok.sum()) * int(lon_ok.sum())


def build_plan(cfg: Config, inventory: Optional[dict] = None) -> dict:
    """Read headers only and return an executable plan plus JSON ``public``.

    This function creates no directories and reads no field values.  The
    optional inventory is the completed preflight result; member choices from
    it are honored.  Files are independently checked by the runtime reader.
    """
    from .grid_daily_io import inspect_source
    from .quality import canonical_units
    errors, _ = validate_config(cfg)
    if errors:
        raise ConfigError("; ".join(errors))
    if not cfg.get_path("daily_grid.enabled", False):
        raise ConfigError("daily_grid.enabled must be true for the daily grid workflow")
    if cfg.varname in {"time", "latitude", "longitude", "group", "quantile"} or not cfg.varname or "/" in cfg.varname:
        raise ConfigError("variable.name must be a NetCDF data-variable name, distinct from coordinate names")
    options = cfg.get_path("daily_grid", {})
    months = resolve_months(options.get("months", "ANN"))
    baseline = cfg.get_path("correction.params_period") or cfg.period("reference_climate")
    historical_period, future_period = cfg.period("historical"), cfg.period("future")
    reference_spec = copy.deepcopy(cfg.get_path("data.reference"))
    model_spec = copy.deepcopy(cfg.get_path("data.models"))
    reference_spec["variable"] = reference_spec.get("variable") or cfg.varname
    model_spec["variable"] = model_spec.get("variable") or cfg.varname
    if reference_spec.get("kind") != "grid" or model_spec.get("kind") != "grid":
        raise ConfigError("daily_grid requires gridded reference and model inputs")
    if model_spec.get("member_combine", "first") != "first":
        raise ConfigError("daily_grid requires member_combine: first; run members separately")
    models = list((inventory or {}).get("models") or io.DataSource(cfg, create_dirs=False).discover_models())
    if not models:
        raise ConfigError("daily_grid found no models")
    if len(models) != len(set(models)):
        raise ConfigError("daily_grid model names must be unique")
    paths = []
    for pattern in reference_spec["paths"]:
        paths.extend(io.expand_paths(pattern, io._input_years(baseline, months)))
    reference = inspect_source(sorted(set(paths)), reference_spec, baseline, months)
    sample = xr.DataArray(np.empty((0, len(reference["latitude"]), len(reference["longitude"]))),
                          dims=("time", "latitude", "longitude"),
                          coords={"latitude": reference["latitude"], "longitude": reference["longitude"]})
    grid = io.resolve_target_grid(cfg, sample=sample)
    if not all(np.isfinite(values).all() and values.size for values in grid.values()):
        raise ConfigError("daily_grid target coordinates must be finite and nonempty")
    sources = {"reference": reference, "models": {}}
    members, actual_inputs, all_paths, warnings = {}, [], [], []
    historical_experiment = model_spec.get("historical_experiment", "historical")

    def record(label, source):
        files = _source_files(source)
        all_paths.extend(files)
        covered = _coverage(source, grid)
        total = len(grid["latitude"]) * len(grid["longitude"])
        if covered == 0:
            raise ConfigError(f"daily_grid {label}: target grid has no source interpolation coverage")
        if covered < total:
            message = (f"daily_grid {label}: {total - covered}/{total} target cell centers lie outside "
                       "source interpolation support; those outputs remain missing")
            if cfg.get_path("quality.coverage", "warn") == "error":
                raise ConfigError(message)
            warnings.append(message)
        actual_inputs.append({"label": label, "files": files, "calendar": source["calendar"],
                              "timesteps": len(source["time"]), "years": list(source["years"]),
                              "months": list(months), "target_cells_covered": covered,
                              "native_shape": [len(source["latitude"]), len(source["longitude"])]})

    record("daily_grid reference", reference)
    for model in models:
        selected = copy.deepcopy(model_spec)
        locked = (inventory or {}).get("model_members", {}).get(model)
        if isinstance(locked, str):
            locked = [locked]
        if locked:
            selected["members"] = locked
        files = io._files_for_grid_source(selected, historical_experiment, model,
                                          io._input_years(historical_period, months))
        expected = {"source_id": model, "experiment_id": historical_experiment}
        if locked:
            expected["variant_label"] = locked[0]
        history = inspect_source(files, selected, historical_period, months, expected=expected)
        member = history["attrs"].get("_cmip_variant_label")
        filename_members = {io._member_of(path, model, historical_experiment, model_spec) for path in files}
        filename_members.discard(None)
        if len(filename_members) > 1:
            raise ConfigError(f"daily_grid {model}: mixed historical members")
        member = member or next(iter(filename_members), None)
        if member:
            selected["members"] = [member]
            members[model] = member
        elif locked:
            members[model] = locked[0]
        model_sources = {"historical": history, "scenarios": {}}
        record(f"daily_grid {model}/{historical_experiment}", history)
        for scenario in cfg.scenario_list():
            paths = io._files_for_grid_source(selected, scenario, model, io._input_years(future_period, months))
            expected = {"source_id": model, "experiment_id": scenario}
            if member:
                expected["variant_label"] = member
            future = inspect_source(paths, selected, future_period, months, expected=expected)
            _check_model_identity(history, future, model, scenario)
            model_sources["scenarios"][scenario] = future
            record(f"daily_grid {model}/{scenario}", future)
        sources["models"][model] = model_sources
        expected_units = canonical_units(cfg.units or _output_units(reference))
        for label, source in [("reference", reference), (model, history)]:
            found = canonical_units(_output_units(source))
            if expected_units and found and expected_units != found:
                raise ConfigError(f"daily_grid {label}: transformed units {found!r} differ from output {expected_units!r}")

    tile_y, tile_x = map(int, options.get("tile_shape", [16, 16]))
    nlat, nlon = len(grid["latitude"]), len(grid["longitude"])
    tile_cells = min(nlat, tile_y) * min(nlon, tile_x)
    bounds = [(y, min(y + tile_y, nlat), x, min(x + tile_x, nlon))
              for y in range(0, nlat, tile_y) for x in range(0, nlon, tile_x)]
    files_metadata = _file_metadata(all_paths)
    numerical_environment = _numerical_environment()
    scientific = {"variable": cfg.get_path("variable"), "data": cfg.get_path("data"),
                  "periods": cfg.get_path("periods"), "correction": cfg.get_path("correction"),
                  "grid": {key: value.tolist() for key, value in grid.items()},
                  "interpolation": cfg.get_path("grid.method", "linear"),
                  "daily_grid": {key: options.get(key) for key in
                                 ("months", "grouping", "tile_shape", "min_samples", "min_valid_fraction",
                                  "output_dtype", "compression")},
                  "model_members": members, "inputs": files_metadata,
                  "implementation": _implementation_digest(), "version": __version__,
                  "numerical_environment": numerical_environment}
    fingerprint = hashlib.sha256(json.dumps(scientific, sort_keys=True, separators=(",", ":"),
                                            ensure_ascii=False).encode("utf-8")).hexdigest()
    directory = Path(cfg.outdir).resolve() / "daily_grid"
    for record in files_metadata:
        if Path(record["path"]).is_relative_to(directory):
            raise ConfigError("daily_grid raw inputs must not be inside its own output/checkpoint directory")
    tasks = []
    for model in models:
        for box in bounds:
            ident = f"{_slug(model)}_y{box[0]:06d}_x{box[2]:06d}"
            tasks.append({"id": ident, "model": model, "bounds": list(box),
                          "directory": str(directory / "tiles" / ident)})

    reference_days = len(reference["time"])
    nq = max(10, int(cfg.get_path("correction.n_quantiles", 100)))
    groups = len(months) if options.get("grouping", "month") == "month" else 1
    worker_estimates, output_values = [], 0
    all_sources = [reference] + [v for data in sources["models"].values()
                                for v in [data["historical"]] + list(data["scenarios"].values())]
    # Coordinate inventories (including CF-date objects and per-file indexes)
    # are replicated by spawn, and must be included in each worker's estimate.
    inventory_mb = int(math.ceil((sum(len(s["time"]) for s in all_sources) * 256
                                  + len(files_metadata) * 4096) / MIB))
    for model in models:
        data = sources["models"][model]
        hist_days = len(data["historical"]["time"])
        application_days = max([hist_days] + [len(s["time"]) for s in data["scenarios"].values()])
        maximum_tile_values = max(reference_days, application_days) * tile_cells
        if maximum_tile_values > int(cfg.get_path("runtime.max_input_values", 30000000)):
            raise ConfigError(f"daily_grid one tile holds {maximum_tile_values} values, exceeding "
                              "runtime.max_input_values; reduce tile_shape or explicitly raise the per-tile guard")
        output_values += (hist_days + sum(len(s["time"]) for s in data["scenarios"].values())) * nlat * nlon
        # Resident obs/history + application/output/ranks/copies, plus quantile
        # tables and temporary statistics. Extra factor and interpreter reserve
        # deliberately cover allocation overlap; this is not measured peak RSS.
        arrays = tile_cells * 8 * (2 * reference_days + 3 * hist_days + 6 * application_days + 4 * nq * groups)
        io_buffers = min(int(cfg.get_path("runtime.max_input_values", 30000000)),
                         int(options.get("time_chunk", 366)) * max(tile_cells * 4, tile_cells)) * 24
        worker_estimates.append(inventory_mb + int(math.ceil((1.5 * arrays + io_buffers + 192 * MIB) / MIB)))
    estimated_worker_mb = max(worker_estimates)
    coordinator_mb = 256 + inventory_mb + int(math.ceil(len(tasks) * 16384 / MIB))
    budget = int(options.get("memory_budget_mb", 8192))
    memory_workers = (budget - coordinator_mb) // estimated_worker_mb
    if memory_workers < 1:
        raise ConfigError(f"daily_grid memory_budget_mb={budget} cannot fit one tile worker "
                          f"(estimated {estimated_worker_mb} MiB + coordinator {coordinator_mb} MiB); "
                          "reduce tile_shape/time_chunk or increase the explicit memory budget")
    requested = int(cfg.get_path("runtime.workers", 1))
    from .parallel import effective_worker_count, platform_worker_limit
    available_workers = effective_worker_count(requested, len(tasks))
    if available_workers < min(requested, len(tasks)):
        warnings.append(f"Windows process-wait limit reduces workers from {requested} to {available_workers}")
    effective = min(available_workers, memory_workers)
    if effective < available_workers:
        warnings.append(f"daily_grid memory planning reduces workers from {available_workers} to {effective}")
    output_bytes = output_values * np.dtype(options.get("output_dtype", "float32")).itemsize
    parameters_bytes = len(models) * nlat * nlon * groups * (16 * nq + 128)
    public = {"workflow": "daily_grid", "version": __version__, "fingerprint": fingerprint,
              "numerical_environment": numerical_environment,
              "models": models, "model_members": members, "scenarios": cfg.scenario_list(),
              "grid_shape": [nlat, nlon], "grid_cells": nlat * nlon,
              "tile_shape": [tile_y, tile_x], "tile_count": len(bounds), "task_count": len(tasks),
              "requested_workers": requested, "effective_workers": effective,
              "platform_worker_limit": platform_worker_limit(),
              "worker_threads": int(cfg.get_path("runtime.worker_threads", 1)),
              "io_workers": min(effective, int(options.get("io_workers", 8))),
              "memory_budget_mb": budget, "estimated_worker_mb": estimated_worker_mb,
              "coordinator_reserve_mb": coordinator_mb,
              "coordinate_inventory_estimate_mb": inventory_mb,
              "estimated_total_mb": coordinator_mb + effective * estimated_worker_mb,
              "memory_estimate_kind": "conservative planning estimate; not an OS-enforced RSS limit",
              "time_chunk": int(options.get("time_chunk", 366)),
              "historical_period": list(historical_period), "future_period": list(future_period),
              "calibration_period": list(baseline), "months": list(months),
              "grouping": options.get("grouping", "month"), "method": cfg.get_path("correction.method"),
              "multiplicative_resolved": _multiplicative(cfg), "output_dtype": options.get("output_dtype", "float32"),
              "estimated_uncompressed_output_gib": (output_bytes + parameters_bytes) / GIB,
              "estimated_workspace_uncompressed_gib": 3 * (output_bytes + parameters_bytes) / GIB,
              "disk_estimate_note": "includes retained tile checkpoints and final/temporary outputs; compression is data-dependent",
              "source_fingerprint_kind": "resolved paths, file sizes and nanosecond modification times",
              "actual_inputs": actual_inputs, "warnings": warnings}
    return {"public": public, "sources": sources, "target_grid": grid,
            "tasks": tasks, "fingerprint": fingerprint, "files_metadata": files_metadata,
            "implementation_digest": scientific["implementation"],
            "directory": str(directory), "model_members": members, "actual_inputs": actual_inputs}


@contextmanager
def _run_lock(directory):
    """An OS-owned advisory lock survives no process crash; no stale PID delete."""
    path = Path(directory) / ".run.lock"
    stream = path.open("a+b")
    locked = False
    try:
        if os.name == "nt":
            import msvcrt
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b" ")
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise ConfigError("another daily_grid controller is using this output directory") from exc
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise ConfigError("another daily_grid controller is using this output directory") from exc
        locked = True
        stream.seek(0)
        stream.truncate()
        stream.write(json.dumps({"pid": os.getpid(), "host": socket.gethostname()}).encode("utf-8"))
        stream.flush()
        yield
    finally:
        if locked:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as stream:
            value = json.load(stream)
        return value if isinstance(value, dict) else None
    except (OSError, ValueError, UnicodeError):
        return None


def _write_json_lines(path, rows):
    """Publish large per-tile evidence separately from compact run manifests."""
    destination = Path(path)
    fd, temporary = tempfile.mkstemp(prefix="." + destination.name + ".", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _valid_artifact(item, within=None):
    try:
        path = Path(item["path"]).resolve()
        if within is not None and path.parent != Path(within).resolve():
            return False
        return (path.is_file() and path.stat().st_size == item["size_bytes"]
                and _sha256(path) == item["sha256"])
    except (OSError, KeyError, TypeError, ValueError):
        return False


def _receipt(task, fingerprint, expected_experiments):
    value = _read_json(Path(task["directory"]) / "complete.json")
    if not value or any(value.get(key) != expected for key, expected in
                        (("schema_version", SCHEMA_VERSION), ("fingerprint", fingerprint),
                         ("task_id", task["id"]), ("model", task["model"]), ("bounds", task["bounds"]))):
        return None
    artifacts = value.get("artifacts", [])
    try:
        keys = [(item["kind"], item.get("experiment")) for item in artifacts]
        required = [("parameters", None)] + [("corrected", name) for name in expected_experiments]
        if len(keys) != len(required) or set(keys) != set(required):
            return None
        if not all(_valid_artifact(item, within=task["directory"]) for item in artifacts):
            return None
    except (TypeError, KeyError):
        return None
    return value


def _chunk_slices(shape, max_values, limits=None):
    """Generate bounded slices, even if a single spatial tile exceeds a limit."""
    if not shape:
        yield ()
        return
    chunks = [min(size, limit) for size, limit in zip(shape, limits)] if limits is not None else list(shape)
    while math.prod(chunks) > max_values:
        axis = max(range(len(chunks)), key=lambda i: chunks[i])
        chunks[axis] = max(1, (chunks[axis] + 1) // 2)
    for starts in itertools.product(*(range(0, size, chunk) for size, chunk in zip(shape, chunks))):
        yield tuple(slice(start, min(start + chunk, size)) for start, chunk, size in zip(starts, chunks, shape))


def _merge_artifact(entries, destination, plan, cfg, *, kind, model, experiment):
    """Copy numeric NetCDF hyperslabs; no full-grid array is ever allocated."""
    import netCDF4
    netCDF4.set_chunk_cache(size=4 * MIB, nelems=1009, preemption=0.75)
    directory = Path(destination).parent
    directory.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + Path(destination).name + ".", suffix=".partial", dir=directory)
    os.close(fd)
    grid = plan["target_grid"]
    options = cfg.get_path("daily_grid")
    max_values = min(int(cfg.get_path("quality.max_chunk_values", 2000000)),
                     int(cfg.get_path("runtime.max_input_values", 30000000)))
    try:
        with netCDF4.Dataset(entries[0]["path"], "r") as template, netCDF4.Dataset(temporary, "w", format="NETCDF4") as output:
            template.set_auto_maskandscale(False)
            for name, dimension in template.dimensions.items():
                output.createDimension(name, len(grid[name]) if name in grid else len(dimension))
            attrs = {key: template.getncattr(key) for key in template.ncattrs()
                     if key not in {"tile_bounds", "tile_id", "worker_pid", "pid"}}
            attrs.update(cmipkit_version=__version__, workflow="daily_grid",
                         run_fingerprint=plan["fingerprint"], source_model=str(model),
                         source_experiment=str(experiment or "calibration"),
                         assembly="single writer; bounded spatial/time hyperslabs")
            output.setncatts(attrs)
            nonspatial = {}
            for name, variable in template.variables.items():
                arguments = {}
                if "_FillValue" in variable.ncattrs():
                    arguments["fill_value"] = variable.getncattr("_FillValue")
                spatial = "latitude" in variable.dimensions or "longitude" in variable.dimensions
                if spatial and variable.ndim > 1:
                    chunks = []
                    for dim in variable.dimensions:
                        cap = ({"time": int(options.get("time_chunk", 366)),
                                "latitude": options["tile_shape"][0], "longitude": options["tile_shape"][1],
                                "group": 1, "quantile": 100}.get(dim, len(output.dimensions[dim])))
                        chunks.append(min(int(cap), len(output.dimensions[dim])))
                    arguments.update(zlib=bool(options.get("compression", 4)),
                                     complevel=int(options.get("compression", 4)), shuffle=True,
                                     chunksizes=tuple(chunks))
                target = output.createVariable(name, variable.dtype, variable.dimensions, **arguments)
                target.set_auto_maskandscale(False)
                target.setncatts({key: variable.getncattr(key) for key in variable.ncattrs() if key != "_FillValue"})
                if name in grid and variable.dimensions == (name,):
                    target[:] = grid[name]
                elif not spatial:
                    value = variable[...]
                    target[...] = value
                    nonspatial[name] = np.asarray(value)
            for entry in entries:
                y0, y1, x0, x1 = entry["bounds"]
                with netCDF4.Dataset(entry["path"], "r") as source:
                    source.set_auto_maskandscale(False)
                    if set(source.variables) != set(output.variables):
                        raise ConfigError("daily_grid tile variables differ during assembly")
                    for axis, limits in (("latitude", (y0, y1)), ("longitude", (x0, x1))):
                        if not np.array_equal(source.variables[axis][:], grid[axis][slice(*limits)]):
                            raise ConfigError(f"daily_grid tile {axis} differs from planned coordinates")
                    for name, values in nonspatial.items():
                        variable = source.variables[name]
                        if variable.dimensions != output.variables[name].dimensions or not np.array_equal(variable[...], values, equal_nan=True):
                            raise ConfigError(f"daily_grid tile {name} coordinate/metadata differs during assembly")
                    for name, variable in source.variables.items():
                        if name in grid or name in nonspatial:
                            continue
                        target = output.variables[name]
                        if variable.dimensions != target.dimensions:
                            raise ConfigError(f"daily_grid tile {name} dimensions differ during assembly")
                        limits = [int(options.get("time_chunk", 366)) if dim == "time" else size
                                  for dim, size in zip(variable.dimensions, variable.shape)]
                        for slices in _chunk_slices(variable.shape, max_values, limits):
                            selection = []
                            for dim, selected in zip(variable.dimensions, slices):
                                offset = y0 if dim == "latitude" else x0 if dim == "longitude" else 0
                                selection.append(slice(selected.start + offset, selected.stop + offset))
                            target[tuple(selection)] = variable[slices]
            output.sync()
        # Reopen writable: Windows fsync/_commit rejects a read-only handle.
        with open(temporary, "r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return {"kind": kind, "model": model, "experiment": experiment, "path": str(Path(destination).resolve()),
            "sha256": _sha256(destination), "size_bytes": os.path.getsize(destination)}


def run_grid_daily(cfg: Config, preflight_result: Optional[dict] = None) -> dict:
    """Run the flat tile pool and publish verified products plus a manifest.

    Resume reuses only complete receipts whose fingerprint and every artifact
    hash match.  A changed input, numerical implementation or scientific
    configuration rebuilds tiles.  Resource-only settings do not change the
    fingerprint.  A failure leaves completed tiles available for the next run.
    """
    from .grid_daily_worker import initialize_worker, execute_tile
    from .parallel import unordered_process_map
    plan = build_plan(cfg, inventory=preflight_result)
    root = Path(plan["directory"])
    root.mkdir(parents=True, exist_ok=True)
    public = plan["public"]
    for message in public["warnings"]:
        log.warning(message)
    log.info("daily_grid: %d models, %d spatial tiles, %d tasks, %d/%d workers, estimated %d/%d MiB",
             len(public["models"]), public["tile_count"], public["task_count"], public["effective_workers"],
             public["requested_workers"], public["estimated_total_mb"], public["memory_budget_mb"])
    with _run_lock(root):
        return _run_locked(cfg, plan, initialize_worker, execute_tile, unordered_process_map)


def _run_locked(cfg, plan, initialize_worker, execute_tile, process_map):
    public = plan["public"]
    root = Path(plan["directory"])
    manifest_path = root / "manifest.json"
    previous = _read_json(manifest_path)
    started = time.perf_counter()
    expected = ["historical"] + cfg.scenario_list()
    receipts, pending = {}, []
    reuse = bool(cfg.get_path("daily_grid.resume", True))
    for task in plan["tasks"]:
        existing = _receipt(task, plan["fingerprint"], expected) if reuse else None
        if existing is None:
            pending.append(task)
        else:
            receipts[task["id"]] = existing
    summary = {"schema_version": SCHEMA_VERSION, "status": "running", "version": __version__,
               "fingerprint": plan["fingerprint"], "plan": public, "models": public["models"],
               "numerical_environment": public["numerical_environment"],
               "model_members": plan["model_members"], "actual_inputs": plan["actual_inputs"],
               "input_files": plan["files_metadata"], "tiles_reused": len(receipts),
               "tiles_computed": 0, "tiles_completed": len(receipts), "artifacts": [],
               "manifest": str(manifest_path), "diagnostics": {},
               "parallel": {"unit": "model_spatial_tile",
                            "start_method": ("spawn" if min(public["effective_workers"], len(pending)) > 1
                                             else "serial" if pending else "none"),
                            "requested_workers": public["requested_workers"],
                            "platform_worker_limit": public["platform_worker_limit"],
                            "effective_workers": min(public["effective_workers"], len(pending)),
                            "worker_threads": public["worker_threads"], "io_workers": public["io_workers"],
                            "worker_pids": [], "task_timings_file": str(root / "task_timings.jsonl")}}
    write_json_atomic(str(root / "plan.json"), public)
    write_json_atomic(str(manifest_path), summary)
    context = {"config": dict(cfg), "sources": plan["sources"], "target_grid": plan["target_grid"],
               "fingerprint": plan["fingerprint"], "multiplicative": public["multiplicative_resolved"]}
    last_progress = time.monotonic()
    task_timings = []
    try:
        _unchanged_inputs(plan["files_metadata"])
        workers = summary["parallel"]["effective_workers"]
        if pending:
            if workers > 1:
                semaphore = mp.get_context("spawn").BoundedSemaphore(public["io_workers"])
                iterator = process_map(execute_tile, pending, workers=workers,
                                       worker_threads=public["worker_threads"],
                                       initializer=initialize_worker, initargs=(context, semaphore))
            else:
                def serial():
                    from threadpoolctl import threadpool_limits
                    with threadpool_limits(limits=public["worker_threads"]):
                        initialize_worker(context, None)
                        for index, task in enumerate(pending):
                            start = time.perf_counter()
                            value = execute_tile(task)
                            yield {"index": index, "pid": os.getpid(), "value": value,
                                   "elapsed_seconds": time.perf_counter() - start}
                iterator = serial()
            with closing(iterator):
                for result in iterator:
                    task = pending[result["index"]]
                    # Workers persist a receipt before sending success. Validate
                    # it here too, so incomplete products cannot enter a merge.
                    value = _receipt(task, plan["fingerprint"], expected)
                    if value is None:
                        raise ConfigError(f"daily_grid worker produced an invalid checkpoint for {task['id']}")
                    receipts[task["id"]] = value
                    summary["tiles_computed"] += 1
                    summary["tiles_completed"] = len(receipts)
                    pid = int(result["pid"])
                    if pid not in summary["parallel"]["worker_pids"]:
                        summary["parallel"]["worker_pids"].append(pid)
                    task_timings.append(
                        {"task_id": task["id"], "pid": pid, "elapsed_seconds": result["elapsed_seconds"]})
                    if time.monotonic() - last_progress >= 5 or len(receipts) == len(plan["tasks"]):
                        log.info("daily_grid: completed %d/%d tiles (%d reused)", len(receipts),
                                 len(plan["tasks"]), summary["tiles_reused"])
                        write_json_atomic(str(manifest_path), summary)
                        last_progress = time.monotonic()
        _unchanged_inputs(plan["files_metadata"])
        if _implementation_digest() != plan["implementation_digest"]:
            raise ConfigError("daily_grid implementation changed during execution; restart with stable source code")
        _write_json_lines(root / "task_timings.jsonl", task_timings)
        previous_artifacts = {}
        if reuse and previous and previous.get("fingerprint") == plan["fingerprint"]:
            previous_artifacts = {(item.get("kind"), item.get("model"), item.get("experiment")): item
                                  for item in previous.get("artifacts", [])}
        for model in public["models"]:
            model_receipts = [receipts[task["id"]] for task in plan["tasks"] if task["model"] == model]
            for kind, internal_exp in [("parameters", None)] + [("corrected", name) for name in expected]:
                experiment = (cfg.get_path("data.models.historical_experiment", "historical")
                              if internal_exp == "historical" else internal_exp)
                directory = root / ("parameters" if kind == "parameters" else "corrected")
                filename = _slug(model) + (("__" + _slug(experiment)) if experiment else "") + ".nc"
                destination = directory / filename
                old = previous_artifacts.get((kind, model, experiment))
                if old and Path(old["path"]).resolve() == destination.resolve() and _valid_artifact(old, within=directory):
                    artifact = dict(old, reused=True)
                else:
                    entries = []
                    for receipt in model_receipts:
                        matching = next(item for item in receipt["artifacts"]
                                        if item["kind"] == kind and item.get("experiment") == internal_exp)
                        entries.append(dict(matching, bounds=receipt["bounds"]))
                    log.info("daily_grid: assembling %s/%s", model, experiment or "parameters")
                    artifact = _merge_artifact(entries, str(destination), plan, cfg,
                                               kind=kind, model=model, experiment=experiment)
                    artifact["reused"] = False
                summary["artifacts"].append(artifact)
                write_json_atomic(str(manifest_path), summary)
        _unchanged_inputs(plan["files_metadata"])
        diagnostics_path = root / "tile_diagnostics.jsonl"
        _write_json_lines(diagnostics_path,
                          ({"task_id": key, "model": value["model"], "bounds": value["bounds"],
                            "diagnostics": value.get("diagnostics", {})} for key, value in receipts.items()))
        summary["diagnostics"] = {"tile_count": len(receipts), "file": str(diagnostics_path)}
        summary["status"] = "completed"
        summary["elapsed_seconds"] = time.perf_counter() - started
        summary["parallel"]["worker_pids"].sort()
        write_json_atomic(str(manifest_path), summary)
        return summary
    except BaseException as exc:
        summary["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["elapsed_seconds"] = time.perf_counter() - started
        _write_json_lines(root / "task_timings.jsonl", task_timings)
        write_json_atomic(str(manifest_path), summary)
        raise
