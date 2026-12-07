"""Header-only daily inventories and spatially bounded tile loading.

The full time window of one target tile is retained for correction. Raw value
reads first select time *and* interpolation support; I/O chunks never become
statistical calibration/application windows. Longitude support is planned from
the complete source coordinate axis before any tile is loaded.
"""
from __future__ import annotations

from contextlib import nullcontext
import copy
import math
import os
from typing import Any, Dict, Sequence

import numpy as np
import xarray as xr

from . import daily, io
from .config import ConfigError, resolve_months


def expected_group_days(times, years: Sequence[int], months, grouping: str = "month") -> Dict[int, int]:
    """Calendar denominators include absent dates and use ending-season years."""
    wanted = resolve_months(months)
    dates = np.asarray(times)
    if not dates.size:
        raise ConfigError("expected daily exposure requires a decoded calendar template")
    _, _, _, _, early = daily._season_layout(dates, dates.size, wanted)
    expected = {
        int(month): sum(daily._expected_days(year, [month], early, dates[0])
                        for year in range(int(years[0]), int(years[1]) + 1))
        for month in wanted
    }
    if grouping == "all":
        return {0: int(sum(expected.values()))}
    if grouping != "month":
        raise ConfigError("daily_grid.grouping must be month or all")
    return expected


def inspect_source(files, spec, years, months, expected=None) -> Dict[str, Any]:
    """Inspect coordinates/headers only; reject mixed identities and daily axes.

    The returned inventory is pickleable, including CF-time coordinates, and
    owns no open file handles or lazy value arrays. Each file's time_indices
    select original rows and output_indices identify their sorted output rows.
    """
    if spec.get("kind", "grid") != "grid":
        raise ConfigError("daily grid correction requires gridded source inputs")
    wanted = resolve_months(months)
    if len(years) != 2 or int(years[0]) > int(years[1]):
        raise ConfigError("daily source years must be an ascending [start, end] pair")
    paths = list(dict.fromkeys(os.path.abspath(os.fspath(path)) for path in files))
    if not paths:
        raise ConfigError("no daily grid source files matched")
    if any(io._is_grib(path) for path in paths):
        raise ConfigError("bounded daily_grid requires NetCDF; convert GRIB before tiled processing")
    headers = io._field_headers(paths, spec.get("variable"), spec.get("plev"),
                                spec.get("bbox"), expected, spec.get("units_in"))
    if io._headers_frequency(headers) != "daily":
        raise ConfigError("daily grid correction requires daily input, not monthly/annual samples")
    selected = []
    all_times = []
    for header in headers:
        times = np.asarray(header["time"])
        if np.issubdtype(times.dtype, np.number):
            raise ConfigError("daily grid correction requires decoded dates, not annual labels")
        coordinate = xr.DataArray(times, dims="time", coords={"time": times})
        actual_months = np.asarray(coordinate.time.dt.month.values, dtype=int)
        labels = io._season_year(times, wanted)
        chosen = np.flatnonzero(np.isin(actual_months, wanted)
                               & (labels >= int(years[0])) & (labels <= int(years[1])))
        if not chosen.size:
            continue
        stat = os.stat(header["path"])
        selected.append({"path": header["path"], "time_indices": chosen,
                         "selected_times": times[chosen].copy(),
                         "size_bytes": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)})
        all_times.append(times[chosen])
    if not selected:
        raise ConfigError("no daily source timesteps inside the requested season-year window")
    try:
        combined = np.concatenate(all_times)
        order = np.argsort(combined, kind="stable")
        times = combined[order]
        daily._date_parts(times, times.size)
        coordinate = xr.DataArray(times, dims="time", coords={"time": times})
        day_keys = (np.asarray(coordinate.time.dt.year.values, dtype=np.int64) * 10000
                    + np.asarray(coordinate.time.dt.month.values, dtype=np.int64) * 100
                    + np.asarray(coordinate.time.dt.day.values, dtype=np.int64))
        if np.unique(day_keys).size != day_keys.size:
            raise ValueError("multiple samples occur on the same calendar day")
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"daily grid source dates must be unique daily timestamps: {exc}") from exc
    inverse = np.empty(order.size, dtype=np.int64)
    inverse[order] = np.arange(order.size, dtype=np.int64)
    offset = 0
    for item in selected:
        count = item["time_indices"].size
        item["output_indices"] = inverse[offset:offset + count]
        offset += count
    first = headers[0]
    return {
        "files": selected, "time": times.copy(),
        "calendar": str(first["attrs"].get("_cmip_calendar", "proleptic_gregorian")),
        "latitude": np.asarray(first["latitude"], dtype=float).copy(),
        "longitude": np.asarray(first["longitude"], dtype=float).copy(),
        "attrs": dict(first["attrs"]), "spec": copy.deepcopy(spec),
        "expected": dict(expected or {}), "years": [int(years[0]), int(years[1])],
        "months": wanted, "expected_counts": expected_group_days(times, years, wanted),
    }


def _axis_plan(axis, query, method):
    axis, query = np.asarray(axis, dtype=float), np.asarray(query, dtype=float)
    if not axis.size or np.any(np.diff(axis) <= 0):
        raise ConfigError("interpolation source coordinates must be nonempty, unique and increasing")
    if axis.size == 1:
        valid = query == axis[0]
        zeros = np.zeros(query.size, dtype=np.int64)
        return zeros, zeros, np.zeros(query.size), valid
    valid = (query >= axis[0]) & (query <= axis[-1])
    left = np.clip(np.searchsorted(axis, query, side="right") - 1, 0, axis.size - 2)
    right = left + 1
    if method == "nearest":
        # Match scipy/xarray nearest interpolation: exact ties use the left cell.
        nearest = np.where(query - axis[left] <= axis[right] - query, left, right)
        return nearest, nearest, np.zeros(query.size), valid
    weight = (query - axis[left]) / (axis[right] - axis[left])
    exact_left = query == axis[left]
    exact_right = query == axis[right]
    right = np.where(exact_left, left, right)
    left = np.where(exact_right, right, left)
    weight = np.where(exact_left | exact_right, 0.0, weight)
    return left, right, weight, valid


def _spatial_plan(source, target_grid, bounds, method):
    if method not in ("linear", "nearest"):
        raise ConfigError("daily tiled interpolation supports only linear or nearest")
    if len(bounds) != 4:
        raise ConfigError("tile bounds must be (y0, y1, x0, x1)")
    y0, y1, x0, x1 = (int(value) for value in bounds)
    target_lat = np.asarray(target_grid["latitude"], dtype=float)
    target_lon = np.asarray(target_grid["longitude"], dtype=float)
    if not (0 <= y0 < y1 <= target_lat.size and 0 <= x0 < x1 <= target_lon.size):
        raise ConfigError("daily tile bounds are outside the target grid")
    lat_t, lon_t = target_lat[y0:y1], target_lon[x0:x1]
    if not np.isfinite(lat_t).all() or not np.isfinite(lon_t).all():
        raise ConfigError("target coordinates must be finite")
    latitude = np.asarray(source["latitude"], dtype=float)
    lon = np.asarray(source["longitude"], dtype=float)
    lon_map = np.arange(lon.size, dtype=np.int64)
    lon_query = np.mod(lon_t, 360.0)
    if lon.size > 1:
        gaps = np.diff(np.r_[lon, lon[0] + 360.0])
        typical = float(np.median(gaps))
        global_grid = np.allclose(gaps, typical, rtol=0.05, atol=1e-6)
        if global_grid:
            longitude = np.r_[lon[-1] - 360.0, lon, lon[0] + 360.0]
            lon_map = np.r_[lon.size - 1, lon_map, 0]
        else:
            start = (int(np.argmax(gaps)) + 1) % lon.size
            lon_map = np.r_[np.arange(start, lon.size), np.arange(start)]
            longitude = np.mod(lon[lon_map] - lon[start], 360.0) + lon[start]
            lon_query = np.mod(lon_query - lon[start], 360.0) + lon[start]
    else:
        longitude = lon
    yl, yr, yw, yvalid = _axis_plan(latitude, lat_t, method)
    xl, xr_, xw, xvalid = _axis_plan(longitude, lon_query, method)
    lat_indices = np.unique(np.r_[yl[yvalid], yr[yvalid]])
    lon_indices = np.unique(np.r_[lon_map[xl[xvalid]], lon_map[xr_[xvalid]]])
    return dict(latitude=lat_t, longitude=lon_t, lat_indices=lat_indices,
                lon_indices=lon_indices, yl=yl, yr=yr, yw=yw, yvalid=yvalid,
                xl=lon_map[xl], xr=lon_map[xr_], xw=xw, xvalid=xvalid)


def _interpolate(values, plan):
    """Separable bilinear/nearest interpolation without zero-times-NaN leakage."""
    yl = np.searchsorted(plan["lat_indices"], plan["yl"])
    yr = np.searchsorted(plan["lat_indices"], plan["yr"])
    xl = np.searchsorted(plan["lon_indices"], plan["xl"])
    xr_ = np.searchsorted(plan["lon_indices"], plan["xr"])
    # Outside targets are overwritten with NaN; clip their unused indices.
    yl = np.clip(yl, 0, values.shape[1] - 1)
    yr = np.clip(yr, 0, values.shape[1] - 1)
    xl = np.clip(xl, 0, values.shape[2] - 1)
    xr_ = np.clip(xr_, 0, values.shape[2] - 1)
    yw = plan["yw"][None, :, None]
    xw = plan["xw"][None, None, :]
    lower = values[:, yl[:, None], xl[None, :]]
    upper = values[:, yr[:, None], xl[None, :]]
    left = np.where(yw == 0, lower, lower * (1.0 - yw) + upper * yw)
    lower = values[:, yl[:, None], xr_[None, :]]
    upper = values[:, yr[:, None], xr_[None, :]]
    right = np.where(yw == 0, lower, lower * (1.0 - yw) + upper * yw)
    result = np.where(xw == 0, left, left * (1.0 - xw) + right * xw)
    result[:, ~plan["yvalid"], :] = np.nan
    result[:, :, ~plan["xvalid"]] = np.nan
    return result


def load_tile(source, target_grid, bounds, max_values, io_semaphore=None,
              time_chunk=366, method="linear") -> xr.DataArray:
    """Load one full-window target tile using bounded raw spatial support reads."""
    if not np.isfinite(max_values) or float(max_values) <= 0:
        raise ConfigError("daily tile max_values must be positive and finite")
    if isinstance(time_chunk, bool) or int(time_chunk) != time_chunk or int(time_chunk) < 1:
        raise ConfigError("daily tile time_chunk must be a positive integer")
    plan = _spatial_plan(source, target_grid, bounds, method)
    shape = (len(source["time"]), len(plan["latitude"]), len(plan["longitude"]))
    n_values = math.prod(shape)
    if n_values > max_values:
        raise ConfigError(f"daily tile exceeds memory guard ({n_values} values > {max_values:g}); reduce tile_shape")
    result = np.full(shape, np.nan, dtype=np.float64)
    attrs = dict(source["attrs"])
    transform = source["spec"].get("units_transform") or {}
    scale, offset = float(transform.get("scale", 1.0)), float(transform.get("offset", 0.0))
    if not np.isfinite(scale) or not np.isfinite(offset):
        raise ConfigError("units_transform scale and offset must be finite")
    if transform.get("units"):
        attrs["units"] = str(transform["units"])
    elif scale != 1.0 or offset != 0.0:
        attrs.pop("units", None)
    if plan["lat_indices"].size and plan["lon_indices"].size:
        spec = source["spec"]
        wanted_lons = np.asarray(source["longitude"])[plan["lon_indices"]]
        for item in source["files"]:
            current = os.stat(item["path"])
            if current.st_size != item["size_bytes"] or current.st_mtime_ns != item["mtime_ns"]:
                raise ConfigError(f"daily source changed after planning: {item['path']}")
            with io_semaphore if io_semaphore is not None else nullcontext():
                with io._open_dataarray_context(item["path"], spec.get("variable"), spec.get("plev"),
                                                expected_metadata=source.get("expected"),
                                                units_in=spec.get("units_in")) as original:
                    cropped = io.select_bbox(original, spec.get("bbox"))
                    raw_lon = np.mod(np.asarray(cropped.longitude.values, dtype=float), 360.0)
                    raw_indices = np.flatnonzero(np.isin(raw_lon, wanted_lons))
                    picked_lon = raw_lon[raw_indices]
                    groups = [np.flatnonzero(picked_lon == value) for value in wanted_lons]
                    if any(group.size == 0 for group in groups):
                        raise ConfigError("planned longitude support no longer matches the source")
                    spatial_size = int(plan["lat_indices"].size * raw_indices.size)
                    chunk = min(int(time_chunk), int(max_values) // spatial_size)
                    if chunk < 1:
                        raise ConfigError("raw interpolation support exceeds daily tile memory guard")
                    for first in range(0, item["time_indices"].size, chunk):
                        last = min(item["time_indices"].size, first + chunk)
                        # Both source spatial axes and timestamps are indexed before .load().
                        selected = cropped.isel(time=item["time_indices"][first:last],
                                                latitude=plan["lat_indices"], longitude=raw_indices)
                        loaded = selected.load()
                        values = np.asarray(loaded.values, dtype=np.float64)
                        if np.isinf(values).any():
                            raise ConfigError(f"infinite daily input values in {item['path']}")
                        for group in groups:
                            if group.size > 1:
                                copies = values[:, :, group]
                                if not np.allclose(copies, copies[:, :, :1], equal_nan=True,
                                                   rtol=1e-7, atol=1e-10):
                                    raise ConfigError(f"conflicting duplicate cyclic longitude in {item['path']}")
                        values = values[:, :, [int(group[0]) for group in groups]]
                        if scale != 1.0 or offset != 0.0:
                            values = values * scale + offset
                        if np.isinf(values).any():
                            raise ConfigError(f"unit conversion produced infinite values in {item['path']}")
                        result[item["output_indices"][first:last]] = _interpolate(values, plan)
    field = xr.DataArray(result, dims=("time", "latitude", "longitude"),
                         coords={"time": source["time"], "latitude": plan["latitude"],
                                 "longitude": plan["longitude"]}, name="field", attrs=attrs)
    field.time.encoding["calendar"] = source["calendar"]
    field.latitude.attrs.update(standard_name="latitude", units="degrees_north")
    field.longitude.attrs.update(standard_name="longitude", units="degrees_east")
    return field
