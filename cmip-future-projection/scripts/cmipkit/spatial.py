"""Small, dependency-free spatial range helpers used by configuration preflight.

The analysis code stores longitudes internally in ``0..360``.  Configuration
files, however, commonly mix ``0..360`` and ``-180..180`` conventions and a
region may cross the dateline.  This module converts both representations into
half-open intervals on a circular longitude axis, then compares them with the
configured input bounding boxes and target grid.

The helpers deliberately do not perform regridding or alter a data field.  They
only answer whether a requested rectangle is fully covered, partly covered, or
disjoint from an available rectangle.  A short reversed interval such as
``[-100, -125]`` is treated as a likely configuration typo; an explicit
``wrap: true`` or ``cross_dateline: true`` on the region opts into that
interpretation when it is intentional.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Sequence, Tuple


class SpatialRangeError(ValueError):
    """A malformed or ambiguous latitude/longitude range."""


Interval = Tuple[float, float]


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise SpatialRangeError(f"{label} must be numeric")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise SpatialRangeError(f"{label} must be numeric") from exc
    if not math.isfinite(value):
        raise SpatialRangeError(f"{label} must be finite")
    return value


def latitude_bounds(bounds: Sequence[Any], label: str = "latitude") -> Tuple[float, float]:
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        raise SpatialRangeError(f"{label} must be [south, north]")
    lo, hi = (_number(v, label) for v in bounds)
    if lo < -90.0 or hi > 90.0:
        raise SpatialRangeError(f"{label} must lie within [-90, 90]")
    if lo == hi:
        raise SpatialRangeError(f"{label} must span a non-zero interval")
    return (min(lo, hi), max(lo, hi))


def longitude_intervals(
    bounds: Sequence[Any],
    *,
    allow_short_wrap: bool = False,
    label: str = "longitude",
) -> List[Interval]:
    """Return non-wrapping intervals on ``[0, 360]``.

    The normal form is an eastward interval from the first bound to the second
    bound.  A reversed interval with a small raw width is almost always a
    west/east typo and is rejected unless the caller explicitly enables short
    wrapping.  Wide reversed intervals (for example ``[170, -170]``) are
    naturally interpreted as a 20-degree dateline-crossing box.
    """
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        raise SpatialRangeError(f"{label} must be [west, east]")
    west, east = (_number(v, label) for v in bounds)
    raw_delta = east - west
    if abs(raw_delta) >= 360.0 - 1e-8:
        return [(0.0, 360.0)]
    # Preserve the existing eastward/wrap convention, but catch the common
    # typo in the same longitude convention: [-100, -125] or [125, 100].
    if raw_delta < 0.0 and abs(raw_delta) < 180.0 - 1e-8 and not allow_short_wrap:
        raise SpatialRangeError(
            f"{label} is reversed ({west:g}, {east:g}); use west < east, or add "
            "wrap: true/cross_dateline: true when a short dateline-crossing interval is intended"
        )
    start = west % 360.0
    width = raw_delta % 360.0
    end = start + width
    if width <= 1e-8:
        return [(start, start)]
    if end <= 360.0 + 1e-8:
        return [(start, min(end, 360.0))]
    return [(start, 360.0), (0.0, end - 360.0)]


def region_intervals(region: Dict[str, Any], label: str = "region") -> Tuple[Tuple[float, float], List[Interval]]:
    if not isinstance(region, dict):
        raise SpatialRangeError(f"{label} must be a mapping")
    if "lat" not in region or "lon" not in region:
        raise SpatialRangeError(f"{label} requires lat and lon bounds")
    lat = latitude_bounds(region["lat"], f"{label}.lat")
    explicit_wrap = bool(region.get("wrap") or region.get("cross_dateline") or region.get("allow_wrap"))
    lon = longitude_intervals(region["lon"], allow_short_wrap=explicit_wrap, label=f"{label}.lon")
    return lat, lon


def _sorted_axis(values: Iterable[Any], label: str):
    """Return finite, unique coordinate centers in ascending cyclic order."""
    import numpy as np

    vals = np.asarray(list(values), dtype=float)
    vals = vals[np.isfinite(vals)]
    if not vals.size:
        raise SpatialRangeError(f"{label} is empty")
    return np.unique(np.mod(vals, 360.0))


def axis_intervals(values: Iterable[Any], label: str = "grid longitude") -> List[Interval]:
    """Return the cell-covered arc(s) of a one-dimensional longitude axis.

    Coordinates are treated as cell centers, so the outermost half-cell is
    included.  The largest cyclic gap is treated as the unrepresented part of
    the circle, which makes coordinates such as ``[350, 0, 10]`` occupy two
    short intervals instead of a misleading 350-degree box.
    """
    import numpy as np

    vals = _sorted_axis(values, label)
    if vals.size == 1:
        return [(float(vals[0]), float(vals[0]))]
    gaps = np.diff(np.r_[vals, vals[0] + 360.0])
    largest = float(np.max(gaps))
    # Equal cyclic gaps mean the coordinate axis covers a complete global
    # circle (for example 0, 90, 180, 270 or -180, -90, 0, 90). Treating the
    # final wrap gap as an unrepresented ocean would incorrectly flag a region
    # near the seam as only partially covered.
    if np.allclose(gaps, gaps[0], rtol=1e-6, atol=1e-8):
        return [(0.0, 360.0)]
    gap_index = int(np.argmax(gaps))
    start_index = (gap_index + 1) % vals.size
    end_index = gap_index
    start = float(vals[start_index])
    end = float(vals[end_index])
    # Expand from coordinate centers to the outer cell edges.  Use the local
    # spacing on each side of the represented arc; this also handles irregular
    # but monotonic axes without inventing a global grid spacing.
    next_index = (start_index + 1) % vals.size
    previous_index = (end_index - 1) % vals.size
    start_step = float((vals[next_index] - vals[start_index]) % 360.0)
    end_step = float((vals[end_index] - vals[previous_index]) % 360.0)
    start = (start - 0.5 * start_step) % 360.0
    end = (end + 0.5 * end_step) % 360.0
    if start <= end:
        return [(start, end)]
    return [(start, 360.0), (0.0, end)]


def rectangle_from_bbox(bbox: Dict[str, Any], label: str) -> Tuple[Tuple[float, float], List[Interval]]:
    if not bbox:
        raise SpatialRangeError(f"{label} is not configured")
    if "lat" not in bbox or "lon" not in bbox:
        raise SpatialRangeError(f"{label} requires lat and lon bounds")
    lat = latitude_bounds(bbox["lat"], f"{label}.lat")
    explicit_wrap = bool(bbox.get("wrap") or bbox.get("cross_dateline") or bbox.get("allow_wrap"))
    lon = longitude_intervals(bbox["lon"], allow_short_wrap=explicit_wrap, label=f"{label}.lon")
    return lat, lon


def rectangle_from_grid(lat_values: Iterable[Any], lon_values: Iterable[Any], label: str = "target grid"):
    import numpy as np

    lat = np.asarray(list(lat_values), dtype=float)
    lat = lat[np.isfinite(lat)]
    if not lat.size:
        raise SpatialRangeError(f"{label} latitude is empty")
    lat = np.unique(lat)
    lat_lo, lat_hi = float(np.min(lat)), float(np.max(lat))
    if lat.size > 1:
        lat_sorted = np.sort(lat)
        lat_lo -= 0.5 * float(lat_sorted[1] - lat_sorted[0])
        lat_hi += 0.5 * float(lat_sorted[-1] - lat_sorted[-2])
    lat_lo, lat_hi = max(-90.0, lat_lo), min(90.0, lat_hi)
    if lat_lo < -90.0 or lat_hi > 90.0:
        raise SpatialRangeError(f"{label} latitude must lie within [-90, 90]")
    return (lat_lo, lat_hi), axis_intervals(lon_values, f"{label} longitude")


def _length(intervals: Iterable[Interval]) -> float:
    return float(sum(max(0.0, hi - lo) for lo, hi in intervals))


def overlap_length(left: Iterable[Interval], right: Iterable[Interval]) -> float:
    total = 0.0
    for lo1, hi1 in left:
        for lo2, hi2 in right:
            total += max(0.0, min(hi1, hi2) - max(lo1, lo2))
    return float(total)


def coverage_fraction(
    requested: Tuple[Tuple[float, float], List[Interval]],
    available: Tuple[Tuple[float, float], List[Interval]],
) -> float:
    """Fraction of requested rectangle covered by an available rectangle."""
    (rlo, rhi), rlon = requested
    (alo, ahi), alon = available
    lat_width = max(0.0, rhi - rlo)
    lon_width = _length(rlon)
    if lat_width <= 0.0 or lon_width <= 0.0:
        return 0.0
    lat_overlap = max(0.0, min(rhi, ahi) - max(rlo, alo))
    lon_overlap = overlap_length(rlon, alon)
    return max(0.0, min(1.0, (lat_overlap * lon_overlap) / (lat_width * lon_width)))


def bounds_summary(rectangle: Tuple[Tuple[float, float], List[Interval]]) -> Dict[str, Any]:
    (lat_lo, lat_hi), lon = rectangle
    return {
        "lat": [float(lat_lo), float(lat_hi)],
        "lon_intervals_360": [[float(lo), float(hi)] for lo, hi in lon],
        "lon_width_degrees": _length(lon),
    }

