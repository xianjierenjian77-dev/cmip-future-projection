"""Generic daily threshold-event detection and frequency-only correction.

The first adapter operates on one daily regional index. It counts independent
threshold episodes, estimates a historical observed/model event-rate ratio,
and applies that fixed factor to future expected counts. It never edits daily
values, event dates, or event magnitudes, and never fabricates event records.
"""
from __future__ import annotations

import csv
import os
import tempfile
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from . import daily as daily_mod


_OPERATORS = {
    ">": np.greater,
    ">=": np.greater_equal,
    "<": np.less,
    "<=": np.less_equal,
}


def _date_text(value) -> str:
    array = np.asarray(value)
    if np.issubdtype(array.dtype, np.datetime64):
        return str(np.datetime_as_string(array, unit="D"))
    return str(value)


def detect_events(
    dates: Sequence,
    values: Sequence[float],
    threshold: float,
    *,
    operator: str = ">",
    months: Optional[Sequence[int]] = None,
    min_duration_days: int = 1,
    gap_tolerance_days: int = 0,
) -> List[Dict]:
    """Detect independent threshold episodes on an actual daily time axis.

    A qualifying run may bridge at most gap_tolerance_days finite, non-event
    days. Missing values and missing timestamps always break an event. The
    minimum duration is the inclusive calendar span from first to last
    qualifying day; qualifying_days is also retained separately.
    """
    d = np.asarray(dates)
    v = np.asarray(values, dtype=float)
    if d.ndim != 1 or v.ndim != 1 or d.size != v.size or not d.size:
        raise ValueError("event detection requires non-empty, equally sized 1-D dates and values")
    if not np.isfinite(threshold):
        raise ValueError("event threshold must be finite")
    if operator not in _OPERATORS:
        raise ValueError(f"event operator must be one of {tuple(_OPERATORS)}, got {operator!r}")
    if (isinstance(min_duration_days, bool) or int(min_duration_days) != min_duration_days
            or int(min_duration_days) < 1):
        raise ValueError("min_duration_days must be a positive integer")
    if (isinstance(gap_tolerance_days, bool) or int(gap_tolerance_days) != gap_tolerance_days
            or int(gap_tolerance_days) < 0):
        raise ValueError("gap_tolerance_days must be a non-negative integer")

    season_year, actual_months, elapsed, wanted, _ = daily_mod._season_layout(d, v.size, months)
    active = np.isin(actual_months, wanted)
    qualifying = active & np.isfinite(v) & _OPERATORS[operator](v, float(threshold))
    indices = np.flatnonzero(qualifying)
    if not indices.size:
        return []

    groups: List[List[int]] = [[int(indices[0])]]
    for raw_index in indices[1:]:
        index = int(raw_index)
        previous = groups[-1][-1]
        day_delta = float(elapsed[index] - elapsed[previous])
        index_delta = index - previous
        gap_days = int(round(day_delta)) - 1
        axis_complete = abs(day_delta - index_delta) <= 1e-8
        intervening_finite = bool(np.isfinite(v[previous + 1:index]).all())
        same_season = int(season_year[index]) == int(season_year[previous])
        if (same_season and axis_complete and intervening_finite
                and 0 <= gap_days <= int(gap_tolerance_days)):
            groups[-1].append(index)
        else:
            groups.append([index])

    output: List[Dict] = []
    counters: Dict[int, int] = {}
    upper_tail = operator in (">", ">=")
    for group in groups:
        first, last = group[0], group[-1]
        duration = int(round(float(elapsed[last] - elapsed[first]))) + 1
        if duration < int(min_duration_days):
            continue
        cluster_values = v[group]
        peak_offset = int(np.argmax(cluster_values) if upper_tail else np.argmin(cluster_values))
        peak_index = group[peak_offset]
        year = int(season_year[first])
        counters[year] = counters.get(year, 0) + 1
        output.append({
            "season_year": year,
            "event_id": f"{year}-{counters[year]:04d}",
            "start_date": _date_text(d[first]),
            "end_date": _date_text(d[last]),
            "peak_date": _date_text(d[peak_index]),
            "duration_days": duration,
            "qualifying_days": len(group),
            "extreme_value": float(v[peak_index]),
        })
    return output


def seasonal_counts(
    dates: Sequence,
    values: Sequence[float],
    months: Sequence[int],
    years: Iterable[int],
    catalog: Sequence[Dict],
    *,
    min_coverage: float = 0.8,
) -> List[Dict]:
    """Count events and estimate valid season exposure for each requested year.

    Incomplete seasons below min_coverage are marked with event_count=None;
    they are not silently interpreted as zero-event seasons. Eligible partial
    seasons contribute fractional exposure to the rate denominator.
    """
    d = np.asarray(dates)
    v = np.asarray(values, dtype=float)
    if d.ndim != 1 or v.ndim != 1 or d.size != v.size or not d.size:
        raise ValueError("seasonal event counts require non-empty, equally sized 1-D dates and values")
    if not 0 < float(min_coverage) <= 1:
        raise ValueError("min_coverage must be in (0, 1]")
    labels, actual_months, _, wanted, early = daily_mod._season_layout(d, v.size, months)
    active = np.isin(actual_months, wanted)
    events_by_year: Dict[int, int] = {}
    for event in catalog:
        year = int(event["season_year"])
        events_by_year[year] = events_by_year.get(year, 0) + 1
    template = d[0]
    output = []
    for year in sorted(set(int(y) for y in years)):
        expected = int(daily_mod._expected_days(year, wanted, early, template))
        selected = (labels == year) & active
        valid_days = int(np.count_nonzero(selected & np.isfinite(v)))
        coverage = min(1.0, valid_days / expected) if expected > 0 else 0.0
        eligible = coverage + 1e-12 >= float(min_coverage)
        output.append({
            "season_year": year,
            "valid_days": valid_days,
            "expected_days": expected,
            "exposure_fraction": float(coverage),
            "event_count": int(events_by_year.get(year, 0)) if eligible else None,
        })
    return output


def fit_rate_ratio(
    observed_rows: Sequence[Dict],
    model_rows: Sequence[Dict],
    *,
    min_events: int = 5,
    max_factor: Optional[float] = None,
    confidence: float = 0.95,
) -> Dict[str, float]:
    """Estimate observed/model event-rate ratio with a conditional Poisson CI."""
    if isinstance(min_events, bool) or int(min_events) != min_events or int(min_events) < 1:
        raise ValueError("min_events must be a positive integer")
    if not 0 < float(confidence) < 1:
        raise ValueError("confidence must be in (0, 1)")
    if max_factor is not None and (not np.isfinite(max_factor) or float(max_factor) <= 0):
        raise ValueError("max_factor must be positive and finite or null")

    def totals(rows):
        valid = [row for row in rows
                 if row.get("event_count") is not None and float(row.get("exposure_fraction", 0)) > 0]
        count = int(sum(int(row["event_count"]) for row in valid))
        exposure = float(sum(float(row["exposure_fraction"]) for row in valid))
        return count, exposure

    obs_count, obs_exposure = totals(observed_rows)
    mod_count, mod_exposure = totals(model_rows)
    if obs_count < int(min_events):
        raise ValueError(f"observed baseline has {obs_count} eligible events; min_events={min_events}")
    if mod_count < int(min_events):
        raise ValueError(f"model baseline has {mod_count} eligible events; min_events={min_events}")
    if obs_exposure <= 0 or mod_exposure <= 0:
        raise ValueError("historical event-rate exposure must be positive")
    obs_rate = obs_count / obs_exposure
    mod_rate = mod_count / mod_exposure
    if mod_rate <= 0:
        raise ValueError("model historical event rate is zero; a rate ratio is undefined")
    raw_factor = obs_rate / mod_rate

    # Conditional on the total Poisson count, the observed count is binomial.
    # The beta interval is an exact conditional interval for the rate ratio.
    from scipy.stats import beta
    alpha = 1.0 - float(confidence)
    p_low = float(beta.ppf(alpha / 2.0, obs_count, mod_count + 1))
    p_high = float(beta.ppf(1.0 - alpha / 2.0, obs_count + 1, mod_count))
    exposure_scale = mod_exposure / obs_exposure
    ci_low = (p_low / (1.0 - p_low)) * exposure_scale
    ci_high = (p_high / (1.0 - p_high)) * exposure_scale
    applied = min(raw_factor, float(max_factor)) if max_factor is not None else raw_factor
    return {
        "observed_event_count": obs_count,
        "observed_exposure_seasons": obs_exposure,
        "observed_rate_per_season": obs_rate,
        "model_event_count": mod_count,
        "model_exposure_seasons": mod_exposure,
        "model_rate_per_season": mod_rate,
        "factor_unbounded": float(raw_factor),
        "factor_applied": float(applied),
        "factor_ci95_low": float(ci_low),
        "factor_ci95_high": float(ci_high),
        "confidence_level": float(confidence),
        "factor_capped": bool(applied < raw_factor),
    }


def future_expected_counts(rows: Sequence[Dict], factor: float) -> List[Dict]:
    """Apply a fixed historical rate ratio to future full-season expected counts."""
    if not np.isfinite(factor) or float(factor) <= 0:
        raise ValueError("frequency factor must be positive and finite")
    output = []
    for row in rows:
        count = row.get("event_count")
        exposure = float(row.get("exposure_fraction", 0.0))
        eligible = count is not None and exposure > 0
        raw_rate = float(count) / exposure if eligible else None
        adjusted = raw_rate * float(factor) if eligible else None
        output.append({
            **row,
            "raw_rate_per_season": raw_rate,
            "frequency_factor": float(factor),
            "frequency_adjusted_expected_count": adjusted,
            "adjusted_rate_per_season": adjusted,
        })
    return output


def write_csv_atomic(path: str, rows: Sequence[Dict], fieldnames: Sequence[str]) -> None:
    """Write a CSV through a same-directory temporary file and atomic replace."""
    parent = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(parent, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".cmip-events-", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(fieldnames), extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
