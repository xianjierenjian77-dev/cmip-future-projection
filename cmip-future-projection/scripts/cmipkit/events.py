"""Generic daily threshold-event detection and frequency-only correction.

The first adapter operates on one daily regional index. It counts independent
threshold episodes, estimates a historical observed/model event-rate ratio,
and applies that fixed factor to future expected counts. It never edits daily
values, event dates, or event magnitudes, and never fabricates event records.
"""
from __future__ import annotations

import csv
import math
import os
import tempfile
from numbers import Integral
from typing import Any, Dict, Iterable, List, Optional, Sequence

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


def _bootstrap_integer(value, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _season_arrays(rows: Sequence[Dict], label: str):
    """Validate and sort count/exposure pairs without treating missing as zero."""
    eligible = []
    seen = set()
    for row in rows:
        year = row.get("season_year")
        if isinstance(year, (bool, np.bool_)) or not isinstance(year, Integral):
            raise ValueError(f"{label} bootstrap rows require integer season_year labels")
        year = int(year)
        if year in seen:
            raise ValueError(f"{label} bootstrap rows have duplicate season_year {year}")
        seen.add(year)
        count = row.get("event_count")
        if count is None:
            continue
        if isinstance(count, (bool, np.bool_)):
            raise ValueError(f"{label} event_count must be a non-negative integer or None")
        try:
            count = float(count)
            exposure = float(row.get("exposure_fraction", 0.0))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{label} counts and exposures must be numeric") from exc
        if not math.isfinite(count) or count < 0 or not count.is_integer():
            raise ValueError(f"{label} event_count must be a non-negative integer or None")
        if not math.isfinite(exposure) or not 0 <= exposure <= 1:
            raise ValueError(f"{label} exposure_fraction must be finite and in [0, 1]")
        if exposure == 0:
            if count > 0:
                raise ValueError(f"{label} positive event_count requires positive exposure")
            continue
        eligible.append((year, count, exposure))
    eligible.sort(key=lambda row: row[0])
    return (np.asarray([row[0] for row in eligible], dtype=np.int64),
            np.asarray([row[1] for row in eligible], dtype=float),
            np.asarray([row[2] for row in eligible], dtype=float))


def _resample_season_indices(rng, n: int, size: int, block_length: int):
    """Draw circular moving blocks, then trim to exactly n sampled seasons."""
    if block_length == 1:
        return rng.integers(n, size=(size, n))
    blocks = (n + block_length - 1) // block_length
    starts = rng.integers(n, size=(size, blocks))
    indices = (starts[:, :, None] + np.arange(block_length)) % n
    return indices.reshape(size, -1)[:, :n]


def _empirical_quantile(values: np.ndarray, probability: float) -> float:
    """Inverse empirical CDF; no interpolation between finite values and +inf."""
    rank = probability * values.size
    nearest = round(rank)
    # e.g. (1 - .95) / 2 * 2000 is 50.00000000000004, not a genuine
    # request for the 51st order statistic. Correct only roundoff-sized gaps.
    if abs(rank - nearest) <= 8 * np.finfo(float).eps * max(1.0, abs(rank)):
        rank = float(nearest)
    index = max(0, min(values.size - 1, math.ceil(rank) - 1))
    return float(np.partition(values, index)[index])


def _season_bootstrap_interval(
    observed, modeled, *, confidence: float, samples: int, block_length: int,
    seed: int, resampling: str, min_seasons: int,
) -> Dict[str, Any]:
    obs_year, obs_count, obs_exposure = observed
    mod_year, mod_count, mod_exposure = modeled
    n_obs, n_mod = obs_year.size, mod_year.size
    for label, years in (("observed", obs_year), ("model", mod_year)):
        if years.size < min_seasons:
            raise ValueError(f"{label} bootstrap has {years.size} eligible seasons; min_seasons={min_seasons}")
        if block_length > 1:
            if block_length > years.size // 2:
                raise ValueError(f"{label} bootstrap block_length must allow at least two blocks (<= n_seasons // 2)")
            if np.any(np.diff(years) != 1):
                raise ValueError(f"{label} multi-season bootstrap requires consecutive eligible season_year labels")
    if resampling == "paired" and not np.array_equal(obs_year, mod_year):
        raise ValueError("paired bootstrap requires identical eligible season_year labels; no implicit intersection")

    # Separate local streams keep numerator and denominator independent and do
    # not consume NumPy's process-global RNG. Paired mode reuses row indices.
    obs_stream, mod_stream = np.random.SeedSequence(seed).spawn(2)
    obs_rng, mod_rng = np.random.default_rng(obs_stream), np.random.default_rng(mod_stream)
    lower = np.empty(samples, dtype=float)
    upper = np.empty(samples, dtype=float)
    zero_model = both_zero = 0
    batch_size = max(1, min(256, 1000000 // (max(n_obs, n_mod) + block_length)))
    for first in range(0, samples, batch_size):
        last = min(samples, first + batch_size)
        oi = _resample_season_indices(obs_rng, n_obs, last - first, block_length)
        mi = oi if resampling == "paired" else _resample_season_indices(
            mod_rng, n_mod, last - first, block_length)
        on, oe = obs_count[oi].sum(axis=1), obs_exposure[oi].sum(axis=1)
        mn, me = mod_count[mi].sum(axis=1), mod_exposure[mi].sum(axis=1)
        # Preserve zero denominators. No pseudocount, discard, redraw or
        # min_events filter is applied to a bootstrap replicate.
        ratios = np.full(last - first, np.inf)
        np.divide(on * me, mn * oe, out=ratios, where=mn > 0)
        lower[first:last] = ratios
        upper[first:last] = ratios
        indeterminate = (mn == 0) & (on == 0)
        lower[first:last][indeterminate] = 0.0
        zero_model += int(np.count_nonzero(mn == 0))
        both_zero += int(np.count_nonzero(indeterminate))

    alpha = 1.0 - confidence
    ci_low = _empirical_quantile(lower, alpha / 2)
    ci_high = _empirical_quantile(upper, 1.0 - alpha / 2)
    diagnostics = []
    if min(n_obs, n_mod) < 20:
        diagnostics.append("few_seasons")
    if min(n_obs, n_mod) // block_length < 10:
        diagnostics.append("few_blocks")
    if zero_model:
        diagnostics.append("zero_model_resamples")
    if both_zero:
        diagnostics.append("both_zero_resamples")
    status = "ok"
    if not math.isfinite(ci_low) or not math.isfinite(ci_high):
        status = "unbounded"
    elif math.isclose(ci_low, ci_high, rel_tol=1e-12, abs_tol=0.0):
        status = "degenerate"
        diagnostics.append("zero_width_interval")
    return {
        "factor_ci_low": ci_low, "factor_ci_high": ci_high,
        "ci_status": status, "ci_diagnostics": diagnostics,
        "bootstrap_samples": samples, "bootstrap_seed": seed,
        "bootstrap_block_length": block_length, "bootstrap_resampling": resampling,
        "bootstrap_min_seasons": min_seasons,
        "bootstrap_observed_seasons": int(n_obs), "bootstrap_model_seasons": int(n_mod),
        "bootstrap_zero_model_replicates": zero_model, "bootstrap_both_zero_replicates": both_zero,
    }


def fit_rate_ratio(
    observed_rows: Sequence[Dict],
    model_rows: Sequence[Dict],
    *,
    min_events: int = 5,
    max_factor: Optional[float] = None,
    confidence: float = 0.95,
    ci_method: str = "conditional_poisson",
    bootstrap_samples: int = 2000,
    block_length: int = 1,
    bootstrap_seed: int = 0,
    resampling: str = "independent",
    min_seasons: int = 5,
) -> Dict[str, Any]:
    """Estimate a rate ratio with an optional season-year block bootstrap CI.

    The default retains the v1.3.1 exact conditional Poisson interval. Bootstrap
    draws count/exposure pairs and conditions on the already chosen threshold
    and detected catalogue. L=1 resamples seasons; L>1 uses circular moving
    blocks of consecutive years. It assumes a stationary seasonal process.
    """
    if isinstance(min_events, bool) or int(min_events) != min_events or int(min_events) < 1:
        raise ValueError("min_events must be a positive integer")
    if isinstance(confidence, (bool, np.bool_)) or not 0 < float(confidence) < 1:
        raise ValueError("confidence must be in (0, 1)")
    if max_factor is not None and (not np.isfinite(max_factor) or float(max_factor) <= 0):
        raise ValueError("max_factor must be positive and finite or null")

    if ci_method not in ("conditional_poisson", "season_block_bootstrap"):
        raise ValueError("ci_method must be conditional_poisson or season_block_bootstrap")
    if ci_method == "season_block_bootstrap":
        bootstrap_samples = _bootstrap_integer(bootstrap_samples, "bootstrap_samples", 200)
        block_length = _bootstrap_integer(block_length, "block_length", 1)
        bootstrap_seed = _bootstrap_integer(bootstrap_seed, "bootstrap_seed", 0)
        min_seasons = _bootstrap_integer(min_seasons, "min_seasons", 2)
        if resampling not in ("independent", "paired"):
            raise ValueError("resampling must be independent or paired")
        observed = _season_arrays(observed_rows, "observed")
        modeled = _season_arrays(model_rows, "model")

    def totals(rows):
        valid = [row for row in rows
                 if row.get("event_count") is not None and float(row.get("exposure_fraction", 0)) > 0]
        count = int(sum(int(row["event_count"]) for row in valid))
        exposure = float(sum(float(row["exposure_fraction"]) for row in valid))
        return count, exposure

    if ci_method == "season_block_bootstrap":
        obs_count, obs_exposure = int(observed[1].sum()), float(observed[2].sum())
        mod_count, mod_exposure = int(modeled[1].sum()), float(modeled[2].sum())
    else:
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

    interval = {
        "ci_status": "ok", "ci_diagnostics": [],
        "bootstrap_samples": 0, "bootstrap_seed": None, "bootstrap_block_length": None,
        "bootstrap_resampling": None, "bootstrap_min_seasons": None,
        "bootstrap_observed_seasons": None, "bootstrap_model_seasons": None,
        "bootstrap_zero_model_replicates": 0, "bootstrap_both_zero_replicates": 0,
    }
    if ci_method == "conditional_poisson":
        # Preserve the original arithmetic and beta-quantile convention.
        from scipy.stats import beta
        alpha = 1.0 - float(confidence)
        p_low = float(beta.ppf(alpha / 2.0, obs_count, mod_count + 1))
        p_high = float(beta.ppf(1.0 - alpha / 2.0, obs_count + 1, mod_count))
        exposure_scale = mod_exposure / obs_exposure
        ci_low = (p_low / (1.0 - p_low)) * exposure_scale
        ci_high = ((p_high / (1.0 - p_high)) * exposure_scale
                   if p_high < 1.0 else math.inf)
    else:
        interval = _season_bootstrap_interval(
            observed, modeled, confidence=float(confidence), samples=bootstrap_samples,
            block_length=block_length, seed=bootstrap_seed, resampling=resampling,
            min_seasons=min_seasons,
        )
        ci_low, ci_high = interval.pop("factor_ci_low"), interval.pop("factor_ci_high")
    low_unbounded, high_unbounded = not math.isfinite(ci_low), not math.isfinite(ci_high)
    if low_unbounded or high_unbounded:
        interval["ci_status"] = "unbounded"
    # JSON null plus explicit flags is portable; JSON Infinity/NaN is not.
    ci_low = None if low_unbounded else float(ci_low)
    ci_high = None if high_unbounded else float(ci_high)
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
        "factor_ci95_low": ci_low,
        "factor_ci95_high": ci_high,
        "confidence_level": float(confidence),
        "factor_capped": bool(applied < raw_factor),
        "factor_ci_low": ci_low, "factor_ci_high": ci_high,
        "factor_ci_low_unbounded": low_unbounded, "factor_ci_high_unbounded": high_unbounded,
        "ci_method": ci_method, "ci_scope": "fixed_threshold_rate_ratio",
        **interval,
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
