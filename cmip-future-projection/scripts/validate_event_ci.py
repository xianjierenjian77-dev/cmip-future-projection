#!/usr/bin/env python3
"""Reproducible Monte Carlo study of the *implemented* event-rate CIs.

This is a method validation experiment on synthetic season counts, not a
validation of a real CMIP archive. Every interval is computed by
cmipkit.events.fit_rate_ratio; the experiment does not reimplement it.

Example (from the repository root)::

    python cmip-future-projection/scripts/validate_event_ci.py \
        --output validation/event-ci --trials 2000 --bootstrap-samples 2000 \
        --workers 3 --seed 20261207

CSV outputs retain every attempted trial, including eligibility failures and
infinite interval widths. JSON uses null plus explicit flags for infinity.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Dict, List, Sequence

import numpy as np
import scipy

from cmipkit.events import fit_rate_ratio


SCENARIO_NAMES = (
    "poisson", "negative_binomial", "underdispersed", "serial_lognormal",
    "partial_exposure", "sparse_poisson", "paired_frailty",
)
SCENARIO_DESCRIPTIONS = {
    "poisson": "Independent Poisson counts, observed mean 2 and model mean 1.",
    "negative_binomial": (
        "Independent gamma-Poisson counts, mean 2/1, gamma shape 0.5; "
        "variance = mean + mean**2/0.5."
    ),
    "underdispersed": (
        "Independent binomial counts, observed Binomial(4, 0.5), "
        "model Binomial(2, 0.5)."
    ),
    "serial_lognormal": (
        "Independent stationary Gaussian AR(1) log-intensity series for the "
        "two samples: phi=0.6, marginal SD=0.8; conditional Poisson counts "
        "with intensity mean_rate*exp(z-0.8**2/2), mean rates 2/1."
    ),
    "partial_exposure": (
        "Independent Uniform(0.8,1.0) season exposures; independent "
        "Poisson counts with means 2*exposure and 1*exposure."
    ),
    "sparse_poisson": (
        "Independent Poisson counts, observed mean 0.4 and model mean 0.2; "
        "the configured original-sample min_events eligibility rule applies."
    ),
    "paired_frailty": (
        "Shared independent Gamma(shape=0.5,scale=2) season intensity W; "
        "conditionally independent observed Poisson(2*W) and model Poisson(W). "
        "Only this scenario has a scientifically meaningful same-year pairing."
    ),
}


@dataclass(frozen=True)
class Scenario:
    name: str
    seasons: int

    @property
    def identifier(self) -> str:
        return f"{self.name}_n{self.seasons}"


@dataclass(frozen=True)
class Method:
    name: str
    ci_method: str
    block_length: int = 1
    resampling: str = "independent"


def methods_for(scenario: Scenario) -> List[Method]:
    methods = [
        Method("conditional_poisson", "conditional_poisson"),
        Method("season_independent_L1", "season_block_bootstrap", 1),
        Method("circular_independent_L3", "season_block_bootstrap", 3),
    ]
    if scenario.name == "serial_lognormal":
        methods.append(Method("circular_independent_L5", "season_block_bootstrap", 5))
    if scenario.name == "paired_frailty":
        methods.extend([
            Method("season_paired_L1", "season_block_bootstrap", 1, "paired"),
            Method("circular_paired_L3", "season_block_bootstrap", 3, "paired"),
        ])
    return methods


def stable_seed(root_seed: int, *labels) -> int:
    """128-bit seed fixed by scientific task IDs, independent of worker order."""
    material = json.dumps([int(root_seed), *labels], separators=(",", ":"), ensure_ascii=True)
    return int.from_bytes(hashlib.sha256(material.encode("ascii")).digest()[:16], "big")


def _stationary_log_intensity(rng, n: int, phi=0.6, sigma=0.8):
    z = np.empty(n, dtype=float)
    z[0] = rng.normal(scale=sigma)
    innovations = rng.normal(scale=sigma * np.sqrt(1.0 - phi * phi), size=n - 1)
    for i in range(1, n):
        z[i] = phi * z[i - 1] + innovations[i - 1]
    return np.exp(z - sigma * sigma / 2.0)


def generate_sample(scenario: Scenario, seed: int):
    """Return season counts/exposures and the known population rate ratio."""
    rng = np.random.default_rng(seed)
    n = scenario.seasons
    eo, em = np.ones(n), np.ones(n)
    if scenario.name == "poisson":
        observed, model = rng.poisson(2.0, n), rng.poisson(1.0, n)
    elif scenario.name == "negative_binomial":
        observed = rng.poisson(2.0 * rng.gamma(0.5, 2.0, n))
        model = rng.poisson(rng.gamma(0.5, 2.0, n))
    elif scenario.name == "underdispersed":
        observed, model = rng.binomial(4, 0.5, n), rng.binomial(2, 0.5, n)
    elif scenario.name == "serial_lognormal":
        observed = rng.poisson(2.0 * _stationary_log_intensity(rng, n))
        model = rng.poisson(_stationary_log_intensity(rng, n))
    elif scenario.name == "partial_exposure":
        eo, em = rng.uniform(0.8, 1.0, n), rng.uniform(0.8, 1.0, n)
        observed, model = rng.poisson(2.0 * eo), rng.poisson(em)
    elif scenario.name == "sparse_poisson":
        observed, model = rng.poisson(0.4, n), rng.poisson(0.2, n)
    elif scenario.name == "paired_frailty":
        common = rng.gamma(0.5, 2.0, n)
        observed, model = rng.poisson(2.0 * common), rng.poisson(common)
    else:
        raise ValueError(f"unknown scenario: {scenario.name}")
    return observed, model, eo, em, 2.0


def make_rows(counts, exposure):
    return [
        {"season_year": 2000 + i, "event_count": int(count), "exposure_fraction": float(e)}
        for i, (count, e) in enumerate(zip(counts, exposure))
    ]


def decode_bounds(fit: Dict):
    """Decode JSON-safe unbounded endpoints; reject an unexplained null."""
    low, high = fit["factor_ci95_low"], fit["factor_ci95_high"]
    if low is None:
        if not fit.get("factor_ci_low_unbounded", False):
            raise ValueError("CI lower endpoint is null without an unbounded flag")
        # Rate ratios are non-negative. An infinite lower percentile here
        # means +infinity, never a negative confidence bound.
        low = math.inf
    if high is None:
        if not fit.get("factor_ci_high_unbounded", False):
            raise ValueError("CI upper endpoint is null without an unbounded flag")
        high = math.inf
    low, high = float(low), float(high)
    if math.isnan(low) or math.isnan(high) or low > high:
        raise ValueError(f"invalid returned confidence interval: {low}, {high}")
    return low, high


def _wilson(successes: int, total: int):
    if not total:
        return None, None
    z = 1.959963984540054
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    radius = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def interval_width(low, high):
    """Keep undefined infinity-minus-infinity separate from infinite width."""
    return None if math.isinf(low) and math.isinf(high) else high - low


def summarize_records(records: Sequence[Dict], *, confidence=0.95) -> Dict:
    """Report failures, coverage and widths with their actual denominators."""
    if not records:
        raise ValueError("at least one attempted Monte Carlo trial is required")
    n = len(records)
    eligible = [r for r in records if r["eligible"]]
    reported = [r for r in records if r["reported"]]
    covered = sum(bool(r["covered"]) for r in reported)
    widths = np.asarray([r["width"] for r in reported if r["width"] is not None], dtype=float)
    undefined_width_count = len(reported) - len(widths)
    finite_widths = widths[np.isfinite(widths)]
    p = covered / len(reported) if reported else None
    wilson_low, wilson_high = _wilson(covered, len(reported))
    meta = records[0]
    return {
        "scenario": meta["scenario"],
        "seasons": meta["seasons"],
        "method": meta["method"],
        "true_ratio": meta["true_ratio"],
        "nominal_coverage": confidence,
        "attempted": n,
        "eligible": len(eligible),
        "eligibility_fraction": len(eligible) / n,
        "reported": len(reported),
        "reported_fraction": len(reported) / n,
        "covered": covered,
        # A failed attempt has no interval. This is operational success, not
        # nominal CI coverage conditional on a statistical sampling model.
        "reported_and_cover_fraction": covered / n,
        "coverage_given_reported": p,
        "coverage_mcse": math.sqrt(p * (1.0 - p) / len(reported)) if reported else None,
        "coverage_mc95_low": wilson_low,
        "coverage_mc95_high": wilson_high,
        "below_truth_fraction_given_reported": (
            sum(r["high"] < r["true_ratio"] for r in reported) / len(reported) if reported else None
        ),
        "above_truth_fraction_given_reported": (
            sum(r["low"] > r["true_ratio"] for r in reported) / len(reported) if reported else None
        ),
        "mean_width": float(np.mean(widths)) if len(widths) and not undefined_width_count else None,
        "median_width": float(np.median(widths)) if len(widths) and not undefined_width_count else None,
        "primary_width_undefined": bool(undefined_width_count),
        "finite_mean_width": float(np.mean(finite_widths)) if len(finite_widths) else None,
        "finite_median_width": float(np.median(finite_widths)) if len(finite_widths) else None,
        "finite_width_count": int(len(finite_widths)),
        "unbounded_fraction_given_reported": (
            sum(math.isinf(r["low"]) or math.isinf(r["high"]) for r in reported) / len(reported)
            if reported else None
        ),
        "degenerate_fraction_given_reported": (
            float(np.count_nonzero(widths == 0) / len(reported)) if reported else None
        ),
        "undefined_width_fraction_given_reported": (
            undefined_width_count / len(reported) if reported else None
        ),
        "bootstrap_zero_model_fraction_mean": (
            float(np.mean([r["bootstrap_zero_model_fraction"] for r in reported])) if reported else None
        ),
        "bootstrap_zero_both_fraction_mean": (
            float(np.mean([r["bootstrap_zero_both_fraction"] for r in reported])) if reported else None
        ),
        "eligible_but_unreported": len(eligible) - len(reported),
    }


def _json_safe(value):
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, dict):
        converted = {}
        for key, item in value.items():
            converted[key] = _json_safe(item)
            if isinstance(item, (float, np.floating)) and math.isinf(item):
                converted[f"{key}_infinite"] = True
        return converted
    if isinstance(value, (tuple, list)):
        return [_json_safe(v) for v in value]
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(_json_safe(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, records):
    if not records:
        return
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def run_cell(arguments):
    """One independently seeded scenario; safe in a spawned process."""
    scenario, trials, bootstrap_samples, seed, min_events, confidence, output = arguments
    started = time.perf_counter()
    methods = methods_for(scenario)
    by_method = {method.name: [] for method in methods}
    all_records = []
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        for trial in range(trials):
            observed, model, eo, em, true_ratio = generate_sample(
                scenario, stable_seed(seed, "data", scenario.identifier, trial)
            )
            obs_rows, mod_rows = make_rows(observed, eo), make_rows(model, em)
            eligible = bool(observed.sum() >= min_events and model.sum() >= min_events)
            for method in methods:
                record = {
                    "scenario": scenario.name, "seasons": scenario.seasons,
                    "trial": trial, "method": method.name, "true_ratio": true_ratio,
                    "eligible": eligible, "reported": False, "covered": False,
                    "point": None, "low": None, "high": None, "width": None,
                    "width_undefined": False,
                    "observed_count": int(observed.sum()), "model_count": int(model.sum()),
                    "observed_exposure": float(eo.sum()), "model_exposure": float(em.sum()),
                    "bootstrap_zero_model_fraction": 0.0, "bootstrap_zero_both_fraction": 0.0,
                    "ci_status": "ineligible", "error": "",
                }
                try:
                    fit = fit_rate_ratio(
                        obs_rows, mod_rows, min_events=min_events, confidence=confidence,
                        ci_method=method.ci_method, bootstrap_samples=bootstrap_samples,
                        block_length=method.block_length, resampling=method.resampling,
                        bootstrap_seed=stable_seed(seed, "bootstrap", scenario.identifier, trial, method.name),
                        min_seasons=5,
                    )
                    low, high = decode_bounds(fit)
                    record.update(
                        reported=True, covered=bool(low <= true_ratio <= high),
                        point=fit["factor_unbounded"], low=low, high=high, width=interval_width(low, high),
                        width_undefined=bool(math.isinf(low) and math.isinf(high)),
                        ci_status=fit.get("ci_status", "ok"),
                        bootstrap_zero_model_fraction=(
                            fit.get("bootstrap_zero_model_replicates", 0) / bootstrap_samples
                        ),
                        bootstrap_zero_both_fraction=(
                            fit.get("bootstrap_both_zero_replicates", 0) / bootstrap_samples
                        ),
                    )
                except ValueError as exc:
                    if eligible:
                        # Unexpected method/API errors must not be mislabeled
                        # as a statistical eligibility failure in a valid run.
                        raise RuntimeError(
                            f"eligible trial failed: {scenario.identifier}, trial={trial}, method={method.name}"
                        ) from exc
                    record["error"] = str(exc)
                by_method[method.name].append(record)
                all_records.append(record)
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(directory / f"trials_{scenario.identifier}.csv", all_records)
    summaries = [summarize_records(by_method[m.name], confidence=confidence) for m in methods]
    write_json(directory / f"summary_{scenario.identifier}.json", summaries)
    return summaries, time.perf_counter() - started


def illustrative_examples(samples: int, seed: int, confidence: float):
    examples = []
    model = make_rows(np.ones(10, dtype=int), np.ones(10))
    for name, counts in [("constant_2", [2] * 10), ("five_zero_five_four", [0] * 5 + [4] * 5),
                         ("alternating_zero_four", [0, 4] * 5)]:
        observed = make_rows(counts, np.ones(10))
        for method in methods_for(Scenario("poisson", 10)):
            fit = fit_rate_ratio(
                observed, model, ci_method=method.ci_method, bootstrap_samples=samples,
                block_length=method.block_length, resampling=method.resampling,
                bootstrap_seed=seed, confidence=confidence,
            )
            examples.append({"example": name, "method": method.name, "fit": fit})
    return examples


def _provenance():
    script = Path(__file__).resolve()
    core = script.parent / "cmipkit" / "events.py"
    repository = script.parents[2]
    result = {
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "platform": platform.platform(),
        "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "events_py_sha256": hashlib.sha256(core.read_bytes()).hexdigest(),
    }
    for key, args in (("git_commit", ["rev-parse", "HEAD"]), ("git_status", ["status", "--short"])):
        try:
            result[key] = subprocess.check_output(["git", "-C", str(repository), *args], text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.SubprocessError):
            result[key] = None
    return result


def make_figure(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {
        "conditional_poisson": "#52677C", "season_independent_L1": "#198B87",
        "circular_independent_L3": "#DF8C3B", "circular_independent_L5": "#9D69AF",
        "season_paired_L1": "#287BB5", "circular_paired_L3": "#D35E68",
    }
    labels = {
        "conditional_poisson": "Conditional Poisson", "season_independent_L1": "Season bootstrap L=1",
        "circular_independent_L3": "Circular block L=3", "circular_independent_L5": "Circular block L=5",
        "season_paired_L1": "Paired seasons L=1", "circular_paired_L3": "Paired circular L=3",
    }
    available = [name for name in SCENARIO_NAMES if any(r["scenario"] == name for r in summary)]
    fig, axes = plt.subplots(2, len(available), figsize=(max(9, len(available) * 2.6), 6.8), squeeze=False)
    for col, name in enumerate(available):
        subset = [r for r in summary if r["scenario"] == name]
        all_n = sorted(set(r["seasons"] for r in subset))
        for method in colors:
            rows = sorted([r for r in subset if r["method"] == method], key=lambda r: r["seasons"])
            if not rows:
                continue
            x = [r["seasons"] for r in rows]
            y = [r["coverage_given_reported"] for r in rows]
            e = [[max(0.0, r["coverage_given_reported"] - r["coverage_mc95_low"]) if r["coverage_given_reported"] is not None else 0 for r in rows],
                 [max(0.0, r["coverage_mc95_high"] - r["coverage_given_reported"]) if r["coverage_given_reported"] is not None else 0 for r in rows]]
            axes[0, col].errorbar(x, y, yerr=e, marker="o", color=colors[method], linewidth=1.5, markersize=3.5, capsize=2, label=labels[method])
            width = [r["median_width"] if r["median_width"] is not None and np.isfinite(r["median_width"]) else np.nan for r in rows]
            axes[1, col].plot(x, width, marker="o", color=colors[method], linewidth=1.5, markersize=3.5)
        axes[0, col].axhline(subset[0]["nominal_coverage"], color="black", linestyle="--", linewidth=0.7)
        axes[0, col].set_title(name.replace("_", " "), fontsize=10)
        all_coverages = [r["coverage_given_reported"] for r in summary if r["coverage_given_reported"] is not None]
        axes[0, col].set_ylim(max(0.0, min(all_coverages, default=0.5) - 0.06), 1.025)
        axes[1, col].set_yscale("log")
        for ax in axes[:, col]:
            ax.grid(alpha=0.18)
            ax.set_xticks(all_n)
        axes[1, col].set_xlabel("Seasons")
    axes[0, 0].set_ylabel("Coverage given a returned CI")
    axes[1, 0].set_ylabel("Median CI width (log scale)")
    handles, names = [], []
    for ax in axes[0]:
        h, n = ax.get_legend_handles_labels()
        for hh, nn in zip(h, n):
            if nn not in names:
                handles.append(hh)
                names.append(nn)
    fig.legend(handles, names, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Synthetic event-rate ratio validation: true ratio = 2", fontsize=15, y=0.99)
    fig.text(0.5, 0.103, "Error bars: 95% Wilson Monte Carlo intervals. Eligibility failures and infinite widths are retained in CSV tables.", ha="center", fontsize=9)
    fig.tight_layout(rect=[0.0, 0.13, 1.0, 0.96])
    fig.savefig(Path(output) / "event_ci_monte_carlo.png", dpi=180)
    fig.savefig(Path(output) / "event_ci_monte_carlo.pdf")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=2000)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--min-events", type=int, default=5)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seasons", type=int, nargs="+", default=[10, 30, 60])
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIO_NAMES, default=list(SCENARIO_NAMES))
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args(argv)
    if args.trials < 1 or args.bootstrap_samples < 200 or args.workers < 1 or args.min_events < 1:
        parser.error("trials, workers and min-events must be positive; bootstrap-samples must be >=200")
    if args.seed < 0 or any(n < 10 for n in args.seasons):
        parser.error("seed must be non-negative and seasons must all be >=10")
    if not 0 < args.confidence < 1:
        parser.error("confidence must be in (0,1)")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "manifest.json").exists():
        parser.error("output already contains a manifest; select a new output directory")
    scenarios = [Scenario(name, n) for name in args.scenarios for n in sorted(set(args.seasons))
                 if name != "paired_frailty" or n == 30]
    if not scenarios:
        parser.error("no selected scenarios (paired_frailty is evaluated at 30 seasons)")
    tasks = [(s, args.trials, args.bootstrap_samples, args.seed, args.min_events, args.confidence,
              str(args.output)) for s in scenarios]
    started = time.perf_counter()
    manifest = {
        "status": "running", "kind": "synthetic_method_validation", "arguments": vars(args) | {"output": str(args.output)},
        "scenarios": [{**asdict(s), "description": SCENARIO_DESCRIPTIONS[s.name],
                       "methods": [asdict(m) for m in methods_for(s)]} for s in scenarios],
        "seed_contract": "SHA256 JSON [root seed, stream label, scenario ID, trial ID, method ID if relevant], first 128 bits",
        "estimand": "Ratio of population expected count / population expected exposure: 2 in every scenario.",
        "coverage_contract": (
            "coverage_given_reported uses returned-CI count as denominator; reported_and_cover_fraction "
            "uses all attempted datasets, counting unreported intervals as operational failures. "
            "Eligibility filtering can change conditional coverage; do not interpret the latter as unconditional coverage."
        ),
        "width_contract": (
            "mean_width and median_width retain infinities; finite-only summaries and counts are separately labeled. "
            "An interval [infinity,infinity] has undefined width, reported as null plus width_undefined; "
            "primary aggregate widths are undefined if any returned interval has undefined width."
        ),
        "limitations": [
            "Finite Monte Carlo and bootstrap sampling error; intervals are approximate outside the conditional Poisson model.",
            "Season bootstrap conditions on estimated event definitions and thresholds and does not propagate threshold-selection uncertainty.",
            "Stationary synthetic samples do not test nonstationary trends, model structural errors or observational measurement errors.",
            "The shared-frailty case intentionally has meaningful year pairs; free-running CMIP normally does not.",
            "The zero/zero interval envelope is a conservative extension of percentile bootstrap, not an exact-coverage theorem.",
            "No scenario chooses a block length from its realized coverage; L=1,3,5 are prespecified sensitivity analyses.",
        ],
        "provenance": _provenance(),
    }
    write_json(args.output / "manifest.json", manifest)
    summary = []
    timings = {}
    try:
        if args.workers == 1:
            for task in tasks:
                rows, seconds = run_cell(task)
                summary.extend(rows)
                timings[task[0].identifier] = seconds
                print(f"completed {task[0].identifier}: {seconds:.2f}s", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                futures = {pool.submit(run_cell, task): task[0] for task in tasks}
                for future in as_completed(futures):
                    rows, seconds = future.result()
                    summary.extend(rows)
                    scenario = futures[future]
                    timings[scenario.identifier] = seconds
                    print(f"completed {scenario.identifier}: {seconds:.2f}s", flush=True)
        summary.sort(key=lambda r: (SCENARIO_NAMES.index(r["scenario"]), r["seasons"], r["method"]))
        write_csv(args.output / "summary.csv", summary)
        write_json(args.output / "summary.json", summary)
        write_json(args.output / "illustrative_examples.json", illustrative_examples(max(9999, args.bootstrap_samples), args.seed, args.confidence))
        if not args.no_figure:
            make_figure(summary, args.output)
        manifest.update(status="complete", elapsed_seconds=time.perf_counter() - started,
                        scenario_cpu_wall_seconds=timings, summary_rows=len(summary))
    except Exception as exc:
        manifest.update(status="failed", error=repr(exc), elapsed_seconds=time.perf_counter() - started)
        write_json(args.output / "manifest.json", manifest)
        raise
    manifest["files"] = [
        {"name": path.name, "size_bytes": path.stat().st_size,
         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in sorted(args.output.iterdir()) if path.is_file() and path.name != "manifest.json"
    ]
    write_json(args.output / "manifest.json", manifest)
    print(f"complete: {len(scenarios)} cells, {len(summary)} method rows, {manifest['elapsed_seconds']:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
