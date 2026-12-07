"""Scientific accounting contracts for the Monte Carlo validation CLI."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from validate_event_ci import (  # noqa: E402
    Scenario, decode_bounds, generate_sample, interval_width, stable_seed, summarize_records,
)


def _record(**updates):
    value = {
        "scenario": "example", "seasons": 10, "method": "example", "true_ratio": 2.0,
        "eligible": True, "reported": True, "covered": True, "low": 1.0, "high": 3.0,
        "width": 2.0, "bootstrap_zero_model_fraction": 0.0,
        "bootstrap_zero_both_fraction": 0.0,
    }
    value.update(updates)
    return value


def test_failures_are_not_dropped_from_operational_denominator():
    records = [
        _record(),
        _record(covered=False, low=3.0, high=4.0, width=1.0),
        _record(eligible=False, reported=False, covered=False, low=None, high=None, width=None),
        _record(reported=False, covered=False, low=None, high=None, width=None),
    ]
    summary = summarize_records(records)
    assert summary["attempted"] == 4
    assert summary["eligible"] == 3
    assert summary["reported"] == 2
    assert summary["coverage_given_reported"] == 0.5
    assert summary["reported_and_cover_fraction"] == 0.25
    assert summary["eligible_but_unreported"] == 1
    assert summary["coverage_mcse"] == math.sqrt(0.5 * 0.5 / 2)
    assert summary["mean_width"] == 1.5


def test_infinite_width_is_retained_in_primary_width():
    records = [_record(), _record(high=math.inf, width=math.inf)]
    summary = summarize_records(records)
    assert math.isinf(summary["mean_width"])
    assert summary["finite_mean_width"] == 2.0
    assert summary["finite_width_count"] == 1
    assert summary["unbounded_fraction_given_reported"] == 0.5


def test_json_safe_unbounded_endpoint_needs_flag():
    fit = {"factor_ci95_low": 0.0, "factor_ci95_high": None, "factor_ci_high_unbounded": True}
    assert decode_bounds(fit) == (0.0, math.inf)
    fit["factor_ci_high_unbounded"] = False
    try:
        decode_bounds(fit)
    except ValueError as exc:
        assert "without an unbounded flag" in str(exc)
    else:
        raise AssertionError("null endpoint without a flag must fail")


def test_infinite_lower_bound_is_positive_and_width_undefined():
    fit = {"factor_ci95_low": None, "factor_ci95_high": None,
           "factor_ci_low_unbounded": True, "factor_ci_high_unbounded": True}
    low, high = decode_bounds(fit)
    assert low == high == math.inf
    assert interval_width(low, high) is None
    summary = summarize_records([_record(covered=False, low=low, high=high, width=None), _record()])
    assert summary["coverage_given_reported"] == 0.5
    assert summary["mean_width"] is None
    assert summary["primary_width_undefined"] is True
    assert summary["finite_mean_width"] == 2.0
    assert summary["undefined_width_fraction_given_reported"] == 0.5
    assert summary["unbounded_fraction_given_reported"] == 0.5
    assert summary["degenerate_fraction_given_reported"] == 0.0


def test_task_seed_does_not_depend_on_scenario_selection_or_order():
    scenarios = [Scenario("poisson", 10), Scenario("negative_binomial", 30)]
    def samples(selection):
        return {s.identifier: generate_sample(s, stable_seed(17, "data", s.identifier, 3)) for s in selection}
    a, b = samples(scenarios), samples(list(reversed(scenarios)))
    for identifier in a:
        for first, second in zip(a[identifier], b[identifier]):
            np.testing.assert_array_equal(first, second)
    assert stable_seed(17, "data", "poisson_n10", 3) != stable_seed(17, "data", "poisson_n10", 4)
    assert stable_seed(17, "data", "poisson_n10", 3) != stable_seed(17, "bootstrap", "poisson_n10", 3)


def test_generators_have_the_declared_means_and_exposure_scaling():
    # A large deterministic generator check catches a missing lognormal
    # mean correction or an omitted exposure multiplier in the DGP itself.
    for name in ("poisson", "negative_binomial", "underdispersed", "serial_lognormal",
                 "partial_exposure", "paired_frailty"):
        observed, model, eo, em, truth = generate_sample(Scenario(name, 100000), stable_seed(123, name))
        assert truth == 2.0
        assert abs(observed.sum() / eo.sum() - 2.0) < 0.07, name
        assert abs(model.sum() / em.sum() - 1.0) < 0.05, name
    observed, model, eo, em, truth = generate_sample(Scenario("sparse_poisson", 100000), stable_seed(123, "sparse"))
    assert abs(observed.mean() - 0.4) < 0.015
    assert abs(model.mean() - 0.2) < 0.015


if __name__ == "__main__":
    tests = [value for name, value in list(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"{len(tests)} event CI simulation accounting tests passed")
