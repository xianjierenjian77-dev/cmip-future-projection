"""Regression contracts for event-rate confidence intervals.

Run directly with the project's scientific Python environment; pytest is not
required.  These tests exercise analytic examples and scientific invariants,
not a second implementation of the bootstrap algorithm.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / ".." / "scripts"))

from cmipkit.events import _empirical_quantile, fit_rate_ratio  # noqa: E402


def rows(counts, exposure=None, first_year=2000):
    """Create independent input records with explicit season-year labels."""
    if exposure is None:
        exposure = [1.0] * len(counts)
    return [
        {"season_year": first_year + i, "event_count": count,
         "exposure_fraction": fraction}
        for i, (count, fraction) in enumerate(zip(counts, exposure))
    ]


def bootstrap(obs, model, **options):
    arguments = {
        "ci_method": "season_block_bootstrap", "bootstrap_samples": 2000,
        "bootstrap_seed": 173,
    }
    arguments.update(options)
    return fit_rate_ratio(obs, model, **arguments)


class EventConfidenceIntervalTests(unittest.TestCase):
    def setUp(self):
        self.obs = rows([2] * 10)
        self.model = rows([1] * 10)

    def assert_bounds(self, fit, low, high):
        self.assertAlmostEqual(fit["factor_ci_low"], low)
        self.assertAlmostEqual(fit["factor_ci_high"], high)
        self.assertEqual(fit["factor_ci95_low"], fit["factor_ci_low"])
        self.assertEqual(fit["factor_ci95_high"], fit["factor_ci_high"])

    def test_empirical_quantile_has_no_float_roundoff_rank_shift(self):
        sample = np.arange(2000, dtype=float)
        self.assertEqual(_empirical_quantile(sample, (1 - .95) / 2), 49.0)
        self.assertEqual(_empirical_quantile(sample, 1 - (1 - .95) / 2), 1949.0)
        self.assertEqual(_empirical_quantile(sample, .025001), 50.0)

    def test_original_poisson_values_and_unlabeled_rows_are_compatible(self):
        obs = [{k: v for k, v in row.items() if k != "season_year"}
               for row in self.obs]
        model = [{k: v for k, v in row.items() if k != "season_year"}
                 for row in self.model]
        fit = fit_rate_ratio(obs, model)
        expected = {
            "observed_event_count": 20, "observed_exposure_seasons": 10.0,
            "observed_rate_per_season": 2.0, "model_event_count": 10,
            "model_exposure_seasons": 10.0, "model_rate_per_season": 1.0,
            "factor_unbounded": 2.0, "factor_applied": 2.0,
            "factor_ci95_low": 0.8935088903846908,
            "factor_ci95_high": 4.784552440338102,
            "confidence_level": 0.95, "factor_capped": False,
        }
        for key, value in expected.items():
            with self.subTest(field=key):
                if isinstance(value, bool):
                    self.assertIs(fit[key], value)
                else:
                    self.assertAlmostEqual(fit[key], value, places=13)
        self.assertEqual(fit["ci_method"], "conditional_poisson")
        self.assertEqual(fit["ci_status"], "ok")
        json.dumps(fit, allow_nan=False)

    def test_poisson_depends_on_totals_not_interannual_dispersion(self):
        homogeneous = fit_rate_ratio(self.obs, self.model)
        clustered = fit_rate_ratio(rows([0] * 5 + [4] * 5), self.model)
        for field in ("factor_unbounded", "factor_ci_low", "factor_ci_high"):
            self.assertEqual(homogeneous[field], clustered[field])

    def test_constant_empirical_sample_is_explicitly_degenerate(self):
        fit = bootstrap(self.obs, self.model)
        self.assert_bounds(fit, 2.0, 2.0)
        self.assertEqual(fit["ci_status"], "degenerate")
        self.assertIn("zero_width_interval", fit["ci_diagnostics"])
        self.assertIn("few_seasons", fit["ci_diagnostics"])
        self.assertFalse(fit["factor_ci_low_unbounded"])
        self.assertFalse(fit["factor_ci_high_unbounded"])
        json.dumps(fit, allow_nan=False)

    def test_user_contrasting_sample_has_nonzero_bootstrap_width(self):
        # K ~ Binomial(10, 1/2), R*=0.4 K; exact 95% percentiles are .8, 3.2.
        fit = bootstrap(rows([0] * 5 + [4] * 5), self.model,
                        bootstrap_samples=20000)
        self.assert_bounds(fit, 0.8, 3.2)
        self.assertEqual(fit["factor_unbounded"], 2.0)
        self.assertEqual(fit["ci_status"], "ok")

    def test_count_exposure_pairs_remain_together_in_each_resample(self):
        counts = [1, 2, 3, 4, 5] * 2
        # Each observed season has rate 5; each modeled season has rate 10.
        obs = rows(counts, [0.2, 0.4, 0.6, 0.8, 1.0] * 2)
        model = rows(counts, [0.1, 0.2, 0.3, 0.4, 0.5] * 2)
        fit = bootstrap(obs, model)
        self.assertAlmostEqual(fit["observed_rate_per_season"], 5.0)
        self.assertAlmostEqual(fit["model_rate_per_season"], 10.0)
        self.assert_bounds(fit, 0.5, 0.5)

    def test_bootstrap_uses_ratio_of_totals_not_mean_of_seasonal_rates(self):
        # The middle resample contains both seasons (probability .5): its
        # pooled rate is 4/1.5, whereas the mean of seasonal rates is 2.
        fit = bootstrap(rows([0, 4], [0.5, 1.0]), rows([1, 1]),
                        min_events=1, min_seasons=2, confidence=0.2,
                        bootstrap_samples=20000)
        self.assertAlmostEqual(fit["factor_unbounded"], 4.0 / 1.5)
        self.assert_bounds(fit, 4.0 / 1.5, 4.0 / 1.5)

    def test_missing_and_zero_exposure_seasons_are_not_zero_events(self):
        missing = {"season_year": 1998, "event_count": None,
                   "exposure_fraction": 0.5}
        absent = {"season_year": 1999, "event_count": 0,
                  "exposure_fraction": 0.0}
        expected = bootstrap(self.obs, self.model)
        actual = bootstrap([missing, absent] + self.obs, self.model)
        self.assertEqual(actual, expected)
        self.assertEqual(actual["bootstrap_observed_seasons"], 10)

    def test_original_min_events_does_not_filter_bootstrap_replicates(self):
        fit = bootstrap(rows([0, 0, 0, 0, 10]), rows([1] * 5), min_events=5)
        self.assertEqual(fit["factor_ci_low"], 0.0)
        self.assertGreater(fit["factor_ci_high"], 0.0)
        with self.assertRaises(ValueError):
            bootstrap(rows([0, 0, 0, 0, 4]), rows([1] * 5), min_events=5)

    def test_zero_model_resamples_are_retained_as_unbounded(self):
        fit = bootstrap(rows([2] * 5), rows([0, 0, 0, 0, 5]))
        self.assertEqual(fit["factor_unbounded"], 2.0)
        self.assertIsNone(fit["factor_ci_high"])
        self.assertIsNone(fit["factor_ci95_high"])
        self.assertTrue(fit["factor_ci_high_unbounded"])
        self.assertEqual(fit["ci_status"], "unbounded")
        self.assertGreater(fit["bootstrap_zero_model_replicates"], 0)
        self.assertEqual(fit["bootstrap_both_zero_replicates"], 0)
        self.assertIn("zero_model_resamples", fit["ci_diagnostics"])
        json.dumps(fit, allow_nan=False)

    def test_zero_over_zero_retains_conservative_endpoint_envelope(self):
        # Paired sampling gives either exactly 1 or an undefined 0/0 ratio.
        # Removing undefined draws would incorrectly return the point [1,1].
        sparse = rows([0, 0, 0, 0, 5])
        fit = bootstrap(sparse, sparse, resampling="paired")
        self.assertEqual(fit["factor_ci_low"], 0.0)
        self.assertIsNone(fit["factor_ci_high"])
        self.assertTrue(fit["factor_ci_high_unbounded"])
        self.assertGreater(fit["bootstrap_both_zero_replicates"], 0)
        self.assertEqual(fit["bootstrap_zero_model_replicates"],
                         fit["bootstrap_both_zero_replicates"])
        self.assertIn("both_zero_resamples", fit["ci_diagnostics"])
        json.dumps(fit, allow_nan=False)

    def test_paired_sampling_preserves_actual_between_dataset_dependence(self):
        counts = [1, 2, 4, 3, 5, 1, 2, 3, 2, 4]
        obs, model = rows([2 * n for n in counts]), rows(counts)
        paired = bootstrap(obs, model, resampling="paired")
        independent = bootstrap(obs, model, resampling="independent")
        self.assert_bounds(paired, 2.0, 2.0)
        self.assertLess(independent["factor_ci_low"], 2.0)
        self.assertGreater(independent["factor_ci_high"], 2.0)

    def test_independent_sampling_accepts_unmatched_lengths_and_years(self):
        fit = bootstrap(self.obs, rows([1] * 8, first_year=1980))
        self.assert_bounds(fit, 2.0, 2.0)
        self.assertEqual(fit["bootstrap_model_seasons"], 8)
        with self.assertRaises(ValueError):
            bootstrap(self.obs, rows([1] * 8, first_year=1980), resampling="paired")
        with self.assertRaises(ValueError):
            bootstrap(self.obs, rows([1] * 10, first_year=1980), resampling="paired")

    def test_paired_sampling_requires_matching_eligible_year_sets(self):
        model = copy.deepcopy(self.model)
        model[0]["event_count"] = None
        with self.assertRaises(ValueError):
            bootstrap(self.obs, model, resampling="paired")

    def test_multiyear_blocks_preserve_ordered_cluster_variability(self):
        # For two circular blocks of length 5 the exact 95% endpoints are
        # .4 and 3.6; length 1 has the narrower .8 and 3.2 endpoints above.
        fit = bootstrap(rows([0] * 5 + [4] * 5), self.model,
                        block_length=5, bootstrap_samples=20000)
        self.assert_bounds(fit, 0.4, 3.6)
        self.assertIn("few_blocks", fit["ci_diagnostics"])
        self.assertEqual(fit["bootstrap_block_length"], 5)

    def test_multiyear_blocks_reject_gaps_and_insufficient_block_count(self):
        gapped = copy.deepcopy(self.obs)
        for row in gapped[5:]:
            row["season_year"] += 1
        self.assert_bounds(bootstrap(gapped, self.model), 2.0, 2.0)
        with self.assertRaises(ValueError):
            bootstrap(gapped, self.model, block_length=2)
        with self.assertRaises(ValueError):
            bootstrap(self.obs, self.model, block_length=6)
        with self.assertRaises(ValueError):
            bootstrap(self.obs, rows([1] * 5), block_length=3)

    def test_sorting_is_canonical_without_modifying_inputs(self):
        obs = rows([0, 1, 2, 3, 4, 5, 3, 1, 0, 2])
        model = rows([1, 3, 0, 2, 1, 4, 3, 1, 2, 0])
        old = copy.deepcopy((obs, model))
        fit = bootstrap(obs, model, block_length=2)
        shuffled = bootstrap(obs[::-1], model[::2] + model[1::2], block_length=2)
        self.assertEqual(fit, shuffled)
        self.assertEqual((obs, model), old)

    def test_seed_reproducibility_and_no_global_rng_changes(self):
        obs = rows([0, 1, 2, 3, 4, 5, 3, 1, 0, 2])
        before = np.random.get_state()
        one = bootstrap(obs, self.model, bootstrap_seed=4294967301)
        two = bootstrap(obs, self.model, bootstrap_seed=4294967301)
        after = np.random.get_state()
        self.assertEqual(one, two)
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        self.assertEqual(one["bootstrap_seed"], 4294967301)

    def test_factor_cap_does_not_clip_confidence_interval(self):
        for method in ("conditional_poisson", "season_block_bootstrap"):
            with self.subTest(method=method):
                common = {"ci_method": method, "bootstrap_seed": 173}
                free = fit_rate_ratio(self.obs, self.model, **common)
                capped = fit_rate_ratio(self.obs, self.model, max_factor=1.5, **common)
                self.assertEqual(capped["factor_unbounded"], 2.0)
                self.assertEqual(capped["factor_applied"], 1.5)
                self.assertIs(capped["factor_capped"], True)
                for key in ("factor_ci_low", "factor_ci_high"):
                    self.assertEqual(free[key], capped[key])

    def test_custom_confidence_level_is_used_and_recorded(self):
        poisson = fit_rate_ratio(self.obs, self.model, confidence=0.9)
        self.assert_bounds(poisson, 1.0022477346157639, 4.173080376959689)
        self.assertEqual(poisson["confidence_level"], 0.9)
        obs = rows([0] * 5 + [4] * 5)
        wide = bootstrap(obs, self.model, confidence=0.95, bootstrap_samples=20000)
        narrow = bootstrap(obs, self.model, confidence=0.5, bootstrap_samples=20000)
        self.assertEqual(narrow["confidence_level"], 0.5)
        self.assertGreaterEqual(narrow["factor_ci_low"], wide["factor_ci_low"])
        self.assertLessEqual(narrow["factor_ci_high"], wide["factor_ci_high"])

    def test_bootstrap_metadata_is_complete_and_json_safe(self):
        fit = bootstrap(self.obs, self.model, bootstrap_samples=1000,
                        block_length=2, bootstrap_seed=42, min_seasons=4)
        self.assertEqual(fit["ci_method"], "season_block_bootstrap")
        expected = {
            "bootstrap_samples": 1000, "bootstrap_seed": 42,
            "bootstrap_block_length": 2, "bootstrap_resampling": "independent",
            "bootstrap_min_seasons": 4, "bootstrap_observed_seasons": 10,
            "bootstrap_model_seasons": 10, "bootstrap_zero_model_replicates": 0,
            "bootstrap_both_zero_replicates": 0,
        }
        for field, value in expected.items():
            self.assertEqual(fit[field], value)
        self.assertIsInstance(fit["ci_diagnostics"], list)
        json.dumps(fit, allow_nan=False)

    def test_invalid_bootstrap_controls_fail_explicitly(self):
        invalid = {
            "bootstrap_samples": (0, 199, True, 200.5, np.nan, np.inf),
            "block_length": (0, -1, True, 1.5, np.nan, np.inf),
            "bootstrap_seed": (-1, True, 0.5, np.nan, np.inf),
            "min_seasons": (1, True, 2.5, np.nan, np.inf),
            "confidence": (0, 1, -0.1, 1.1, True, np.nan, np.inf),
            "resampling": ("automatic", "", None),
        }
        for field, values in invalid.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    with self.assertRaises((TypeError, ValueError)):
                        bootstrap(self.obs, self.model, **{field: value})
        with self.assertRaises(ValueError):
            fit_rate_ratio(self.obs, self.model, ci_method="percentile_magic")

    def test_too_few_eligible_seasons_fail_without_a_silent_fallback(self):
        with self.assertRaises(ValueError):
            bootstrap(rows([5] * 4), self.model)
        with self.assertRaises(ValueError):
            bootstrap(self.obs, rows([5] * 4))
        with self.assertRaises(ValueError):
            bootstrap(rows([10]), rows([5]), min_seasons=2)

    def test_invalid_years_and_duplicate_labels_are_rejected(self):
        for value in (2000.5, True, np.nan, np.inf, "2000"):
            obs = copy.deepcopy(self.obs)
            obs[0]["season_year"] = value
            with self.subTest(year=value):
                with self.assertRaises((TypeError, ValueError)):
                    bootstrap(obs, self.model)
        obs = copy.deepcopy(self.obs)
        del obs[0]["season_year"]
        with self.assertRaises((KeyError, TypeError, ValueError)):
            bootstrap(obs, self.model)
        for event_count in (None, 1):
            duplicate = dict(self.obs[0], event_count=event_count)
            with self.subTest(duplicate_count=event_count):
                with self.assertRaises(ValueError):
                    bootstrap(self.obs + [duplicate], self.model)

    def test_invalid_counts_and_exposures_are_rejected(self):
        for value in (-1, 1.5, True, np.nan, np.inf):
            obs = copy.deepcopy(self.obs)
            obs[0]["event_count"] = value
            with self.subTest(count=value):
                with self.assertRaises((TypeError, ValueError)):
                    bootstrap(obs, self.model)
        for value in (-0.1, 1.1, np.nan, np.inf, 0.0):
            obs = copy.deepcopy(self.obs)
            obs[0]["exposure_fraction"] = value
            with self.subTest(exposure=value):
                with self.assertRaises((TypeError, ValueError)):
                    bootstrap(obs, self.model)


if __name__ == "__main__":
    unittest.main(verbosity=2)
