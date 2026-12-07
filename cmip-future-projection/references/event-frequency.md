# Event-frequency correction and confidence intervals

Contents: 1. Definition and estimand; 2. Conditional Poisson interval;
3. Season-year bootstrap; 4. Eligibility and dependence;
5. Configuration and Python API; 6. Outputs and diagnostics;
7. Method choice; 8. Validation and scope; 9. Sources.

## 1. Definition and estimand

The events stage detects threshold episodes in one daily regional index, using `events.index` and
`index.region` or `index.regions`. The threshold is supplied in converted input units or estimated once
from the observed baseline. The comparator, minimum duration and allowed finite non-event gaps are
explicit. Missing values and missing timestamps split episodes. Minimum duration is the inclusive span
between the first and last qualifying day; the catalogue also records the number of qualifying days. A
wrapping season such as DJF uses its ending year, including the preceding December.

For each season-year, exposure is the number of finite selected days divided by the number expected under
that input's calendar. Seasons below `min_coverage` have `event_count: null` and contribute neither
events nor exposure. A genuine eligible zero-event season contributes its exposure. Eligible partial
seasons contribute fractional exposure. This adjustment assumes missingness does not preferentially
remove events; it cannot recover lost episodes or repair an informative observation schedule.

For each model, sum counts and exposures separately over the eligible baseline:

~~~text
N_obs = sum(observed event_count); E_obs = sum(observed exposure_fraction)
N_mod = sum(model event_count);    E_mod = sum(model exposure_fraction)
rate_obs = N_obs / E_obs;          rate_mod = N_mod / E_mod
R = rate_obs / rate_mod
future_expected_count[y] = (future_count[y] / future_exposure[y]) * R_applied
~~~

These are ratios of sums, not averages of individual seasonal rates. Changing `ci_method` changes
interval estimation, not this point estimator. Both methods require the original observed and model
totals to meet `min_events` (default 5). A zero original modeled total has no estimable finite rate
ratio.

Under stationary ergodic sampling with finite means and positive mean exposure, each pooled rate
targets `E[C] / E[e]`, where `C` is seasonal count and `e` is seasonal exposure. The target ratio is
`(E[C_obs] / E[e_obs]) / (E[C_mod] / E[e_mod])`; this also specifies the estimand for partial exposures.

`max_factor` optionally caps only `R_applied`. The interval always targets the uncapped historical ratio,
`factor_unbounded`. Future output is a full-season frequency-adjusted expected count and can be
fractional. It is not a new integer event catalogue; daily values, dates and magnitudes remain unchanged.

## 2. Conditional Poisson interval: the compatible default

`ci_method: conditional_poisson` retains the v1.3.1 calculation. Under independent Poisson counts with
known exposures, conditioning on `N_obs + N_mod` gives a binomial count. Invert its two-sided
Clopper-Pearson interval and transform both endpoints using [the conditional two-rate
construction][r-poisson]:

~~~text
alpha = 1 - confidence
p_low  = BetaQuantile(alpha/2,     N_obs,   N_mod+1)
p_high = BetaQuantile(1-alpha/2,   N_obs+1, N_mod)
R_endpoint = (p_endpoint / (1-p_endpoint)) * E_mod / E_obs
~~~

The totals and exposures are the relevant sufficient statistics under this model. Therefore ten observed
seasons with two events each and ten seasons with counts `0,0,0,0,0,4,4,4,4,4`, compared with one modeled
event each season, have the same factor and Poisson interval. That equality is expected model behavior,
not a numerical bug. The model does not estimate additional variance from the empirical distribution of
seasonal counts.

Randomly varying intensities, dependence or other count-model departures can invalidate the Poisson
coverage interpretation. Deterministic variation of independent Poisson means across years does not by
itself break the Poisson law of their sum; the target then concerns that window's exposure-weighted mean
rates. Exact-model coverage also does not imply exact coverage conditional on passing the original-sample
`min_events` selection rule. Report eligibility as well as coverage in a validation study.

## 3. Season-year bootstrap

`ci_method: season_block_bootstrap` resamples the existing seasonal count and exposure records. It does
not rerun daily detection or reconstruct a daily series. The selected event threshold and event
definition stay fixed.

For each of `B = n_resamples` replicates:

1. Draw whole count/exposure rows according to the specified dependence scheme.
2. Retain exactly the original number of eligible seasons in each data set.
3. Recompute both rates from resampled total counts and total exposures.
4. Form their ratio without reapplying `min_events`, adding pseudocounts,
   discarding draws or redrawing until a finite ratio appears.

With `block_length: 1`, sample season-year rows with replacement. This retains within-season event
aggregation but does not retain dependence between years. For `block_length: L > 1`, sort by season-year,
draw uniformly selected circular block starts, take `L` consecutive rows from each start, wrap at the
record end, concatenate `ceil(n/L)` blocks, and trim to exactly `n` rows. This is circular moving-block
resampling for a stationary sequence; see the [implementation reference in arch][arch-circular] and
[original report metadata][politis]. The circular seam and the number of blocks matter in short records.

### Percentiles and sparse replicates

For finite replicate ratios, return the empirical `alpha/2` and `1-alpha/2` quantiles. The inverse
empirical CDF selects order statistic `ceil(q*B)` using one-based indexing. Roundoff-sized deviations
from an integer rank are normalized before taking the ceiling. No interpolation occurs between finite
values and infinity, and no BCa or studentized adjustment is implemented.

| Resampled counts | Contribution to endpoint samples |
|---|---|
| Model count positive | The ordinary resampled rate ratio, including zero when the observed count is zero. |
| Model count zero, observed count positive | Positive infinity for both endpoint samples. |
| Both counts zero | Zero for the lower-endpoint sample and positive infinity for the upper-endpoint sample. |

The last rule represents the unidentified `0/0` ratio by `[0,+infinity]`. Taking quantiles of these lower
and upper samples is an explicit endpoint **envelope**, not an ordinary percentile interval of a defined
scalar statistic. It avoids silently treating undefined draws as finite information. It does not
establish conservative or nominal frequentist coverage. The numbers of zero model and both-zero draws are
retained; the latter is a subset of the former.

Identical empirical rates can yield a zero-width interval. For example, constant observed counts of two
and constant modeled counts of one, with full exposure, resample to `[2,2]`. This describes the empirical
distribution; it is not evidence that the population rate ratio is known without uncertainty. The
implementation reports this degeneracy explicitly, consistent with the need to inspect [degenerate
bootstrap distributions][scipy-bootstrap].

## 4. Eligibility and dependence

Bootstrap rows require unique integer `season_year` labels, including rows whose count is missing.
Nonmissing counts must be finite nonnegative integers; exposures must be finite and in `[0,1]`. A
zero-count/zero-exposure row is omitted; a positive count with zero exposure is rejected. Missing counts
are omitted, not converted to zero. Both samples must meet `bootstrap.min_seasons`.

For `L > 1`, eligible years must be consecutive in each sample and `L <= floor(n/2)` must hold separately
for each sample. An excluded season can therefore create a disallowed gap. No missing year is filled or
joined across implicitly. With `L = 1`, gaps are allowed, but exchangeability and the missingness
assumptions still need scientific justification.

`resampling: independent` draws separate observed and modeled row indices and allows different valid-year
sets and sample lengths. This is the default for free-running CMIP simulations: matching calendar labels
do not mean matching weather realizations. Choose calibration periods that support the intended climate
comparison even when the API accepts different labels.

`resampling: paired` reuses the same drawn indices for both samples, preserving within-pair dependence.
Use it only for genuinely matched experiments or observations. The sorted eligible year sets must be
identical; the code does not silently intersect them. Paired sampling is never inferred from shared
calendar years. The [SciPy bootstrap documentation][scipy-bootstrap] explains the corresponding
distinction between shared and separate indices.

## 5. Configuration and Python API

Merge this complete events block into a configuration with validated daily reference/model inputs and a
region. The example explicitly opts into the new method; omission of the CI settings preserves the
Poisson default.

~~~yaml
events:
  enabled: true
  months: [12, 1, 2]
  index: region_mean
  baseline: [1985, 2014]
  threshold:
    mode: reference_quantile
    value: null
    quantile: 0.95
    operator: '>'
  min_duration_days: 1
  gap_tolerance_days: 0
  min_coverage: 0.9
  min_events: 5
  correction:
    method: rate_ratio
    max_factor: null
    confidence: 0.95
    ci_method: season_block_bootstrap
    bootstrap:
      n_resamples: 2000
      block_length: 1
      seed: 20261207
      resampling: independent
      min_seasons: 5
runtime:
  workers: 4
  worker_threads: 1
~~~

Use `conditional_poisson` to select the original interval. `confidence` must lie strictly between zero
and one. Bootstrap controls require integers: `n_resamples >= 200`, `block_length >= 1`, `seed >= 0`, and
`min_seasons >= 2`; booleans are not valid integers. The default minimum of five eligible seasons and the
minimum of 200 replicates are execution guards, not evidence of sufficient information or calibrated
coverage. Increasing `B` reduces simulation noise in the estimated percentiles; it creates no additional
climate years.

For the Python API, put the repository's `cmip-future-projection/scripts` on `PYTHONPATH`. This
executable example uses synthetic seasonal records:

~~~python
from cmipkit.events import fit_rate_ratio

observed = [
    {"season_year": 1985 + i, "event_count": count, "exposure_fraction": 1.0}
    for i, count in enumerate([0, 2, 3] * 10)
]
modeled = [
    {"season_year": 1985 + i, "event_count": count, "exposure_fraction": 1.0}
    for i, count in enumerate([1, 1, 2] * 10)
]
fit = fit_rate_ratio(
    observed, modeled, min_events=5, max_factor=None, confidence=0.95,
    ci_method="season_block_bootstrap", bootstrap_samples=2000,
    block_length=1, bootstrap_seed=20261207,
    resampling="independent", min_seasons=5,
)
print(fit["factor_ci_low"], fit["factor_ci_high"], fit["ci_diagnostics"])
~~~

The API uses `bootstrap_seed` directly with local NumPy `SeedSequence` streams; it does not change the
global RNG. The pipeline first derives a stable model-specific seed from SHA-256 of a versioned
namespace, the configured seed and model name. It records the input as `bootstrap_seed_configured` and
the effective seed as `bootstrap_seed`. Consequently, setting the same literal seed in the API and YAML
does not reproduce the same stream; use the recorded effective seed to reproduce a pipeline model through
the API. Model order, process IDs and worker count do not determine these streams. All future scenarios
for a model use its one historical fit. Record implementation and NumPy versions as well as seeds; see
[NumPy's parallel RNG guidance][numpy-rng].

## 6. Outputs and diagnostics

`events/frequency_factors.csv` and `events/summary.json` retain the original fields and add method
metadata. Use `factor_ci_low`, `factor_ci_high`, `confidence_level`, `ci_method` and `ci_scope` for new
readers. The old `factor_ci95_low/high` names remain aliases for the **requested** confidence level, even
when it is not 95%; their names are not a fixed-level guarantee.

Infinite endpoints are JSON `null` and empty CSV cells accompanied by `factor_ci_low_unbounded` or
`factor_ci_high_unbounded`. Interpret both together; never map a null to zero. For this nonnegative
ratio, an infinite endpoint means positive infinity. Diagnostics are a JSON list, including a
JSON-encoded list in the CSV cell. Poisson fits have empty diagnostics and bootstrap fields set to zero
or null, as applicable.

| Field or diagnostic | Meaning |
|---|---|
| `ci_scope: fixed_threshold_rate_ratio` | Uncapped historical ratio with the chosen threshold held fixed. |
| `ci_status: ok` | Finite, nondegenerate interval; not certification of the assumptions or coverage. |
| `ci_status: degenerate` / `zero_width_interval` | Endpoints agree to numerical tolerance; inspect limited empirical variability. |
| `ci_status: unbounded` | At least one endpoint is infinite. |
| `few_seasons` | Fewer than 20 eligible seasons in at least one sample. |
| `few_blocks` | `floor(n/L) < 10` in at least one sample. |
| `zero_model_resamples` | Some replicate modeled totals are zero. |
| `both_zero_resamples` | Some replicates use the unidentified-ratio envelope. |
| `bootstrap_observed_seasons`, `bootstrap_model_seasons` | Actual eligible sample sizes, after exclusions. |
| `bootstrap_zero_model_replicates`, `bootstrap_both_zero_replicates` | Counts out of `bootstrap_samples`; both-zero draws are included in zero-model draws. |
| `bootstrap_samples`, `bootstrap_block_length`, `bootstrap_resampling`, `bootstrap_min_seasons`, `bootstrap_seed` | Effective resampling settings, retained for reproduction. |

The diagnostic cutoffs are transparent screening rules, not formal adequacy tests. There is no automatic
switch to Poisson when bootstrap fails. Invalid bootstrap inputs raise errors; the existing
strict/permissive pipeline policy determines whether a failed model stops the run or is explicitly
recorded.

## 7. Choosing a method

| Scientific setting | Method consideration and limit |
|---|---|
| Independent Poisson counts at a fixed threshold | Conditional Poisson gives the model-based exact interval; examine eligibility selection separately. |
| Independent, stationary seasons with extra or reduced dispersion | Whole-season bootstrap can reflect empirical dispersion; short records and sparse denominators can still have poor coverage. |
| Stationary dependence across years | Consider longer circular blocks that retain relevant memory, and inspect sensitivity to block length; too few blocks can still underestimate uncertainty. |
| Actual observed/model pairing | Use paired resampling only when the scientific design supports that dependence and eligible years match. |
| Short or sparse record | Inspect degeneracy, undefined draws and unbounded endpoints; neither more replicates nor a finite-output filter repairs missing information. |
| Trend, regime shift or changing detection process | Neither stationary bootstrap nor an unexamined constant-rate interpretation resolves the problem; define the target and consider an explicit nonstationary model. |

Block length is user-selected; the implementation does not estimate an optimal length or test
stationarity. In particular, five low-count seasons followed by five high-count seasons may indicate a
regime change rather than stationary variability. One-year resampling forgets that ordering; longer
blocks preserve some ordering but do not make a nonstationary record stationary.

## 8. Validation and scope

[Event CI validation](event-ci-validation.md) supplies the reproducible Monte
Carlo design, realized results and commands. It compares independent Poisson, overdispersed
gamma-Poisson, underdispersed binomial, serially correlated random intensities, partial exposures, sparse
counts and truly paired random effects. Assess eligible fraction, interval availability, the probability
of returning an interval that covers the truth among all attempts (operational success), coverage
conditional on reporting, width, unbounded/degenerate frequency, and Monte Carlo error together.
A finite-only mean width must be labeled as such; infinite or unidentified widths cannot
silently disappear. The study follows the separation of estimand, data generation, methods and
performance measures recommended by [Morris, White and Crowther][morris]. Synthetic coverage does not
validate the user's actual climate record or guarantee other regimes.

Both interval methods treat the chosen threshold as fixed. A reference quantile estimated from the same
observed baseline adds uncertainty that is not propagated: the threshold is not reestimated and the
catalogue is not redetected inside bootstrap draws. Full uncertainty would require a different workflow
that refits those stages. These intervals also omit future count variability, model structural
uncertainty, threshold-definition uncertainty, and uncertainty from holding the historical correction
fixed into the future. They are neither future prediction intervals nor multi-model ensemble intervals.

The adapter supports daily gridded inputs, one regional single-variable index, one member per model,
multiple scenarios and model-level parallel processing. It does not implement subdaily or multivariate
compound events, event-by-cell maps, station-file ingestion, event synthesis or a modified daily field.
The `daily` POT/GPD stage and the `events` frequency stage answer different questions.

## 9. Sources

- [R `poisson.test`][r-poisson]: exact two-rate inference through binomial conditioning.
- [SciPy `stats.bootstrap`][scipy-bootstrap]: resampling, paired indices and degenerate-distribution caveats; this module implements its own season/block sampler.
- [arch `CircularBlockBootstrap`][arch-circular]: documented fixed-length circular block resampling.
- [Politis and Romano, 1991][politis]: Stanford catalogue metadata for *A Circular Block-Resampling Procedure for Stationary Data*; metadata, not an independently reviewed proof for this implementation.
- [NumPy parallel random generation][numpy-rng]: local streams and `SeedSequence`.
- [Morris, White and Crowther, 2019][morris]: *Using simulation studies to evaluate statistical methods*, Statistics in Medicine, DOI `10.1002/sim.8086`.

[r-poisson]: https://stat.ethz.ch/R-manual/R-devel/library/stats/html/poisson.test.html
[scipy-bootstrap]: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html
[arch-circular]: https://bashtage.github.io/arch/bootstrap/generated/arch.bootstrap.CircularBlockBootstrap.html
[politis]: https://statistics.stanford.edu/technical-reports/circular-block-resampling-procedure-stationary-data
[numpy-rng]: https://numpy.org/doc/stable/reference/random/parallel.html
[morris]: https://doi.org/10.1002/sim.8086
