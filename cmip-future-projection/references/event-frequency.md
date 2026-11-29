# Generic event-frequency correction

This note documents the first supported adapter in the events stage. It is a frequency-only expected-count adjustment for a single-variable daily regional index, not a synthetic corrected daily time series.

## Event definition

The input is reduced to a daily regional index using events.index and the configured index.region or index.regions. A single threshold is chosen from the observed baseline (reference quantile) or supplied as an absolute value in converted input units. The comparator is explicit.

A detected episode consists of one or more threshold-qualifying days. Finite non-event days may be bridged up to gap_tolerance_days; missing values and missing timestamps always split episodes. The minimum duration is the inclusive calendar span between the first and last qualifying days. The catalogue also records the number of qualifying days. Wrapping seasons use the ending-year convention already used by the daily loader.

## Exposure and counts

For each requested season-year, the expected number of calendar days is computed using the input calendar. Valid exposure is the finite selected days divided by expected days. Below min_coverage, event_count is missing and that season contributes neither a count nor exposure. Eligible partial seasons contribute fractional exposure. This assumes missing days are not preferentially extreme; lost events cannot be reconstructed.

## Rate-ratio correction

```text
lambda_obs = N_obs / E_obs
lambda_model = N_model / E_model
R_model = lambda_obs / lambda_model
```

The same model-specific historical ratio is applied to each future seasonal rate. Future output is a full-season-equivalent expected event count and may be fractional. No events are invented or deleted; no daily values, dates or magnitudes are changed. The event catalogue lists only episodes detected in the original series.

The confidence interval is an exact conditional Poisson rate-ratio interval, derived from the binomial distribution conditional on the total event count. It assumes independent Poisson event counts. Event clustering across years, overdispersion, serial dependence, model nonstationarity or a changing event definition can invalidate this interpretation. Consider block bootstrap or hierarchical count models for those cases. max_factor is an optional user-selected cap; both uncapped and applied factors are retained.

## Scope limits

Supported: daily gridded reference and model inputs, one regional index, single-variable threshold episodes, one member per model, multiple scenarios, calendar-aware seasonal counts, and model-level parallel processing.

Not supported: multivariate compound events, gridded event-by-cell maps, subdaily events, station CSV inputs, event morphology synthesis, inserting or deleting event dates, or exporting a modified daily field. The fractional expected count must not be presented as an actual integer event catalogue. events and daily are independent stages; POT/GPD return-level fitting is not a replacement for the frequency-ratio method.
