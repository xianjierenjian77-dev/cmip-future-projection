# Changelog

## v1.3.1 — Generic event-frequency correction

- Add a configurable daily threshold-event detector for regional 1-D indices, including comparator, absolute/reference-quantile threshold, minimum duration, finite-gap tolerance, seasonal grouping and calendar-aware exposure.
- Fit model-specific observed/model historical event-rate ratios and apply the fixed factor to future expected counts.
- Preserve raw daily values, event timestamps and event magnitudes. Do not synthesize or delete events; future outputs are full-season-equivalent expected counts and may be fractional.
- Add event catalogues, annual count/exposure tables, rate-ratio diagnostics and conditional Poisson confidence intervals.
- Extend preflight to audit daily files used by the events stage, including member and experiment consistency.
- Add an events CLI template, method/configuration documentation and synthetic serial/parallel regression tests.

Scope: the first adapter supports single-variable daily threshold events on a regional index. Multivariate compound events, subdaily events, grid-cell event maps, event morphology synthesis and corrected daily occurrence series remain unsupported.
