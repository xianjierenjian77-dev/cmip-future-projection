# Changelog

## v1.4.0 — Bounded daily full-grid correction

- Add a dedicated `daily_grid` stage and `daily-grid` template for daily
  rectilinear NetCDF fields. It does not invoke annual aggregation or regional
  index reduction as prerequisites.
- Schedule independent model/spatial-tile tasks in a flat spawned process pool;
  limit native numerical threads and concurrent file reads independently.
- Reuse existing correction methods within calendar-month or all-selected-day
  groups. Every QDM application group retains its complete configured future
  sample; time chunks are used only for I/O and cannot redefine ranks.
- Estimate tile-worker, replicated inventory and coordinator memory; reduce
  effective workers to the explicit budget and reject plans that cannot fit one
  tile. Record that this is a planning estimate, not an OS-enforced RSS cap.
- Read only spatial interpolation support before loading bounded time chunks;
  retain native CF calendars, ending-year seasons, units and missing data.
  Minimum valid fractions use expected calendar days, including absent dates.
- Persist hash-checked worker-owned NetCDF shards and completion receipts.
  Resume only matching inputs/configuration/code, rebuild corrupt shards, and
  stream them through one coordinator into atomically published final files.
- Include Python, numerical-library and NetCDF runtime versions in checkpoint
  fingerprints and recorded plans so upgrades cannot mix cached and new tiles.
- Cap effective Windows workers at the supported pipe-wait handle limit while
  preserving the requested count; Linux can use the full resource-limited plan.
  Preserve configured historical experiment labels in final NetCDF metadata and
  reject collisions between historical and future experiment names.
- Flush temporary NetCDF files through writable handles on Windows before
  atomic replacement. Test that flush failures preserve previous products and
  never publish partial replacements; make grouped Windows CI commands fail
  immediately when any script fails.
- Add whole-grid numerical references, real spawn, calendar, resource-budget,
  corruption/restart and interrupted-assembly tests, plus a reproducible small
  synthetic 1/2/4-worker benchmark. Preserve existing annual/monthly, regional
  daily, event-frequency and spatial-preflight workflows.
- Keep this release focused on execution architecture. It does not add wet-day
  occurrence adjustment, spatial copulas, multivariate correction, conservative
  regridding, GPU execution or distributed MPI scheduling. The new bounded
  reader requires NetCDF; convert GRIB upstream.

### Included optional season-year confidence intervals

Originally developed and validated against baseline
`e5aa2b9fdec60ece6cafb03633c4294bafb27db6` (version 1.3.1, including the original
event integration-test correction); the following optional event changes are
included in v1.4.0 alongside the v1.3.2 spatial checks. The archived Monte Carlo
report identifies the exact numerical source hashes used for that experiment.

- Keep the conditional Poisson interval as the default, including existing
  point estimates and legacy CSV columns.
- Add opt-in percentile bootstrap intervals that resample each season's event
  count and exposure together; support independent samples and explicitly
  paired seasons. Multi-year circular blocks preserve local serial dependence.
- Reject ambiguous year labels, duplicate seasons, unsupported gap bridging,
  too few seasons and blocks, and invalid settings. Do not filter bootstrap
  replicates using the original-sample event-count eligibility threshold.
- Preserve zero-denominator replicates and diagnose unbounded, indeterminate,
  and degenerate intervals. Encode infinite endpoints as JSON null plus flags.
- Derive model-specific random streams from the configured seed and stable
  model identifier; keep serial, spawn-parallel and model-order results equal.
- Report the actual CI method, confidence level, block length, seed, scope and
  diagnostics. Intervals refer to the uncapped historical ratio with the
  threshold held fixed; they are not future-count prediction intervals.
- Add core, configuration, whole-pipeline and simulation-accounting regression
  tests, plus a reproducible Monte Carlo validation CLI and method documentation.

## v1.3.2 — Spatial configuration preflight

- Add a pre-load spatial coverage check comparing `index.region` with every selected reference/model bbox and the configured target grid.
- Normalize `0--360` and `-180--180` longitude conventions before overlap tests, including circular intervals crossing the date line.
- Fail on zero spatial overlap; make partial-overlap behavior explicit through `quality.coverage` (`warn` to continue on the intersection, `error` to stop).
- Document the corrected event-template region convention, spatial configuration rules, diagnostics and troubleshooting path.
- Add regression coverage for equivalent longitude conventions, date-line wrapping, full and partial overlap, and non-overlap failures while preserving existing serial/parallel behavior.

Scope: this release validates geometry and reports coverage; it does not add conservative remapping, curvilinear/rotated-grid support, missing-value filling or statistical downscaling.

## v1.3.1 — Generic event-frequency correction

- Add a configurable daily threshold-event detector for regional 1-D indices, including comparator, absolute/reference-quantile threshold, minimum duration, finite-gap tolerance, seasonal grouping and calendar-aware exposure.
- Fit model-specific observed/model historical event-rate ratios and apply the fixed factor to future expected counts.
- Preserve raw daily values, event timestamps and event magnitudes. Do not synthesize or delete events; future outputs are full-season-equivalent expected counts and may be fractional.
- Add event catalogues, annual count/exposure tables, rate-ratio diagnostics and conditional Poisson confidence intervals.
- Extend preflight to audit daily files used by the events stage, including member and experiment consistency.
- Add an events CLI template, method/configuration documentation and synthetic serial/parallel regression tests.

Scope: the first adapter supports single-variable daily threshold events on a regional index. Multivariate compound events, subdaily events, grid-cell event maps, event morphology synthesis and corrected daily occurrence series remain unsupported.
