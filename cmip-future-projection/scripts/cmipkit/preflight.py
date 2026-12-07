"""Read-only discovery and quality checks; no analysis output is created."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from .config import Config, resolve_months, validate_config
from . import spatial


def _configured_regions(cfg: Config):
    """Yield every configured index rectangle with a stable human label."""
    if cfg.get_path("daily_grid.enabled", False):
        return
    itype = cfg.get_path("index.type", "region_mean")
    if itype == "region_diff":
        for i, region in enumerate(cfg.get_path("index.regions") or []):
            yield f"index.regions[{i}]", region
        return
    region = cfg.get_path("index.region")
    if region:
        yield "index.region", region


def spatial_config_audit(cfg: Config) -> Dict[str, Any]:
    """Check that configured index rectangles are covered by their inputs.

    The check is intentionally performed before opening any data.  It catches
    the common case where a region is written in a different longitude
    convention, is reversed by typo, or lies outside one of the configured
    source bounding boxes/target grids.  ``quality.coverage`` controls whether
    a partial overlap is a warning or a hard error.
    """
    policy = str(cfg.get_path("quality.coverage", "warn") or "warn").lower()
    out: Dict[str, Any] = {"ok": True, "policy": policy, "checks": [], "findings": []}
    requested = list(_configured_regions(cfg))
    if not requested:
        return out

    available = []
    for label in ("data.reference.bbox", "data.models.bbox"):
        bbox = cfg.get_path(label)
        if bbox:
            try:
                available.append((label, spatial.rectangle_from_bbox(bbox, label)))
            except spatial.SpatialRangeError as exc:
                out["findings"].append({"severity": "error", "code": "spatial_invalid_bbox",
                                        "message": str(exc), "source": label})

    # An explicitly configured target grid is another independent spatial
    # domain.  If either axis is omitted it will be copied from the reference
    # field at runtime and cannot be audited before opening the data.
    try:
        from . import io
        lat = io.make_axis(cfg.get_path("grid.lat"))
        lon = io.make_axis(cfg.get_path("grid.lon"))
        if lat is not None and lon is not None:
            available.append(("grid.target", spatial.rectangle_from_grid(lat, lon)))
    except (spatial.SpatialRangeError, TypeError, ValueError, KeyError) as exc:
        out["findings"].append({"severity": "error", "code": "spatial_invalid_target_grid",
                                "message": str(exc), "source": "grid.target"})

    for region_label, region in requested:
        try:
            rectangle = spatial.region_intervals(region, region_label)
        except spatial.SpatialRangeError as exc:
            out["findings"].append({"severity": "error", "code": "spatial_invalid_region",
                                    "message": str(exc), "source": region_label})
            continue
        if not available:
            continue
        for source_label, source_rectangle in available:
            fraction = spatial.coverage_fraction(rectangle, source_rectangle)
            check = {"region": region_label, "source": source_label,
                     "coverage_fraction": float(fraction),
                     "region_bounds": spatial.bounds_summary(rectangle),
                     "source_bounds": spatial.bounds_summary(source_rectangle)}
            out["checks"].append(check)
            if fraction <= 1e-12:
                code = "spatial_grid_no_overlap" if source_label == "grid.target" else "spatial_no_overlap"
                out["findings"].append({
                    "severity": "error", "code": code,
                    "message": f"{region_label} does not overlap {source_label}",
                    **check,
                })
            elif fraction < 1.0 - 1e-10:
                severity = "error" if policy == "error" else "warning"
                code = "spatial_grid_partial_coverage" if source_label == "grid.target" else "spatial_partial_coverage"
                out["findings"].append({
                    "severity": severity, "code": code,
                    "message": f"{region_label} is only {fraction:.3f} covered by {source_label}",
                    **check,
                })
    out["ok"] = not any(f["severity"] == "error" for f in out["findings"])
    return out


def _append_actual_spatial_audits(cfg: Config, spatial_result: Dict[str, Any], audits) -> None:
    """Compare requested regions with coordinate extents found in file headers."""
    requested = list(_configured_regions(cfg))
    if not requested:
        return
    policy = str(cfg.get_path("quality.coverage", "warn") or "warn").lower()
    for audit in audits:
        headers = audit.get("files") or []
        # Check every selected file rather than trusting the first header. A
        # CMIP archive can mix tiles/versions with different coordinate axes;
        # the requested region must be supported by each file used downstream.
        for header in headers:
            actual = header.get("spatial")
            if not isinstance(actual, dict) or "error" in actual:
                continue
            try:
                source = (
                    (float(actual["lat"][0]), float(actual["lat"][1])),
                    [tuple(map(float, pair)) for pair in actual["lon_intervals_360"]],
                )
            except (KeyError, TypeError, ValueError):
                continue
            file_label = audit.get("label", "input")
            if header.get("path"):
                file_label = f"{file_label} ({header['path']})"
            for region_label, region in requested:
                try:
                    rectangle = spatial.region_intervals(region, region_label)
                except spatial.SpatialRangeError:
                    continue
                fraction = spatial.coverage_fraction(rectangle, source)
                check = {"region": region_label, "source": f"actual:{file_label}",
                         "coverage_fraction": float(fraction),
                         "region_bounds": spatial.bounds_summary(rectangle),
                         "source_bounds": spatial.bounds_summary(source)}
                spatial_result["checks"].append(check)
                if fraction <= 1e-12:
                    spatial_result["findings"].append({
                        "severity": "error", "code": "spatial_grid_no_overlap",
                        "message": f"{region_label} does not overlap the coordinates in {file_label}",
                        **check,
                    })
                elif fraction < 1.0 - 1e-10:
                    severity = "error" if policy == "error" else "warning"
                    spatial_result["findings"].append({
                        "severity": severity, "code": "spatial_grid_partial_coverage",
                        "message": f"{region_label} is only {fraction:.3f} covered by the coordinates in {file_label}",
                        **check,
                    })
    spatial_result["ok"] = not any(f["severity"] == "error" for f in spatial_result["findings"])


def inspect_config(cfg: Config, *, check_inputs: bool = False,
                   check_data: bool = False) -> Dict[str, Any]:
    """Check every discovered input; optionally scan all selected field values."""
    check_inputs = bool(check_inputs or check_data)
    errors, warnings = validate_config(cfg)
    result = {
        "ok": not errors, "config": cfg.get_path("_config_path"), "outdir": cfg.outdir,
        "inputs_checked": check_inputs, "models": [], "datasets": [],
        "errors": list(errors), "warnings": list(warnings),
        "quality": {
            "level": "full" if check_data else "headers" if check_inputs else "config",
            "data_values_checked": False, "ok": not errors, "datasets": [],
            "summary": {"datasets": 0, "files": 0, "errors": len(errors),
                        "warnings": len(warnings), "values_checked": 0},
        },
    }
    spatial_result = spatial_config_audit(cfg)
    result["spatial"] = spatial_result
    for finding in spatial_result["findings"]:
        text = f"{finding['source']}: [{finding['code']}] {finding['message']}"
        result["errors" if finding["severity"] == "error" else "warnings"].append(text)
    # Spatial errors are configuration-level failures too: stop before opening
    # every raw file rather than spending time on an input scan that cannot
    # produce a valid regional result.
    if result["errors"] or not check_inputs:
        result["ok"] = not result["errors"]
        result["quality"]["ok"] = result["ok"]
        result["quality"]["summary"].update(
            errors=len(result["errors"]), warnings=len(result["warnings"]))
        return result
    if cfg.get_path("daily_grid.enabled", False):
        return _inspect_daily_grid_inputs(cfg, result, check_data=check_data)
    from . import io, quality
    source = io.DataSource(cfg, create_dirs=False)
    options = cfg.get_path("quality", {}) or {}
    audited_scopes = {}

    def scope_key(files, spec, years, months, frequency, expected):
        selected = {key: spec.get(key) for key in
                    ("kind", "variable", "units_in", "units_transform", "plev", "bbox")}
        return (tuple(sorted(set(files))), tuple(years), tuple(sorted(months)), frequency,
                json.dumps(selected, sort_keys=True, default=str), json.dumps(expected, sort_keys=True, default=str))

    def add(label, files, spec, years, months, expected=None, *, use="annual"):
        files = sorted(set(files))
        item = {"label": label, "files": files, "files_metadata": []}
        result["datasets"].append(item)
        if spec.get("kind") == "series":
            audit = quality.audit_series(files, spec, label=label, years=years,
                                         quality=options, check_data=check_data)
        else:
            audit = quality.audit_grid(files, spec, label=label, years=years, months=months,
                                       quality=options, check_data=check_data, expected=expected)
        if not files:
            audit["findings"].insert(0, dict(severity="error", code="no_files",
                                            message="no files matched the configured paths/member"))
            audit["ok"] = False
        for header in audit["files"]:
            if "size_bytes" in header:
                item["files_metadata"].append({key: header[key] for key in ("path", "size_bytes", "mtime_ns")})
        if audit["files"]:
            item["sample_header"] = {k: v for k, v in audit["files"][0].items()
                                      if k not in ("path", "size_bytes", "mtime_ns", "values")}
        result["quality"]["datasets"].append(audit)
        audit["uses"] = [use]
        frequency = audit.get("coverage", {}).get("frequency", spec.get("aggregate", {}).get("frequency", "auto"))
        audited_scopes[scope_key(files, spec, years, months, frequency, expected)] = audit
        return audit

    def add_daily(label, files, spec, years, months, expected=None):
        # An annual-context aggregation of daily data can already have scanned
        # exactly this scope. Reuse it, but require genuinely daily samples.
        spec = dict(spec, aggregate=dict(spec.get("aggregate") or {}, frequency="daily"))
        existing = audited_scopes.get(scope_key(files, spec, years, months, "daily", expected))
        if existing is not None:
            if "daily" not in existing["uses"]:
                existing["uses"].append("daily")
            audit = existing
        else:
            audit = add(label, files, spec, years, months, expected, use="daily")
        if audit.get("input_frequency") != "daily":
            finding = dict(severity="error", code="daily_sampling_required",
                           message=f"daily analysis requires daily input; raw sampling resolved to {audit.get('input_frequency')!r}")
            if finding not in audit["findings"]:
                audit["findings"].append(finding)
            audit["ok"] = False
        return audit

    ref = cfg.get_path("data.reference")
    ref_years = ref.get("years") or cfg.period("historical")
    if ref["kind"] == "series":
        add("reference", [ref["series_file"]], ref, ref_years, cfg.months("reference"))
    else:
        files = []
        for template in ref["paths"]:
            files.extend(io.expand_paths(template, io._input_years(ref_years, cfg.months("reference"))))
        add("reference", files, ref, ref_years, cfg.months("reference"))

    try:
        models = source.discover_models()
    except Exception as exc:
        models = []
        result["errors"].append(f"model discovery: {exc}")
    result["models"] = models
    if not models:
        result["errors"].append("no models found: check root, patterns, models, members and historical experiment")
    elif len(models) < int(cfg.get_path("ensemble.min_models", 3)):
        result["warnings"].append(
            f"[insufficient_models] discovered {len(models)} model(s), below ensemble.min_models="
            f"{cfg.get_path('ensemble.min_models', 3)}; this inventory cannot form an ensemble meeting "
            "that minimum. Add models, or explicitly choose a smaller minimum for a pilot run; "
            "the configured threshold has not been changed."
        )
    spec = cfg.get_path("data.models")
    hist = spec.get("historical_experiment", "historical")
    experiments = [hist] + cfg.scenario_list()
    months = cfg.months("models")
    primary_members = {}
    for model in models:
        locked_members = None
        historical_identity = {}
        for experiment in experiments:
            years = cfg.period("historical" if experiment == hist else "future")
            if spec["kind"] == "series":
                root = Path(spec["series_dir"])
                paths = ([root / model / f"{experiment}{suffix}" for suffix in (".csv", ".npz")]
                         + [root / f"{model}_{experiment}{suffix}" for suffix in (".csv", ".npz")])
                files = [str(p) for p in paths if p.is_file()]
                if len(files) > 1:
                    result["errors"].append(f"{model}/{experiment}: multiple series files match; select one layout unambiguously")
                add(f"{model}/{experiment}", files, spec, years, months)
                continue
            try:
                input_years = io._input_years(years, months)
                expected = {"source_id": model, "experiment_id": experiment}
                if spec.get("member_combine", "first") != "first":
                    configured = list(spec.get("members") or ["*"])
                    members = io.discover_members(spec, experiment, model, input_years) if configured == ["*"] else configured
                    if not members:
                        raise ValueError("cannot identify ensemble members; configure an explicit {member} pattern")
                    if locked_members is not None and members != locked_members:
                        result["errors"].append(f"{model}/{experiment}: member sets differ across experiments; choose common members explicitly")
                    if experiment == hist:
                        locked_members = members
                    for member in locked_members or members:
                        files = io._files_for_member(spec, experiment, model, member, input_years)
                        audit = add(f"{model}/{experiment}/{member}", files, spec, years, months,
                                    dict(expected, variant_label=member))
                        _compare_experiments(audit, historical_identity, member, experiment == hist)
                else:
                    selected = dict(spec)
                    if locked_members:
                        selected["members"] = locked_members
                    files = io._files_for_grid_source(selected, experiment, model, input_years)
                    members = {io._member_of(path, model, experiment, spec) for path in files}
                    members.discard(None)
                    if len(members) > 1:
                        raise ValueError("multiple members selected for a single-member dataset")
                    if experiment == hist:
                        locked_members = sorted(members) or None
                    if locked_members:
                        expected["variant_label"] = locked_members[0]
                    audit = add(f"{model}/{experiment}", files, spec, years, months, expected)
                    # Metadata can establish identity even for an explicit filename
                    # pattern without a parseable member component.
                    if experiment == hist and not locked_members:
                        variant = audit["identity"].get("variant_label")
                        locked_members = [variant] if variant else None
                    if experiment == hist:
                        primary_members[model] = locked_members
                    _compare_experiments(audit, historical_identity, "selected", experiment == hist)
            except Exception as exc:
                result["errors"].append(f"{model}/{experiment}: {type(exc).__name__}: {exc}")

    for daily_scope in ("daily", "events"):
        if cfg.get_path(f"{daily_scope}.enabled", False):
            # Both optional daily branches inspect the raw daily source. Reuse
            # an identical audit when their season/member selections coincide.
            daily_months = resolve_months(cfg.get_path(f"{daily_scope}.months"))
            hist_years = cfg.period("historical")
            daily_files = []
            for template in ref["paths"]:
                daily_files.extend(io.expand_paths(template, io._input_years(hist_years, daily_months)))
            add_daily(f"{daily_scope} reference", daily_files, ref, hist_years, daily_months)
            for model in models:
                daily_members = primary_members.get(model)
                historical_identity = {}
                for experiment in experiments:
                    years = cfg.period("historical" if experiment == hist else "future")
                    try:
                        selected = dict(spec)
                        if daily_members:
                            selected["members"] = daily_members
                        files = io._files_for_grid_source(selected, experiment, model,
                                                          io._input_years(years, daily_months))
                        if experiment == hist:
                            found_members = {io._member_of(path, model, experiment, spec) for path in files}
                            found_members.discard(None)
                            if len(found_members) > 1:
                                raise ValueError("daily historical files mix multiple members")
                            if found_members:
                                daily_members = sorted(found_members)
                        expected = {"source_id": model, "experiment_id": experiment}
                        if daily_members:
                            expected["variant_label"] = daily_members[0]
                        audit = add_daily(f"{daily_scope} {model}/{experiment}", files, spec, years,
                                          daily_months, expected)
                        if experiment == hist and not daily_members:
                            variant = audit["identity"].get("variant_label")
                            daily_members = [variant] if variant else None
                        _compare_experiments(audit, historical_identity, "selected", experiment == hist)
                    except Exception as exc:
                        result["errors"].append(
                            f"{daily_scope} {model}/{experiment}: {type(exc).__name__}: {exc}")
    discovery_complete = not result["errors"]
    audits = result["quality"]["datasets"]
    for audit in audits:
        for finding in audit["findings"]:
            context = f" ({finding['file']})" if finding.get("file") else ""
            text = f"{audit['label']}{context}: [{finding['code']}] {finding['message']}"
            result["errors" if finding["severity"] == "error" else "warnings"].append(text)
    _append_actual_spatial_audits(cfg, spatial_result, audits)
    # Actual coordinate checks happen after the header scan.  Add their
    # findings to the top-level lists using the same contract as config-level
    # spatial checks so CLI and JSON reports expose one consistent result.
    for finding in spatial_result["findings"]:
        text = f"{finding['source']}: [{finding['code']}] {finding['message']}"
        bucket = result["errors"] if finding["severity"] == "error" else result["warnings"]
        if text not in bucket:
            bucket.append(text)
    result["ok"] = not result["errors"]
    result["quality"]["ok"] = result["ok"]
    result["quality"]["data_values_checked"] = bool(check_data and discovery_complete and audits
                                                    and all(a["values_checked"] for a in audits))
    result["quality"]["summary"].update(
        datasets=len(audits), files=sum(len(a["files"]) for a in audits),
        errors=len(result["errors"]), warnings=len(result["warnings"]),
        values_checked=sum(a.get("values", {}).get("count", 0) for a in audits))
    return result


def _inspect_daily_grid_inputs(cfg: Config, result: Dict[str, Any], *, check_data: bool):
    """Audit daily grid sources without loading annual fields or regional indices."""
    from . import io, quality

    source = io.DataSource(cfg, create_dirs=False)
    options = cfg.get_path("quality", {}) or {}
    months = resolve_months(cfg.get_path("daily_grid.months", "ANN"))
    calibration = cfg.get_path("correction.params_period") or cfg.period("reference_climate")
    audits = result["quality"]["datasets"]
    result["model_members"] = {}

    def audit_source(label, files, spec, years, expected=None):
        files = sorted(set(files))
        daily_spec = dict(spec, aggregate=dict(spec.get("aggregate") or {}, frequency="daily"))
        grib_files = [path for path in files if Path(path).suffix.lower() in (".grib", ".grb", ".grib2", ".grb2")]
        if grib_files:
            audit = {"label": label, "kind": "grid", "level": "headers", "files": [],
                     "identity": {}, "values_checked": False, "input_frequency": None,
                     "findings": [{"severity": "error", "code": "daily_grid_netcdf_required",
                        "message": "daily_grid requires rectilinear NetCDF inputs; convert GRIB to NetCDF first "
                                   "because whole-message decoding cannot guarantee bounded tile reads",
                        "examples": grib_files[:5]}]}
        else:
            audit = quality.audit_grid(files, daily_spec, label=label, years=years, months=months,
                                       quality=options, check_data=check_data, expected=expected)
        audit["uses"] = ["daily_grid"]
        if not files:
            audit["findings"].insert(0, dict(severity="error", code="no_files",
                                             message="no files matched the configured paths/member"))
        if not grib_files and audit.get("input_frequency") != "daily":
            audit["findings"].append(dict(severity="error", code="daily_sampling_required",
                message=f"daily_grid requires daily input; raw sampling resolved to {audit.get('input_frequency')!r}"))
        audit["ok"] = not any(item["severity"] == "error" for item in audit["findings"])
        audits.append(audit)
        item = {"label": label, "files": files, "years": list(years), "months": months,
                "files_metadata": [{key: header[key] for key in ("path", "size_bytes", "mtime_ns")}
                                   for header in audit["files"] if "size_bytes" in header]}
        if audit["files"]:
            item["sample_header"] = {key: value for key, value in audit["files"][0].items()
                                      if key not in ("path", "size_bytes", "mtime_ns", "values")}
        result["datasets"].append(item)
        return audit

    ref = cfg.get_path("data.reference")
    reference_files = []
    for template in ref["paths"]:
        reference_files.extend(io.expand_paths(template, io._input_years(calibration, months)))
    reference_audit = audit_source("reference", reference_files, ref, calibration)
    try:
        models = source.discover_models()
    except Exception as exc:
        models = []
        result["errors"].append(f"model discovery: {exc}")
    result["models"] = models
    if not models:
        result["errors"].append("no models found: check root, patterns, models, members and historical experiment")
    spec = cfg.get_path("data.models")
    historical = spec.get("historical_experiment", "historical")
    # apply_to selects which categories are adjusted. Every configured
    # category is still emitted, with unselected categories kept raw after
    # unit conversion and spatial interpolation.
    experiments = [historical] + cfg.scenario_list()
    for model in models:
        locked_members = None
        historical_identity = {}
        for experiment in experiments:
            years = cfg.period("historical" if experiment == historical else "future")
            try:
                selected = dict(spec)
                if locked_members:
                    selected["members"] = locked_members
                files = io._files_for_grid_source(selected, experiment, model, io._input_years(years, months))
                members = {io._member_of(path, model, experiment, spec) for path in files}
                members.discard(None)
                if len(members) > 1:
                    raise ValueError("daily_grid selects one member per model; selected files mix members")
                if experiment == historical:
                    locked_members = sorted(members) or None
                expected = {"source_id": model, "experiment_id": experiment}
                if locked_members:
                    expected["variant_label"] = locked_members[0]
                audit = audit_source(f"{model}/{experiment}", files, selected, years, expected)
                if experiment == historical and not locked_members:
                    variant = audit["identity"].get("variant_label")
                    locked_members = [variant] if variant else None
                if experiment == historical:
                    result["model_members"][model] = locked_members or []
                _compare_experiments(audit, historical_identity, "selected", experiment == historical)
            except Exception as exc:
                result["errors"].append(f"{model}/{experiment}: {type(exc).__name__}: {exc}")
    discovery_complete = not result["errors"]
    for audit in audits:
        for finding in audit["findings"]:
            file_context = f" ({finding['file']})" if finding.get("file") else ""
            message = f"{audit['label']}{file_context}: [{finding['code']}] {finding['message']}"
            result["errors" if finding["severity"] == "error" else "warnings"].append(message)
    _audit_daily_grid_target(cfg, result, reference_audit, audits)
    result["ok"] = not result["errors"]
    result["quality"]["ok"] = result["ok"]
    result["quality"]["data_values_checked"] = bool(
        check_data and discovery_complete and audits and all(audit["values_checked"] for audit in audits))
    result["quality"]["summary"].update(
        datasets=len(audits), files=sum(len(audit["files"]) for audit in audits),
        errors=len(result["errors"]), warnings=len(result["warnings"]),
        values_checked=sum(audit.get("values", {}).get("count", 0) for audit in audits))
    return result


def _audit_daily_grid_target(cfg, result, reference_audit, audits):
    """Check the target domain against every selected file's spatial coverage."""
    import numpy as np
    from . import io, quality
    from .grid_daily import _coverage

    coordinate_cache = {}

    def coordinates(header, spec):
        key = header.get("grid_fingerprint") or header["path"]
        if key not in coordinate_cache:
            with quality._open(header["path"]) as dataset:
                field, _ = quality._prepare(dataset, spec)
                coordinate_cache[key] = {axis: np.asarray(field[axis].values, dtype=float)
                                         for axis in ("latitude", "longitude")}
        return coordinate_cache[key]

    spatial_report = result["spatial"]
    try:
        reference_headers = reference_audit.get("files", [])
        if not reference_headers:
            return
        target = dict(coordinates(reference_headers[0], cfg.get_path("data.reference")))
        lat = io.make_axis(cfg.get_path("grid.lat"))
        lon = io.make_axis(cfg.get_path("grid.lon"))
        if lat is not None:
            target["latitude"] = np.asarray(lat, dtype=float)
        if lon is not None:
            target["longitude"] = np.asarray(lon, dtype=float)
    except (OSError, spatial.SpatialRangeError, KeyError, TypeError, ValueError) as exc:
        result["errors"].append(f"daily_grid target coordinates: {exc}")
        return

    for audit in audits:
        spec = cfg.get_path("data.reference" if audit["label"] == "reference" else "data.models")
        for header in audit.get("files", []):
            if "grid_fingerprint" not in header:
                continue  # A failed header audit is already recorded above.
            try:
                available = coordinates(header, spec)
            except (OSError, KeyError, TypeError, ValueError):
                continue
            total = int(target["latitude"].size * target["longitude"].size)
            supported = _coverage(available, target)
            fraction = supported / total if total else 0.0
            check = {"region": "daily_grid target", "source": f"{audit['label']} ({header.get('path', '')})",
                     "coverage_fraction": fraction, "coverage_kind": "target_cell_centers",
                     "supported_target_cells": supported, "target_cells": total}
            spatial_report["checks"].append(check)
            if fraction >= 1.0 - 1e-10:
                continue
            severity = "error" if fraction <= 1e-12 or spatial_report["policy"] == "error" else "warning"
            code = "spatial_grid_no_overlap" if fraction <= 1e-12 else "spatial_grid_partial_coverage"
            message = f"daily_grid target is {fraction:.3f} covered by {check['source']}; unsupported cells remain missing"
            finding = dict(check, severity=severity, code=code, message=message)
            spatial_report["findings"].append(finding)
            result["errors" if severity == "error" else "warnings"].append(f"[{code}] {message}")
    spatial_report["ok"] = not any(finding["severity"] == "error" for finding in spatial_report["findings"])


def _compare_experiments(audit, historical, member, is_historical):
    identity = audit["identity"]
    if is_historical:
        historical[member] = identity
        return
    baseline = historical.get(member, {})
    # Experiments themselves necessarily differ. Calendars are compared only
    # within a model/member, never across unrelated climate models.
    for key in ("source_id", "variant_label", "grid_label", "units", "calendar"):
        if key in identity and key in baseline and identity[key] != baseline[key]:
            finding = dict(severity="error", code="historical_scenario_mismatch",
                           message=f"{key}={identity[key]!r} differs from historical {baseline[key]!r}")
            if finding not in audit["findings"]:
                audit["findings"].append(finding)
            audit["ok"] = False
