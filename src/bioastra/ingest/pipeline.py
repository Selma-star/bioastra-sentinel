"""Public ingestion API: file / upload / manual-entry  ->  validated, analysis-ready tables."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import pandas as pd

from bioastra.ingest.loaders import Source, read_source
from bioastra.ingest.validate import (
    IngestError,
    Severity,
    ValidationReport,
    validate_baselines,
    validate_telemetry,
)


@dataclass
class IngestResult:
    telemetry: pd.DataFrame
    baselines: pd.DataFrame | None
    report: ValidationReport
    mission: str | None = None
    profile: str | None = None


def _finish(
    tel_raw: pd.DataFrame | None,
    base_raw: pd.DataFrame | None,
    mission: str | None,
    profile: str | None,
    raise_on_fatal: bool,
    **tol: Any,
) -> IngestResult:
    report = ValidationReport()
    if tel_raw is None:
        report.add(Severity.FATAL, "no_telemetry", "No telemetry table found in the source.")
        raise IngestError("No telemetry found", report)

    tel, rep_t = validate_telemetry(tel_raw, **tol)
    report.extend(rep_t)
    base = None
    if report.ok and base_raw is not None:
        base, rep_b = validate_baselines(base_raw, tel["astronaut_id"].unique())
        report.extend(rep_b, prefix="baseline.")
    elif report.ok:
        report.add(Severity.INFO, "no_baselines",
                   "No pre-flight baselines supplied: they will be estimated from a robust "
                   "run-in window by the feature layer.")
    if not report.ok and raise_on_fatal:
        raise IngestError(report.summary(), report)
    return IngestResult(
    telemetry=tel,
    baselines=base,
    report=report,
    mission=mission,
    profile=profile,
)


def ingest(telemetry_source: Source, baselines_source: Source | None = None, *,
           fmt: str | None = None, baselines_fmt: str | None = None,
           raise_on_fatal: bool = True, **tol: Any) -> IngestResult:
    """Ingest a CSV/JSON telemetry file (optionally with a separate baselines file).

    A JSON bundle with a "baselines" block is picked up automatically. `tol` forwards options
    to `validate_telemetry` (e.g. cum_tol=0.1).
    """
    bundle = read_source(telemetry_source, fmt)
    base_raw, mission, profile = bundle.baselines, bundle.mission, bundle.profile
    if baselines_source is not None:
        b = read_source(baselines_source, baselines_fmt)
        base_raw = b.baselines if b.baselines is not None else b.telemetry
        mission = mission or b.mission
    return _finish(
    bundle.telemetry,
    base_raw,
    mission,
    profile,
    raise_on_fatal,
    **tol,
)


def ingest_records(records: Iterable[dict], baselines: Iterable[dict] | None = None, *,
                   raise_on_fatal: bool = True, **tol: Any) -> IngestResult:
    """Manual onboard entry form: a list of dict rows (one per astronaut-sol)."""
    tel = pd.DataFrame(list(records))
    base = pd.DataFrame(list(baselines)) if baselines is not None else None
    return _finish(tel, base, None, None, raise_on_fatal, **tol)
