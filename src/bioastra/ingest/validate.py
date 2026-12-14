"""Validation of telemetry and baselines, producing a structured, UI-ready report.

Design principles
-----------------
* Never silently "fix" data. Every modification (value nulled, row dropped, column derived)
  is recorded as an Issue with a severity, a machine-readable code and a row count.
* Hard physiological bounds only (sensor garbage). Clinical thresholds belong to triage.
* Implausible values become NaN (missing) rather than being clipped: clipping would fabricate
  a plausible-looking measurement.
* All numeric columns are returned as float64 (NaN-able) for simple downstream maths.

Severities: INFO (note), WARNING (kept, suspicious), ERROR (value/row rejected or modified),
FATAL (cannot proceed - ingestion raises IngestError).
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np
import pandas as pd

from bioastra.schema import (
    BASELINE_MAP,
    BASELINE_REQUIRED,
    BIOMARKERS,
    COLUMN_ALIASES,
    OPTIONAL_ID_COLS,
    REQUIRED_ID_COLS,
    REQUIRED_VARS,
    VAR_BY_NAME,
    VARS,
)

# Columns written by the simulator (provenance); recognised, passed through untouched.
_PROVENANCE_COLS = {"phase", "is_synthetic"}


class Severity(IntEnum):
    INFO = 10
    WARNING = 20
    ERROR = 30
    FATAL = 40


@dataclass(frozen=True)
class Issue:
    severity: Severity
    code: str
    message: str
    column: str | None = None
    astronaut_id: str | None = None
    n_rows: int = 0


@dataclass
class ValidationReport:
    issues: list[Issue] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def add(self, severity: Severity, code: str, message: str, *, column: str | None = None,
            astronaut_id: str | None = None, n_rows: int = 0) -> None:
        self.issues.append(Issue(severity, code, message, column, astronaut_id, n_rows))

    def extend(self, other: ValidationReport, prefix: str = "") -> None:
        for i in other.issues:
            self.issues.append(Issue(i.severity, prefix + i.code, i.message, i.column,
                                     i.astronaut_id, i.n_rows))
        self.stats.update({f"{prefix}{k}": v for k, v in other.stats.items()})

    @property
    def ok(self) -> bool:
        """True unless a FATAL issue prevented ingestion."""
        return not any(i.severity >= Severity.FATAL for i in self.issues)

    def count(self, severity: Severity) -> int:
        return sum(i.severity == severity for i in self.issues)

    def by_code(self, code: str) -> list[Issue]:
        return [i for i in self.issues if i.code == code]

    def to_frame(self) -> pd.DataFrame:
        cols = ["severity", "code", "column", "astronaut_id", "n_rows", "message"]
        if not self.issues:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame([{"severity": i.severity.name, "code": i.code, "column": i.column,
                              "astronaut_id": i.astronaut_id, "n_rows": i.n_rows,
                              "message": i.message} for i in self.issues])[cols]

    def summary(self) -> str:
        parts = [f"{self.count(s)} {s.name.lower()}" for s in
                 (Severity.FATAL, Severity.ERROR, Severity.WARNING, Severity.INFO)
                 if self.count(s)]
        head = "OK" if self.ok else "FAILED"
        return f"[{head}] " + (", ".join(parts) if parts else "no issues")


class IngestError(ValueError):
    """Raised when data cannot be ingested at all (carries the report)."""

    def __init__(self, message: str, report: ValidationReport):
        super().__init__(message)
        self.report = report


# --------------------------------------------------------------------------- telemetry
def _normalize_columns(df: pd.DataFrame, report: ValidationReport) -> pd.DataFrame:
    renamed: dict[str, str] = {}
    new_cols = []
    for c in df.columns:
        key = str(c).strip().lower().replace(" ", "_").replace("-", "_")
        key = COLUMN_ALIASES.get(key, key)
        if key != c:
            renamed[str(c)] = key
        new_cols.append(key)
    df = df.copy()
    df.columns = new_cols
    if renamed:
        report.add(Severity.INFO, "columns_renamed",
                   f"Normalised column names: {renamed}")
    dup = pd.Index(new_cols)[pd.Index(new_cols).duplicated()].unique().tolist()
    if dup:
        report.add(Severity.FATAL, "duplicate_columns", f"Duplicate columns after normalisation: {dup}")
    return df


def _parse_sol(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce")
    return pd.to_numeric(s.astype(str).str.extract(r"(\d+)")[0], errors="coerce")


def validate_telemetry(raw: pd.DataFrame, *, cum_tol: float = 0.05,
                       missing_warn_frac: float = 0.20) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate and clean a long-format telemetry table (one row per astronaut-sol)."""
    report = ValidationReport()
    report.stats["n_rows_in"] = len(raw)
    if len(raw) == 0:
        report.add(Severity.FATAL, "empty", "Telemetry table has no rows.")
        return raw, report

    df = _normalize_columns(raw, report)
    if not report.ok:
        return df, report

    missing_req = [c for c in (*REQUIRED_ID_COLS, *REQUIRED_VARS) if c not in df.columns]
    if missing_req:
        report.add(Severity.FATAL, "missing_columns", f"Required columns missing: {missing_req}")
        return df, report

    known = set(REQUIRED_ID_COLS) | set(OPTIONAL_ID_COLS) | {v.name for v in VARS} | _PROVENANCE_COLS
    extra = [c for c in df.columns if c not in known]
    if extra:
        report.add(Severity.INFO, "extra_columns", f"Unrecognised columns kept as-is: {extra}")

    # ---- identifiers ------------------------------------------------------------------------
    df["astronaut_id"] = df["astronaut_id"].astype("string").str.strip()
    bad_id = df["astronaut_id"].isna() | (df["astronaut_id"] == "")
    if bad_id.any():
        report.add(Severity.ERROR, "missing_astronaut_id", "Rows without astronaut_id dropped.",
                   n_rows=int(bad_id.sum()))
        df = df[~bad_id]
    df["astronaut_id"] = df["astronaut_id"].astype(str)

    df["sol_index"] = _parse_sol(df["sol"])
    bad_sol = df["sol_index"].isna()
    if bad_sol.any():
        report.add(Severity.ERROR, "unparseable_sol", "Rows with unparseable sol dropped.",
                   column="sol", n_rows=int(bad_sol.sum()))
        df = df[~bad_sol]
    df["sol_index"] = df["sol_index"].astype(int)

    parsed_date = pd.to_datetime(df["date"], errors="coerce")
    n_bad_date = int((parsed_date.isna() & df["date"].notna()).sum() + df["date"].isna().sum())
    if n_bad_date:
        report.add(Severity.WARNING, "bad_date", "Unparseable/missing dates set to NaT.",
                   column="date", n_rows=n_bad_date)
    df["date"] = parsed_date

    # ---- duplicates --------------------------------------------------------------------------
    dup = df.duplicated(["astronaut_id", "sol_index"], keep="last")
    if dup.any():
        report.add(Severity.WARNING, "duplicate_rows",
                   "Duplicate (astronaut_id, sol) rows: kept the last occurrence.",
                   n_rows=int(dup.sum()))
        df = df[~dup]

    df = df.sort_values(["astronaut_id", "sol_index"]).reset_index(drop=True)

    # ---- roster ------------------------------------------------------------------------------
    for col in OPTIONAL_ID_COLS:
        if col not in df.columns:
            df[col] = df["astronaut_id"]
            report.add(Severity.INFO, "derived_column", f"'{col}' absent: filled with astronaut_id.",
                       column=col)
        else:
            df[col] = df[col].astype("string").fillna(df["astronaut_id"]).astype(str)
            multi = df.groupby("astronaut_id")[col].nunique()
            for aid in multi[multi > 1].index:
                report.add(Severity.WARNING, "inconsistent_roster",
                           f"astronaut '{aid}' has several distinct values of '{col}'.",
                           column=col, astronaut_id=aid)

    # ---- numeric coercion + hard bounds ----------------------------------------------------
    for spec in VARS:
        c = spec.name
        if c not in df.columns:
            continue
        orig = df[c]
        num = pd.to_numeric(orig, errors="coerce").astype(float)
        non_numeric = int((orig.notna() & num.isna()).sum())
        if non_numeric:
            report.add(Severity.WARNING, "non_numeric",
                       f"Non-numeric entries in {c} set to NaN.", column=c, n_rows=non_numeric)
        oob = (num < spec.hard_min) | (num > spec.hard_max)
        if oob.any():
            report.add(Severity.ERROR, "implausible_value",
                       f"{c}: {int(oob.sum())} value(s) outside the physical range "
                       f"[{spec.hard_min}, {spec.hard_max}] {spec.unit}; set to NaN.",
                       column=c, n_rows=int(oob.sum()))
            num[oob] = np.nan
        df[c] = num

    # ---- cross-field: blood pressure ---------------------------------------------------------
    inverted = (df["bp_systolic_mmhg"] <= df["bp_diastolic_mmhg"]) & \
        df["bp_systolic_mmhg"].notna() & df["bp_diastolic_mmhg"].notna()
    if inverted.any():
        report.add(Severity.ERROR, "bp_inverted",
                   "Systolic <= diastolic: both values set to NaN (cannot tell which is wrong).",
                   n_rows=int(inverted.sum()))
        df.loc[inverted, ["bp_systolic_mmhg", "bp_diastolic_mmhg"]] = np.nan

    # ---- radiation invariants ----------------------------------------------------------------
    daily = df["daily_radiation_msv"]
    if "cumulative_radiation_msv" not in df.columns:
        df["cumulative_radiation_msv"] = daily.fillna(0.0).groupby(df["astronaut_id"]).cumsum()
        report.add(Severity.INFO, "derived_cumulative",
                   "cumulative_radiation_msv absent: derived as cumsum of daily dose.")
    else:
        cum = df["cumulative_radiation_msv"]
        for aid, g in df.groupby("astronaut_id"):
            c = g["cumulative_radiation_msv"]
            drops = int((c.diff() < -cum_tol).sum())
            if drops:
                report.add(Severity.WARNING, "cumulative_decreasing",
                           "Cumulative dose decreases (should be monotonic).",
                           column="cumulative_radiation_msv", astronaut_id=aid, n_rows=drops)
            if g["daily_radiation_msv"].notna().all() and c.notna().all():
                implied = g["daily_radiation_msv"].cumsum()
                # allow the log to start from a non-zero carried-over dose
                gap = (c - implied)
                if (gap - gap.iloc[0]).abs().max() > cum_tol:
                    report.add(Severity.WARNING, "cumulative_mismatch",
                               f"cumulative != cumsum(daily) beyond {cum_tol} mSv.",
                               column="cumulative_radiation_msv", astronaut_id=aid,
                               n_rows=int(((gap - gap.iloc[0]).abs() > cum_tol).sum()))
        _ = cum

    # ---- temporal structure ------------------------------------------------------------------
    sols_by = df.groupby("astronaut_id")["sol_index"]
    for aid, s in sols_by:
        expected = int(s.max() - s.min() + 1)
        if expected != len(s):
            report.add(Severity.WARNING, "missing_sols",
                       f"{expected - len(s)} sol(s) absent inside the observed range "
                       f"({s.min()}-{s.max()}).", astronaut_id=aid, n_rows=expected - len(s))
    sets = {aid: frozenset(s) for aid, s in sols_by}
    if len(set(sets.values())) > 1:
        report.add(Severity.WARNING, "unbalanced_panel",
                   "Astronauts do not share the same set of sols.")
    if df["date"].notna().any():
        implied_start = df["date"] - pd.to_timedelta(df["sol_index"], unit="D")
        nun = implied_start.groupby(df["astronaut_id"]).nunique()
        for aid in nun[nun > 1].index:
            report.add(Severity.WARNING, "date_sol_mismatch",
                       "Dates are not consistent with the sol numbering (1 sol = 1 day).",
                       astronaut_id=aid)

    # ---- distributional diagnostics for the downstream stats layer ----------------------------
    flat: dict[str, list[str]] = {}
    for spec in VARS:
        c = spec.name
        if c not in df.columns or c == "cumulative_radiation_msv":
            continue
        for aid, g in df.groupby("astronaut_id"):
            x = g[c].dropna()
            if len(x) >= 5 and x.nunique() == 1:
                flat.setdefault(c, []).append(aid)
    for c, aids in flat.items():
        report.add(Severity.INFO, "zero_variance",
                   f"{c} is constant for {aids}: robust scales (MAD) would be 0 - the detection "
                   "layer must apply a variance floor / prior scale.", column=c)

    miss = {v.name: float(df[v.name].isna().mean()) for v in VARS if v.name in df.columns}
    report.stats["missing_frac"] = miss
    for c, f in miss.items():
        if c in BIOMARKERS:   # weekly blood draws are sparse by design
            continue
        if f > missing_warn_frac:
            report.add(Severity.WARNING, "high_missingness",
                       f"{c}: {f:.0%} missing.", column=c, n_rows=int(round(f * len(df))))

    report.stats.update({
        "n_rows_out": len(df), "n_astronauts": int(df["astronaut_id"].nunique()),
        "sol_min": int(df["sol_index"].min()), "sol_max": int(df["sol_index"].max()),
    })

    ordered = [*REQUIRED_ID_COLS, "sol_index", *OPTIONAL_ID_COLS,
               *[v.name for v in VARS if v.name in df.columns]]
    rest = [c for c in df.columns if c not in ordered]
    return df[ordered + rest], report


# --------------------------------------------------------------------------- baselines
def validate_baselines(raw: pd.DataFrame | Iterable[dict], astronaut_ids: Iterable[str] = ()
                       ) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate pre-flight baselines (one row per astronaut)."""
    report = ValidationReport()
    df = pd.DataFrame(raw).copy()
    if df.empty:
        report.add(Severity.FATAL, "empty_baselines", "Baselines table has no rows.")
        return df, report
    df = df.rename(columns={"id": "astronaut_id", "name": "astronaut_name"})
    if "astronaut_id" not in df.columns:
        report.add(Severity.FATAL, "baseline_missing_id", "Baselines need an 'id'/'astronaut_id'.")
        return df, report
    df["astronaut_id"] = df["astronaut_id"].astype(str).str.strip()

    dup = df["astronaut_id"].duplicated(keep="last")
    if dup.any():
        report.add(Severity.WARNING, "baseline_duplicate_ids",
                   "Duplicate baseline ids: kept the last.", n_rows=int(dup.sum()))
        df = df[~dup]

    missing_req = [c for c in BASELINE_REQUIRED if c not in df.columns]
    if missing_req:
        report.add(Severity.ERROR, "baseline_missing_columns",
                   f"Baseline columns missing: {missing_req}")

    for bcol, var in BASELINE_MAP.items():
        if bcol not in df.columns:
            continue
        spec = VAR_BY_NAME[var]
        num = pd.to_numeric(df[bcol], errors="coerce").astype(float)
        oob = (num < spec.hard_min) | (num > spec.hard_max)
        if oob.any():
            report.add(Severity.ERROR, "baseline_implausible",
                       f"{bcol}: value(s) outside [{spec.hard_min}, {spec.hard_max}] {spec.unit}; "
                       "set to NaN.", column=bcol, n_rows=int(oob.sum()))
            num[oob] = np.nan
        df[bcol] = num
        if bcol in BASELINE_REQUIRED and df[bcol].isna().any():
            report.add(Severity.WARNING, "baseline_value_missing",
                       f"{bcol} missing for some astronauts: a run-in estimate will be needed.",
                       column=bcol, n_rows=int(df[bcol].isna().sum()))

    have = set(df["astronaut_id"])
    want = set(astronaut_ids)
    if want:
        no_base = sorted(want - have)
        if no_base:
            report.add(Severity.WARNING, "no_baseline_for_astronaut",
                       f"No baseline for {no_base}: will be estimated from a run-in window.")
        orphan = sorted(have - want)
        if orphan:
            report.add(Severity.INFO, "baseline_without_telemetry",
                       f"Baselines for {orphan} have no telemetry.")
    report.stats["n_baselines"] = len(df)
    return df.reset_index(drop=True), report
