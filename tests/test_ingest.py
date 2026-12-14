from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bioastra.ingest import IngestError, Severity, ingest, ingest_records, validate_telemetry

RAW = Path(__file__).parent.parent / "data" / "raw"


@pytest.fixture
def raw_df():
    return pd.read_csv(RAW / "bioAstra_crew_vitals.csv")


def codes(rep):
    return {i.code for i in rep.issues}


def test_provided_json_bundle_ingests_cleanly():
    r = ingest(RAW / "bioAstra_crew_vitals.json")
    assert r.report.ok and r.report.count(Severity.ERROR) == 0
    assert r.telemetry.shape[0] == 42 and r.baselines is not None and len(r.baselines) == 3
    assert r.mission == "Ares-IV Mars Transit"
    assert r.telemetry["sol_index"].min() == 1 and r.telemetry["sol_index"].max() == 14
    assert pd.api.types.is_datetime64_any_dtype(r.telemetry["date"])


def test_provided_csv_without_baselines_notes_it():
    r = ingest(RAW / "bioAstra_crew_vitals.csv")
    assert "no_baselines" in codes(r.report)


def test_zero_variance_is_flagged_for_the_detection_layer(raw_df):
    _, rep = validate_telemetry(raw_df)
    assert "zero_variance" in codes(rep)


def test_implausible_values_become_nan_not_clipped(raw_df):
    raw_df.loc[0, "heart_rate_bpm"] = 400
    raw_df.loc[1, "body_temp_c"] = 12.0
    df, rep = validate_telemetry(raw_df)
    assert np.isnan(df.loc[(df.astronaut_id == "AST-01") & (df.sol_index == 1), "heart_rate_bpm"]).all()
    assert rep.count(Severity.ERROR) == 2 and "implausible_value" in codes(rep)


def test_non_numeric_and_inverted_bp(raw_df):
    raw_df["glucose_text"] = "x"
    raw_df["blood_glucose_mgdl"] = raw_df["blood_glucose_mgdl"].astype(object)
    raw_df.loc[2, "blood_glucose_mgdl"] = "n/a"
    raw_df.loc[3, "bp_systolic_mmhg"] = 70
    raw_df.loc[3, "bp_diastolic_mmhg"] = 90
    df, rep = validate_telemetry(raw_df)
    assert {"non_numeric", "bp_inverted", "extra_columns"} <= codes(rep)
    row = df[(df.astronaut_id == "AST-01") & (df.sol_index == 2)].iloc[0]
    assert np.isnan(row.bp_systolic_mmhg) and np.isnan(row.bp_diastolic_mmhg)


def test_duplicates_gaps_and_dates(raw_df):
    raw_df = pd.concat([raw_df, raw_df.iloc[[0]]])                      # duplicate row
    raw_df = raw_df[~((raw_df.astronaut_id == "AST-02") & (raw_df.sol == "Sol-05"))]  # gap
    raw_df.loc[raw_df.astronaut_id == "AST-03", "date"] = "2030-01-01"  # inconsistent dates
    df, rep = validate_telemetry(raw_df)
    assert {"duplicate_rows", "missing_sols", "unbalanced_panel", "date_sol_mismatch"} <= codes(rep)
    assert not df.duplicated(["astronaut_id", "sol_index"]).any()


def test_cumulative_radiation_checks(raw_df):
    bad = raw_df.copy()
    bad.loc[(bad.astronaut_id == "AST-01") & (bad.sol == "Sol-08"), "cumulative_radiation_msv"] = 99.0
    _, rep = validate_telemetry(bad)
    assert "cumulative_mismatch" in codes(rep)
    derived = raw_df.drop(columns="cumulative_radiation_msv")
    df, rep = validate_telemetry(derived)
    assert "derived_cumulative" in codes(rep)
    assert df.groupby("astronaut_id")["cumulative_radiation_msv"].max().round(2).tolist() == [9.1, 9.1, 16.55]


def test_fatal_on_missing_columns_and_empty(raw_df):
    with pytest.raises(IngestError) as e:
        ingest_records(raw_df.drop(columns="heart_rate_bpm").to_dict("records"))
    assert "missing_columns" in codes(e.value.report)
    with pytest.raises(IngestError):
        ingest_records([])


def test_alias_columns_for_manual_entry():
    rec = [{"Sol": 1, "Date": "2026-11-10", "ID": "A1", "HR": 64, "SBP": 115, "DBP": 74,
            "Glucose": 95, "Temp": 36.7, "Sleep": 7.4, "Mood": 8, "Exercise": 120,
            "Daily Radiation": 0.65}]
    r = ingest_records(rec)
    assert r.report.ok and r.telemetry.loc[0, "heart_rate_bpm"] == 64
    assert "derived_cumulative" in codes(r.report)


def test_baseline_validation_flags_orphans_and_bad_values():
    base = [{"id": "AST-01", "base_hr": 64, "base_sys": 116, "base_dia": 74, "base_temp": 36.7, "base_sleep": 7.5},
            {"id": "AST-09", "base_hr": 640, "base_sys": 116, "base_dia": 74, "base_temp": 36.7, "base_sleep": 7.5}]
    r = ingest(RAW / "bioAstra_crew_vitals.csv", baselines_source=None)
    from bioastra.ingest import validate_baselines
    b, rep = validate_baselines(base, r.telemetry["astronaut_id"].unique())
    assert {"baseline_implausible", "no_baseline_for_astronaut", "baseline_without_telemetry"} <= codes(rep)
    assert np.isnan(b.loc[b.astronaut_id == "AST-09", "base_hr"]).all()
