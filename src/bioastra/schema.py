"""Canonical telemetry schema, shared by the ingestion layer and the simulator.

Single source of truth for variable names, units, and *hard* physiological bounds.
Hard bounds mean "physically impossible / sensor garbage", NOT "clinically abnormal":
a heart rate of 140 bpm is a legitimate (alarming) reading; 400 bpm is a sensor fault.
Clinical thresholds live in the triage layer, never here.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VarSpec:
    name: str
    unit: str
    hard_min: float
    hard_max: float
    decimals: int = 0          # reporting precision of the instrument
    required: bool = True
    description: str = ""


VARS: tuple[VarSpec, ...] = (
    VarSpec("heart_rate_bpm", "bpm", 20, 250, 0, True, "Resting heart rate"),
    VarSpec("bp_systolic_mmhg", "mmHg", 50, 260, 0, True, "Systolic blood pressure"),
    VarSpec("bp_diastolic_mmhg", "mmHg", 30, 160, 0, True, "Diastolic blood pressure"),
    VarSpec("blood_glucose_mgdl", "mg/dL", 20, 600, 0, True, "Blood glucose"),
    VarSpec("body_temp_c", "degC", 30, 43, 1, True, "Core body temperature"),
    VarSpec("sleep_hours", "h", 0, 24, 1, True, "Sleep duration"),
    VarSpec("mood_score_1_10", "score", 1, 10, 0, True, "Self-reported mood"),
    VarSpec("exercise_minutes", "min", 0, 600, 0, True, "Countermeasure exercise"),
    VarSpec("daily_radiation_msv", "mSv", 0, 500, 2, True, "Daily dose equivalent"),
    VarSpec("cumulative_radiation_msv", "mSv", 0, 5000, 2, False, "Cumulative dose (derivable)"),
    # Optional slow biomarkers (weekly blood draw) - validated if present.
    VarSpec("crp_mg_l", "mg/L", 0, 500, 2, False, "C-reactive protein (inflammation)"),
    VarSpec("hematocrit_pct", "%", 15, 65, 1, False, "Hematocrit (space anaemia / fluid shift)"),
    VarSpec("cortisol_ug_dl", "ug/dL", 0, 80, 1, False, "Morning serum cortisol (stress axis)"),
)

VAR_BY_NAME: dict[str, VarSpec] = {v.name: v for v in VARS}
VAR_NAMES: tuple[str, ...] = tuple(v.name for v in VARS)
REQUIRED_VARS: tuple[str, ...] = tuple(v.name for v in VARS if v.required)
BIOMARKERS: tuple[str, ...] = ("crp_mg_l", "hematocrit_pct", "cortisol_ug_dl")

REQUIRED_ID_COLS: tuple[str, ...] = ("sol", "date", "astronaut_id")
OPTIONAL_ID_COLS: tuple[str, ...] = ("astronaut_name", "role")

# Tolerant column aliases (manual forms / third-party feeds). Applied after lower-casing
# and replacing spaces/hyphens with underscores.
COLUMN_ALIASES: dict[str, str] = {
    "hr": "heart_rate_bpm", "heart_rate": "heart_rate_bpm", "heartrate": "heart_rate_bpm",
    "sbp": "bp_systolic_mmhg", "systolic": "bp_systolic_mmhg", "bp_sys": "bp_systolic_mmhg",
    "dbp": "bp_diastolic_mmhg", "diastolic": "bp_diastolic_mmhg", "bp_dia": "bp_diastolic_mmhg",
    "glucose": "blood_glucose_mgdl", "blood_glucose": "blood_glucose_mgdl",
    "temp": "body_temp_c", "temperature": "body_temp_c", "body_temp": "body_temp_c",
    "sleep": "sleep_hours", "mood": "mood_score_1_10", "mood_score": "mood_score_1_10",
    "exercise": "exercise_minutes", "exercise_min": "exercise_minutes",
    "radiation": "daily_radiation_msv", "daily_radiation": "daily_radiation_msv",
    "cumulative_radiation": "cumulative_radiation_msv",
    "id": "astronaut_id", "astronaut": "astronaut_id", "name": "astronaut_name",
    "crp": "crp_mg_l", "hematocrit": "hematocrit_pct", "hct": "hematocrit_pct",
    "cortisol": "cortisol_ug_dl",
}

# JSON "baselines" block (pre-flight healthy reference) -> telemetry variable.
BASELINE_MAP: dict[str, str] = {
    "base_hr": "heart_rate_bpm",
    "base_sys": "bp_systolic_mmhg",
    "base_dia": "bp_diastolic_mmhg",
    "base_temp": "body_temp_c",
    "base_sleep": "sleep_hours",
    "base_glucose": "blood_glucose_mgdl",
    "base_mood": "mood_score_1_10",
    "base_exercise": "exercise_minutes",
    "base_crp": "crp_mg_l",
    "base_hct": "hematocrit_pct",
    "base_cortisol": "cortisol_ug_dl",
}
BASELINE_REQUIRED: tuple[str, ...] = ("base_hr", "base_sys", "base_dia", "base_temp", "base_sleep")
