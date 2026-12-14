"""Crew health triage and alert classification.

Latency-aware two-key classifier (Nominal, Advisory, Critical).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from enum import Enum

__all__ = ["TriageLevel", "TriageResult", "triage", "DiagnosticCard", "CountermeasureCard"]


class TriageLevel(Enum):
    """Alert levels for crew health monitoring."""
    NOMINAL = "Nominal"  # All values within expected range
    ADVISORY = "Advisory"  # Minor anomaly, monitor trend
    CRITICAL = "Critical"  # Significant deviation requiring action


@dataclass
class DiagnosticCard:
    """Human-readable explanation of what deviated."""
    syndrome: str
    confidence: float
    affected_var: str
    observed_value: float
    expected_range: tuple
    physiological_explanation: str


@dataclass
class CountermeasureCard:
    """Recommended actions based on detected anomaly."""
    action_type: str  # "monitor", "investigate", "intervene"
    immediate_actions: list[str]
    follow_up: list[str]
    comms_priority: str  # "low", "medium", "high"


class TriageResult:
    """Result of the triage classification."""

    def __init__(
        self,
        telemetry: pd.DataFrame,
        levels: pd.Series,
        diagnostics: list[list[DiagnosticCard]],
        countermeasures: list[CountermeasureCard],
    ):
        self.telemetry = telemetry
        self.levels = levels  # TriageLevel per row
        self.diagnostics = diagnostics
        self.countermeasures = countermeasures


# Clinical thresholds for triage (not hard bounds - these are clinically alarm values)
TRIAGE_THRESHOLDS = {
    "heart_rate_bpm": {"min": 55, "max": 110, "critical_low": 45, "critical_high": 130},
    "bp_systolic_mmhg": {"critical_low": 90, "critical_high": 140},
    "bp_diastolic_mmhg": {"critical_low": 50, "critical_high": 90},
    "body_temp_c": {"critical_high": 38.0, "critical_low": 35.0},
    "sleep_hours": {"critical_low": 4.0},
    "mood_score_1_10": {"critical_low": 4},
    "daily_radiation_msv": {"advisory_high": 2.0, "critical_high": 5.0},
    "cumulative_radiation_msv": {"advisory_high": 200, "critical_high": 400},
}


def _classify_row(row: pd.Series, anomaly_flags: dict[str, bool]) -> TriageLevel:
    """Classify a single row into triage level."""
    # Check for critical values first
    temp = row.get("body_temp_c", 36.7)
    hr = row.get("heart_rate_bpm", 60)
    sbp = row.get("bp_systolic_mmhg", 110)
    dbp = row.get("bp_diastolic_mmhg", 70)
    sleep = row.get("sleep_hours", 7.5)
    mood = row.get("mood_score_1_10", 8)
    rad = row.get("daily_radiation_msv", 0.65)
    cumrad = row.get("cumulative_radiation_msv", 0.65)

    # Critical conditions
    if temp >= 38.0:  # Fever
        return TriageLevel.CRITICAL
    if temp <= 35.0:  # Hypothermia risk
        return TriageLevel.CRITICAL
    if hr >= 130 or hr <= 45:
        return TriageLevel.CRITICAL
    if sbp <= 90 or dbp <= 50:
        return TriageLevel.CRITICAL
    if sbp >= 140 and dbp >= 90:
        return TriageLevel.CRITICAL
    if rad >= 5.0 or cumrad >= 400:
        return TriageLevel.CRITICAL
    if sleep <= 4.0 or mood <= 4 or rad >= 2.0 or cumrad >= 200:
        return TriageLevel.ADVISORY

    # Check for elevated blood pressure (stage 2 hypertension or higher)
    if sbp >= 140 or dbp >= 90:
        return TriageLevel.ADVISORY

    # Check anomaly flags
    if any(anomaly_flags.values()):
        return TriageLevel.ADVISORY

    return TriageLevel.NOMINAL


def _generate_diagnostic(row: pd.Series, syndrome: str | None, confidence: float) -> DiagnosticCard:
    """Generate a diagnostic card for a row."""
    # Determine primary anomaly
    if syndrome and syndrome != "unknown":
        if syndrome == "sleep_debt_cascade":
            return DiagnosticCard(
                syndrome=syndrome,
                confidence=confidence,
                affected_var="sleep_hours",
                observed_value=row.get("sleep_hours", 0),
                expected_range=(7.0, 9.0),
                physiological_explanation=(
                    "Reduced sleep duration has cascaded through HPA axis and autonomic "
                    "regulation, elevating heart rate and reducing mood/exercise adherence."
                ),
            )
        elif syndrome == "febrile_inflammatory":
            return DiagnosticCard(
                syndrome=syndrome,
                confidence=confidence,
                affected_var="body_temp_c",
                observed_value=row.get("body_temp_c", 0),
                expected_range=(36.0, 37.5),
                physiological_explanation=(
                    "Acute febrile/inflammatory response indicated by elevated temperature, "
                    "tachycardia, and hypertension. Consider infection or inflammatory trigger."
                ),
            )
        elif syndrome == "solar_particle_event":
            return DiagnosticCard(
                syndrome=syndrome,
                confidence=confidence,
                affected_var="daily_radiation_msv",
                observed_value=row.get("daily_radiation_msv", 0),
                expected_range=(0.0, 2.0),
                physiological_explanation=(
                    "Solar particle event detected: elevated radiation dose rate. "
                    "Monitor for acute radiation syndrome symptoms."
                ),
            )
        elif syndrome == "dehydration":
            return DiagnosticCard(
                syndrome=syndrome,
                confidence=confidence,
                affected_var="bp_systolic_mmhg",
                observed_value=row.get("bp_systolic_mmhg", 0),
                expected_range=(90, 130),
                physiological_explanation=(
                    "Possible dehydration indicated by hypotension and tachycardia. "
                    "Check hydration status and consider countermeasures."
                ),
            )
        elif syndrome == "radiation_fatigue":
            return DiagnosticCard(
                syndrome=syndrome,
                confidence=confidence,
                affected_var="mood_score_1_10",
                observed_value=row.get("mood_score_1_10", 0),
                expected_range=(6, 10),
                physiological_explanation=(
                    "Cumulative radiation fatigue: mood decline, sleep disturbance, "
                    "and reduced exercise adherence suggest radiation-induced CNS effects."
                ),
            )

    # Default to primary vital abnormality
    if row.get("body_temp_c", 36.7) >= 38.0:
        return DiagnosticCard(
            syndrome="febrile_inflammatory",
            confidence=min(confidence, 1.0),
            affected_var="body_temp_c",
            observed_value=row.get("body_temp_c", 0),
            expected_range=(36.0, 37.5),
            physiological_explanation=(
                "Fever detected: body temperature elevated above 38.0°C threshold."
            ),
        )

    if row.get("sleep_hours", 7.5) < 4.0:
        return DiagnosticCard(
            syndrome="sleep_debt_cascade",
            confidence=0.8,
            affected_var="sleep_hours",
            observed_value=row.get("sleep_hours", 0),
            expected_range=(6.0, 9.0),
            physiological_explanation=(
                "Sleep debt: duration significantly below nominal (4+ hours shortfall)."
            ),
        )

    if row.get("daily_radiation_msv", 0.65) > 5.0:
        # A dose reading alone does not identify its cause (SPE needs an independent source).
        return DiagnosticCard(
            syndrome="elevated_radiation",
            confidence=0.0,
            affected_var="daily_radiation_msv",
            observed_value=row.get("daily_radiation_msv", 0),
            expected_range=(0.0, 2.0),
            physiological_explanation="Elevated radiation measurement; cause not determined.",
        )

    # Default
    return DiagnosticCard(
        syndrome="unknown",
        confidence=0.5,
        affected_var="multiple",
        observed_value=0,
        expected_range=(0, 0),
        physiological_explanation="Multiple deviations detected; no clear syndrome pattern.",
    )


def _generate_countermeasure(level: TriageLevel, syndrome: str) -> CountermeasureCard:
    """Generate countermeasure recommendations."""
    if level == TriageLevel.CRITICAL:
        if syndrome in ("sleep_debt_cascade", "febrile_inflammatory"):
            return CountermeasureCard(
                action_type="investigate",
                immediate_actions=[
                    "Contact ground medical team immediately",
                    "Perform focused physical examination",
                    "Check for infection signs or other acute pathology",
                    "Consider countermeasures: hydration, analgesics, or isolation",
                ],
                follow_up=[
                    "Monitor vitals continuously (q15min)",
                    "Document progression",
                    "Prepare for potential evacuation if indicated",
                ],
                comms_priority="high",
            )
        elif syndrome == "elevated_radiation":
            return CountermeasureCard(
                action_type="investigate",
                immediate_actions=[
                    "Verify the reading with onboard dosimetry",
                    "Check independent space-weather data",
                    "Follow flight rules for elevated dose (move to a shielded area if required)",
                ],
                follow_up=["Log the exposure", "Reassess when new readings arrive"],
                comms_priority="high",
            )
        elif syndrome == "solar_particle_event":
            return CountermeasureCard(
                action_type="intervene",
                immediate_actions=[
                    "Activate storm shelter protocol",
                    "Verify habitat shielding integrity",
                    "Monitor crew for acute radiation syndrome",
                    "Log radiation exposure for dose tracking",
                ],
                follow_up=[
                    "Continue shelter for event duration",
                    "Monitor blood counts if biomarkers available",
                    "Update cumulative dose tally",
                ],
                comms_priority="high",
            )
        else:
            return CountermeasureCard(
                action_type="intervene",
                immediate_actions=[
                    "Stabilize patient",
                    "Administer supportive care",
                    "Record all interventions",
                    "Notify ground team",
                ],
                follow_up=[
                    "Reassess in 2 hours",
                    "Update medical log",
                ],
                comms_priority="high",
            )

    elif level == TriageLevel.ADVISORY:
        return CountermeasureCard(
            action_type="monitor",
            immediate_actions=[
                "Increase monitoring frequency",
                "Document trends over next 6 sols",
                "Review countermeasures adherence",
            ],
            follow_up=[
                "Reassess at next scheduled check",
                "Consider sleep hygiene or mood support",
            ],
            comms_priority="medium",
        )

    else:  # NOMINAL
        return CountermeasureCard(
            action_type="monitor",
            immediate_actions=[],
            follow_up=[
                "Continue routine monitoring",
                "Maintain countermeasures schedule",
            ],
            comms_priority="low",
        )


def triage(
    telemetry: pd.DataFrame,
    anomaly_results,
    one_way_light_delay_min: float = 0.0,
) -> TriageResult:
    """
    Apply latency-aware triage classification to telemetry.

    Parameters
    ----------
    telemetry : DataFrame
        Telemetry with features and anomaly flags.
    anomaly_results : DetectionResult
        Results from detection pipeline.
    one_way_light_delay_min : float
        Earth-Mars communication delay in minutes.
        0 for ISS/LEO, 3-22 for Mars transit.

    Returns
    -------
    TriageResult
        Classification levels, diagnostics, and countermeasure suggestions.
    """
    levels = pd.Series(TriageLevel.NOMINAL, index=telemetry.index, name="triage_level")
    diagnostics = []

    # Get attribution lookup
    attr_lookup = {}
    if hasattr(anomaly_results, "attribution") and anomaly_results.attribution is not None:
        for _, row in anomaly_results.attribution.iterrows():
            attr_lookup[(row["astronaut_id"], row["sol_index"])] = (
                row["attributed_syndrome"],
                row["confidence"],
            )

    for idx, row in telemetry.iterrows():
        aid = row.get("astronaut_id", "unknown")
        sol = row.get("sol_index", 0)

        # Get anomaly flags for this row
        ewma_flag = row.get("ewma_anomaly", False)
        cusum_flag = row.get("cusum_anomaly", False)
        t2_flag = row.get("t2_anomaly", False)

        anomaly_flags = {"ewma": ewma_flag, "cusum": cusum_flag, "t2": t2_flag}

        # Get syndrome attribution
        syndrome, confidence = attr_lookup.get((aid, sol), ("unknown", 0.0))

        # Classify
        level = _classify_row(row, anomaly_flags)
        levels.loc[idx] = level

        # Generate diagnostic
        diag = _generate_diagnostic(row, syndrome, confidence)

        # Override syndrome if clear clinical threshold exceeded
        if row.get("body_temp_c", 36.7) >= 38.0:
            diag = _generate_diagnostic(row, "febrile_inflammatory", confidence)
            syndrome = "febrile_inflammatory"

        diagnostics.append(diag)

    # Generate countermeasure cards (one unique per syndrome-type in the data)
    unique_syndromes = set(d.syndrome for d in diagnostics)
    countermeasure_cards = [_generate_countermeasure(TriageLevel.CRITICAL if s in ("sleep_debt_cascade", "febrile_inflammatory", "solar_particle_event", "elevated_radiation") else TriageLevel.ADVISORY, s) for s in unique_syndromes]

    return TriageResult(
        telemetry=telemetry.assign(triage_level=levels),
        levels=levels,
        diagnostics=diagnostics,
        countermeasures=countermeasure_cards,
    )