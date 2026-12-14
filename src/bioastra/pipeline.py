"""End to end: telemetry -> features -> detection -> triage -> alerts."""
import pandas as pd
from bioastra.config import load_params
from bioastra.detect import run_detection
from bioastra.features import compute_features
from bioastra.triage import triage

PROFILES = {"ISS": "provided_like", "Mars transit": "mars_transit"}
INPUTS = ["heart_rate_bpm", "bp_systolic_mmhg", "bp_diastolic_mmhg", "blood_glucose_mgdl",
          "body_temp_c", "sleep_hours", "mood_score_1_10", "exercise_minutes", "daily_radiation_msv"]
ACTIONS = {"NOMINAL": "Continue routine monitoring.",
           "ADVISORY": "Repeat measurements, review rest and hydration, notify the crew medical officer.",
           "CRITICAL": "Re-measure now and have the crew medical officer assess the astronaut; follow onboard protocol."}


def delay_minutes(mission: str) -> float:
    return float(load_params()["mission"]["profiles"][PROFILES[mission]]["one_way_light_delay_min"])


def analyze(telemetry: pd.DataFrame, baselines=None, mission: str = "ISS") -> pd.DataFrame:
    """One row per astronaut-sol with severity, indicators, explanation and action."""
    # Simulator event labels are deliberately removed before detection.
    tel = telemetry.drop(columns=[c for c in telemetry if c.startswith(("event", "label", "gt_"))])
    if "sol_index" not in tel:
        tel = tel.assign(sol_index=tel["sol"].astype(str).str.extract(r"(\d+)")[0].astype(int))
    feats = compute_features(tel, baselines, profile=PROFILES[mission])
    det = run_detection(feats.telemetry, feats.baselines, profile=PROFILES[mission])
    res = triage(det.telemetry.reset_index(drop=True), det, delay_minutes(mission))
    out = res.telemetry.copy()
    syndromes = {(r.astronaut_id, r.sol_index): r.attributed_syndrome for r in det.attribution.itertuples()}
    rows = []
    for _, r in out.iterrows():
        level = r["triage_level"].name
        found = [name for flag, name in (("ewma_anomaly", "EWMA drift"), ("cusum_anomaly", "CUSUM shift"),
                                         ("t2_anomaly", "multivariate T² outlier")) if bool(r.get(flag, False))]
        vitals = f"HR {r.get('heart_rate_bpm', float('nan')):.0f} bpm, temp {r.get('body_temp_c', float('nan')):.1f} °C, " \
                 f"sleep {r.get('sleep_hours', float('nan')):.1f} h, dose {r.get('daily_radiation_msv', float('nan')):.2f} mSv"
        missing = [c for c in INPUTS if pd.isna(r.get(c))]
        pattern = syndromes.get((r["astronaut_id"], r["sol_index"]), "unknown")
        why = f"Indicators: {', '.join(found) or 'rule thresholds only' if level != 'NOMINAL' else 'none'}. {vitals}."
        if r.get("daily_radiation_msv", 0) > 5.0:
            why += " Elevated radiation measurement; cause not determined."
        if missing:
            why += f" Missing: {', '.join(missing)}."
        rows.append((level, pattern, why, ACTIONS[level], level == "CRITICAL"))
    out[["severity", "possible_pattern", "explanation", "action", "contact_earth"]] = pd.DataFrame(rows, index=out.index)
    return out
