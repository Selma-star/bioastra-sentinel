"""Feature engineering for crew health monitoring.

Personal baseline estimator + derived physiological features organized by system.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bioastra.config import load_params, radiation_reference_msv
from bioastra.schema import BASELINE_MAP, VAR_BY_NAME

__all__ = [
    "estimate_baselines",
    "compute_features",
    "FeaturesResult",
]


class FeaturesResult:
    """Result of the feature engineering pipeline."""

    def __init__(
        self,
        telemetry: pd.DataFrame,
        baselines: pd.DataFrame,
        features: pd.DataFrame,
        per_system: dict[str, pd.DataFrame],
    ):
        self.telemetry = telemetry
        self.baselines = baselines
        self.features = features
        self.per_system = per_system


def _mad(x: np.ndarray) -> float:
    """Median absolute deviation, a robust scale estimator."""
    return float(np.median(np.abs(x - np.median(x))))


def _empirical_bayes_shrink(
    deviations: np.ndarray, scale: float, prior_floor: float
) -> float:
    """
    Shrink per-astronaut variance estimates toward a population prior floor.
    Prevents zero-variance features (e.g., exercise=120 min) from dividing by zero.
    Uses James-Stein-style weighting.
    Returns a scalar variance estimate.
    """
    n = len(deviations)
    if n < 2:
        return prior_floor

    # Per-astronaut variance
    var_emp = np.var(deviations, ddof=1)
    if var_emp < 1e-10:
        return prior_floor

    # Shrinkage factor: more data = less shrinkage
    weight_emp = n / (n + 1)
    return weight_emp * var_emp + (1 - weight_emp) * prior_floor


def estimate_baselines(
    telemetry: pd.DataFrame,
    baselines: pd.DataFrame | None = None,
    runin_window: int = 3,
    variance_prior: float = 0.1,
) -> pd.DataFrame:
    """
    Estimate personal baselines and scales.

    Priority:
    1. JSON preflight baselines (from baselines DataFrame)
    2. Run-in window median (first N sols) with robust scaling
    3. Empirical-Bayes shrinkage toward population prior for variance floor

    Parameters
    ----------
    telemetry : DataFrame
        Validated telemetry table with sol_index column.
    baselines : DataFrame | None
        Pre-flight baselines (may lack some variables).
    runin_window : int
        Number of initial sols to use as fallback.
    variance_prior : float
        Population variance floor for robust scaling.

    Returns
    -------
    DataFrame
        Columns: astronomer_id, var_name, baseline, scale, method
    """
    vars_with_baselines = ["heart_rate_bpm", "bp_systolic_mmhg", "bp_diastolic_mmhg",
                           "body_temp_c", "sleep_hours", "blood_glucose_mgdl",
                           "mood_score_1_10", "exercise_minutes", "daily_radiation_msv"]

    results = []

    telemetry = telemetry.loc[:, ~telemetry.columns.duplicated()]
    src = "sol_index" if "sol_index" in telemetry.columns else "sol"
    if src in telemetry.columns and (src != "sol_index" or not pd.api.types.is_numeric_dtype(telemetry[src])):
        telemetry = telemetry.assign(
            sol_index=telemetry[src].astype(str).str.extract(r"(\d+)")[0].astype(int))

    for aid in telemetry["astronaut_id"].unique():
        astro = telemetry[telemetry["astronaut_id"] == aid]
        sol_min = int(astro["sol_index"].min()) if "sol_index" in astro.columns else 0

        for var in vars_with_baselines:
            if var not in astro.columns:
                continue

            # Try preflight baseline first
            baseline_val = None
            method = "preflight"

            if baselines is not None and not baselines.empty:
                bcol = None
                for bc, v in BASELINE_MAP.items():
                    if v == var and bc in baselines.columns:
                        bcol = bc
                        break
                if bcol is not None:
                    mask = baselines["astronaut_id"] == aid
                    val = baselines.loc[mask, bcol]
                    if len(val) > 0 and not pd.isna(val.iloc[0]):
                        baseline_val = float(val.iloc[0])

            # Fallback: run-in window median
            if baseline_val is None:
                # Ensure sol_index is numeric for comparison
                sol_idx = pd.to_numeric(astro["sol_index"], errors="coerce")
                runin_mask = sol_idx <= runin_window
                runin_vals = astro.loc[runin_mask, var].dropna()
                if len(runin_vals) >= max(1, runin_window // 2):
                    baseline_val = float(runin_vals.median())
                    method = "runin_median"
                else:
                    # Ultimate fallback: global median
                    global_vals = astro[var].dropna()
                    if len(global_vals) > 0:
                        baseline_val = float(global_vals.median())
                        method = "global_median"
                    else:
                        continue

            # Compute robust scale (median absolute deviation)
            # For preflight baselines, use run-in window to avoid including anomaly data
            if method == "preflight":
                # Use run-in window for scale computation with preflight baselines
                sol_idx = pd.to_numeric(astro["sol_index"], errors="coerce")
                runin_mask = sol_idx <= runin_window
                scale_vals = astro.loc[runin_mask, var].dropna()
                dev = scale_vals - baseline_val
            else:
                # For run-in/global median baselines, use all data
                dev = astro[var].dropna() - baseline_val

            # Define default scales for zero-variance variables
            default_scales = {
                "heart_rate_bpm": 5.0,
                "bp_systolic_mmhg": 8.0,
                "bp_diastolic_mmhg": 5.0,
                "body_temp_c": 0.3,
                "sleep_hours": 0.8,
                "blood_glucose_mgdl": 2.5,
                "mood_score_1_10": 0.8,
                "exercise_minutes": 10.0,
                "daily_radiation_msv": 0.3,
            }

            if len(dev) > 0:
                # Use MAD as robust scale estimator
                if len(dev) > 1:
                    mad_val = _mad(dev.values)
                    mad_scale = mad_val * 1.4826
                    # If MAD is 0 (zero variance data), use default scale
                    if mad_scale < 1e-6:
                        mad_scale = default_scales.get(var, 5.0)
                else:
                    # For single data point, use default scale
                    mad_scale = default_scales.get(var, 5.0)

                # Shrink toward population prior for stability
                weight_emp = len(dev) / (len(dev) + 1)
                final_scale = weight_emp * mad_scale + (1 - weight_emp) * np.sqrt(variance_prior)
            else:
                # No data - use default scale with prior floor
                final_scale = default_scales.get(var, 5.0) * np.sqrt(variance_prior)

            results.append({
                "astronaut_id": aid,
                "var_name": var,
                "baseline": baseline_val,
                "scale": final_scale,
                "method": method,
            })

    return pd.DataFrame(results)


def _compute_cardiovascular(df: pd.DataFrame) -> pd.DataFrame:
    """Cardiovascular system features: MAP, pulse_pressure, shock_index, rate_pressure_product, delta_hr."""
    out = pd.DataFrame(index=df.index)

    # Mean arterial pressure (Foster's formula)
    out["map_mmhg"] = (df["bp_systolic_mmhg"] + 2 * df["bp_diastolic_mmhg"]) / 3

    # Pulse pressure
    out["pulse_pressure_mmhg"] = df["bp_systolic_mmhg"] - df["bp_diastolic_mmhg"]

    # Shock index = HR/SBP
    out["shock_index"] = df["heart_rate_bpm"] / df["bp_systolic_mmhg"]

    # Rate pressure product
    out["rate_pressure_product"] = df["heart_rate_bpm"] * df["bp_systolic_mmhg"]

    # Delta HR (day-to-day change)
    # Delta HR (day-to-day change, calculated chronologically per astronaut)
    if "sol_index" in df.columns:
        day_column = "sol_index"
    elif "sol" in df.columns:
        day_column = "sol"
    else:
        raise ValueError("Telemetry must contain 'sol' or 'sol_index'.")

    ordered = df[["astronaut_id", day_column, "heart_rate_bpm"]].copy()
    ordered["_original_position"] = np.arange(len(df))

    ordered = ordered.sort_values(
        ["astronaut_id", day_column],
        kind="stable",
    )

    ordered["delta_hr"] = (
        ordered.groupby("astronaut_id")["heart_rate_bpm"].diff()
    )

    ordered = ordered.sort_values("_original_position", kind="stable")

    out["delta_hr"] = ordered["delta_hr"].to_numpy()

    return out



def _compute_sleep_circadian(
    df: pd.DataFrame,
    baselines: pd.DataFrame | None = None,
    decay_per_sol: float = 0.02,
) -> pd.DataFrame:
    """
    Compute sleep deficit and outstanding sleep debt per astronaut.

    The debt recurrence follows the simulator:
        debt_t = max(0, debt_(t-1) * (1 - decay) + nominal - actual)

    Pre-flight sleep baseline is preferred. If unavailable, the
    astronaut's first three mission sols provide a run-in reference.
    """
    out = pd.DataFrame(index=df.index)

    if "sol_index" in df.columns:
        day_column = "sol_index"
    elif "sol" in df.columns:
        day_column = "sol"
    else:
        raise ValueError("Telemetry must contain 'sol' or 'sol_index'.")

    ordered = df.copy()
    ordered["_original_position"] = np.arange(len(ordered))

    if day_column == "sol":
        ordered["_day"] = (
            ordered["sol"].astype(str)
            .str.extract(r"(\d+)")[0]
            .astype(float)
        )
    else:
        ordered["_day"] = pd.to_numeric(
            ordered[day_column], errors="coerce"
        )

    ordered = ordered.sort_values(
        ["astronaut_id", "_day"],
        kind="stable",
    )

    for aid, astro in ordered.groupby("astronaut_id", sort=False):
        sleep_baseline = None

        # Prefer the pre-flight sleep baseline.
        if baselines is not None and not baselines.empty:
            if "base_sleep" in baselines.columns:
                values = baselines.loc[
                    baselines["astronaut_id"] == aid,
                    "base_sleep",
                ].dropna()

                if not values.empty:
                    sleep_baseline = float(values.iloc[0])

        # Fallback: first three mission sols.
        if sleep_baseline is None:
            runin = astro.loc[
                astro["_day"] <= 3, "sleep_hours"
            ].dropna()

            if not runin.empty:
                sleep_baseline = float(runin.median())
            else:
                sleep_baseline = float(
                    astro["sleep_hours"].median()
                )

        debt = 0.0
        daily_deficits = []
        cumulative_debts = []

        for sleep in astro["sleep_hours"]:
            deficit = sleep_baseline - sleep

            debt = max(
                0.0,
                debt * (1.0 - decay_per_sol) + deficit,
            )

            daily_deficits.append(max(0.0, deficit))
            cumulative_debts.append(debt)

        positions = astro["_original_position"].to_numpy()

        out.loc[
            df.index[positions], "sleep_debt_h"
        ] = daily_deficits

        out.loc[
            df.index[positions], "cumulative_sleep_debt_h"
        ] = cumulative_debts

        rolling = (
            pd.Series(daily_deficits)
            .rolling(window=3, min_periods=1)
            .mean()
            .to_numpy()
        )

        out.loc[
            df.index[positions], "rolling_3sol_sleep_deficit"
        ] = rolling

    return out



def _compute_thermoregulation(
    df: pd.DataFrame,
    baselines: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Thermoregulation features: personal baseline deviation and fever flag."""
    out = pd.DataFrame(index=df.index)

    for aid in df["astronaut_id"].unique():
        mask = df["astronaut_id"] == aid
        nominal = None

        # Prefer the astronaut's pre-flight temperature baseline.
        if baselines is not None and not baselines.empty:
            if "base_temp" in baselines.columns:
                values = baselines.loc[
                    baselines["astronaut_id"] == aid,
                    "base_temp",
                ].dropna()

                if not values.empty:
                    nominal = float(values.iloc[0])

        # Fallback: use the astronaut's mission median.
        if nominal is None:
            nominal = float(df.loc[mask, "body_temp_c"].median())

        out.loc[mask, "delta_temp_c"] = (
            df.loc[mask, "body_temp_c"] - nominal
        )

    # Fever flag: fixed threshold, independent of personal baseline.
    out["fever_flag"] = (df["body_temp_c"] >= 38.0).astype(int)

    return out


def _compute_radiation(
    df: pd.DataFrame,
    background_rate: float = 0.65,
) -> pd.DataFrame:
    """Radiation features relative to the selected mission environment."""
    if background_rate <= 0:
        raise ValueError("background_rate must be greater than zero")

    out = pd.DataFrame(index=df.index)

    daily_dose = pd.to_numeric(
        df["daily_radiation_msv"],
        errors="coerce",
    )

    out["dose_rate_ratio"] = daily_dose / background_rate

    # Flag daily dose above three times the mission background.
    out["spe_flag"] = (
        daily_dose > 3 * background_rate
    ).astype(int)

    # Retained temporarily as a legacy metric.
    # Its reference value will be made configurable separately.
    out["career_cap_pct"] = (
        100 * df["cumulative_radiation_msv"] / radiation_reference_msv()
    )

    return out


def _compute_behavioral(df: pd.DataFrame) -> pd.DataFrame:
    """Behavioral features: mood slope, exercise adherence."""
    out = pd.DataFrame(index=df.index)

    # Mood slope (6-sol rolling linear regression simplified)
    window = 6
    for aid in df["astronaut_id"].unique():
        mask = df["astronaut_id"] == aid
        order = df.loc[mask].sort_values("sol_index" if "sol_index" in df else "sol").index
        mood = pd.to_numeric(df.loc[order, "mood_score_1_10"], errors="coerce").to_numpy(float)

        slopes = np.zeros(len(mood))
        for i in range(len(mood)):
            start = max(0, i - window + 1)
            seg = mood[start : i + 1]
            ok = np.isfinite(seg)
            if ok.sum() > 1:
                slopes[i] = np.polyfit(np.arange(len(seg))[ok], seg[ok], 1)[0]
        out.loc[order, "mood_slope"] = slopes

    # Exercise adherence: % of days with >= 90 min exercise
    target_exercise = 90
    out["exercise_adherence"] = (
        (df["exercise_minutes"] >= target_exercise).groupby(df["astronaut_id"]).transform("mean")
    )
    # Per-row: 1 if adherent, 0 otherwise (for scoring)
    out["exercise_adherent_flag"] = (df["exercise_minutes"] >= target_exercise).astype(int)

    return out


def compute_features(
    telemetry: pd.DataFrame,
    baselines: pd.DataFrame | None = None,
    *,
    profile: str | None = None,
) -> FeaturesResult:
    """
    Compute all derived features from telemetry.

    Returns a FeaturesResult with:
    - telemetry: with added feature columns
    - baselines: estimated baselines with scales
    - features: wide-format with all features
    - per_system: dict of per-system feature DataFrames
    """
    params = load_params()
    profile_name = profile or params["mission"]["default_profile"]

    profiles = params["mission"]["profiles"]
    if profile_name not in profiles:
        raise ValueError(
            f"Unknown mission profile '{profile_name}'. "
            f"Available profiles: {list(profiles)}"
        )

    background_rate = float(
        profiles[profile_name]["background_dose"]["mean_msv_per_day"]
    )
    # Estimate baselines (or use provided)
    est_baselines = estimate_baselines(telemetry, baselines)

    # Work with telemetry copy
    df = telemetry.copy()
    n_rows = len(df)

    # Add baseline deviations (z-scores) - per astronaut, per variable
    for var in VAR_BY_NAME.keys():
        if var not in df.columns:
            continue
        # Get baseline for this variable
        var_mask = est_baselines["var_name"] == var
        if not var_mask.any():
            continue

        # Create a lookup dict: astronaut_id -> (baseline, scale)
        # Use .item() to extract scalar values from Series
        var_data = est_baselines[var_mask][["astronaut_id", "baseline", "scale"]]
        baseline_map = {}
        for _, row in var_data.iterrows():
            baseline_map[row["astronaut_id"]] = (float(row["baseline"]), float(row["scale"]))

        # Compute z-scores for each row
        z_values = np.zeros(n_rows)
        for i in range(n_rows):
            aid = df.iloc[i]["astronaut_id"]
            if aid in baseline_map:
                base, scale = baseline_map[aid]
                z_values[i] = (df.iloc[i][var] - base) / scale if scale > 0 else 0.0
            else:
                z_values[i] = np.nan

        df[f"{var}_z"] = z_values

    # Compute per-system features
    cardiovascular = _compute_cardiovascular(df)
    sleep_circadian = _compute_sleep_circadian(
        df,
        baselines=baselines,
    )
    thermoregulation = _compute_thermoregulation(
        df,
        baselines=baselines,
    )
    radiation = _compute_radiation(
        df,
        background_rate=background_rate,
    )
    behavioral = _compute_behavioral(df)

    # Composite per-system strain scores
    per_system = {
        "cardiovascular": cardiovascular,
        "sleep_circadian": sleep_circadian,
        "thermoregulation": thermoregulation,
        "radiation": radiation,
        "behavioral": behavioral,
    }

    # Combine all features
    features = pd.concat([df, cardiovascular, sleep_circadian, thermoregulation, radiation, behavioral], axis=1)
    features = features.loc[:, ~features.columns.duplicated(keep="last")]

    # Composite strain scores (normalized z-scores summed)
    feature_cols = ["map_mmhg", "pulse_pressure_mmhg", "shock_index",
                    "rate_pressure_product", "delta_hr", "sleep_debt_h",
                    "cumulative_sleep_debt_h", "delta_temp_c", "fever_flag",
                    "dose_rate_ratio", "spe_flag", "career_cap_pct",
                    "mood_slope", "exercise_adherence"]

    # Normalize for composite score
    for col in feature_cols:
        if col in features.columns:
            mean = features[col].mean()
            std = features[col].std()
            if pd.notna(std) and std > 0:
                features[f"{col}_norm"] = (features[col] - mean) / std

    # Composite cardiovascular strain
    cv_features = [c for c in feature_cols[:5] if c + "_norm" in features.columns]
    features["cv_strain_score"] = features[[c + "_norm" for c in cv_features]].mean(axis=1)

    # Composite sleep/circadian strain
    sleep_features = ["sleep_debt_h_norm", "cumulative_sleep_debt_h_norm", "rolling_3sol_sleep_deficit_norm"]
    features["sleep_strain_score"] = features[[c for c in sleep_features if c in features.columns]].mean(axis=1)

    # Composite thermoregulation strain
    if "delta_temp_c_norm" in features.columns and "fever_flag" in features.columns:
        features["thermo_strain_score"] = (
            features["delta_temp_c_norm"] + 2 * features["fever_flag"]
        ) / 2

    # Composite radiation strain
    rad_features = ["dose_rate_ratio_norm", "spe_flag_norm", "career_cap_pct_norm"]
    features["rad_strain_score"] = features[[c for c in rad_features if c in features.columns]].mean(axis=1)

    # Composite behavioral strain
    beh_features = ["mood_slope_norm", "exercise_adherence_norm"]
    features["behavioral_strain_score"] = features[[c for c in beh_features if c in features.columns]].mean(axis=1)

    return FeaturesResult(telemetry=features, baselines=est_baselines, features=features, per_system=per_system)