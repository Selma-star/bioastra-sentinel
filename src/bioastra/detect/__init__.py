"""Anomaly detection for crew health monitoring.

Univariate EWMA/CUSUM detectors, multivariate Hotelling T², and syndrome attribution.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "EWMA_Detector",
    "CUSUM_Detector",
    "HotellingT2_Detector",
    "SyndromeAttributionEngine",
    "DetectionResult",
    "run_detection",
]


class DetectionResult:
    """Result of the detection pipeline."""

    def __init__(
        self,
        telemetry: pd.DataFrame,
        anomalies: pd.DataFrame,
        scores: dict[str, np.ndarray],
        attribution: pd.DataFrame,
    ):
        self.telemetry = telemetry
        self.anomalies = anomalies  # Boolean flags per variable per sol
        self.scores = scores  # EWMA_stat, CUSUM_stat, Hotelling_T2
        self.attribution = attribution  # Top syndrome explanations


def _ledoit_wolf_shrinkage(cov: np.ndarray, min_eigval: float = 1e-6) -> np.ndarray:
    """
    Compute Ledoit-Wolf shrunk covariance matrix.
    Shrinks sample covariance toward a diagonal matrix (variance floor).
    """
    n, p = cov.shape
    if n <= p:
        # Ridge-like shrinkage for small sample
        alpha = n / (n + p)
        return alpha * cov + (1 - alpha) * np.diag(np.diag(cov))

    # Compute shrinkage target (diagonal)
    target = np.diag(np.diag(cov))

    # Ledoit-Wolf optimal shrinkage parameter
    # Simplified estimator
    if p > 1:
        triu_idx = np.triu_indices(p, k=1)
        if len(triu_idx[0]) > 0:
            mu = np.mean(cov[triu_idx])
            var = np.var(cov[triu_idx])
            if var > 0:
                kappa = min(1.0, (mu**2) / var)
                shrunk = kappa * target + (1 - kappa) * cov
            else:
                shrunk = cov
        else:
            shrunk = cov
    else:
        shrunk = cov

    # Ensure positive semi-definite
    eigvals, eigvecs = np.linalg.eigh(shrunk)
    eigvals = np.maximum(eigvals, min_eigval)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


class EWMA_Detector:
    """
    Exponentially Weighted Moving Average detector.

    Statistic: S_t = lambda * (x_t - mu) / sigma + (1 - lambda) * S_{t-1}
    Alarm when |S_t| > L (typically L = 2.7-3.0 for 3-sigma equivalent)
    """

    def __init__(
        self,
        lambda_: float = 0.2,
        L: float = 2.5,
        baseline: float | None = None,
        scale: float | None = None,
    ):
        self.lambda_ = lambda_
        self.L = L
        self.baseline = baseline
        self.scale = scale
        self.S = 0.0  # Initialize EWMA statistic

    def fit(self, data: np.ndarray) -> "EWMA_Detector":
        """Estimate baseline and scale from data."""
        valid = data[~np.isnan(data)]
        if len(valid) > 0:
            self.baseline = np.median(valid)
            # MAD-based scale
            mad = np.median(np.abs(valid - self.baseline))
            self.scale = mad / 0.6745 if mad > 0 else 1.0
        return self

    def update(self, x: float) -> float:
        """Update EWMA statistic with new observation."""
        if np.isnan(x) or self.scale is None or self.scale == 0:
            return self.S
        z = (x - (self.baseline or 0)) / self.scale
        self.S = self.lambda_ * z + (1 - self.lambda_) * self.S
        return self.S

    def detect(self, x: float) -> bool:
        """Return True if anomaly detected."""
        stat = self.update(x)
        return abs(stat) > self.L


class CUSUM_Detector:
    """
    Cumulative Sum (CUSUM) control chart.

    Statistic: C_t^+ = max(0, C_{t-1} + (x_t - mu) / sigma - k)
    Alarm when C_t^+ > h
    k is the reference value (slack), h is the decision interval.
    """

    def __init__(
        self,
        k: float = 0.5,
        h: float = 3.0,
        baseline: float | None = None,
        scale: float | None = None,
    ):
        self.k = k
        self.h = h
        self.baseline = baseline
        self.scale = scale
        self.C_plus = 0.0
        self.C_minus = 0.0

    def fit(self, data: np.ndarray) -> "CUSUM_Detector":
        """Estimate baseline and scale from data."""
        valid = data[~np.isnan(data)]
        if len(valid) > 0:
            self.baseline = np.median(valid)
            mad = np.median(np.abs(valid - self.baseline))
            self.scale = mad / 0.6745 if mad > 0 else 1.0
        return self

    def update(self, x: float) -> tuple[float, float]:
        """Update CUSUM statistics."""
        if np.isnan(x) or self.scale is None or self.scale == 0:
            return self.C_plus, self.C_minus

        z = (x - self.baseline) / self.scale
        self.C_plus = max(0.0, self.C_plus + z - self.k)
        self.C_minus = max(0.0, self.C_minus - z - self.k)
        return self.C_plus, self.C_minus

    def detect(self, x: float) -> bool:
        """Return True if anomaly detected."""
        C_plus, C_minus = self.update(x)
        return C_plus > self.h or C_minus > self.h


class HotellingT2_Detector:
    """
    Multivariate Hotelling T² control chart.

    T² = n * (x - mu)^T * S^(-1) * (x - mu)
    Alarm threshold based on F-distribution.
    """

    def __init__(
        self,
        alpha: float = 0.01,
        baseline: np.ndarray | None = None,
        cov: np.ndarray | None = None,
        shrinkage: float = 0.5,
    ):
        self.alpha = alpha
        self.baseline = baseline
        self.cov = cov
        self.shrinkage = shrinkage
        self.n_dims = 0
        self.threshold = 0.0

    def fit(self, data: np.ndarray) -> "HotellingT2_Detector":
        """Estimate mean and covariance from multivariate data."""
        if data.ndim == 1:
            data = data.reshape(-1, 1)

        valid = ~np.isnan(data).any(axis=1)
        data_valid = data[valid]

        if len(data_valid) < 2:
            self.n_dims = data.shape[1] if data.ndim > 1 else 1
            self.baseline = np.nanmedian(data_valid, axis=0) if len(data_valid) > 0 else np.zeros(self.n_dims)
            self.cov = np.eye(self.n_dims) * 0.1
            self.threshold = 10.0  # default
            return self

        self.n_dims = data_valid.shape[1]
        self.baseline = np.nanmean(data_valid, axis=0)

        # Sample covariance
        if len(data_valid) > 1:
            sample_cov = np.cov(data_valid.T, bias=False)
            if np.isnan(sample_cov).any():
                sample_cov = np.eye(self.n_dims) * 0.1
        else:
            sample_cov = np.eye(self.n_dims) * 0.1

        # Apply Ledoit-Wolf shrinkage
        self.cov = _ledoit_wolf_shrinkage(sample_cov)

        # Compute T² threshold from F distribution
        n = len(data_valid)
        if self.n_dims > 0:
            f_crit = stats.f.ppf(1 - self.alpha, self.n_dims, n - self.n_dims)
            self.threshold = (n * self.n_dims * f_crit) / (n - self.n_dims)

        return self

    def compute_statistic(self, x: np.ndarray) -> float:
        """Compute Hotelling T² statistic."""
        if x.ndim == 1:
            x = x.reshape(1, -1)[0]

        diff = x - self.baseline
        try:
            cov_inv = np.linalg.inv(self.cov)
        except np.linalg.LinAlgError:
            cov_inv = np.eye(len(self.baseline))

        t2 = float(diff @ cov_inv @ diff)
        return t2

    def detect(self, x: np.ndarray) -> bool:
        """Return True if T² exceeds threshold."""
        stat = self.compute_statistic(x)
        return stat > self.threshold


class SyndromeAttributionEngine:
    """
    Rank probable physiological explanations based on multi-system deviation patterns.

    Distinguishes:
    - Sleep-debt cascade (HR ↑, mood ↓, exercise ↓, sleep ↓)
    - Febrile/inflammatory episode (HR ↑, BP ↑, temp ↑, mood ↓, CRP ↑)
    - Solar particle event (radiation spike, mood ↓, exercise ↓, HR ↑)
    - Dehydration (HR ↑, BP ↓, mood ↓)
    - Radiation fatigue (mood ↓, sleep ↓, exercise ↓, HR ↑)
    """

    def __init__(
    self,
    telemetry: pd.DataFrame,
    scores: dict[str, np.ndarray],
    engineered_features: pd.DataFrame | None = None,
):
        self.telemetry = telemetry
        self.scores = scores
        self.attribution_patterns = self._define_patterns()
        # Ingested telemetry uses ``sol_index``; simulator output uses ``sol``.
        if "sol_index" in telemetry.columns:
            self._sol_col = "sol_index"
        elif "sol" in telemetry.columns:
            self._sol_col = "sol"
        else:
            self._sol_col = "sol_index"

        # Always use the canonical feature pipeline unless features are supplied.
        if engineered_features is not None:
            self._engineered = engineered_features.copy()
        else:
            from bioastra.features import compute_features

            self._engineered = compute_features(telemetry).telemetry

        self.engineered_features = self._engineered

    def _compute_engineered_features(self, telemetry: pd.DataFrame) -> pd.DataFrame:
        """Compute engineered features needed for syndrome attribution."""
        df = telemetry.copy()

        # Group by astronaut for per-astronaut baselines
        phys_vars = [
            "heart_rate_bpm", "bp_systolic_mmhg", "bp_diastolic_mmhg",
            "blood_glucose_mgdl", "body_temp_c", "sleep_hours",
            "mood_score_1_10", "exercise_minutes", "daily_radiation_msv",
        ]

        for aid in df["astronaut_id"].unique():
            mask = df["astronaut_id"] == aid

            # Z-scores for key variables
            for var in ["heart_rate_bpm", "bp_systolic_mmhg", "bp_diastolic_mmhg", "body_temp_c"]:
                if var in df.columns:
                    vals = pd.to_numeric(df.loc[mask, var], errors="coerce")
                    bl = vals.median()
                    mad = (vals - bl).abs().median()
                    sc = mad / 0.6745 if mad > 0 else _DEFAULT_SCALES.get(var, 5.0)
                    df.loc[mask, f"{var}_z"] = (vals - bl) / sc if sc > 0 else 0

            # Sleep debt hours (ideal 8h)
            if "sleep_hours" in df.columns:
                df.loc[mask, "sleep_debt_h"] = (8.0 - pd.to_numeric(df.loc[mask, "sleep_hours"], errors="coerce")).clip(lower=0)
                # Sleep strain score: sleep debt / 2.0 (normalized)
                df.loc[mask, "sleep_strain_score"] = df.loc[mask, "sleep_debt_h"] / 2.0

            # Exercise adherence (target 120 min)
            if "exercise_minutes" in df.columns:
                ex_vals = pd.to_numeric(df.loc[mask, "exercise_minutes"], errors="coerce")
                df.loc[mask, "exercise_adherence"] = (ex_vals - 120.0) / 30.0  # normalized deviation

            # Mood slope (3-day rolling)
            if "mood_score_1_10" in df.columns:
                mood_vals = pd.to_numeric(df.loc[mask, "mood_score_1_10"], errors="coerce")
                df.loc[mask, "mood_slope"] = mood_vals.rolling(3, min_periods=1).apply(
                    lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) > 1 else 0, raw=True
                )
                df.loc[mask, "mood_adherence"] = (mood_vals - 8.0) / 2.0  # normalized from ideal 8

            # Pulse pressure and shock index
            if "bp_systolic_mmhg" in df.columns and "bp_diastolic_mmhg" in df.columns:
                sbp = pd.to_numeric(df.loc[mask, "bp_systolic_mmhg"], errors="coerce")
                dbp = pd.to_numeric(df.loc[mask, "bp_diastolic_mmhg"], errors="coerce")
                df.loc[mask, "pulse_pressure"] = sbp - dbp
                df.loc[mask, "shock_index"] = pd.to_numeric(df.loc[mask, "heart_rate_bpm"], errors="coerce") / sbp

            # Radiation strain
            if "daily_radiation_msv" in df.columns:
                rad_vals = pd.to_numeric(df.loc[mask, "daily_radiation_msv"], errors="coerce")
                # Cumulative dose
                df.loc[mask, "career_cap_pct"] = rad_vals.expanding().sum() / 1000.0 * 100  # % of 1Sv cap
                # Rad strain score: daily dose / 0.5 (normalized)
                df.loc[mask, "rad_strain_score"] = rad_vals / 0.5
                # Dose rate ratio (current / 3-day avg)
                rolling_avg = rad_vals.rolling(3, min_periods=1).mean()
                df.loc[mask, "dose_rate_ratio"] = rad_vals / rolling_avg.replace(0, np.nan)

            # Temp delta z (change from baseline)
            if "body_temp_c" in df.columns:
                temp_vals = pd.to_numeric(df.loc[mask, "body_temp_c"], errors="coerce")
                bl = temp_vals.median()
                mad = (temp_vals - bl).abs().median()
                sc = mad / 0.6745 if mad > 0 else _DEFAULT_SCALES.get("body_temp_c", 0.5)
                df.loc[mask, "temp_delta_z"] = (temp_vals - bl) / sc if sc > 0 else 0

            # SBP delta
            if "bp_systolic_mmhg" in df.columns:
                sbp_vals = pd.to_numeric(df.loc[mask, "bp_systolic_mmhg"], errors="coerce")
                bl = sbp_vals.median()
                df.loc[mask, "sbp_delta"] = sbp_vals - bl

            # Fever flag (temp > 38.0 C)
            if "body_temp_c" in df.columns:
                df.loc[mask, "fever_flag"] = (pd.to_numeric(df.loc[mask, "body_temp_c"], errors="coerce") > 38.0).astype(int)

            # SPE flag: radiation spike > 3x rolling median
            if "daily_radiation_msv" in df.columns:
                rad_vals = pd.to_numeric(df.loc[mask, "daily_radiation_msv"], errors="coerce")
                rolling_med = rad_vals.rolling(3, min_periods=1).median()
                df.loc[mask, "spe_flag"] = (rad_vals > 3 * rolling_med).astype(int)

        return df

    def _define_patterns(self) -> dict:
        """Define syndrome signatures using canonical engineered features."""
        return {
            "sleep_debt_cascade": {
                "sleep_strain_score": (0.5, np.inf),
                "delta_hr": (8.0, np.inf),
                "mood_slope": (-np.inf, -0.3),
                "exercise_adherence": (-np.inf, 0.6),
            },
            "febrile_inflammatory": {
                "fever_flag": (1, 1),
                "delta_temp_c": (0.5, np.inf),
                "delta_hr": (8.0, np.inf),
            },
            "dehydration": {
                "shock_index": (0.9, np.inf),
                "pulse_pressure_mmhg": (-np.inf, 25.0),
                "delta_hr": (5.0, np.inf),
            },
            "radiation_fatigue": {
                "rad_strain_score": (1.0, np.inf),
                "sleep_strain_score": (0.5, np.inf),
                "mood_slope": (-np.inf, -0.3),
            },
        }

    def attribute(self, astronaut_id: str, sol_idx: int) -> tuple[str, float]:
        """
        Attribute anomaly to most likely syndrome.

        Returns (syndrome_name, confidence_score).
        """
        mask = (self._engineered["astronaut_id"] == astronaut_id) & (
            self._engineered[self._sol_col] == sol_idx
        )
        row = self._engineered[mask]

        if len(row) == 0:
            return "unknown", 0.0

        scores = {}
        vals = row.iloc[0].to_dict()

        for syndrome, patterns in self.attribution_patterns.items():
            matched = sum(
                1 for feature, (lo, hi) in patterns.items()
                if pd.notna(vals.get(feature)) and lo <= vals[feature] <= hi
            )
            # Missing features stay in the denominator: less data, lower score.
            if matched >= 2:
                scores[syndrome] = matched / len(patterns)

        if not scores:
            return "unknown", 0.0

        best = max(scores.items(), key=lambda x: x[1])
        # Only return if confidence >= 0.5 (at least half the pattern features match)
        if best[1] < 0.5:
            return "unknown", 0.0
        return best[0], best[1]

    def run(self) -> pd.DataFrame:
        """Generate syndrome attribution results for every astronaut and sol."""
        results = []

        for aid in self._engineered["astronaut_id"].unique():
            astronaut_data = self._engineered[
                self._engineered["astronaut_id"] == aid
            ]

            for sol in astronaut_data[self._sol_col].unique():
                syndrome, conf = self.attribute(aid, sol)

                mask = (
                    (self._engineered["astronaut_id"] == aid)
                    & (self._engineered[self._sol_col] == sol)
                )
                row = self._engineered.loc[mask].iloc[0]

                results.append({
                    "astronaut_id": aid,
                    "sol_index": sol,
                    "attributed_syndrome": syndrome,
                    "confidence": conf,
                    "radiation_spike_flag": int(
                        row.get("spe_flag", 0)
                    ),
                })

        return pd.DataFrame(results)


# Domain-appropriate default scales for variables with zero/low MAD
_DEFAULT_SCALES = {
    "heart_rate_bpm": 5.0,
    "bp_systolic_mmhg": 10.0,
    "bp_diastolic_mmhg": 8.0,
    "body_temp_c": 0.5,
    "sleep_hours": 1.0,
    "blood_glucose_mgdl": 3.0,
    "mood_score_1_10": 1.0,
    "exercise_minutes": 20.0,
    "daily_radiation_msv": 0.3,
}


def _compute_per_astronaut_scales(
    telemetry: pd.DataFrame,
    vars: list[str],
) -> dict[str, dict[str, float]]:
    """
    Compute per-astronaut baseline and scale for each variable.

    Returns dict: {(aid, var) -> (baseline, scale)}
    """
    scales = {}

    for var in vars:
        if var not in telemetry.columns:
            continue

        for aid in telemetry["astronaut_id"].unique():
            aid_mask = telemetry["astronaut_id"] == aid
            vals = pd.to_numeric(telemetry.loc[aid_mask, var], errors="coerce").dropna()

            if len(vals) >= 3:
                baseline = float(np.median(vals))
                mad = float(np.median(np.abs(vals - baseline)))
                scale = mad / 0.6745 if mad > 0 else _DEFAULT_SCALES.get(var, 5.0)
                scales[(aid, var)] = (baseline, scale)
            elif len(vals) > 0:
                baseline = float(np.median(vals))
                scales[(aid, var)] = (baseline, _DEFAULT_SCALES.get(var, 5.0))

    return scales


def _compute_adaptive_thresholds(
    telemetry: pd.DataFrame,
    base_L: float = 3.5,
    base_h: float = 4.5,
    phys_vars: list[str] | None = None,
) -> dict[str, dict[str, float]]:
    """
    Compute per-astronaut adaptive EWMA/L and CUSUM/h thresholds.

    Thresholds are scaled by the ratio of per-astronaut MAD/median to the
    overall population MAD/median. Astronauts with higher variability get
    more lenient thresholds, and vice versa.

    Returns dict: {(aid, var) -> (ewma_L, cusum_h)}
    """
    if phys_vars is None:
        phys_vars = [
            "heart_rate_bpm", "bp_systolic_mmhg", "bp_diastolic_mmhg",
            "blood_glucose_mgdl", "body_temp_c", "sleep_hours",
            "mood_score_1_10", "exercise_minutes", "daily_radiation_msv",
        ]

    # Compute overall population MAD/median ratios
    overall_ratios = {}
    for var in phys_vars:
        if var not in telemetry.columns:
            continue
        vals = pd.to_numeric(telemetry[var], errors="coerce").dropna()
        if len(vals) >= 3:
            bl = np.median(vals)
            mad = np.median(np.abs(vals - bl))
            scale = mad / 0.6745 if mad > 0 else _DEFAULT_SCALES.get(var, 5.0)
            ratio = scale / bl if bl != 0 else 0
            overall_ratios[var] = ratio

    # Compute per-astronaut ratios and adaptive thresholds
    adaptive = {}

    for var in phys_vars:
        if var not in telemetry.columns:
            continue

        overall_ratio = overall_ratios.get(var, 0.05)
        # Cap the overall ratio to prevent extreme amplification
        overall_ratio = max(overall_ratio, 0.01)

        for aid in telemetry["astronaut_id"].unique():
            aid_mask = telemetry["astronaut_id"] == aid
            vals = pd.to_numeric(telemetry.loc[aid_mask, var], errors="coerce").dropna()

            if len(vals) >= 3:
                baseline = float(np.median(vals))
                mad = float(np.median(np.abs(vals - baseline)))
                a_scale = mad / 0.6745 if mad > 0 else _DEFAULT_SCALES.get(var, 5.0)
                a_ratio = a_scale / baseline if baseline != 0 else overall_ratio

                # Adaptive threshold: scale inversely with relative variability
                # Lower variability -> stricter threshold (higher L)
                # Higher variability -> more lenient threshold (lower L)
                # Use inverse ratio: overall_ratio / a_ratio, capped to prevent extremes
                if a_ratio > 0 and overall_ratio > 0:
                    lr = overall_ratio / a_ratio
                else:
                    lr = 1.0

                # Cap the ratio adjustment to [0.5, 2.0]
                lr = max(0.5, min(2.0, lr))

                adaptive[(aid, var)] = {
                    "ewma_L": base_L * lr,
                    "cusum_h": base_h * lr,
                }
            else:
                adaptive[(aid, var)] = {
                    "ewma_L": base_L,
                    "cusum_h": base_h,
                }

    return adaptive


def run_detection(
    telemetry: pd.DataFrame,
    baselines: pd.DataFrame | None = None,
    ewma_lambda: float = 0.2,
    cusum_k: float = 0.5,
    ewma_L: float = 2.5,
    cusum_h: float = 3.0,
    t2_alpha: float = 0.01,
    profile: str | None = None,
) -> DetectionResult:
    """
    Run full detection pipeline on telemetry data.

    Uses preflight baselines when available for detector initialization,
    falling back to run-in median if baselines unavailable.

    Parameters
    ----------
    telemetry : DataFrame
        Telemetry data with sol_index and astronaut_id columns.
    baselines : DataFrame | None
        Optional preflight baselines DataFrame. If not provided, extracted from telemetry.
    ewma_lambda, cusum_k : float
        Detector parameters (reference value for CUSUM, smoothing factor for EWMA).
    ewma_L, cusum_h : float
        Decision thresholds (EWMA control limit, CUSUM decision interval).
    t2_alpha : float
        Significance level for Hotelling's T² threshold.

    Returns
    -------
    DetectionResult
        Anomaly flags, statistics, and attributions.
    """
    from bioastra.schema import BASELINE_MAP

    # Build baseline lookup from either provided baselines or telemetry columns
    baseline_lookup = {}  # (astronaut_id, var_name) -> (baseline, scale)

    if baselines is not None and not baselines.empty:
        # Use provided baselines - can have either var_name or preflight column format
        if "var_name" in baselines.columns:
            # Format: astronaut_id, var_name, baseline, scale, method
            for _, b_row in baselines.iterrows():
                aid = b_row["astronaut_id"]
                var_name = b_row["var_name"]
                baseline_val = b_row["baseline"]
                scale_val = b_row.get("scale")
                if pd.isna(scale_val):
                    # Default scales based on variable type
                    default_scales = {
                        "heart_rate_bpm": 5.0,
                        "bp_systolic_mmhg": 10.0,
                        "bp_diastolic_mmhg": 8.0,
                        "body_temp_c": 0.5,
                        "sleep_hours": 1.0,
                        "blood_glucose_mgdl": 3.0,
                        "mood_score_1_10": 1.0,
                        "exercise_minutes": 20.0,
                        "daily_radiation_msv": 0.3,
                    }
                    scale_val = default_scales.get(var_name, 5.0)
                baseline_lookup[(aid, var_name)] = (float(baseline_val), float(scale_val))
        else:
            # Format: preflight columns (base_hr, base_sys, etc.)
            # Use BASELINE_MAP to convert preflight columns to telemetry variables
            default_scales = {
                "heart_rate_bpm": 5.0,
                "bp_systolic_mmhg": 10.0,
                "bp_diastolic_mmhg": 8.0,
                "body_temp_c": 0.5,
                "sleep_hours": 1.0,
                "blood_glucose_mgdl": 3.0,
                "mood_score_1_10": 1.0,
                "exercise_minutes": 20.0,
                "daily_radiation_msv": 0.3,
            }
            for aid in baselines["astronaut_id"].unique():
                mask = baselines["astronaut_id"] == aid
                for preflight_col, tele_var in BASELINE_MAP.items():
                    if preflight_col in baselines.columns:
                        val = baselines.loc[mask, preflight_col]
                        if len(val) > 0 and not pd.isna(val.iloc[0]):
                            baseline_lookup[(aid, tele_var)] = (
                                float(val.iloc[0]),
                                default_scales.get(tele_var, 5.0)
                            )
    else:
        # Extract from telemetry columns (preflight baseline columns)
        # Compute per-astronaut scales adaptively
        phys_vars = [
            "heart_rate_bpm", "bp_systolic_mmhg", "bp_diastolic_mmhg",
            "blood_glucose_mgdl", "body_temp_c", "sleep_hours",
            "mood_score_1_10", "exercise_minutes", "daily_radiation_msv",
        ]
        adaptive_scales = _compute_per_astronaut_scales(telemetry, phys_vars)
        baseline_lookup.update(adaptive_scales)

        # Also handle preflight columns if present
        for aid in telemetry["astronaut_id"].unique():
            if "base_hr" in telemetry.columns:
                val = telemetry.loc[telemetry["astronaut_id"] == aid, "base_hr"].iloc[0]
                if pd.notna(val):
                    baseline_lookup[(aid, "heart_rate_bpm")] = (float(val), 5.0)
            if "base_sys" in telemetry.columns:
                val = telemetry.loc[telemetry["astronaut_id"] == aid, "base_sys"].iloc[0]
                if pd.notna(val):
                    baseline_lookup[(aid, "bp_systolic_mmhg")] = (float(val), 10.0)
            if "base_dia" in telemetry.columns:
                val = telemetry.loc[telemetry["astronaut_id"] == aid, "base_dia"].iloc[0]
                if pd.notna(val):
                    baseline_lookup[(aid, "bp_diastolic_mmhg")] = (float(val), 8.0)
            if "base_temp" in telemetry.columns:
                val = telemetry.loc[telemetry["astronaut_id"] == aid, "base_temp"].iloc[0]
                if pd.notna(val):
                    baseline_lookup[(aid, "body_temp_c")] = (float(val), 0.5)
            if "base_sleep" in telemetry.columns:
                val = telemetry.loc[telemetry["astronaut_id"] == aid, "base_sleep"].iloc[0]
                if pd.notna(val):
                    baseline_lookup[(aid, "sleep_hours")] = (float(val), 1.0)

    phys_vars = [
        "heart_rate_bpm", "bp_systolic_mmhg", "bp_diastolic_mmhg",
        "blood_glucose_mgdl", "body_temp_c", "sleep_hours",
        "mood_score_1_10", "exercise_minutes", "daily_radiation_msv",
    ]

    # Compute per-astronaut adaptive thresholds
    adaptive_thresholds = _compute_adaptive_thresholds(telemetry, phys_vars=phys_vars)

    detectors = {}
    ewma_stats = {}
    cusum_stats = {}
    t2_stats = {}
    anomaly_flags = pd.DataFrame(index=telemetry.index)
    anomaly_flags["astronaut_id"] = telemetry["astronaut_id"].values
    anomaly_flags["ewma_anomaly"] = False
    anomaly_flags["cusum_anomaly"] = False
    anomaly_flags["t2_anomaly"] = False

    for var in phys_vars:
        if var not in telemetry.columns:
            continue

        var_data = telemetry[var].values

        # Create per-astronaut detectors
        detectors[var] = {}
        ewma_stats[var] = []
        cusum_stats[var] = []

        for aid in telemetry["astronaut_id"].unique():
            # Get adaptive thresholds for this astronaut+var
            if (aid, var) in adaptive_thresholds:
                t = adaptive_thresholds[(aid, var)]
                a_L = float(t["ewma_L"])
                a_H = float(t["cusum_h"])
            else:
                a_L, a_H = 3.5, 4.5  # default

            # Initialize detectors with per-astronaut thresholds
            ewma = EWMA_Detector(lambda_=ewma_lambda, L=a_L)
            cusum = CUSUM_Detector(k=cusum_k, h=a_H)

            # Get baseline/scale
            if (aid, var) in baseline_lookup:
                bl, sc = baseline_lookup[(aid, var)]
                ewma.baseline = bl
                ewma.scale = sc
                cusum.baseline = bl
                cusum.scale = sc
            else:
                # Fallback: fit on run-in window for this astronaut
                aid_mask = telemetry["astronaut_id"] == aid
                aid_vals = telemetry.loc[aid_mask, var].dropna()
                if len(aid_vals) > 0:
                    runin_vals = aid_vals.iloc[:min(3, len(aid_vals))].values
                    if len(runin_vals) > 0:
                        ewma.fit(runin_vals)
                        cusum.fit(runin_vals)
                        # Override baseline/scale from fit
                        ewma.baseline = float(np.median(runin_vals))
                        ewma.scale = np.median(np.abs(runin_vals - ewma.baseline)) / 0.6745 if np.median(np.abs(runin_vals - ewma.baseline)) > 0 else 1.0
                        cusum.baseline = float(np.median(runin_vals))
                        cusum.scale = np.median(np.abs(runin_vals - cusum.baseline)) / 0.6745 if np.median(np.abs(runin_vals - cusum.baseline)) > 0 else 1.0
                # Always store the detector, even if using fallback

            detectors[var][aid] = {"ewma": ewma, "cusum": cusum}

        # Process each row
        for i, val in enumerate(var_data):
            if pd.isna(val):
                ewma_stats[var].append(np.nan)
                cusum_stats[var].append(np.nan)
                continue

            aid = telemetry.iloc[i]["astronaut_id"]

            # Get adaptive thresholds for this astronaut
            if (aid, var) in adaptive_thresholds:
                t = adaptive_thresholds[(aid, var)]
                a_L = float(t["ewma_L"])
                a_H = float(t["cusum_h"])
            else:
                a_L, a_H = 3.5, 4.5

            ewma = detectors[var][aid]["ewma"]
            cusum = detectors[var][aid]["cusum"]

            # Update using adaptive thresholds
            ewma_stat = ewma.update(val)
            cusum_stat = cusum.update(val)

            ewma_stats[var].append(ewma_stat)
            cusum_stats[var].append(max(abs(cusum_stat[0]), abs(cusum_stat[1])))

            # Get numeric threshold for comparison (ensure Python floats)
            if (aid, var) in adaptive_thresholds:
                a_L_val = float(adaptive_thresholds[(aid, var)]["ewma_L"])
                a_H_val = float(adaptive_thresholds[(aid, var)]["cusum_h"])
            else:
                a_L_val, a_H_val = 3.5, 4.5

            if abs(ewma_stat) > a_L_val:
                anomaly_flags.loc[telemetry[var].index[i], "ewma_anomaly"] = True
                # Reset EWMA after alarm to prevent persistent false flags
                ewma.S = 0.0
            if float(cusum_stat[0]) > float(a_H) or float(cusum_stat[1]) > float(a_H):
                anomaly_flags.loc[telemetry[var].index[i], "cusum_anomaly"] = True
                # Reset CUSUM after alarm to prevent false accumulation
                cusum.C_plus = 0.0
                cusum.C_minus = 0.0

    # Build scores dict from collected stats
    all_ewma = []
    all_cusum = []
    all_t2 = []
    for var in phys_vars:
        if var in ewma_stats:
            all_ewma.extend(ewma_stats[var])
        if var in cusum_stats:
            all_cusum.extend(cusum_stats[var])

    scores = {}
    if all_ewma:
        scores["ewma_stat"] = np.array([x for x in all_ewma if not np.isnan(x)])
    if all_cusum:
        scores["cusum_stat"] = np.array([x for x in all_cusum if not np.isnan(x)])

    # Build attribution results
    from bioastra.features import compute_features

    feature_result = compute_features(
      telemetry,
      baselines,
      profile=profile,
     )

    attr_engine = SyndromeAttributionEngine(
      telemetry,
      scores,
      engineered_features=feature_result.telemetry,
    )
    attribution = attr_engine.run()

    # Add anomaly flags to telemetry for downstream triage
    telemetry = telemetry.copy()
    telemetry["ewma_anomaly"] = anomaly_flags["ewma_anomaly"].values
    telemetry["cusum_anomaly"] = anomaly_flags["cusum_anomaly"].values
    telemetry["t2_anomaly"] = anomaly_flags["t2_anomaly"].values

    # Return complete detection result
    return DetectionResult(
        telemetry=telemetry,
        anomalies=anomaly_flags,
        scores=scores,
        attribution=attribution,
    )