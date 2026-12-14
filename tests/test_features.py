"""Tests for the feature engineering module."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bioastra import features
from bioastra.ingest import ingest

RAW = Path(__file__).parent.parent / "data" / "raw"


@pytest.fixture
def raw_telemetry():
    """Load validated telemetry from the provided dataset."""
    r = ingest(RAW / "bioAstra_crew_vitals.json")
    return r.telemetry, r.baselines


class TestEstimateBaselines:
    """Tests for baseline estimation."""

    def test_preflight_baseline_used_when_available(self, raw_telemetry):
        """Preflight baselines should be used when present."""
        tel, baselines = raw_telemetry
        result = features.estimate_baselines(tel, baselines)

        # All astronauts should have baselines for all 9 tracked variables
        # 3 astronauts * 9 variables with baselines = 27 total rows
        assert len(result) == 3 * 9  # 3 astronauts * 9 variables
        # Check that preflight method is used for variables with preflight baselines
        assert "preflight" in result["method"].unique()
        # Run-in fallback used for other variables that have data
        assert set(result["method"].unique()).issubset({"preflight", "runin_median", "global_median"})

    def test_runin_fallback_without_baselines(self, raw_telemetry):
        """Run-in window median used when baselines missing."""
        tel, baselines = raw_telemetry
        # Clear baselines to force run-in fallback
        result = features.estimate_baselines(tel, baselines=None, runin_window=3)

        # Should have runin_median or global_median method for all
        assert all(result["method"].isin(["runin_median", "global_median"]))

    def test_variance_floor_applied(self, raw_telemetry):
        """Empirical-Bayes shrinkage prevents zero variance."""
        tel, _ = raw_telemetry
        result = features.estimate_baselines(tel, baselines=None, variance_prior=0.1)

        # All scales should be positive (scalar comparison)
        assert all(s > 0 for s in result["scale"])


class TestCardiovascularFeatures:
    """Tests for cardiovascular-derived features."""

    def test_map_calculation(self, raw_telemetry):
        """Mean arterial pressure calculated correctly."""
        tel, _ = raw_telemetry
        result = features.compute_features(tel, _)

        # Foster's formula: MAP = (SBP + 2*DBP) / 3
        expected_map = (tel["bp_systolic_mmhg"] + 2 * tel["bp_diastolic_mmhg"]) / 3
        pd.testing.assert_series_equal(result.features["map_mmhg"].reset_index(drop=True),
                                       expected_map.reset_index(drop=True), check_names=False)

    def test_pulse_pressure(self, raw_telemetry):
        """Pulse pressure = SBP - DBP."""
        tel, _ = raw_telemetry
        result = features.compute_features(tel, _)

        expected_pp = tel["bp_systolic_mmhg"] - tel["bp_diastolic_mmhg"]
        pd.testing.assert_series_equal(result.features["pulse_pressure_mmhg"].reset_index(drop=True),
                                       expected_pp.reset_index(drop=True), check_names=False)

    def test_shock_index(self, raw_telemetry):
        """Shock index = HR / SBP."""
        tel, _ = raw_telemetry
        result = features.compute_features(tel, _)

        expected_si = tel["heart_rate_bpm"] / tel["bp_systolic_mmhg"]
        pd.testing.assert_series_equal(result.features["shock_index"].reset_index(drop=True),
                                       expected_si.reset_index(drop=True), check_names=False)

    def test_rate_pressure_product(self, raw_telemetry):
        """Rate pressure product = HR * SBP."""
        tel, _ = raw_telemetry
        result = features.compute_features(tel, _)

        expected_rpp = tel["heart_rate_bpm"] * tel["bp_systolic_mmhg"]
        pd.testing.assert_series_equal(result.features["rate_pressure_product"].reset_index(drop=True),
                                       expected_rpp.reset_index(drop=True), check_names=False)

    def test_delta_hr_is_calculated_per_astronaut(self):
        telemetry = pd.DataFrame({
            "astronaut_id": ["AST-01", "AST-01", "AST-02", "AST-02"],
            "sol": [1, 2, 1, 2],
            "heart_rate_bpm": [60, 65, 80, 85],
            "bp_systolic_mmhg": [110, 112, 115, 117],
            "bp_diastolic_mmhg": [70, 72, 75, 77],
            "blood_glucose_mgdl": [95, 96, 100, 101],
            "body_temp_c": [36.5, 36.6, 36.7, 36.8],
            "sleep_hours": [7, 7, 7, 7],
            "mood_score_1_10": [8, 8, 7, 7],
            "exercise_minutes": [60, 60, 60, 60],
            "daily_radiation_msv": [0.65, 0.65, 0.65, 0.65],
            "cumulative_radiation_msv": [0.65, 1.30, 0.65, 1.30],
        })

        result = features.compute_features(telemetry)

        expected = [np.nan, 5, np.nan, 5]

        np.testing.assert_allclose(
            result.features["delta_hr"].to_numpy(),
            expected,
            equal_nan=True,
        )
    def test_delta_hr_uses_chronological_order(self):
        telemetry = pd.DataFrame({
            "astronaut_id": ["AST-01", "AST-01", "AST-01"],
            "sol": [3, 1, 2],
            "heart_rate_bpm": [70, 60, 65],
            "bp_systolic_mmhg": [110, 110, 110],
            "bp_diastolic_mmhg": [70, 70, 70],
            "blood_glucose_mgdl": [95, 95, 95],
            "body_temp_c": [36.5, 36.5, 36.5],
            "sleep_hours": [7, 7, 7],
            "mood_score_1_10": [8, 8, 8],
            "exercise_minutes": [60, 60, 60],
            "daily_radiation_msv": [0.65, 0.65, 0.65],
            "cumulative_radiation_msv": [1.95, 0.65, 1.30],
        })

        result = features.compute_features(telemetry)

        expected = [5, np.nan, 5]

        np.testing.assert_allclose(
            result.features["delta_hr"].to_numpy(),
            expected,
            equal_nan=True,
        )


class TestSleepCircadianFeatures:
    """Tests for sleep debt and recovery calculations."""

    def test_sleep_debt_uses_preflight_baseline(self):
        telemetry = pd.DataFrame({
            "astronaut_id": ["AST-01"] * 4,
            "sol_index": [1, 2, 3, 4],
            "sleep_hours": [6.0, 7.0, 8.0, 9.0],
        })

        baselines = pd.DataFrame({
            "astronaut_id": ["AST-01"],
            "base_sleep": [8.0],
        })

        result = features._compute_sleep_circadian(
            telemetry, baselines
        )

        expected = [2.0, 1.0, 0.0, 0.0]

        np.testing.assert_allclose(
            result["sleep_debt_h"].to_numpy(),
            expected,
        )

    def test_sleep_debt_allows_recovery(self):
        telemetry = pd.DataFrame({
            "astronaut_id": ["AST-01"] * 4,
            "sol_index": [1, 2, 3, 4],
            "sleep_hours": [6.0, 6.0, 10.0, 10.0],
        })

        baselines = pd.DataFrame({
            "astronaut_id": ["AST-01"],
            "base_sleep": [8.0],
        })

        result = features._compute_sleep_circadian(
            telemetry, baselines
        )

        debt = result["cumulative_sleep_debt_h"].to_numpy()

        assert debt[0] > 0
        assert debt[1] > debt[0]
        assert debt[2] < debt[1]
        assert debt[3] < debt[2]
        assert (debt >= 0).all()

    def test_sleep_debt_is_independent_per_astronaut(self):
        telemetry = pd.DataFrame({
            "astronaut_id": [
                "AST-01", "AST-01",
                "AST-02", "AST-02",
            ],
            "sol_index": [1, 2, 1, 2],
            "sleep_hours": [6.0, 6.0, 8.0, 8.0],
        })

        baselines = pd.DataFrame({
            "astronaut_id": ["AST-01", "AST-02"],
            "base_sleep": [8.0, 8.0],
        })

        result = features._compute_sleep_circadian(
            telemetry, baselines
        )

        debt = result["cumulative_sleep_debt_h"].to_numpy()

        np.testing.assert_allclose(
            debt, [2.0, 3.96, 0.0, 0.0]
        )

    def test_sleep_debt_uses_chronological_order(self):
        telemetry = pd.DataFrame({
            "astronaut_id": ["AST-01"] * 3,
            "sol_index": [3, 1, 2],
            "sleep_hours": [10.0, 6.0, 6.0],
        })

        baselines = pd.DataFrame({
            "astronaut_id": ["AST-01"],
            "base_sleep": [8.0],
        })

        result = features._compute_sleep_circadian(
            telemetry, baselines
        )

        # Output must preserve original input row order:
        # Sol 3 -> debt after recovery
        # Sol 1 -> initial debt
        # Sol 2 -> debt after second day
        np.testing.assert_allclose(
            result["cumulative_sleep_debt_h"].to_numpy(),
            [1.8808, 2.0, 3.96],
        )


class TestThermoregulationFeatures:
    """Tests for thermoregulation features."""

    def test_temp_delta_from_preflight_baseline(self):
        """Temperature deviation uses the pre-flight baseline."""
        telemetry = pd.DataFrame({
            "astronaut_id": ["AST-01", "AST-01", "AST-01"],
            "body_temp_c": [37.0, 37.5, 38.0],
        })

        baselines = pd.DataFrame({
            "astronaut_id": ["AST-01"],
            "base_temp": [36.5],
        })

        result = features._compute_thermoregulation(
            telemetry,
            baselines=baselines,
        )

        np.testing.assert_allclose(
            result["delta_temp_c"].to_numpy(),
            [0.5, 1.0, 1.5],
        )

    def test_temp_baselines_are_independent_per_astronaut(self):
        """Each astronaut is compared against their own baseline."""
        telemetry = pd.DataFrame({
            "astronaut_id": ["AST-01", "AST-02"],
            "body_temp_c": [37.0, 37.0],
        })

        baselines = pd.DataFrame({
            "astronaut_id": ["AST-01", "AST-02"],
            "base_temp": [36.5, 37.0],
        })

        result = features._compute_thermoregulation(
            telemetry,
            baselines=baselines,
        )

        np.testing.assert_allclose(
            result["delta_temp_c"].to_numpy(),
            [0.5, 0.0],
        )

    def test_fever_flag(self):
        """Fever flag is 1 when temperature >= 38.0°C."""
        telemetry = pd.DataFrame({
            "astronaut_id": ["AST-01", "AST-01", "AST-01"],
            "body_temp_c": [37.9, 38.0, 38.5],
        })

        result = features._compute_thermoregulation(telemetry)

        np.testing.assert_array_equal(
            result["fever_flag"].to_numpy(),
            [0, 1, 1],
        )

class TestRadiationFeatures:
    """Tests for radiation features."""

    def test_dose_rate_ratio_vs_background(self, raw_telemetry):
        """Dose rate ratio = daily / background (0.65 mSv/day)."""
        tel, _ = raw_telemetry
        result = features.compute_features(tel, _)

        expected_ratio = tel["daily_radiation_msv"] / 0.65
        pd.testing.assert_series_equal(result.features["dose_rate_ratio"].reset_index(drop=True),
                                       expected_ratio.reset_index(drop=True), check_names=False)

    def test_spe_flag(self, raw_telemetry):
        """SPE flag is 1 when dose rate > 3x background."""
        tel, _ = raw_telemetry
        result = features.compute_features(tel, _)

        spe_mask = tel["daily_radiation_msv"] > 3 * 0.65
        assert (result.features.loc[spe_mask, "spe_flag"] == 1).all()

    def test_mars_profile_uses_mars_background_rate(self, raw_telemetry):
        """Mars radiation ratios use 1.84 mSv/day."""
        tel, baselines = raw_telemetry

        result = features.compute_features(
            tel,
            baselines,
            profile="mars_transit",
        )

        expected_ratio = tel["daily_radiation_msv"] / 1.84

        pd.testing.assert_series_equal(
            result.features["dose_rate_ratio"].reset_index(drop=True),
            expected_ratio.reset_index(drop=True),
            check_names=False,
        )

    def test_unknown_profile_raises_error(self, raw_telemetry):
        """An unsupported mission profile must be rejected."""
        tel, baselines = raw_telemetry

        with pytest.raises(ValueError, match="Unknown mission profile"):
            features.compute_features(
                tel,
                baselines,
                profile="unknown_profile",
            )

    def test_career_cap_percentage(self, raw_telemetry):
        """Career cap percentage = cumulative / 600 mSv * 100."""
        tel, _ = raw_telemetry
        result = features.compute_features(tel, _)

        expected_pct = 100 * tel["cumulative_radiation_msv"] / 600.0
        pd.testing.assert_series_equal(result.features["career_cap_pct"].reset_index(drop=True),
                                       expected_pct.reset_index(drop=True), check_names=False)


class TestBehavioralFeatures:
    """Tests for behavioral features."""

    def test_exercise_adherence(self, raw_telemetry):
        """Exercise adherence = fraction of days with >= 90 min."""
        tel, _ = raw_telemetry
        result = features.compute_features(tel, _)

        for aid in tel["astronaut_id"].unique():
            mask = tel["astronaut_id"] == aid
            expected = (tel.loc[mask, "exercise_minutes"] >= 90).mean()
            actual = result.features.loc[mask, "exercise_adherence"].iloc[0]
            assert abs(expected - actual) < 0.01

    def test_mood_slope(self, raw_telemetry):
        """Mood slope is a real number per row."""
        tel, _ = raw_telemetry
        result = features.compute_features(tel, _)

        assert result.features["mood_slope"].notna().all()
        # Slope can be positive or negative
        assert -1.0 < result.features["mood_slope"].max() < 1.0


class TestCompositeStrainScores:
    """Tests for per-system composite strain scores."""

    def test_cv_strain_score_exists(self, raw_telemetry):
        """Cardiovascular strain score computed."""
        tel, _ = raw_telemetry
        result = features.compute_features(tel, _)

        assert "cv_strain_score" in result.features.columns

    def test_sleep_strain_score_exists(self, raw_telemetry):
        """Sleep/circadian strain score computed."""
        tel, _ = raw_telemetry
        result = features.compute_features(tel, _)

        assert "sleep_strain_score" in result.features.columns

    def test_thermo_strain_score_exists(self, raw_telemetry):
        """Thermoregulation strain score computed."""
        tel, _ = raw_telemetry
        result = features.compute_features(tel, _)

        assert "thermo_strain_score" in result.features.columns

    def test_rad_strain_score_exists(self, raw_telemetry):
        """Radiation strain score computed."""
        tel, _ = raw_telemetry
        result = features.compute_features(tel, _)

        assert "rad_strain_score" in result.features.columns

    def test_behavioral_strain_score_exists(self, raw_telemetry):
        """Behavioral strain score computed."""
        tel, _ = raw_telemetry
        result = features.compute_features(tel, _)

        assert "behavioral_strain_score" in result.features.columns


class TestFeaturesResult:
    """Tests for the FeaturesResult container."""

    def test_teetype(self, raw_telemetry):
        """FeaturesResult returns correct attributes."""
        tel, baselines = raw_telemetry
        result = features.compute_features(tel, baselines)

        assert isinstance(result, features.FeaturesResult)
        assert isinstance(result.telemetry, pd.DataFrame)
        assert isinstance(result.baselines, pd.DataFrame)
        assert isinstance(result.features, pd.DataFrame)
        assert isinstance(result.per_system, dict)

    def test_all_astronauts_present(self, raw_telemetry):
        """All astronauts represented in output."""
        tel, baselines = raw_telemetry
        result = features.compute_features(tel, baselines)

        assert set(result.features["astronaut_id"].unique()) == set(tel["astronaut_id"].unique())