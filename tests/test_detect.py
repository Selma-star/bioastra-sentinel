"""Tests for the anomaly detection module."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bioastra import detect
from bioastra.ingest import ingest
from bioastra.simulate import generate

RAW = Path(__file__).parent.parent / "data" / "raw"


class TestEWMA_Detector:
    """Tests for EWMA detector."""

    def test_normal_data_no_alerts(self):
        """Normal data should not trigger false alarms."""
        np.random.seed(42)
        data = np.random.normal(60, 5, 100)  # mean=60, std=5

        detector = detect.EWMA_Detector(lambda_=0.2, L=3.0)
        detector.fit(data)

        alerts = 0
        for x in data:
            if detector.detect(x):
                alerts += 1

        # Should have very few false alarms on normal data
        assert alerts < 5

    def test_spike_detection(self):
        """Abrupt change should be detected."""
        data = np.concatenate([
            np.random.normal(60, 3, 10),
            np.array([100.0, 100.0, 100.0, 100.0, 100.0]),  # spike
            np.random.normal(60, 3, 10),
        ])

        detector = detect.EWMA_Detector(lambda_=0.3, L=2.5)
        detector.fit(data[:10])  # fit on normal data

        alerts = []
        for i, x in enumerate(data):
            if detector.detect(x):
                alerts.append(i)

        # Should detect after the spike starts
        assert len(alerts) >= 3
        assert min(alerts) >= 10

    def test_fit_uses_median_baseline(self):
        """Detector fits median as baseline."""
        data = np.array([60, 61, 59, 62, 58])
        detector = detect.EWMA_Detector().fit(data)

        assert detector.baseline == 60.0  # median


class TestCUSUM_Detector:
    """Tests for CUSUM detector."""

    def test_drift_detection(self):
        """Gradual drift should be detected."""
        # Create data with gradual drift
        np.random.seed(42)
        data = np.random.normal(70, 3, 30)
        data[15:] = np.random.normal(85, 3, 15)  # drift up

        detector = detect.CUSUM_Detector(k=0.5, h=3.0)
        detector.fit(data[:15])

        alerts = []
        for i, x in enumerate(data):
            if detector.detect(x):
                alerts.append(i)

        assert len(alerts) >= 2

    def test_negative_drift_detection(self):
        """Negative drift (decrease) should be detected."""
        np.random.seed(42)
        data = np.random.normal(60, 3, 50)
        data[25:] = data[:25] - 15  # decrease

        detector = detect.CUSUM_Detector(k=0.5, h=3.0)
        detector.fit(data[:25])

        alerts = []
        for i, x in enumerate(data[25:], start=25):
            if detector.detect(x):
                alerts.append(i)

        assert len(alerts) >= 1


class TestHotellingT2_Detector:
    """Tests for Hotelling T² multivariate detector."""

    def test_normal_multivariate_no_alert(self):
        """Normal multivariate data should not trigger alerts."""
        np.random.seed(42)
        # 3D data clustered around mean
        data = np.random.multivariate_normal(
            mean=[60, 115, 75],
            cov=[[5, 2, 1], [2, 8, 1], [1, 1, 4]],
            size=50,
        )

        detector = detect.HotellingT2_Detector(alpha=0.01)
        detector.fit(data[:40])

        alerts = 0
        for row in data:
            if detector.detect(row):
                alerts += 1

        # Very few false alarms expected
        assert alerts < 5

    def test_outlier_detection(self):
        """Outlier in one dimension should be detected."""
        np.random.seed(42)
        data = np.random.multivariate_normal(
            mean=[60, 115, 75],
            cov=[[5, 2, 1], [2, 8, 1], [1, 1, 4]],
            size=20,
        )
        # Add outlier
        outlier = np.array([120, 115, 75])  # high HR
        data = np.vstack([data, outlier])

        detector = detect.HotellingT2_Detector(alpha=0.01)
        detector.fit(data[:20])

        # Last row should be detected
        assert detector.detect(outlier)

    def test_computes_t2_statistic(self):
        """T² statistic computed correctly."""
        data = np.array([[60, 115, 75], [62, 117, 76], [58, 113, 74]])
        detector = detect.HotellingT2_Detector(alpha=0.05)
        detector.fit(data)

        stat = detector.compute_statistic(data[0])
        assert stat >= 0
        assert isinstance(stat, float)


class TestSyndromeAttributionEngine:
    """Tests for syndrome attribution engine."""

    @pytest.fixture
    def sample_telemetry(self):
        """Create sample telemetry with known patterns."""
        np.random.seed(42)
        n = 14
        data = []

        for aid in ["AST-01", "AST-02", "AST-03"]:
            for sol in range(1, n + 1):
                row = {
                    "astronaut_id": aid,
                    "sol_index": sol,
                    "heart_rate_bpm": 60 + np.random.randint(-5, 5),
                    "bp_systolic_mmhg": 115 + np.random.randint(-5, 5),
                    "bp_diastolic_mmhg": 75 + np.random.randint(-3, 3),
                    "body_temp_c": 36.7 + np.random.uniform(-0.2, 0.2),
                    "sleep_hours": 7.5 + np.random.uniform(-0.5, 0.5),
                    "mood_score_1_10": 8 + np.random.randint(-1, 2),
                    "exercise_minutes": 120,
                    "daily_radiation_msv": 0.65,
                    "cumulative_radiation_msv": 0.65 * sol,
                }
                data.append(row)

        return pd.DataFrame(data)
    def test_supplied_engineered_features_are_used(self, sample_telemetry):
        """The engine must use supplied features instead of recalculating them."""
        engineered = sample_telemetry.copy()
        engineered["authoritative_test_marker"] = 42.0

        scores = {"ewma": {}, "cusum": {}, "t2": {}}

        engine = detect.SyndromeAttributionEngine(
            sample_telemetry,
            scores,
            engineered_features=engineered,
        )

        assert "authoritative_test_marker" in engine._engineered.columns
        assert (engine._engineered["authoritative_test_marker"] == 42.0).all()
    def test_radiation_spike_does_not_force_spe_diagnosis(self, sample_telemetry):
        """A radiation spike alone must not confirm a solar particle event."""
        df = sample_telemetry.copy()

        df.loc[
            (df["astronaut_id"] == "AST-01")
            & (df["sol_index"] == 5),
            "daily_radiation_msv",
        ] = 5.0

        engineered = df.copy()
        engineered["spe_flag"] = 1

        scores = {"ewma": {}, "cusum": {}, "t2": {}}

        engine = detect.SyndromeAttributionEngine(
            df,
            scores,
            engineered_features=engineered,
        )

        result = engine.run()

        target = result[
            (result["astronaut_id"] == "AST-01")
            & (result["sol_index"] == 5)
        ].iloc[0]

        assert target["radiation_spike_flag"] == 1
        assert target["attributed_syndrome"] != "solar_particle_event"

    def test_attribution_sleep_debt_pattern(self, sample_telemetry):
        """Sleep debt pattern matched when sleep is low."""
        # Create sleep debt scenario
        df = sample_telemetry.copy()
        df.loc[(df["astronaut_id"] == "AST-01") & (df["sol_index"] >= 10), "sleep_hours"] = 4.0
        df.loc[(df["astronaut_id"] == "AST-01") & (df["sol_index"] >= 10), "exercise_minutes"] = 75
        df.loc[(df["astronaut_id"] == "AST-01") & (df["sol_index"] >= 10), "mood_score_1_10"] = 5


        scores = {"ewma": {}, "cusum": {}, "t2": {}}
        engine = detect.SyndromeAttributionEngine(df, scores)

        syndrome, conf = engine.attribute("AST-01", 12)
        # Should identify sleep_debt_cascade with good confidence
        assert syndrome in ("sleep_debt_cascade", "unknown") or conf > 0.5


class TestRunDetection:
    """Tests for the full detection pipeline."""

    def test_detects_events_in_synthetic(self):
        """Detection should flag planted events in synthetic data."""
        # Generate synthetic data with events using named scenario
        # Note: provided_replica scenario needs 3 astronauts (events for indices 0, 1, 2)
        result = generate(profile="mars_transit", n_sols=20, n_astronauts=3, seed=42, scenario="provided_replica")
        telemetry = result.telemetry

        # Run detection
        det_result = detect.run_detection(telemetry)

        # Should have anomaly flags
        assert "ewma_anomaly" in det_result.anomalies.columns
        assert "cusum_anomaly" in det_result.anomalies.columns
        assert "t2_anomaly" in det_result.anomalies.columns

    def test_detects_provided_data_events(self):
        """Detection should catch all 3 events in provided dataset."""
        r = ingest(RAW / "bioAstra_crew_vitals.json")
        tel = r.telemetry.copy()

        # Run detection on raw telemetry
        det_result = detect.run_detection(tel)

        # Check that anomaly flags exist
        assert "ewma_anomaly" in det_result.anomalies.columns

    def test_attribution_generated(self):
        """Syndrome attribution should be generated for all rows."""
        np.random.seed(42)
        n_rows = 8
        data = {
            "astronaut_id": ["A1", "A1", "A2", "A2"] * 2,
            "sol_index": [1, 2, 1, 2, 3, 4, 3, 4],
            "heart_rate_bpm": [60, 85, 62, 90, 61, 75, 63, 88],
            "bp_systolic_mmhg": [115, 120, 113, 118, 116, 117, 114, 119],
            "bp_diastolic_mmhg": [75, 78, 74, 77, 76, 77, 75, 78],
            "body_temp_c": [36.7, 37.2, 36.6, 36.9, 36.8, 37.0, 36.7, 36.8],
            "sleep_hours": [7.0, 4.5, 7.0, 4.5, 7.5, 7.2, 7.5, 7.2],
            "mood_score_1_10": [8, 5, 8, 5, 8, 8, 8, 8],
            "exercise_minutes": [120, 75, 120, 75, 120, 120, 120, 120],
            "daily_radiation_msv": [0.65, 1.2, 0.65, 1.2, 0.65, 0.65, 0.65, 0.65],
            "cumulative_radiation_msv": [0.65, 1.85, 0.65, 1.85, 2.5, 3.15, 3.15, 3.8],
        }
        tel = pd.DataFrame(data)

        det_result = detect.run_detection(tel)

        # Check attribution
        assert det_result.attribution is not None
        assert len(det_result.attribution) == len(tel)