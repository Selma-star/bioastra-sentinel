"""Tests for the evaluate module."""
from pathlib import Path
import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from bioastra import evaluate
from bioastra.simulate import generate, expand_labels

RAW = Path(__file__).parent.parent / "data" / "raw"

# Check for optional dependencies
plotly = "plotly" if importlib.util.find_spec("plotly") else None
sklearn = "sklearn" if importlib.util.find_spec("sklearn") else None


@pytest.mark.skipif(plotly is None, reason="plotly not installed")
class TestPlotFunctions:
    """Tests for plot builder functions."""

    def test_plot_vital_control_chart_returns_dict(self):
        """plot_vital_control_chart should return a plotly figure dict."""
        np.random.seed(42)

        telemetry = pd.DataFrame({
            "astronaut_id": ["A1"] * 10,
            "sol_index": list(range(1, 11)),
            "heart_rate_bpm": np.random.normal(70, 5, 10),
            "body_temp_c": np.random.normal(37.0, 0.2, 10),
        })

        fig = evaluate.plot_vital_control_chart(
            telemetry=telemetry,
            vital="heart_rate_bpm",
            astronaut_id="A1",
        )

        assert isinstance(fig, dict)
        assert "data" in fig
        assert "layout" in fig

    def test_plot_strain_heatmap_returns_dict(self):
        """plot_strain_heatmap should return a plotly figure dict."""
        np.random.seed(42)

        telemetry = pd.DataFrame({
            "astronaut_id": ["A1", "A2", "A1", "A2"],
            "sol_index": [1, 1, 2, 2],
            "cv_strain_score": [0.1, 0.2, 0.3, 0.1],
            "sleep_strain_score": [0.5, 0.3, 0.2, 0.4],
            "thermo_strain_score": [0.1, 0.1, 0.2, 0.1],
            "rad_strain_score": [0.05, 0.06, 0.07, 0.05],
            "behavioral_strain_score": [0.2, 0.3, 0.2, 0.3],
        })

        fig = evaluate.plot_strain_heatmap(telemetry=telemetry)

        assert isinstance(fig, dict)
        assert "data" in fig
        assert "layout" in fig

    def test_plot_pca_orbit_returns_dict(self):
        """plot_pca_orbit should return a plotly figure dict."""
        np.random.seed(42)

        telemetry = pd.DataFrame({
            "astronaut_id": ["A1", "A1", "A1", "A2", "A2", "A2"],
            "sol_index": [1, 2, 3, 1, 2, 3],
            "heart_rate_bpm": np.random.normal(70, 5, 6),
            "bp_systolic_mmhg": np.random.normal(120, 10, 6),
            "bp_diastolic_mmhg": np.random.normal(75, 5, 6),
            "body_temp_c": np.random.normal(37.0, 0.2, 6),
            "sleep_hours": np.random.normal(8, 1, 6),
            "mood_score_1_10": np.random.normal(7, 1, 6),
            "exercise_minutes": np.random.normal(120, 30, 6),
        })

        fig = evaluate.plot_pca_orbit(telemetry=telemetry, n_components=2)

        assert isinstance(fig, dict)
        assert "data" in fig
        assert "layout" in fig

    def test_plot_sleep_debt_ledger_returns_dict(self):
        """plot_sleep_debt_ledger should return a plotly figure dict."""
        telemetry = pd.DataFrame({
            "astronaut_id": ["A1", "A1", "A2", "A2"],
            "sol_index": [1, 2, 1, 2],
            "sleep_hours": [8, 6, 7, 7.5],  # A1 has sleep debt
        })

        fig = evaluate.plot_sleep_debt_ledger(telemetry=telemetry)

        assert isinstance(fig, dict)
        assert "data" in fig
        assert "layout" in fig

    def test_plot_radiation_dose_returns_dict(self):
        """plot_radiation_dose should return a plotly figure dict."""
        telemetry = pd.DataFrame({
            "astronaut_id": ["A1", "A1", "A2", "A2"],
            "sol_index": [1, 2, 1, 2],
            "cumulative_radiation_msv": [0.65, 1.3, 0.65, 1.0],
            "daily_radiation_msv": [0.65, 0.65, 0.65, 0.35],
        })

        fig = evaluate.plot_radiation_dose(telemetry=telemetry)

        assert isinstance(fig, dict)
        assert "data" in fig
        assert "layout" in fig

    def test_plot_latency_swimlane_returns_dict(self):
        """plot_latency_swimlane should return a plotly figure dict."""
        telemetry = pd.DataFrame({
            "sol_index": [1, 2, 3],
        })

        fig = evaluate.plot_latency_swimlane(
            telemetry=telemetry,
            one_way_light_delay_min=180.0,
        )

        assert isinstance(fig, dict)
        assert "data" in fig
        assert "layout" in fig


class TestBenchmark:
    """Tests for benchmark.py module."""

    def test_benchmark_runs_successfully(self, tmp_path):
        """Verify benchmark produces valid output with small cohort."""
        # Generate simple synthetic cohort
        np.random.seed(42)
        n_astronauts = 5
        n_sols = 10

        result = generate(
            profile="mars_transit",
            n_astronauts=n_astronauts,
            n_sols=n_sols,
            seed=42,
            events="none",
        )

        telemetry = result.telemetry.copy()
        labels = expand_labels(telemetry, result.events)

        # Add sol_index
        telemetry["sol_index"] = pd.to_numeric(
            telemetry["sol"].astype(str).str.extract(r"(\d+)")[0]
        )

        # Compute metrics manually
        detections = pd.Series([False] * len(telemetry))
        ground_truth = pd.Series(labels)
        sol_indices = telemetry["sol_index"]
        astronaut_ids = telemetry["astronaut_id"]

        metrics = evaluate.compute_metrics(
            detections, ground_truth, sol_indices, astronaut_ids
        )

        # Verify metrics structure
        assert "recall" in metrics
        assert "false_alarms_per_100" in metrics
        assert "median_detection_delay_sols" in metrics

    def test_compute_metrics_recall(self):
        """Recall should be TP / (TP + FN)."""
        detections = pd.Series([True, False, True, False])
        ground_truth = pd.Series(
            ["event", "event", "event", "event"], dtype=object
        )
        sol_indices = pd.Series([1, 2, 3, 4])
        astronaut_ids = pd.Series(["A1", "A1", "A2", "A2"])

        metrics = evaluate.compute_metrics(detections, ground_truth, sol_indices, astronaut_ids)
        # TP=2, FN=2, recall=0.5
        assert metrics["recall"] == 0.5

    def test_compute_metrics_false_alarms(self):
        """False alarms per 100 astronaut-sols should be computed correctly."""
        n = 100
        detections = pd.Series([True] + [False] * (n - 1))  # 1 detection
        ground_truth = pd.Series(["nominal"] * n)  # all nominal

        sol_indices = pd.Series(range(1, n + 1))
        astronaut_ids = pd.Series(["A1"] * n)

        metrics = evaluate.compute_metrics(detections, ground_truth, sol_indices, astronaut_ids)
        # FP=1, total=100, FA per 100 = 1.0
        assert metrics["false_alarms_per_100"] == 1.0

    def test_compute_metrics_no_events(self):
        """Metrics should return 0 for recall when no events in ground truth."""
        detections = pd.Series([True, False, True])
        ground_truth = pd.Series(["nominal", "nominal", "nominal"], dtype=object)
        sol_indices = pd.Series([1, 2, 3])
        astronaut_ids = pd.Series(["A1", "A1", "A1"])

        metrics = evaluate.compute_metrics(detections, ground_truth, sol_indices, astronaut_ids)
        # TP=0, FN=0, recall should be 0 (division by zero case)
        assert metrics["recall"] == 0.0


class TestEvaluateAgainstRaw:
    """Tests for evaluate_against_raw function."""

    def test_evaluate_against_raw_detects_planted_events(self):
        """Evaluation against raw dataset should detect planted events."""
        summary = evaluate.evaluate_against_raw(
            raw_path=RAW / "bioAstra_crew_vitals.json"
        )

        # Check structure
        assert "total_rows" in summary
        assert "planted_events" in summary
        assert "detected_events" in summary
        assert "false_alarms" in summary
        assert "detection_rate" in summary

        # Should detect all 8 planted events with 0 false alarms
        assert summary["detected_events"]  # Should have detected events
        assert summary["detection_rate"] == 1.0  # All events detected
        assert summary["false_alarm_count"] == 0  # No false alarms


class TestDetectors:
    """Tests for detector classes in benchmark module."""

    def test_fixed_clinical_threshold_detector(self):
        """Fixed clinical threshold detector should flag out-of-range values."""
        import pandas as pd

        from bioastra.evaluate.benchmark import FixedClinicalThresholdDetector

        det = FixedClinicalThresholdDetector()

        # Normal data within thresholds
        telemetry = pd.DataFrame({
            "astronaut_id": ["A1", "A1", "A1"],
            "heart_rate_bpm": [70, 72, 68],
            "body_temp_c": [36.8, 37.0, 36.9],
        })

        flags = det.detect(telemetry)
        assert not flags["anomaly"].any()

        # Out-of-range data
        telemetry_bad = pd.DataFrame({
            "astronaut_id": ["A1", "A1", "A1"],
            "heart_rate_bpm": [70, 150, 68],  # 150 is above max (130)
            "body_temp_c": [36.8, 37.0, 36.9],
        })

        flags = det.detect(telemetry_bad)
        assert flags["anomaly"].any()  # Should have anomaly

    def test_population_mean_2sd_detector(self, tmp_path):
        """Population mean ± 2SD detector should use run-in window."""
        from bioastra.evaluate.benchmark import PopulationMean2SDDetector

        # Create data with known mean/std
        np.random.seed(42)
        normal_data = np.random.normal(70, 5, 10)  # mean=70, std=5
        outlier_data = np.concatenate([normal_data, [100]])  # add outlier

        telemetry = pd.DataFrame({
            "astronaut_id": ["A1"] * 11,
            "sol_index": list(range(1, 12)),
            "heart_rate_bpm": outlier_data,
        })

        det = PopulationMean2SDDetector(runin_window=3)
        det.fit(telemetry)

        # Check that stats were computed
        assert "A1" in det.stats_

        # Check that outlier is detected
        flags = det.detect(telemetry)
        # The last value (100) should be flagged
        assert flags["anomaly"].iloc[-1]  # Outlier should be detected


class TestFullMultivariatePipeline:
    """Tests for full multivariate pipeline detector."""

    def test_full_multivariate_detects_anomalies(self):
        """Full multivariate pipeline should detect anomalies in synthetic data."""
        np.random.seed(42)

        # Create telemetry with some anomalies
        n = 30
        telemetry = pd.DataFrame({
            "astronaut_id": ["A1"] * n,
            "sol_index": list(range(1, n + 1)),
            "heart_rate_bpm": np.concatenate([np.random.normal(70, 5, 25), np.random.normal(100, 5, 5)]),
            "bp_systolic_mmhg": np.random.normal(120, 10, n),
            "bp_diastolic_mmhg": np.random.normal(75, 5, n),
            "body_temp_c": np.random.normal(37.0, 0.2, n),
            "sleep_hours": np.random.normal(8, 1, n),
            "mood_score_1_10": np.random.normal(7, 1, n),
            "exercise_minutes": np.random.normal(120, 30, n),
            "daily_radiation_msv": np.random.normal(0.65, 0.1, n),
            "cumulative_radiation_msv": np.cumsum(np.random.normal(0.65, 0.1, n)),
        })

        from bioastra.evaluate.benchmark import FullMultivariatePipelineDetector

        det = FullMultivariatePipelineDetector(runin_window=3)
        flags = det.detect(telemetry)

        # Should return anomaly column
        assert "anomaly" in flags.columns
        # Should be boolean
        assert flags["anomaly"].dtype == bool


class TestBenchmarkResult:
    """Tests for BenchmarkResult dataclass."""

    def test_benchmark_result_comparison_table(self):
        """BenchmarkResult should create comparison table."""
        from bioastra.evaluate.benchmark import (
            BenchmarkResult,
            DetectorComparison,
        )

        detections = pd.Series([True, False, True])
        ground_truth = pd.Series(["nominal", "event", "event"], dtype=object)

        detectors = {
            "Test Detector": DetectorComparison(
                name="Test Detector",
                metrics={"recall": 0.95, "false_alarms_per_100": 0.5},
                detections=detections,
                ground_truth=ground_truth,
            ),
        }

        result = BenchmarkResult(
            detectors=detectors,
            cohort_size=10,
            mission_sols=20,
            n_events=2,
        )

        assert "detector" in result.comparison_table.columns
        assert "recall" in result.comparison_table.columns
        assert result.comparison_table.iloc[0]["detector"] == "Test Detector"

    def test_benchmark_result_to_csv(self, tmp_path):
        """BenchmarkResult should save to CSV."""
        from bioastra.evaluate.benchmark import (
            BenchmarkResult,
            DetectorComparison,
        )

        detections = pd.Series([True, False])
        ground_truth = pd.Series(["nominal", "event"], dtype=object)

        detectors = {
            "Test": DetectorComparison(
                name="Test",
                metrics={"recall": 0.9, "false_alarms_per_100": 1.0},
                detections=detections,
                ground_truth=ground_truth,
            ),
        }

        result = BenchmarkResult(
            detectors=detectors,
            cohort_size=5,
            mission_sols=10,
            n_events=1,
        )

        csv_path = tmp_path / "test_comparison.csv"
        result.to_csv(csv_path)

        assert csv_path.exists()

        df = pd.read_csv(csv_path)
        assert len(df) == 1
        assert df.iloc[0]["detector"] == "Test"

    def test_benchmark_result_to_json(self, tmp_path):
        """BenchmarkResult should save to JSON."""
        from bioastra.evaluate.benchmark import (
            BenchmarkResult,
            DetectorComparison,
        )

        detections = pd.Series([True, False])
        ground_truth = pd.Series(["nominal", "event"], dtype=object)

        detectors = {
            "Test": DetectorComparison(
                name="Test",
                metrics={"recall": 0.9, "false_alarms_per_100": 1.0},
                detections=detections,
                ground_truth=ground_truth,
            ),
        }

        result = BenchmarkResult(
            detectors=detectors,
            cohort_size=5,
            mission_sols=10,
            n_events=1,
        )

        json_path = tmp_path / "benchmark_results.json"
        result.to_json(json_path)

        assert json_path.exists()
        with open(json_path) as f:
            data = json.load(f)

        assert "cohort_size" in data
        assert "detectors" in data
        assert "comparison_table" in data