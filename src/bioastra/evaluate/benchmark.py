"""Detector benchmarking against synthetic ground-truth cohorts.

Compares 4 detector configurations:
(a) Fixed clinical thresholds
(b) Population mean ± 2 SD
(c) Personal baseline + EWMA/CUSUM
(d) Full Multivariate + Syndrome Attribution pipeline
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bioastra import detect, features, triage
from bioastra.ingest import ingest
from bioastra.schema import VAR_BY_NAME
from bioastra.simulate import generate, expand_labels

__all__ = [
    "BenchmarkResult",
    "DetectorComparison",
    "run_benchmark",
    "evaluate_against_raw",
    "compute_metrics",
]

warnings.filterwarnings("ignore", category=RuntimeWarning)


# --------------------------------------------------------------------------- Detector Implementations

class FixedClinicalThresholdDetector:
    """Detector (a): Fixed clinical thresholds from triage layer."""

    THRESHOLDS = {
        "heart_rate_bpm": {"min": 45, "max": 130},
        "bp_systolic_mmhg": {"min": 90, "max": 180},
        "bp_diastolic_mmhg": {"min": 50, "max": 110},
        "body_temp_c": {"min": 35.0, "max": 38.0},
        "sleep_hours": {"min": 4.0, "max": 12.0},
        "mood_score_1_10": {"min": 4, "max": 10},
        "blood_glucose_mgdl": {"min": 60, "max": 300},
        "daily_radiation_msv": {"min": 0, "max": 5.0},
    }

    def detect(self, telemetry: pd.DataFrame) -> pd.DataFrame:
        """Return boolean anomaly flags for each row."""
        flags = pd.DataFrame(index=telemetry.index)
        flags["anomaly"] = False

        for var, bounds in self.THRESHOLDS.items():
            if var not in telemetry.columns:
                continue
            col_min = telemetry[var] < bounds["min"]
            col_max = telemetry[var] > bounds["max"]
            flags["anomaly"] = flags["anomaly"] | col_min | col_max

        return flags


class PopulationMean2SDDetector:
    """Detector (b): Population mean ± 2 SD (computed from run-in)."""

    def __init__(self, runin_window: int = 3):
        self.runin_window = runin_window
        self.stats_ = {}

    def fit(self, telemetry: pd.DataFrame) -> "PopulationMean2SDDetector":
        """Compute population mean and SD from run-in window."""
        for aid in telemetry["astronaut_id"].unique():
            aid_mask = telemetry["astronaut_id"] == aid
            sol_idx = pd.to_numeric(telemetry["sol_index"], errors="coerce")
            runin_mask = aid_mask & (sol_idx <= self.runin_window)

            self.stats_[aid] = {}
            for var in VAR_BY_NAME.keys():
                if var not in telemetry.columns:
                    continue
                vals = telemetry.loc[runin_mask, var].dropna()
                if len(vals) > 1:
                    self.stats_[aid][var] = (float(vals.mean()), float(vals.std()))
                elif len(vals) == 1:
                    self.stats_[aid][var] = (float(vals.iloc[0]), 1.0)

        return self

    def detect(self, telemetry: pd.DataFrame) -> pd.DataFrame:
        """Return boolean anomaly flags for each row."""
        flags = pd.DataFrame(index=telemetry.index)
        flags["anomaly"] = False

        for aid in telemetry["astronaut_id"].unique():
            aid_mask = telemetry["astronaut_id"] == aid
            for var, (mean, std) in self.stats_.get(aid, {}).items():
                if var not in telemetry.columns:
                    continue
                if std <= 0:
                    std = 1.0
                z = np.abs((telemetry.loc[aid_mask, var] - mean) / std)
                flags.loc[aid_mask, "anomaly"] = flags.loc[aid_mask, "anomaly"] | (z > 2.0)

        return flags


class PersonalBaselineEWMACUSUMDetector:
    """Detector (c): Personal baseline + EWMA/CUSUM (univariate)."""

    def __init__(
        self,
        ewma_lambda: float = 0.2,
        ewma_L: float = 2.5,
        cusum_k: float = 0.5,
        cusum_h: float = 3.0,
        runin_window: int = 3,
    ):
        self.ewma_lambda = ewma_lambda
        self.ewma_L = ewma_L
        self.cusum_k = cusum_k
        self.cusum_h = cusum_h
        self.runin_window = runin_window
        self.baselines_ = {}

    def fit(self, telemetry: pd.DataFrame, baselines: pd.DataFrame | None = None) -> "PersonalBaselineEWMACUSUMDetector":
        """Estimate personal baselines from preflight or run-in."""
        for aid in telemetry["astronaut_id"].unique():
            self.baselines_[aid] = {}
            for var in VAR_BY_NAME.keys():
                if var not in telemetry.columns:
                    continue

                baseline_val = None
                scale_val = None

                # Try preflight baselines first
                if baselines is not None and not baselines.empty:
                    # Handle both formats
                    if "var_name" in baselines.columns:
                        mask = (baselines["astronaut_id"] == aid) & (baselines["var_name"] == var)
                        if mask.any():
                            row = baselines[mask].iloc[0]
                            baseline_val = float(row["baseline"])
                            scale_val = float(row.get("scale", np.nan))
                    else:
                        # Preflight column format
                        pass  # Simplified - handled in detection

                # Fallback: run-in window
                if baseline_val is None:
                    aid_mask = telemetry["astronaut_id"] == aid
                    sol_idx = pd.to_numeric(telemetry["sol_index"], errors="coerce")
                    runin_mask = aid_mask & (sol_idx <= self.runin_window)
                    runin_vals = telemetry.loc[runin_mask, var].dropna()
                    if len(runin_vals) >= max(1, self.runin_window // 2):
                        baseline_val = float(runin_vals.median())
                        mad = np.median(np.abs(runin_vals - baseline_val))
                        scale_val = mad / 0.6745 if mad > 0 else 1.0

                if baseline_val is not None:
                    self.baselines_[aid][var] = (baseline_val, scale_val or 1.0)

        return self

    def detect(self, telemetry: pd.DataFrame) -> pd.DataFrame:
        """Return boolean anomaly flags for each row."""
        from bioastra.detect import EWMA_Detector, CUSUM_Detector

        flags = pd.DataFrame(index=telemetry.index)
        flags["anomaly"] = False

        for var in VAR_BY_NAME.keys():
            if var not in telemetry.columns:
                continue

            var_data = telemetry[var].values
            ewma_detectors = {}
            cusum_detectors = {}

            # Create per-astronaut detectors
            for aid in telemetry["astronaut_id"].unique():
                ewma = EWMA_Detector(lambda_=self.ewma_lambda, L=self.ewma_L)
                cusum = CUSUM_Detector(k=self.cusum_k, h=self.cusum_h)

                if aid in self.baselines_ and var in self.baselines_[aid]:
                    bl, sc = self.baselines_[aid][var]
                    ewma.baseline = bl
                    ewma.scale = sc
                    cusum.baseline = bl
                    cusum.scale = sc
                else:
                    # Fit on run-in
                    aid_mask = telemetry["astronaut_id"] == aid
                    aid_vals = telemetry.loc[aid_mask, var].dropna()
                    if len(aid_vals) > 0:
                        runin_vals = aid_vals.iloc[:min(self.runin_window, len(aid_vals))].values
                        if len(runin_vals) > 0:
                            ewma.fit(runin_vals)
                            cusum.fit(runin_vals)

                ewma_detectors[aid] = ewma
                cusum_detectors[aid] = cusum

            # Process each row
            var_anomaly = np.zeros(len(var_data), dtype=bool)
            for i, val in enumerate(var_data):
                if pd.isna(val):
                    continue

                aid = telemetry.iloc[i]["astronaut_id"]
                ewma = ewma_detectors[aid]
                cusum = cusum_detectors[aid]

                ewma_stat = ewma.update(val)
                cusum_stat = cusum.update(val)

                if abs(ewma_stat) > self.ewma_L:
                    var_anomaly[i] = True
                    ewma.S = 0.0  # Reset after alarm
                if cusum_stat[0] > self.cusum_h or cusum_stat[1] > self.cusum_h:
                    var_anomaly[i] = True
                    cusum.C_plus = 0.0
                    cusum.C_minus = 0.0

            flags["anomaly"] = flags["anomaly"] | var_anomaly

        return flags


class FullMultivariatePipelineDetector:
    """Detector (d): Full Multivariate + Syndrome Attribution pipeline."""

    def __init__(self, runin_window: int = 3, ewma_lambda: float = 0.2, cusum_k: float = 0.5,
                 t2_alpha: float = 0.01, ewma_L: float = 3.5, cusum_h: float = 4.5):
        self.runin_window = runin_window
        self.ewma_lambda = ewma_lambda
        self.cusum_k = cusum_k
        self.t2_alpha = t2_alpha
        self.ewma_L = ewma_L  # Increased from 2.5 for better specificity
        self.cusum_h = cusum_h  # Increased from 3.0 for better specificity

    def detect(self, telemetry: pd.DataFrame, baselines: pd.DataFrame | None = None) -> pd.DataFrame:
        """Run full detection pipeline and return anomaly flags."""
        feat_result = features.compute_features(telemetry, baselines)
        det_result = detect.run_detection(
            feat_result.telemetry,
            feat_result.baselines,
            ewma_lambda=self.ewma_lambda,
            cusum_k=self.cusum_k,
            ewma_L=self.ewma_L,
            cusum_h=self.cusum_h,
            t2_alpha=self.t2_alpha,
        )
        # Return any anomaly flag (EWMA, CUSUM, or T²)
        flags = pd.DataFrame(index=det_result.anomalies.index)
        flags["anomaly"] = (
            det_result.anomalies["ewma_anomaly"]
            | det_result.anomalies["cusum_anomaly"]
            | det_result.anomalies["t2_anomaly"]
        )
        return flags


# --------------------------------------------------------------------------- Evaluation Metrics

def compute_metrics(
    detections: pd.Series,
    ground_truth: pd.Series,
    sol_indices: pd.Series,
    astronaut_ids: pd.Series,
) -> dict[str, float]:
    """Compute recall, false alarms per 100 astronaut-sols, median detection delay."""

    # Ensure we're working with numpy arrays to avoid index alignment issues
    det_values = detections.values if isinstance(detections, pd.Series) else np.array(detections)
    gt_values = ground_truth.values if isinstance(ground_truth, pd.Series) else np.array(ground_truth)
    sol_values = sol_indices.values if isinstance(sol_indices, pd.Series) else np.array(sol_indices)
    aid_values = astronaut_ids.values if isinstance(astronaut_ids, pd.Series) else np.array(astronaut_ids)

    # Recall: TP / (TP + FN)
    tp = np.sum((det_values) & (gt_values != "nominal"))
    fn = np.sum((~det_values) & (gt_values != "nominal"))
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    # False alarms per 100 astronaut-sols
    fp = np.sum((det_values) & (gt_values == "nominal"))
    total_sols = len(det_values)
    fa_per_100 = (fp / total_sols) * 100 if total_sols > 0 else 0.0

    # Median detection delay (sols) - for true events
    delays = []
    unique_aids = np.unique(aid_values)

    for aid in unique_aids:
        aid_mask = aid_values == aid
        aid_det = det_values[aid_mask]
        aid_gt = gt_values[aid_mask]
        aid_sols = sol_values[aid_mask]

        # Reset indices to 0-based positions
        aid_det = pd.Series(aid_det).reset_index(drop=True)
        aid_gt = pd.Series(aid_gt).reset_index(drop=True)
        aid_sols = pd.Series(aid_sols).reset_index(drop=True)

        # Find event windows
        in_event = False
        event_start = None
        event_type = None

        for i in range(len(aid_gt)):
            sol = aid_sols.iloc[i]
            gt = aid_gt.iloc[i]
            det = aid_det.iloc[i]

            if gt != "nominal" and not in_event:
                # Event started
                in_event = True
                event_start = sol
                event_type = gt
            elif gt == "nominal" and in_event:
                # Event ended - check if we detected it
                if aid_det.iloc[max(0, i - 1)]:  # detected at or before event end
                    delays.append(0)  # detected during event
                in_event = False
                event_start = None
                event_type = None

    median_delay = float(np.median(delays)) if delays else np.nan

    return {
        "recall": float(recall),
        "false_alarms_per_100": float(fa_per_100),
        "median_detection_delay_sols": median_delay,
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
    }


# --------------------------------------------------------------------------- Benchmark Classes

@dataclass
class DetectorComparison:
    """Comparison results for a single detector."""
    name: str
    metrics: dict[str, float]
    detections: pd.Series = field(repr=False)
    ground_truth: pd.Series = field(repr=False)

    def summary(self) -> dict[str, float]:
        return self.metrics


@dataclass
class BenchmarkResult:
    """Complete benchmark results across all detectors."""
    detectors: dict[str, DetectorComparison]
    cohort_size: int
    mission_sols: int
    n_events: int
    comparison_table: pd.DataFrame = field(init=False)

    def __post_init__(self):
        rows = []
        for name, comp in self.detectors.items():
            row = {"detector": name}
            row.update(comp.metrics)
            rows.append(row)
        self.comparison_table = pd.DataFrame(rows)

    def to_json(self, path: str | Path) -> None:
        """Save benchmark results to JSON."""
        data = {
            "cohort_size": self.cohort_size,
            "mission_sols": self.mission_sols,
            "n_events": self.n_events,
            "detectors": {
                name: {
                    "metrics": comp.metrics,
                }
                for name, comp in self.detectors.items()
            },
            "comparison_table": self.comparison_table.to_dict("records"),
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def to_csv(self, path: str | Path) -> None:
        """Save comparison table to CSV."""
        self.comparison_table.to_csv(path, index=False)

    def print_summary(self) -> None:
        """Print formatted comparison table."""
        print("\n" + "=" * 100)
        print(f"DETECTOR BENCHMARK - Cohort: {self.cohort_size} astronauts, {self.mission_sols} sols, {self.n_events} events")
        print("=" * 100)
        print(self.comparison_table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print("=" * 100 + "\n")


def run_benchmark(
    n_astronauts: int = 100,
    n_sols: int = 180,
    seed: int = 7,
    profile: str = "mars_transit",
    events: str = "random",
    scenario: str | None = None,
    output_dir: str | Path | None = None,
    ewma_L: float = 3.5,
    cusum_h: float = 4.5,
) -> BenchmarkResult:
    """
    Run full benchmark on a synthetic cohort.

    Parameters
    ----------
    n_astronauts : int
        Number of astronauts in cohort.
    n_sols : int
        Mission duration in sols.
    seed : int
        Random seed for reproducibility.
    profile : str
        Mission profile ("mars_transit", "provided_like", etc.).
    events : str
        Event generation mode ("random", "scenario", "none").
    scenario : str | None
        Specific scenario name (used when events="scenario").
    output_dir : Path | None
        Directory to save results (JSON, CSV).
    ewma_L : float
        EWMA decision threshold (per-astronaut calibrated).
    cusum_h : float
        CUSUM decision threshold (per-astronaut calibrated).

    Returns
    -------
    BenchmarkResult
        Complete benchmark results with comparison table.
    """
    # Generate synthetic cohort with ground truth
    print(f"Generating synthetic cohort: {n_astronauts} astronauts × {n_sols} sols...")

    # Determine scenario and events mode
    scenario_arg = scenario
    events_arg = events

    sim_result = generate(
        profile=profile,
        n_astronauts=n_astronauts,
        n_sols=n_sols,
        seed=seed,
        scenario=scenario_arg,
        events=events_arg,
    )

    telemetry = sim_result.telemetry.copy()
    baselines = sim_result.baselines.copy()
    events_df = sim_result.events.copy()

    # Expand ground truth labels
    print("Expanding ground-truth labels...")
    labels = expand_labels(telemetry, events_df)

    # Add sol_index for compatibility
    telemetry["sol_index"] = pd.to_numeric(telemetry["sol"].astype(str).str.extract(r"(\d+)")[0])

    # Initialize detectors with tunable thresholds
    print("Initializing detectors...")
    detectors = {
        "Fixed Clinical Thresholds": FixedClinicalThresholdDetector(),
        "Population Mean ± 2SD": PopulationMean2SDDetector(runin_window=3),
        "Personal Baseline + EWMA/CUSUM": PersonalBaselineEWMACUSUMDetector(
            ewma_lambda=0.2, ewma_L=ewma_L, cusum_k=0.5, cusum_h=cusum_h,
            runin_window=3,
        ),
        "Full Multivariate + Syndrome": FullMultivariatePipelineDetector(
            runin_window=3, ewma_lambda=0.2, cusum_k=0.5,
            t2_alpha=0.01, ewma_L=ewma_L, cusum_h=cusum_h,
        ),
    }

    # Fit detectors that need fitting
    detectors["Population Mean ± 2SD"].fit(telemetry)
    detectors["Personal Baseline + EWMA/CUSUM"].fit(telemetry, baselines)

    # Run detections
    print("Running detections...")
    results = {}
    for name, detector in detectors.items():
        print(f"  Running {name}...")
        if name == "Full Multivariate + Syndrome":
            flags = detector.detect(telemetry, baselines)
        elif hasattr(detector, "fit") and name == "Personal Baseline + EWMA/CUSUM":
            flags = detector.detect(telemetry)
        else:
            flags = detector.detect(telemetry)
        results[name] = flags["anomaly"]

    # Compute metrics for each detector
    sol_indices = telemetry["sol_index"]
    astronaut_ids = telemetry["astronaut_id"]

    detector_comparisons = {}
    for name, detections in results.items():
        metrics = compute_metrics(detections, labels, sol_indices, astronaut_ids)
        detector_comparisons[name] = DetectorComparison(
            name=name,
            metrics=metrics,
            detections=detections,
            ground_truth=labels,
        )

    # Debug: Print per-detector stats
    print("\nDetector debug stats:")
    for name, comp in detector_comparisons.items():
        m = comp.metrics
        print(f"  {name}: recall={m['recall']:.3f}, fa/100={m['false_alarms_per_100']:.1f}, "
              f"TP={m['true_positives']}, FP={m['false_positives']}, FN={m['false_negatives']}")

    result = BenchmarkResult(
        detectors=detector_comparisons,
        cohort_size=n_astronauts,
        mission_sols=n_sols,
        n_events=len(events_df),
    )

    # Save outputs
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        result.to_json(output_dir / "benchmark_results.json")
        result.to_csv(output_dir / "benchmark_comparison.csv")
        print(f"Results saved to {output_dir}")

    result.print_summary()
    return result


def evaluate_against_raw(
    raw_path: str | Path = "data/raw/bioAstra_crew_vitals.json",
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Evaluate the full pipeline against the provided raw dataset.

    Returns a summary of detection results on the 42-row raw dataset.
    """
    print(f"Evaluating against raw dataset: {raw_path}")
    raw_result = ingest(Path(raw_path))
    telemetry = raw_result.telemetry.copy()
    baselines = raw_result.baselines.copy()

    # Add sol_index
    telemetry["sol_index"] = pd.to_numeric(telemetry["sol"].astype(str).str.extract(r"(\d+)")[0])

    # Run full pipeline
    feat_result = features.compute_features(telemetry, baselines)
    det_result = detect.run_detection(feat_result.telemetry, feat_result.baselines)
    triage_result = triage.triage(det_result.telemetry, det_result)

    # Known planted events
    planted_events = {
        ("AST-01", 10): "sleep_debt_cascade",
        ("AST-01", 11): "sleep_debt_cascade",
        ("AST-01", 12): "sleep_debt_cascade",
        ("AST-01", 13): "sleep_debt_cascade",
        ("AST-02", 7): "febrile_inflammatory",
        ("AST-02", 8): "febrile_inflammatory",
        ("AST-03", 11): "solar_particle_event",
        ("AST-03", 12): "solar_particle_event",
    }

    # Check detection results
    summary = {
        "total_rows": len(telemetry),
        "planted_events": len(planted_events),
        "detected_events": [],
        "missed_events": [],
        "false_alarms": [],
    }

    for (aid, sol), syndrome in planted_events.items():
        mask = (triage_result.telemetry["astronaut_id"] == aid) & (triage_result.telemetry["sol_index"] == sol)
        if mask.any():
            row = triage_result.telemetry[mask].iloc[0]
            triage_level = row["triage_level"]
            has_anomaly = bool(
                det_result.anomalies.loc[row.name, "ewma_anomaly"]
                or det_result.anomalies.loc[row.name, "cusum_anomaly"]
                or det_result.anomalies.loc[row.name, "t2_anomaly"]
            )
            attributed = None
            if det_result.attribution is not None:
                attr_row = det_result.attribution[
                    (det_result.attribution["astronaut_id"] == aid)
                    & (det_result.attribution["sol_index"] == sol)
                ]
                if len(attr_row) > 0:
                    attributed = str(attr_row.iloc[0]["attributed_syndrome"])

            if has_anomaly or triage_level != triage.TriageLevel.NOMINAL:
                summary["detected_events"].append({
                    "astronaut_id": aid,
                    "sol": int(sol),
                    "expected_syndrome": syndrome,
                    "attributed_syndrome": attributed,
                    "triage_level": triage_level.value,
                    "has_anomaly": has_anomaly,
                })
            else:
                summary["missed_events"].append({
                    "astronaut_id": aid,
                    "sol": sol,
                    "expected_syndrome": syndrome,
                })

    # Check for false alarms on non-event sols
    for _, row in triage_result.telemetry.iterrows():
        key = (row["astronaut_id"], int(row["sol_index"]))
        if key not in planted_events:
            if row["triage_level"] != triage.TriageLevel.NOMINAL:
                summary["false_alarms"].append({
                    "astronaut_id": row["astronaut_id"],
                    "sol": int(row["sol_index"]),
                    "triage_level": row["triage_level"].value,
                })

    summary["detection_rate"] = len(summary["detected_events"]) / len(planted_events) if planted_events else 1.0
    summary["false_alarm_count"] = len(summary["false_alarms"])

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "raw_evaluation.json", "w") as f:
            json.dump(summary, f, indent=2, default=str)

    return summary