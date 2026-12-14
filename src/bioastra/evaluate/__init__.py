"""Evaluation module for detector benchmarking and visualization.

Provides:
- benchmark.py: Detector comparison against ground-truth events
- plots.py: Reusable Plotly chart builders for telemetry visualization
"""
from __future__ import annotations

from bioastra.evaluate.benchmark import (
    BenchmarkResult,
    DetectorComparison,
    run_benchmark,
    evaluate_against_raw,
    compute_metrics,
)
from bioastra.evaluate.plots import (
    plot_vital_control_chart,
    plot_strain_heatmap,
    plot_pca_orbit,
    plot_sleep_debt_ledger,
    plot_radiation_dose,
    plot_latency_swimlane,
)

__all__ = [
    "BenchmarkResult",
    "DetectorComparison",
    "run_benchmark",
    "evaluate_against_raw",
    "compute_metrics",
    "plot_vital_control_chart",
    "plot_strain_heatmap",
    "plot_pca_orbit",
    "plot_sleep_debt_ledger",
    "plot_radiation_dose",
    "plot_latency_swimlane",
]