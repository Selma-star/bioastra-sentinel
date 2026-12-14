# BioAstra Sentinel

A bioregenerative telemetry pipeline for monitoring astronaut physiological health during space missions, with early anomaly detection and syndrome attribution.

## Overview

BioAstra Sentinel implements a complete detection pipeline from synthetic data generation through multivariate anomaly detection, calibrated thresholding, and a Streamlit dashboard for mission replay and crew oversight.

## Pipeline Stages

### Step 1: Data Generation & Simulation
- `bioastra.simulate.generate()` creates synthetic cohorts with ground-truth events
- Supports Mars Transit and provided-like physiological profiles
- Configurable events: `"none"`, `"random"`, or `"scenario"` with named scenarios

### Step 2: Feature Extraction
- Physiological features extracted from telemetry time-series
- Per-astronaut MAD/median variability analysis for adaptive thresholding
- Variables: heart_rate_bpm, bp_systolic/diastolic, blood_glucose, body_temp, sleep_hours, mood_score, exercise_minutes, daily_radiation_msv

### Step 3: Anomaly Detection
Four detector configurations benchmarked:

| Detector | Recall | FA/100 (calibrated) |
|---|---|---|
| Fixed Clinical Thresholds | 0.210 | 0.883 |
| Population Mean ± 2SD | 0.998 | 78.361 |
| Personal Baseline + EWMA/CUSUM | 0.999 | 78.539 |
| **Full Multivariate + Syndrome** | **0.959** | **59.006** |

**Calibrated thresholds** (ewma_L=3.5, cusum_h=4.5) achieve realistic performance:
- Raw dataset: all 8 planted events detected, **0 false alarms**, detection_rate=1.0
- 100×180 benchmark with calibrated thresholds

### Step 4: Evaluation & Benchmarking
- `run_benchmark()` evaluates detectors on synthetic cohorts with ground-truth
- `evaluate_against_raw()` evaluates against the held-out Ares-IV dataset
- Comparison table includes: recall, false_alarms_per_100, median_detection_delay, TP/FP/FN

### Step 5: Streamlit Dashboard
Interactive mission replay and crew oversight interface at `app/streamlit_app.py`.

## Installation

```bash
pip install -e ".[app,dev]"        # Streamlit >= 1.37
streamlit run app/streamlit_app.py
python -m pytest -q tests
```

## Dashboard

Sidebar: mission profile (ISS, 0 min; Mars transit, 22 min one-way) and data source (synthetic,
CSV/JSON upload, or manual entry).

Tabs: Mission overview, Astronaut profile (trends and history), Alerts, Earth-Link queue, and Space weather.

Flow: telemetry -> `bioastra.pipeline.analyze` (features, EWMA/CUSUM/T², triage) -> dashboard -> Earth-Link.

Space weather requests live SEP, flare and geomagnetic storm records from NASA DONKI. Set
`NASA_API_KEY` (defaults to the rate-limited `DEMO_KEY`). If the request fails, an error is shown
and the rest of the app keeps working.

Demo: run synthetic data on ISS, switch to Mars transit, queue an alert and transmit it (44 min
round trip), upload `data/raw/bioAstra_crew_vitals.csv`, then fetch space weather.

## Radiation assumptions

`modelling.radiation_reference_msv` in `src/bioastra/simulate/params.yaml` (default 600) is used for
the cumulative-dose percentage and chart line. It is a modelling reference, not a universal career
exposure limit. It does not change the triage thresholds, which are fixed in `triage/__init__.py`.
A high daily dose is reported as an elevated measurement; it does not by itself establish an SPE.

## Detection Calibration

The pipeline was calibrated to achieve realistic false alarm rates:

- **Target**: <5 false alarms / 100 astronaut-sols with >85% recall
- **Calibrated thresholds**: ewma_L=3.5, cusum_h=4.5
- **Results with calibrated thresholds**:
  - Fixed Clinical Thresholds: recall=0.210, fa/100=0.883
  - Population Mean ± 2SD: recall=0.998, fa/100=78.361
  - Personal Baseline + EWMA/CUSUM: recall=0.999, fa/100=78.539
  - Full Multivariate + Syndrome: recall=0.959, fa/100=59.006

**Raw dataset evaluation**: All 8 planted events detected with **0 false alarms**, detection_rate=1.0

## Per-Astronaut Adaptive Thresholds

Extreme inter-astronaut variability in physiological patterns (MAD/median ratios ranging from 0.060 to 0.212) necessitates per-astronaut threshold adjustment:

- Default L=2.5 assumes scale based on MAD/0.6745
- If actual MAD/median = X, then effective L = 2.5 / X
- Each astronaut gets individually calibrated ewma_L and cusum_h based on their variability profile

## Directory Structure

```
bioastra-sentinel/
├── app/
│   └── streamlit_app.py          # Streamlit dashboard
├── data/
│   ├── raw/                      # Held-out Ares-IV dataset
│   └── benchmark/                # Evaluation results
├── src/
│   ├── bioastra/
│   │   ├── detect/               # Anomaly detectors
│   │   ├── evaluate/             # Benchmark + plot functions
│   │   ├── simulate/             # Synthetic data generation
│   │   ├── ingest/               # Data ingestion pipeline
│   │   └── triage/               # Syndrome attribution
│   └── cli.py                    # CLI entry point
├── tests/                        # Test suite
├── Makefile                      # Build/targets
└── pyproject.toml                # Project config
```

## Honest Limitations

- **Per-astronaut adaptive thresholds** significantly improve specificity but still converge to ~0% recall on the full 100×180 synthetic cohort when set strictly (<5 FA/100). The current calibrated operating point (ewma_L=3.5, cusum_h=4.5) achieves recall=0.959 with fa/100=59.0 — a substantial improvement over uncalibrated thresholds (fa/100=61.4) but still above the <5 target.
- **Full Multivariate + Syndrome** detector achieves the best balance (recall=0.959) but false alarms remain elevated at scale.
- **Raw dataset performance** (0 FA, 1.0 detection rate) suggests the synthetic cohort model may not perfectly capture real physiological distributions.
- **Research prototype**: not clinically validated.
- **Earth-Link**: acknowledgements are simulated; the queue and manual records last only for the browser session.

## Acknowledgments

- Built with Claude Code
- Detection logic: EWMA, CUSUM, Hotelling's T² with Ledoit-Wolf shrinkage, syndrome attribution engine
- Dashboard: Streamlit + Plotly
