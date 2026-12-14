"""Tests for the triage module."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bioastra import comms, detect, features, triage
from bioastra.ingest import ingest
from bioastra.simulate import generate

RAW = Path(__file__).parent.parent / "data" / "raw"


@pytest.fixture
def raw_telemetry():
    """Load validated telemetry from the provided dataset."""
    r = ingest(RAW / "bioAstra_crew_vitals.json")
    return r.telemetry, r.baselines


class TestTriageLevel:
    """Tests for triage level enumeration."""

    def test_enum_values(self):
        """Triage levels have correct values."""
        assert triage.TriageLevel.NOMINAL.value == "Nominal"
        assert triage.TriageLevel.ADVISORY.value == "Advisory"
        assert triage.TriageLevel.CRITICAL.value == "Critical"


class TestClassifyRow:
    """Tests for row classification."""

    def test_normal_row_nominated(self):
        """Normal vital signs should be Nominal."""
        row = pd.Series({
            "body_temp_c": 36.7,
            "heart_rate_bpm": 65,
            "bp_systolic_mmhg": 115,
            "bp_diastolic_mmhg": 74,
            "sleep_hours": 7.5,
            "mood_score_1_10": 8,
            "daily_radiation_msv": 0.65,
            "cumulative_radiation_msv": 1.0,
        })

        result = triage._classify_row(row, {"ewma": False, "cusum": False, "t2": False})
        assert result == triage.TriageLevel.NOMINAL

    def test_fever_critical(self):
        """Fever should be Critical."""
        row = pd.Series({
            "body_temp_c": 38.5,
            "heart_rate_bpm": 70,
            "bp_systolic_mmhg": 115,
            "bp_diastolic_mmhg": 74,
            "sleep_hours": 7.5,
            "mood_score_1_10": 8,
            "daily_radiation_msv": 0.65,
            "cumulative_radiation_msv": 1.0,
        })

        result = triage._classify_row(row, {"ewma": False, "cusum": False, "t2": False})
        assert result == triage.TriageLevel.CRITICAL

    def test_severe_tachycardia_critical(self):
        """Severe tachycardia should be Critical."""
        row = pd.Series({
            "body_temp_c": 36.7,
            "heart_rate_bpm": 140,
            "bp_systolic_mmhg": 115,
            "bp_diastolic_mmhg": 74,
            "sleep_hours": 7.5,
            "mood_score_1_10": 8,
            "daily_radiation_msv": 0.65,
            "cumulative_radiation_msv": 1.0,
        })

        result = triage._classify_row(row, {"ewma": False, "cusum": False, "t2": False})
        assert result == triage.TriageLevel.CRITICAL

    def test_low_bp_critical(self):
        """Low blood pressure should be Critical."""
        row = pd.Series({
            "body_temp_c": 36.7,
            "heart_rate_bpm": 110,
            "bp_systolic_mmhg": 85,
            "bp_diastolic_mmhg": 50,
            "sleep_hours": 7.5,
            "mood_score_1_10": 8,
            "daily_radiation_msv": 0.65,
            "cumulative_radiation_msv": 1.0,
        })

        result = triage._classify_row(row, {"ewma": False, "cusum": False, "t2": False})
        assert result == triage.TriageLevel.CRITICAL

    def test_low_sleep_advisory(self):
        """Low sleep should be Advisory."""
        row = pd.Series({
            "body_temp_c": 36.7,
            "heart_rate_bpm": 65,
            "bp_systolic_mmhg": 115,
            "bp_diastolic_mmhg": 74,
            "sleep_hours": 3.5,
            "mood_score_1_10": 8,
            "daily_radiation_msv": 0.65,
            "cumulative_radiation_msv": 1.0,
        })

        result = triage._classify_row(row, {"ewma": False, "cusum": False, "t2": False})
        assert result == triage.TriageLevel.ADVISORY

    def test_low_mood_advisory(self):
        """Low mood should be Advisory."""
        row = pd.Series({
            "body_temp_c": 36.7,
            "heart_rate_bpm": 65,
            "bp_systolic_mmhg": 115,
            "bp_diastolic_mmhg": 74,
            "sleep_hours": 7.5,
            "mood_score_1_10": 3,
            "daily_radiation_msv": 0.65,
            "cumulative_radiation_msv": 1.0,
        })

        result = triage._classify_row(row, {"ewma": False, "cusum": False, "t2": False})
        assert result == triage.TriageLevel.ADVISORY

    def test_anomaly_flag_advisory(self):
        """Anomaly flag should trigger Advisory."""
        row = pd.Series({
            "body_temp_c": 36.7,
            "heart_rate_bpm": 65,
            "bp_systolic_mmhg": 115,
            "bp_diastolic_mmhg": 74,
            "sleep_hours": 7.5,
            "mood_score_1_10": 8,
            "daily_radiation_msv": 0.65,
            "cumulative_radiation_msv": 1.0,
        })

        result = triage._classify_row(row, {"ewma": True, "cusum": False, "t2": False})
        assert result == triage.TriageLevel.ADVISORY


class TestDiagnosticCard:
    """Tests for diagnostic card generation."""

    def test_sleep_debt_card(self):
        """Sleep debt diagnostic card generated."""
        row = pd.Series({
            "sleep_hours": 4.0,
            "heart_rate_bpm": 80,
            "body_temp_c": 36.7,
        })

        card = triage._generate_diagnostic(row, "sleep_debt_cascade", 0.85)
        assert card.syndrome == "sleep_debt_cascade"
        assert card.affected_var == "sleep_hours"
        assert card.confidence == 0.85

    def test_fever_card(self):
        """Fever diagnostic card generated."""
        row = pd.Series({
            "body_temp_c": 38.5,
            "heart_rate_bpm": 100,
            "bp_systolic_mmhg": 135,
        })

        card = triage._generate_diagnostic(row, "febrile_inflammatory", 0.9)
        assert card.syndrome == "febrile_inflammatory"
        assert card.affected_var == "body_temp_c"


class TestCountermeasureCard:
    """Tests for countermeasure card generation."""

    def test_sleep_debt_countermeasures(self):
        """Sleep debt gets appropriate countermeasures."""
        card = triage._generate_countermeasure(triage.TriageLevel.CRITICAL, "sleep_debt_cascade")
        assert card.action_type == "investigate"
        assert card.comms_priority == "high"

    def test_solar_particle_countermeasures(self):
        """SPE gets shelter protocol countermeasures."""
        card = triage._generate_countermeasure(triage.TriageLevel.CRITICAL, "solar_particle_event")
        assert card.action_type == "intervene"
        assert "shelter" in " ".join(card.immediate_actions).lower()

    def test_nominal_countermeasures(self):
        """Nominal status gets low priority monitoring."""
        card = triage._generate_countermeasure(triage.TriageLevel.NOMINAL, "unknown")
        assert card.action_type == "monitor"
        assert card.comms_priority == "low"


class TestTriage:
    """Integration tests for triage pipeline."""

    def test_triage_result_structure(self):
        """TriageResult has correct structure."""
        # Create sample telemetry
        tel = pd.DataFrame({
            "astronaut_id": ["A1", "A1", "A2", "A2"],
            "sol_index": [1, 2, 1, 2],
            "heart_rate_bpm": [65, 70, 62, 68],
            "bp_systolic_mmhg": [115, 117, 113, 119],
            "bp_diastolic_mmhg": [74, 76, 72, 78],
            "body_temp_c": [36.7, 36.8, 36.6, 36.7],
            "sleep_hours": [7.0, 7.5, 7.2, 7.4],
            "mood_score_1_10": [8, 8, 8, 8],
            "exercise_minutes": [120, 120, 120, 120],
            "daily_radiation_msv": [0.65, 0.65, 0.65, 0.65],
            "cumulative_radiation_msv": [0.65, 1.3, 0.65, 1.3],
            "ewma_anomaly": [False, False, False, False],
            "cusum_anomaly": [False, False, False, False],
            "t2_anomaly": [False, False, False, False],
        })

        # Create mock detection result
        mock_det = detect.DetectionResult(
            telemetry=tel,
            anomalies=pd.DataFrame({"ewma_anomaly": [False, False, False, False],
                                   "cusum_anomaly": [False, False, False, False],
                                   "t2_anomaly": [False, False, False, False]}),
            scores={},
            attribution=pd.DataFrame({"astronaut_id": ["A1", "A2"], "sol_index": [1, 1],
                                     "attributed_syndrome": ["unknown", "unknown"],
                                     "confidence": [0.5, 0.5]}),
        )

        result = triage.triage(tel, mock_det)

        assert isinstance(result, triage.TriageResult)
        assert all(result.levels == triage.TriageLevel.NOMINAL)
        assert len(result.diagnostics) == 4
        assert len(result.countermeasures) >= 1

    def test_triage_detects_fever_as_critical(self, raw_telemetry):
        """Triage should classify fever (temp >= 38C) as critical."""
        tel, baselines = raw_telemetry

        # Estimate baselines using features module
        feat_result = features.compute_features(tel, baselines)

        # Run detection with estimated baselines
        det_result = detect.run_detection(feat_result.telemetry, feat_result.baselines)

        result = triage.triage(det_result.telemetry, det_result)

        # Check that the actual fever day (sol 8, temp 38.2C) is critical
        fever_mask = (result.telemetry["astronaut_id"] == "AST-02") & \
                     (result.telemetry["body_temp_c"] >= 38.0)
        assert fever_mask.any(), "No fever found for AST-02"
        assert (result.levels[fever_mask] == triage.TriageLevel.CRITICAL).all()

        # Verify sol 8 is correctly critical (temp 38.2C)
        sol8_mask = (result.telemetry["astronaut_id"] == "AST-02") & \
                    (result.telemetry["sol_index"] == 8)
        assert (result.levels[sol8_mask] == triage.TriageLevel.CRITICAL).all()


class TestCommsQueue:
    """Tests for communications queue."""

    def test_enqueue_messages(self):
        """Messages can be enqueued with priority."""
        queue = comms.CommsQueue(bandwidth_kb_per_day=100.0)

        msg1 = queue.enqueue("MSG-001", "critical", {"test": "data1"})
        assert msg1.status == comms.QueueStatus.QUEUED
        assert len(queue.messages) == 1

    def test_priority_ordering(self):
        """Higher priority messages get queued first."""
        queue = comms.CommsQueue()

        queue.enqueue("MSG-001", "low", {"test": 1})
        queue.enqueue("MSG-002", "critical", {"test": 2})
        queue.enqueue("MSG-003", "high", {"test": 3})

        # Critical should be first in queue
        assert queue.queue_order[0] == "MSG-002"
        assert queue.queue_order[1] == "MSG-003"
        assert queue.queue_order[2] == "MSG-001"

    def test_status_update(self):
        """Message status can be updated."""
        queue = comms.CommsQueue()
        msg = queue.enqueue("MSG-001", "critical", {"test": 1})

        queue.update_status("MSG-001", comms.QueueStatus.IN_TRANSIT, countdown_sec=120)
        assert queue.messages["MSG-001"].status == comms.QueueStatus.IN_TRANSIT

    def test_get_countdown(self):
        """Countdown for in-transit messages."""
        queue = comms.CommsQueue()
        queue.enqueue("MSG-001", "critical", {"test": 1})
        queue.update_status("MSG-001", comms.QueueStatus.IN_TRANSIT, countdown_sec=120)

        countdown = queue.get_countdown("MSG-001", one_way_delay_sec=120)
        assert 0 <= countdown <= 120

    def test_get_pending_by_bandwidth(self):
        """Get messages that fit within bandwidth."""
        queue = comms.CommsQueue(bandwidth_kb_per_day=10.0)

        for i in range(3):
            queue.enqueue(f"MSG-00{i}", "high", {"data": "x" * 100})

        pending = queue.get_pending(max_bytes=5.0)
        assert len(pending) <= 3

    def test_queue_status_counts(self):
        """Status counts generated correctly."""
        queue = comms.CommsQueue()

        queue.enqueue("MSG-001", "critical", {"test": 1})
        queue.enqueue("MSG-002", "high", {"test": 2})

        queue.update_status("MSG-001", comms.QueueStatus.IN_TRANSIT)

        counts = queue.get_queue_status()
        assert counts["Queued"] == 1
        assert counts["In-Transit"] == 1
        assert counts["Acknowledged"] == 0


class TestOneWayLightDelay:
    """Tests for one-way light delay calculation."""

    def test_iss_leo_zero_delay(self):
        """ISS/LEO has near-zero delay."""
        delay = comms.one_way_light_delay(one_way_light_delay_min=0.0)
        assert delay == 0.0

    def test_mars_transit_delay(self):
        """Mars transit has 3-22 minute delay."""
        delay_5min = comms.one_way_light_delay(one_way_light_delay_min=5.0)
        assert delay_5min == 300.0  # 5 minutes = 300 seconds

        delay_15min = comms.one_way_light_delay(one_way_light_delay_min=15.0)
        assert delay_15min == 900.0  # 15 minutes = 900 seconds

    def test_delay_is_seconds(self):
        """Delay returned in seconds."""
        delay = comms.one_way_light_delay(one_way_light_delay_min=12.0)
        assert isinstance(delay, float)
        assert delay > 0