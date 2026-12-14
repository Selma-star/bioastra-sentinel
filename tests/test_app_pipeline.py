import io
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from bioastra import triage
from bioastra.comms import CommsQueue
from bioastra.config import radiation_reference_msv
from bioastra.comms.earthlink import refresh, transmit
from bioastra.pipeline import PROFILES, analyze, delay_minutes
from bioastra.simulate import generate
from bioastra.spaceweather import fetch


@pytest.mark.parametrize("mission", PROFILES)
def test_analyze_both_missions_with_missing_values(mission):
    sim = generate(profile=PROFILES[mission], seed=1)
    tel = sim.telemetry.copy()
    tel.loc[tel.index[:3], "mood_score_1_10"] = None
    out = analyze(tel, sim.baselines, mission)
    assert len(out) == len(tel) and set(out.severity) <= {"NOMINAL", "ADVISORY", "CRITICAL"}


def test_delays_and_queue():
    assert delay_minutes("ISS") == 0 and delay_minutes("Mars transit") == 22
    q = CommsQueue()
    q.enqueue("a", "critical", {})
    transmit(q, "a", 1320, now=0)
    assert refresh(q, now=2639)[0]["status"] == "In-Transit"
    assert refresh(q, now=2640)[0]["status"] == "Acknowledged"


def test_donki_offline_and_empty():
    def down(*a, **k):
        raise OSError
    assert fetch("SEP", opener=down)[0] == [] and fetch("SEP", opener=down)[1]
    assert fetch("SEP", opener=lambda *a, **k: io.BytesIO(b"")) == ([], None)


def test_dashboard_runs():
    at = AppTest.from_file("../app/streamlit_app.py", default_timeout=90).run()
    assert not at.exception and not at.error
    at.sidebar.selectbox[0].select("Mars transit").run()
    assert not at.exception and not at.error


@pytest.mark.parametrize("syndrome", ["unknown", ""])
def test_high_dose_alone_is_not_attributed_to_spe(syndrome):
    row = pd.Series({"body_temp_c": 36.7, "sleep_hours": 7.5, "daily_radiation_msv": 8.0})
    card = triage._generate_diagnostic(row, syndrome, 0.0)
    assert card.syndrome == "elevated_radiation"
    assert "solar" not in card.physiological_explanation.lower()
    assert triage._classify_row(row, {}) is triage.TriageLevel.CRITICAL
    actions = triage._generate_countermeasure(triage.TriageLevel.CRITICAL, card.syndrome)
    assert "Verify the reading with onboard dosimetry" in actions.immediate_actions


def test_radiation_reference_is_configurable():
    assert radiation_reference_msv({"modelling": {"radiation_reference_msv": 500}}) == 500
    with pytest.raises(ValueError):
        radiation_reference_msv({"modelling": {"radiation_reference_msv": 0}})
