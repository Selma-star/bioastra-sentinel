import numpy as np
import pandas as pd
import pytest

from bioastra.config import load_params, validate_params
from bioastra.ingest import Severity, ingest_records, validate_telemetry
from bioastra.simulate import expand_labels, generate, to_bundle_json


def test_params_file_is_valid():
    validate_params(load_params())


def test_deterministic_given_seed():
    a = generate(profile="mars_transit", seed=3, n_sols=40).telemetry
    b = generate(profile="mars_transit", seed=3, n_sols=40).telemetry
    pd.testing.assert_frame_equal(a, b)
    c = generate(profile="mars_transit", seed=4, n_sols=40).telemetry
    assert not a["heart_rate_bpm"].equals(c["heart_rate_bpm"])


def test_adding_astronauts_does_not_change_existing_ones():
    small = generate(profile="mars_transit", seed=5, n_astronauts=3, n_sols=60).telemetry
    big = generate(profile="mars_transit", seed=5, n_astronauts=8, n_sols=60).telemetry
    cols = ["heart_rate_bpm", "sleep_hours", "mood_score_1_10", "daily_radiation_msv"]
    pd.testing.assert_frame_equal(
        small[cols].reset_index(drop=True),
        big[big.astronaut_id.isin(small.astronaut_id.unique())][cols].reset_index(drop=True))


def test_replica_scenario_places_events_and_effects_are_visible():
    r = generate(profile="provided_like", scenario="provided_replica", seed=42)
    t, ev = r.telemetry, r.events
    assert set(ev["type"]) == {"sleep_debt", "infection", "spe"}
    a1 = t[t.astronaut_id == "AST-01"].set_index("sol")
    a2 = t[t.astronaut_id == "AST-02"].set_index("sol")
    a3 = t[t.astronaut_id == "AST-03"].set_index("sol")
    assert a1.loc["Sol-12", "sleep_hours"] < a1.loc["Sol-03", "sleep_hours"] - 2.5
    assert a1.loc["Sol-12", "heart_rate_bpm"] > a1.loc["Sol-03", "heart_rate_bpm"] + 10
    assert a2.loc["Sol-07", "body_temp_c"] > 37.6 and a2.loc["Sol-07", "bp_systolic_mmhg"] > 130
    assert a3.loc["Sol-11", "daily_radiation_msv"] > 4.0 and a3.loc["Sol-09", "daily_radiation_msv"] == 0.65
    # sleep-debt recovery is gradual, not an instant reset
    assert a1.loc["Sol-14", "heart_rate_bpm"] > a1.loc["Sol-03", "heart_rate_bpm"] + 5


def test_radiation_invariants_and_dtypes():
    t = generate(profile="provided_like", scenario="provided_replica", seed=1).telemetry
    for _, g in t.groupby("astronaut_id"):
        assert np.allclose(g["cumulative_radiation_msv"], g["daily_radiation_msv"].cumsum(), atol=0.011)
        assert g["cumulative_radiation_msv"].is_monotonic_increasing
    assert (t["heart_rate_bpm"] % 1 == 0).all() and (t["sleep_hours"].round(1) == t["sleep_hours"]).all()
    assert t["is_synthetic"].all() and t.attrs["params_hash"]


def test_spe_is_crew_wide_in_random_mode():
    p = load_params()
    p["events"]["types"]["spe"]["rate_per_100_sols"] = 200.0   # force several storms
    r = generate(p, profile="mars_transit", seed=9, n_astronauts=4, n_sols=60)
    spe = r.events[r.events.type == "spe"]
    assert len(spe) > 0
    per_group = spe.groupby("group_id")["astronaut_id"].nunique()
    assert (per_group == 4).all()


def test_mars_profile_has_realistic_dose_rate_biomarkers_and_missingness():
    t = generate(profile="mars_transit", seed=2, n_sols=70, events="none").telemetry
    assert 1.6 < t["daily_radiation_msv"].median() < 2.1
    assert {"crp_mg_l", "hematocrit_pct", "cortisol_ug_dl"} <= set(t.columns)
    first = t[t.astronaut_id == t.astronaut_id.iloc[0]]
    assert first["crp_mg_l"].notna().sum() == 10          # weekly draws over 70 sols
    assert t["heart_rate_bpm"].isna().mean() > 0           # dropouts exist


@pytest.mark.parametrize("profile,scenario", [("provided_like", "provided_replica"),
                                              ("mars_transit", None)])
def test_generated_data_round_trips_through_ingestion_without_errors(profile, scenario):
    r = generate(profile=profile, scenario=scenario, seed=11, n_sols=50 if scenario is None else None)
    df, rep = validate_telemetry(r.telemetry)
    assert rep.count(Severity.ERROR) == 0 and rep.ok, rep.to_frame()
    # via the manual-entry/JSON-shaped path as well
    bundle = to_bundle_json(r)
    res = ingest_records(bundle["telemetry"], bundle["baselines"])
    assert res.report.count(Severity.ERROR) == 0 and len(res.baselines) == len(r.baselines)


def test_labels_match_event_windows():
    r = generate(profile="provided_like", scenario="provided_replica", seed=42)
    lab = expand_labels(r.telemetry, r.events)
    t = r.telemetry.assign(label=lab)
    assert (t.loc[(t.astronaut_id == "AST-02") & t.sol.isin(["Sol-07", "Sol-08"]), "label"] == "infection").all()
    assert (t.loc[(t.astronaut_id == "AST-01") & t.sol.isin([f"Sol-{i}" for i in range(10, 14)]), "label"]
            == "sleep_debt").all()
    assert (lab == "nominal").sum() == len(t) - 4 - 2 - 2


def test_bad_scenario_inputs_fail_loudly():
    with pytest.raises(ValueError):
        generate(profile="provided_like", scenario="nope")
    with pytest.raises(ValueError):
        generate(profile="provided_like", scenario="provided_replica", n_astronauts=2)
