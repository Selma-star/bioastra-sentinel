"""Hierarchical physiological simulator with ground-truth event labels.

Generative model (per astronaut i, sol t, variable v):

    x[i,t,v] = base[i,v]                       # latent healthy baseline (random effect)
             + phase_effect[phase(t), v]       # spaceflight adaptation, scaled per profile
             + slow_trend[v] * t/100           # deconditioning-like drift
             + sum_e susc[i] * sev_e * curve_e(t) * coef[e,v]   # injected health events
             + susc[i] * k[v] * debt[i,t]      # coupling through the sleep-debt state
             + AR(1) biological noise          # within-person day-to-day variability
    y[i,t,v] = x[i,t,v] + measurement noise (+ sensor drift), then quantized / masked

The sleep-debt state makes HR, mood and exercise *respond* to sleep loss with a realistic,
multi-night recovery instead of an instantaneous reset. Solar particle events are crew-wide,
and scaled by each astronaut's shielding factor.

Randomness is keyed per (astronaut) / (event type, entity) via SeedSequence spawn keys, so
adding astronauts to a cohort never changes the existing astronauts' trajectories.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from bioastra import __version__
from bioastra.config import load_params, params_hash
from bioastra.schema import BASELINE_MAP, BIOMARKERS, VAR_BY_NAME

GENERATOR_VERSION = f"bioastra-sim/{__version__}"

PHYS_VARS = (
    "heart_rate_bpm", "bp_systolic_mmhg", "bp_diastolic_mmhg", "blood_glucose_mgdl",
    "body_temp_c", "sleep_hours", "mood_score_1_10", "exercise_minutes",
)
# Variables whose latent value is evolved with AR(1) noise (sleep is handled separately).
AR_VARS = tuple(v for v in PHYS_VARS if v != "sleep_hours")

_INT_BASELINES = {"heart_rate_bpm", "bp_systolic_mmhg", "bp_diastolic_mmhg",
                  "blood_glucose_mgdl", "exercise_minutes"}


@dataclass
class SimResult:
    telemetry: pd.DataFrame           # canonical schema (+ phase, is_synthetic)
    baselines: pd.DataFrame           # pre-flight reference estimates, one row per astronaut
    events: pd.DataFrame              # ground-truth events (never fed to detectors)
    meta: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- helpers
def _rng(seed: int, *key: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))


def _roster(params: dict, n: int) -> list[dict]:
    named = params["roster"]["named"]
    roles = params["roster"]["auto_roles"]
    out = []
    for i in range(n):
        if i < len(named):
            out.append(dict(named[i]))
        else:
            out.append({"id": f"AST-{i + 1:03d}", "name": f"Virtual Crew {i + 1:03d}",
                        "role": roles[i % len(roles)]})
    return out


def _phase_labels(profile: dict, n_sols: int) -> list[str]:
    labels = [""] * n_sols
    for ph in profile["phases"]:
        lo = ph["from_sol"]
        hi = ph["to_sol"] if ph["to_sol"] is not None else n_sols
        for t in range(lo, min(hi, n_sols) + 1):
            labels[t - 1] = ph["name"]
    return [lab or profile["phases"][-1]["name"] for lab in labels]


def _event_curve(shape: dict, onset: int, duration: int, n: int) -> np.ndarray:
    """Unit-peak temporal profile of an event, length n (zeros outside its window)."""
    k = np.arange(duration)
    if shape["kind"] == "exp_decay":
        v = float(shape["decay"]) ** k
    else:
        up = max(1, int(shape.get("ramp_up_sols", 1)))
        down = max(1, int(shape.get("ramp_down_sols", 1)))
        v = np.minimum.reduce([np.ones(duration), (k + 1) / up, (duration - k) / down])
    curve = np.zeros(n)
    start = onset - 1
    end = min(n, start + duration)
    curve[start:end] = v[: end - start]
    return curve


def _ar1(rng: np.random.Generator, prev: float, phi: float, sd: float) -> float:
    return phi * prev + np.sqrt(max(0.0, 1.0 - phi**2)) * sd * rng.standard_normal()


# --------------------------------------------------------------------------- events
def _build_events(params: dict, profile: dict, n_astro: int, n_sols: int, seed: int,
                  scenario: str | None, mode: str) -> pd.DataFrame:
    cols = ["event_id", "group_id", "astronaut_idx", "type", "onset_sol", "duration_sols",
            "end_sol", "severity", "scope"]
    rows: list[dict] = []
    gid = 0
    types = params["events"]["types"]

    if mode == "none":
        return pd.DataFrame(columns=cols)

    if mode == "scenario":
        for ev in params["scenarios"][scenario]["events"]:
            scope = ev.get("scope", types[ev["type"]]["scope"])
            targets = range(n_astro) if ev["astronaut_index"] == "all" else [ev["astronaut_index"]]
            gid += 1
            for idx in targets:
                if idx >= n_astro:
                    raise ValueError(f"scenario '{scenario}' needs astronaut_index {idx} "
                                     f"but only {n_astro} astronauts requested")
                rows.append(dict(group_id=gid, astronaut_idx=idx, type=ev["type"],
                                 onset_sol=ev["onset_sol"], duration_sols=ev["duration_sols"],
                                 severity=ev["severity"], scope=scope))
    else:  # random
        mult = params["events"]["rate_multiplier"]
        min_onset = params["events"]["min_onset_sol"]
        for t_idx, (etype, spec) in enumerate(types.items()):
            entities = [None] if spec["scope"] == "crew" else list(range(n_astro))
            lam = spec["rate_per_100_sols"] * mult * n_sols / 100.0
            lo, hi = spec["duration_sols"]
            for ent in entities:
                rng = _rng(seed, 2, t_idx, 0 if ent is None else ent + 1)
                placed: list[tuple[int, int]] = []
                for _ in range(int(rng.poisson(lam))):
                    for _attempt in range(20):
                        dur = int(rng.integers(lo, hi + 1))
                        max_onset = n_sols - dur + 1
                        if max_onset < min_onset:
                            break
                        onset = int(rng.integers(min_onset, max_onset + 1))
                        if all(onset > e or onset + dur - 1 < s for s, e in placed):
                            placed.append((onset, onset + dur - 1))
                            sev = float(rng.uniform(*spec["severity"]))
                            gid += 1
                            for idx in (range(n_astro) if ent is None else [ent]):
                                rows.append(dict(group_id=gid, astronaut_idx=idx, type=etype,
                                                 onset_sol=onset, duration_sols=dur,
                                                 severity=sev, scope=spec["scope"]))
                            break

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["end_sol"] = df["onset_sol"] + df["duration_sols"] - 1
    df = df.sort_values(["astronaut_idx", "onset_sol", "type"]).reset_index(drop=True)
    df["event_id"] = [f"EV-{i + 1:04d}" for i in range(len(df))]
    return df[cols]


# --------------------------------------------------------------------------- core
def _simulate_astronaut(idx: int, member: dict, events: pd.DataFrame, params: dict,
                        profile: dict, n_sols: int, phases: list[str], seed: int,
                        blackout: np.ndarray) -> tuple[pd.DataFrame, dict]:
    rng = _rng(seed, 0, idx)
    phys = params["physiology"]
    use_bio = bool(profile["biomarkers"])
    phase_scale = float(profile["phase_effect_scale"])
    trend_scale = float(profile["slow_trend_scale"])
    miss_scale = float(profile["missingness_scale"])
    coup = params["coupling"]["sleep_debt"]

    # ---- latent traits (random effects) ------------------------------------------------
    base = {}
    for v in PHYS_VARS:
        p = phys[v]
        lo, hi = p["clip"]
        base[v] = float(np.clip(rng.normal(p["between_mean"], p["between_sd"]), lo, hi))
    susc = float(rng.lognormal(0.0, params["coupling"]["susceptibility_sd"]))
    bg = profile["background_dose"]
    shield = float(max(0.5, rng.normal(1.0, bg["shielding_sd"])))
    drift_sd = params["sensor"]["drift_sd_per_100sol"]
    drift = {v: float(rng.normal(0.0, sd)) for v, sd in drift_sd.items()}

    bio_base: dict[str, float] = {}
    if use_bio:
        for b in BIOMARKERS:
            bp = params["biomarkers"][b]
            z = rng.normal(0.0, bp["between_sd"])
            bio_base[b] = float(np.log(bp["between_mean"]) + z) if bp["log_scale"] \
                else float(bp["between_mean"] + z)

    # ---- pre-flight baseline estimate (what a flight surgeon would have on file) -----------
    pre_n = int(profile["preflight_days"])
    pre = {}
    for v in PHYS_VARS:
        p = phys[v]
        e = 0.0
        vals = []
        for _ in range(pre_n):
            e = _ar1(rng, e, p["phi"], p["within_sd"])
            vals.append(base[v] + e + rng.normal(0.0, p["meas_sd"]))
        pre[v] = float(np.mean(vals))
    pre_bio = {}
    if use_bio:
        for b in BIOMARKERS:
            bp = params["biomarkers"][b]
            draws = [rng.normal(0.0, bp["within_sd"]) for _ in range(2)]
            if bp["log_scale"]:
                pre_bio[b] = float(np.mean([np.exp(bio_base[b] + d) for d in draws]))
            else:
                pre_bio[b] = float(np.mean([bio_base[b] + d for d in draws]))

    # ---- event contributions ---------------------------------------------------------------
    contrib = {v: np.zeros(n_sols) for v in (*PHYS_VARS, "daily_radiation_msv", *BIOMARKERS)}
    restricting = np.zeros(n_sols, dtype=bool)
    own = events[events["astronaut_idx"] == idx] if len(events) else events
    for ev in own.itertuples(index=False):
        spec = params["events"]["types"][ev.type]
        curve = _event_curve(spec["shape"], int(ev.onset_sol), int(ev.duration_sols), n_sols)
        if spec.get("restricts_sleep"):
            restricting |= curve > 0
        for var, coef in spec["effects"].items():
            if var == "daily_radiation_msv":
                contrib[var] += ev.severity * shield * curve * coef
            elif var in contrib:
                contrib[var] += ev.severity * susc * curve * coef

    # ---- slow trends -----------------------------------------------------------------------
    trends = params["slow_trends"]
    t_axis = np.arange(1, n_sols + 1) / 100.0

    # ---- day loop --------------------------------------------------------------------------
    noise = {v: 0.0 for v in PHYS_VARS}
    debt = 0.0
    out = {v: np.zeros(n_sols) for v in PHYS_VARS}
    debt_series = np.zeros(n_sols)
    for t in range(n_sols):
        ph_eff = params["phase_effects"].get(phases[t], {})
        def mu(v: str, t=t, ph_eff=ph_eff) -> float:
            return (base[v] + phase_scale * ph_eff.get(v, 0.0)
                    + trend_scale * trends.get(v, 0.0) * t_axis[t] + contrib[v][t])

        # sleep first: it drives the debt state
        nominal = (base["sleep_hours"] + phase_scale * ph_eff.get("sleep_hours", 0.0)
                   + trend_scale * trends.get("sleep_hours", 0.0) * t_axis[t])
        target = mu("sleep_hours")
        if not restricting[t]:
            target += min(coup["rebound_max_h"], coup["rebound_gain"] * debt)
        sp = phys["sleep_hours"]
        noise["sleep_hours"] = _ar1(rng, noise["sleep_hours"], sp["phi"], sp["within_sd"])
        sleep = float(np.clip(target + noise["sleep_hours"], *sp["clip"]))
        out["sleep_hours"][t] = sleep
        debt = max(0.0, debt * (1.0 - coup["decay_per_sol"]) + (nominal - sleep))
        d_eff = min(debt, coup["effect_cap_h"])
        debt_series[t] = debt

        for v in AR_VARS:
            p = phys[v]
            noise[v] = _ar1(rng, noise[v], p["phi"], p["within_sd"])
            val = mu(v) + susc * coup["effects_per_debt_hour"].get(v, 0.0) * d_eff + noise[v]
            out[v][t] = float(np.clip(val, *p["clip"]))

    # ---- radiation ---------------------------------------------------------------------------
    cv = bg["daily_cv"]
    bg_daily = bg["mean_msv_per_day"] * shield * np.clip(1.0 + cv * rng.standard_normal(n_sols), 0, None)
    daily_dose = bg_daily + contrib["daily_radiation_msv"]

    # ---- observation layer ---------------------------------------------------------------------
    obs: dict[str, np.ndarray] = {}
    for v in PHYS_VARS:
        y = out[v] + rng.normal(0.0, phys[v]["meas_sd"], n_sols)
        if v in drift:
            y = y + drift[v] * t_axis
        obs[v] = y

    # weekly biomarkers
    if use_bio:
        step = int(params["biomarkers"]["sample_every_sols"])
        sample_mask = (np.arange(n_sols) % step) == 0
        for b in BIOMARKERS:
            bp = params["biomarkers"][b]
            noise_b = rng.normal(0.0, bp["within_sd"], n_sols)
            if bp["log_scale"]:
                y = np.exp(bio_base[b] + noise_b) + contrib[b]
            else:
                y = bio_base[b] + noise_b + trend_scale * trends.get(b, 0.0) * t_axis + contrib[b]
                if b == "cortisol_ug_dl":
                    y = y + susc * coup["effects_per_debt_hour"].get(b, 0.0) * np.minimum(
                        debt_series, coup["effect_cap_h"])
            y = np.clip(y, VAR_BY_NAME[b].hard_min, VAR_BY_NAME[b].hard_max)
            obs[b] = np.where(sample_mask, y, np.nan)

    # quantize like the real instruments
    quantize = bool(params.get("output", {}).get("quantize", True))
    if quantize:
        for v in obs:
            obs[v] = np.round(obs[v], VAR_BY_NAME[v].decimals)
        daily_dose = np.round(daily_dose, VAR_BY_NAME["daily_radiation_msv"].decimals)
    cumulative = np.cumsum(daily_dose)
    if quantize:
        cumulative = np.round(cumulative, VAR_BY_NAME["cumulative_radiation_msv"].decimals)

    # missingness
    p_val = params["missing"]["per_value_prob"] * miss_scale
    for v in obs:
        if v in BIOMARKERS:
            continue
        mask = rng.random(n_sols) < p_val
        obs[v] = np.where(mask, np.nan, obs[v])
    for v in obs:
        obs[v] = np.where(blackout, np.nan, obs[v])

    width = max(2, len(str(n_sols)))
    df = pd.DataFrame({
        "sol": [f"Sol-{t + 1:0{width}d}" for t in range(n_sols)],
        "date": pd.date_range(profile["start_date"], periods=n_sols, freq="D"),
        "astronaut_id": member["id"],
        "astronaut_name": member["name"],
        "role": member["role"],
    })
    for v in PHYS_VARS:
        df[v] = obs[v]
    df["daily_radiation_msv"] = daily_dose
    df["cumulative_radiation_msv"] = cumulative
    if use_bio:
        for b in BIOMARKERS:
            df[b] = obs[b]
    df["phase"] = phases
    df["is_synthetic"] = True

    # baseline record in the same shape as the hackathon JSON
    brow: dict[str, Any] = {"astronaut_id": member["id"], "astronaut_name": member["name"],
                            "role": member["role"]}
    for bcol, var in BASELINE_MAP.items():
        if var in pre:
            val = pre[var]
        elif var in pre_bio:
            val = pre_bio[var]
        else:
            continue
        if var in _INT_BASELINES:
            brow[bcol] = int(round(val))
        else:
            brow[bcol] = round(val, 2 if var == "crp_mg_l" else 1)
    return df, brow


def generate(params: dict[str, Any] | None = None, *, profile: str | None = None, seed: int = 42,
             n_astronauts: int | None = None, n_sols: int | None = None,
             scenario: str | None = None, events: str = "random") -> SimResult:
    """Generate a labelled synthetic mission.

    events: "random" (Poisson-scheduled), "scenario" (explicit list, needs `scenario`), "none".
    Passing scenario=... implies events="scenario".
    """
    params = params or load_params()
    prof_name = profile or params["mission"]["default_profile"]
    profile_cfg = dict(params["mission"]["profiles"][prof_name])
    if n_astronauts is not None:
        profile_cfg["n_astronauts"] = n_astronauts
    if n_sols is not None:
        profile_cfg["n_sols"] = n_sols
    n_a, n_s = int(profile_cfg["n_astronauts"]), int(profile_cfg["n_sols"])
    if scenario is not None:
        events = "scenario"
        if scenario not in params["scenarios"]:
            raise ValueError(f"unknown scenario '{scenario}'; options: {list(params['scenarios'])}")
    if events not in ("random", "scenario", "none"):
        raise ValueError("events must be 'random', 'scenario' or 'none'")

    phases = _phase_labels(profile_cfg, n_s)
    ev_df = _build_events(params, profile_cfg, n_a, n_s, seed, scenario, events)

    crew_rng = _rng(seed, 1)
    blackout = crew_rng.random(n_s) < params["missing"]["blackout_day_prob"] * \
        float(profile_cfg["missingness_scale"])

    roster = _roster(params, n_a)
    frames, brows = [], []
    for i, member in enumerate(roster):
        df, brow = _simulate_astronaut(i, member, ev_df, params, profile_cfg, n_s, phases, seed,
                                       blackout)
        frames.append(df)
        brows.append(brow)

    telemetry = pd.concat(frames, ignore_index=True)
    baselines = pd.DataFrame(brows)

    events_out = ev_df.copy()
    if len(events_out):
        ids = [roster[i]["id"] for i in events_out["astronaut_idx"]]
        events_out.insert(2, "astronaut_id", ids)
        events_out["label"] = [params["events"]["types"][t]["label"] for t in events_out["type"]]
        events_out = events_out.drop(columns="astronaut_idx")
    else:
        events_out = pd.DataFrame(columns=["event_id", "group_id", "astronaut_id", "type",
                                           "onset_sol", "duration_sols", "end_sol", "severity",
                                           "scope", "label"])

    meta = {
        "generator": GENERATOR_VERSION, "profile": prof_name, "seed": seed,
        "params_hash": params_hash(params), "mission": params["mission"]["name"],
        "n_astronauts": n_a, "n_sols": n_s, "events_mode": events, "scenario": scenario,
        "one_way_light_delay_min": profile_cfg["one_way_light_delay_min"],
        "n_events": len(events_out),
        "disclaimer": "Synthetic data for method benchmarking; not clinically validated.",
    }
    telemetry.attrs.update(meta)
    return SimResult(telemetry=telemetry, baselines=baselines, events=events_out, meta=meta)


# --------------------------------------------------------------------------- labels & export
def expand_labels(telemetry: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
    """Per-row ground truth: '+'-joined active event types, or 'nominal'.

    Join key is (astronaut_id, sol index). Use ONLY for evaluation, never as a model input.
    """
    sol_idx = pd.to_numeric(telemetry["sol"].astype(str).str.extract(r"(\d+)")[0])
    labels = pd.Series("nominal", index=telemetry.index, dtype=object)
    for ev in events.itertuples(index=False):
        m = (telemetry["astronaut_id"] == ev.astronaut_id) & sol_idx.between(ev.onset_sol, ev.end_sol)
        cur = labels[m]
        labels[m] = np.where(cur == "nominal", ev.type, cur + "+" + ev.type)
    return labels


def to_bundle_json(result: SimResult) -> dict[str, Any]:
    """Export in the same layout as the hackathon JSON (mission / baselines / telemetry)."""
    b = result.baselines.rename(columns={"astronaut_id": "id", "astronaut_name": "name"})
    tel = result.telemetry.copy()
    tel["date"] = tel["date"].dt.strftime("%Y-%m-%d")
    tel = tel.astype(object).where(tel.notna(), None)
    b = b.astype(object).where(b.notna(), None)
    return {"mission": result.meta["mission"], "baselines": b.to_dict("records"),
            "telemetry": tel.to_dict("records")}
