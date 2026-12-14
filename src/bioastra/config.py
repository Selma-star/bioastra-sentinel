"""Loading, validating and fingerprinting the simulator parameter file."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from bioastra.schema import VAR_NAMES

DEFAULT_PARAMS_PATH = Path(__file__).parent / "simulate" / "params.yaml"

_REQUIRED_TOP = ("mission", "roster", "physiology", "phase_effects", "slow_trends",
                 "coupling", "events", "missing", "sensor", "biomarkers", "scenarios")


# Fallback for parameter files without modelling.radiation_reference_msv.
# A modelling reference, NOT a universal career exposure limit.
RADIATION_REFERENCE_MSV = 600.0


def radiation_reference_msv(params: dict[str, Any] | None = None) -> float:
    params = load_params() if params is None else params
    value = float(params.get("modelling", {}).get("radiation_reference_msv", RADIATION_REFERENCE_MSV))
    if not value > 0:
        raise ValueError("modelling.radiation_reference_msv must be greater than zero")
    return value


def load_params(path: str | Path | None = None) -> dict[str, Any]:
    with open(path or DEFAULT_PARAMS_PATH, encoding="utf-8") as fh:
        params = yaml.safe_load(fh)
    validate_params(params)
    return params


def params_hash(params: dict[str, Any]) -> str:
    """Stable short hash of the parameters - stamped on every synthetic dataset (lineage)."""
    blob = json.dumps(params, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def validate_params(p: dict[str, Any]) -> None:
    """Fail fast with a readable message instead of a KeyError deep inside the simulator."""
    missing = [k for k in _REQUIRED_TOP if k not in p]
    if missing:
        raise ValueError(f"params: missing top-level sections {missing}")

    def check_vars(where: str, keys) -> None:
        bad = [k for k in keys if k not in VAR_NAMES]
        if bad:
            raise ValueError(f"params.{where}: unknown variable(s) {bad}")

    default = p["mission"]["default_profile"]
    if default not in p["mission"]["profiles"]:
        raise ValueError(f"params.mission.default_profile '{default}' is not a defined profile")
    for name, prof in p["mission"]["profiles"].items():
        for key in ("n_sols", "n_astronauts", "start_date", "phases", "background_dose"):
            if key not in prof:
                raise ValueError(f"params.mission.profiles.{name}: missing '{key}'")
        if prof["n_sols"] < 1 or prof["n_astronauts"] < 1:
            raise ValueError(f"params.mission.profiles.{name}: n_sols/n_astronauts must be >= 1")
    check_vars("physiology", p["physiology"])
    for phase, eff in p["phase_effects"].items():
        check_vars(f"phase_effects.{phase}", eff)
    check_vars("slow_trends", p["slow_trends"])
    check_vars("coupling.sleep_debt.effects_per_debt_hour",
               p["coupling"]["sleep_debt"]["effects_per_debt_hour"])
    for etype, spec in p["events"]["types"].items():
        check_vars(f"events.types.{etype}.effects", spec["effects"])
        if spec["scope"] not in ("individual", "crew"):
            raise ValueError(f"events.types.{etype}.scope must be 'individual' or 'crew'")
        lo, hi = spec["duration_sols"]
        if not 1 <= lo <= hi:
            raise ValueError(f"events.types.{etype}.duration_sols invalid: {spec['duration_sols']}")
        kind = spec["shape"]["kind"]
        if kind not in ("trapezoid", "exp_decay"):
            raise ValueError(f"events.types.{etype}.shape.kind '{kind}' unsupported")
    for sname, scen in p["scenarios"].items():
        for ev in scen["events"]:
            if ev["type"] not in p["events"]["types"]:
                raise ValueError(f"scenario '{sname}': unknown event type '{ev['type']}'")
