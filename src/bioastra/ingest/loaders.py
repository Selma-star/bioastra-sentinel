"""Format-aware readers: CSV, JSON bundles ({mission, baselines, telemetry}), record lists."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import pandas as pd

from bioastra.ingest.validate import IngestError, Severity, ValidationReport

Source = str | Path | IO[bytes] | IO[str]


@dataclass
class RawBundle:
    telemetry: pd.DataFrame | None
    baselines: pd.DataFrame | None = None
    mission: str | None = None
    profile: str | None = None


def _fail(msg: str) -> IngestError:
    rep = ValidationReport()
    rep.add(Severity.FATAL, "unreadable_source", msg)
    return IngestError(msg, rep)


def detect_format(source: Source, fmt: str | None = None) -> str:
    if fmt:
        return fmt.lower().lstrip(".")
    name = getattr(source, "name", None) or str(source)
    suffix = Path(str(name)).suffix.lower().lstrip(".")
    if suffix in ("csv", "json"):
        return suffix
    raise _fail(f"Cannot infer format from '{name}'. Pass fmt='csv' or fmt='json'.")


def _json_payload(source: Source) -> Any:
    try:
        if isinstance(source, (str, Path)):
            with open(source, encoding="utf-8") as fh:
                return json.load(fh)
        return json.load(source)           # file-like (works for Streamlit UploadedFile too)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise _fail(f"Could not parse JSON: {exc}") from exc


def read_source(source: Source, fmt: str | None = None) -> RawBundle:
    kind = detect_format(source, fmt)
    if kind == "csv":
        try:
            return RawBundle(telemetry=pd.read_csv(source))
        except Exception as exc:
            raise _fail(f"Could not parse CSV: {exc}") from exc
    if kind == "json":
        payload = _json_payload(source)
        if isinstance(payload, list):
            return RawBundle(telemetry=pd.DataFrame(payload))
        if isinstance(payload, dict):
            tel_key = next((k for k in ("telemetry", "records", "data") if k in payload), None)
            tel = pd.DataFrame(payload[tel_key]) if tel_key else None
            base = pd.DataFrame(payload["baselines"]) if payload.get("baselines") else None
            return RawBundle(
    telemetry=tel,
    baselines=base,
    mission=payload.get("mission"),
    profile=payload.get("profile"),
)
        raise _fail("JSON root must be an object or a list of records.")
    raise _fail(f"Unsupported format '{kind}'.")
