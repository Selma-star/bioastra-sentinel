"""NASA DONKI client. Returns real API records or an explicit error, never sample data."""
import json
import os
from datetime import date, timedelta
from urllib.request import urlopen

KINDS = {"SEP": "Solar energetic particles", "FLR": "Solar flares", "GST": "Geomagnetic storms"}


def fetch(kind: str, days: int = 30, opener=urlopen) -> tuple[list[dict], str | None]:
    key = os.getenv("NASA_API_KEY", "DEMO_KEY")
    url = (f"https://api.nasa.gov/DONKI/{kind}?startDate={date.today() - timedelta(days=days)}"
           f"&endDate={date.today()}&api_key={key}")
    try:
        with opener(url, timeout=10) as resp:
            body = resp.read()
        return (json.loads(body) if body.strip() else []), None
    except Exception as exc:  # network, rate limit, bad JSON
        return [], f"DONKI unavailable ({type(exc).__name__})"
