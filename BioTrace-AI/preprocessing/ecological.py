"""Environmental feature preparation. Missing values stay missing."""
from __future__ import annotations

import numpy as np
import pandas as pd

from common.io import is_missing
from common.schema import season_for

CONTEXT_FIELDS = ("latitude", "longitude", "elevation", "temperature", "humidity", "habitat", "season", "timestamp")
VALID_RANGES = {"latitude": (-90, 90), "longitude": (-180, 180), "elevation": (-450, 9000),
                "temperature": (-60, 60), "humidity": (0, 100)}


def build_context(record: dict) -> dict:
    """Validated context with derived month/hour/season. Out-of-range values are dropped and listed."""
    out: dict = {"invalid_fields": []}
    for f in CONTEXT_FIELDS:
        v = record.get(f)
        v = None if is_missing(v) else v
        if v is not None and f in VALID_RANGES:
            lo, hi = VALID_RANGES[f]
            try:
                v = float(v)
            except (TypeError, ValueError):
                v = np.nan
            if not lo <= v <= hi:
                out["invalid_fields"].append(f)
                v = None
        out[f] = v
    if (out["latitude"] is None) != (out["longitude"] is None):
        out["invalid_fields"].append("incomplete_coordinates")
        out["latitude"] = out["longitude"] = None
    ts = pd.to_datetime(out["timestamp"], errors="coerce") if out["timestamp"] is not None else pd.NaT
    has_time = out["timestamp"] is not None and not pd.isna(ts) and (hasattr(out["timestamp"], "hour") or ":" in str(out["timestamp"]))
    out["month"] = None if pd.isna(ts) else int(ts.month)
    out["hour"] = int(ts.hour) if has_time else None
    if out["season"] is None and out["month"] is not None:
        out["season"] = season_for(out["timestamp"], out["latitude"], out["longitude"])
    return out


FEATURES = ["latitude", "longitude", "elevation", "temperature", "humidity",
            "month_sin", "month_cos", "hour_sin", "hour_cos", "habitat", "season"]
CATEGORICAL = ["habitat", "season"]


def ecological_frame(contexts: list[dict]) -> pd.DataFrame:
    rows = []
    for c in contexts:
        row = {k: c.get(k) for k in ("latitude", "longitude", "elevation", "temperature", "humidity")}
        for name, period in (("month", 12), ("hour", 24)):
            v = c.get(name)
            row[f"{name}_sin"] = np.nan if v is None else np.sin(2 * np.pi * v / period)
            row[f"{name}_cos"] = np.nan if v is None else np.cos(2 * np.pi * v / period)
        for k in CATEGORICAL:
            row[k] = "missing" if is_missing(c.get(k)) else str(c[k])
        rows.append(row)
    df = pd.DataFrame(rows, columns=FEATURES)
    num = [f for f in FEATURES if f not in CATEGORICAL]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce").astype(float)
    return df
