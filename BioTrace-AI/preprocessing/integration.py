"""Cross-source integration: event associations and occurrence references."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OCCURRENCE_COLUMNS = ["species_id", "latitude", "longitude", "month", "elevation", "habitat", "hour", "temperature",
                      "humidity", "reference", "source"]


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def paired_events(manifest: pd.DataFrame) -> list[dict]:
    """Audio-image pairs that share a recorded event_id. Species labels are never used to create a pair."""
    pairs = []
    valid = manifest[manifest["event_id"].notna()]
    for event, g in valid.groupby("event_id"):
        if {"audio", "image"} <= set(g["modality"]):
            pairs.append({"event_id": event, "audio": g.index[g.modality == "audio"].tolist(),
                          "image": g.index[g.modality == "image"].tolist(), "association": "verified_event"})
    return pairs


def spatiotemporal_links(a: pd.DataFrame, b: pd.DataFrame, max_km: float, max_hours: float) -> list[tuple[int, int]]:
    """Index pairs (a, b) close in space and time. Rows with missing coordinates or time are never linked."""
    links = []
    ta = pd.to_datetime(a["timestamp"], errors="coerce", utc=True, format="mixed")
    tb = pd.to_datetime(b["timestamp"], errors="coerce", utc=True, format="mixed")
    blat, blon = (pd.to_numeric(b[c], errors="coerce").to_numpy(float) for c in ("latitude", "longitude"))
    for i in range(len(a)):
        lat, lon = a["latitude"].iloc[i], a["longitude"].iloc[i]
        if pd.isna(lat) or pd.isna(lon) or pd.isna(ta.iloc[i]):
            continue
        near = haversine_km(float(lat), float(lon), blat, blon) <= max_km
        dt = (tb - ta.iloc[i]).abs() <= pd.Timedelta(hours=max_hours)
        links += [(i, int(j)) for j in np.flatnonzero(near & dt.to_numpy())]
    return links


def occurrence_reference(manifest: pd.DataFrame, gbif_path: str | Path | None = None,
                         splits: tuple[str, ...] = ("train",)) -> pd.DataFrame:
    """GBIF occurrences plus located training records. Evaluation records are excluded to avoid leakage."""
    frames = []
    if gbif_path and Path(gbif_path).exists():
        g = pd.read_parquet(gbif_path)
        g["source"] = g.get("source", pd.Series("gbif", index=g.index))
        frames.append(g)
    m = manifest[manifest["split"].isin(splits) & manifest["species_id"].notna() & manifest["latitude"].notna()]
    if len(m):
        ts = pd.to_datetime(m["timestamp"], errors="coerce", utc=True, format="mixed")
        has_time = m["timestamp"].astype(str).str.contains(":")
        frames.append(pd.DataFrame({
            "species_id": m["species_id"], "latitude": m["latitude"], "longitude": m["longitude"], "month": ts.dt.month,
            "hour": ts.dt.hour.where(has_time), "elevation": m["elevation"], "habitat": m["habitat"],
            "temperature": m["temperature"], "humidity": m["humidity"],
            "reference": m["source_url"].fillna(m["media_id"]), "source": m["source"]}))
    # GBIF republishes iNaturalist and xeno-canto: drop references that are our own evaluation observations.
    held = manifest[~manifest["split"].isin(splits) & manifest["latitude"].notna()]
    own = set(zip(held["species_id"], held["latitude"].round(3), held["longitude"].round(3)))
    frames = [f[[k not in own for k in zip(f["species_id"], f["latitude"].astype(float).round(3), f["longitude"].astype(float).round(3))]]
              for f in frames]
    frames = [f.reindex(columns=OCCURRENCE_COLUMNS).dropna(axis=1, how="all") for f in frames if len(f)]
    if not frames:
        return pd.DataFrame(columns=OCCURRENCE_COLUMNS)
    out = pd.concat(frames, ignore_index=True).reindex(columns=OCCURRENCE_COLUMNS)
    for c in ("latitude", "longitude", "month", "elevation", "hour", "temperature", "humidity"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out.drop_duplicates(["species_id", "latitude", "longitude", "month", "hour"]).reset_index(drop=True)
