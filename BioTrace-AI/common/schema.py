"""Canonical observation record and shared vocabulary."""
from __future__ import annotations

from enum import Enum

import pandas as pd


class Status(str, Enum):
    ACCEPTED = "ACCEPTED"
    QUARANTINE = "QUARANTINE_FOR_REVIEW"
    REJECTED = "REJECTED"


class Decision(str, Enum):
    KNOWN = "KNOWN_SPECIES"
    UNKNOWN = "POTENTIALLY_UNKNOWN"
    NOISE = "ENVIRONMENTAL_NOISE"
    AMBIGUOUS = "AMBIGUOUS"


AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg"}
IMAGE_EXT = {".jpg", ".jpeg", ".png"}

# One row per media file. Missing values stay null; nothing is imputed here.
CANONICAL_COLUMNS = [
    "observation_id", "event_id", "media_id", "source_id", "site_id", "sensor_id", "file_path", "modality",
    "timestamp", "latitude", "longitude", "elevation", "temperature", "humidity", "habitat", "season",
    "species_id", "scientific_name", "taxonomy", "label_status", "label_scope", "label_completeness",
    "background_noise_labels", "quality_score", "source", "license", "file_checksum", "group_id", "split",
]
# Extra provenance needed by validation and leakage control.
EXTRA_COLUMNS = [
    "parent_media_id", "sequence_id", "additional_species", "noise_label", "biological_label", "boxes", "official_fold",
    "source_quality", "source_url", "attribution", "annotation_provenance", "coordinate_uncertainty_m",
    "captive", "validation_status", "validation_reasons", "quality_metrics", "native_sample_rate", "duration_seconds",
]
ALL_COLUMNS = CANONICAL_COLUMNS + EXTRA_COLUMNS
LIST_COLUMNS = ("additional_species", "background_noise_labels", "validation_reasons")

# label_status: verified | unverified | unlabelled
# label_scope: recording | sequence | image | box | window
# label_completeness: complete | primary_only | unknown
# biological_label: True for a verified animal sound with no species-level identity (presence training only)
# noise_label: non-biological class; a record carries a species, a noise_label, or neither (= unlabelled)


def to_manifest(records: list[dict] | pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(records)
    for col in ALL_COLUMNS:
        if col not in df:
            df[col] = None
    df = df[ALL_COLUMNS + [c for c in df.columns if c not in ALL_COLUMNS]].copy()
    for col in ("latitude", "longitude", "elevation", "temperature", "humidity", "quality_score",
                "coordinate_uncertainty_m", "duration_seconds"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in LIST_COLUMNS:
        df[col] = [as_list(v) for v in df[col]]
    return df


def as_list(value) -> list:
    if value is None or (isinstance(value, float) and value != value):
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split(";") if v.strip()]
    return [v for v in list(value) if v is not None]


def season_for(timestamp, latitude=None, longitude=None) -> str | None:
    """India Meteorological Department seasons inside India; meteorological seasons elsewhere.
    Returns None when the date, or the hemisphere, is unknown."""
    ts = pd.to_datetime(timestamp, errors="coerce", utc=True)
    if pd.isna(ts) or latitude is None or pd.isna(latitude):
        return None
    m = ts.month
    if longitude is not None and not pd.isna(longitude) and 6 <= latitude <= 37 and 68 <= longitude <= 98:
        return "winter" if m <= 2 else "pre_monsoon" if m <= 5 else "monsoon" if m <= 9 else "post_monsoon"
    idx = (m % 12) // 3
    names = ["winter", "spring", "summer", "autumn"]
    return names[idx if latitude >= 0 else (idx + 2) % 4]
