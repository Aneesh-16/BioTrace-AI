"""Rule-based record validation. Rules judge files, labels, licenses and metadata, never model confidence,
and an unfamiliar or unlabelled biological record is never rejected for being unfamiliar."""
from __future__ import annotations

import pandas as pd

from common.io import is_missing
from common.schema import Status

REJECT, REVIEW = Status.REJECTED.value, Status.QUARANTINE.value


def validate_record(r: dict, media: dict, cfg) -> tuple[str, list[str], list[str]]:
    """Returns (status, reasons, notes). Notes are informative and do not change the status."""
    v, issues, notes = cfg.validation, [], []
    metrics = media["metrics"]

    if media["error"]:
        return REJECT, [media["error"]], notes
    lic = r.get("license")
    if is_missing(lic):
        issues.append((REVIEW, "license missing"))
    elif "nd" in str(lic).split("-"):
        if v.no_derivatives_policy != "accept":
            issues.append((REVIEW, f"license {lic} does not permit derivatives"))
    elif lic not in v.allowed_licenses:
        issues.append((REVIEW, f"license not on the allowed list: {lic}"))

    if r["modality"] == "audio":
        if metrics["is_silent"]:
            issues.append((REJECT, "recording is silent"))
        if metrics["duration_seconds"] < v.min_audio_seconds:
            issues.append((REVIEW, "recording is very short"))
        if metrics["clipping_fraction"] > cfg.audio.clipping_reject_fraction:
            issues.append((REVIEW, "severe clipping"))
    else:
        if min(metrics["width"], metrics["height"]) < v.min_image_side:
            issues.append((REJECT, "image too small"))
        if metrics["is_blurred"]:
            notes.append("blurred")            # kept: the platform must learn to handle poor images

    source = str(r.get("source"))
    labelled = not is_missing(r.get("species_id"))
    if source == "xeno-canto":
        if r.get("source_quality") not in v.xeno_canto_qualities:
            issues.append((REVIEW, f"xeno-canto quality {r.get('source_quality')}"))
        if not labelled:
            notes.append("identity unresolved; available for unlabelled discovery only")
    if source == "inaturalist":
        if r.get("source_quality") not in v.inat_quality_grades:
            issues.append((REVIEW, f"iNaturalist grade {r.get('source_quality')}"))
        if r.get("captive") in (True, "true"):
            issues.append((REVIEW, "captive or cultivated"))
    if source.startswith("lila") and r.get("label_scope") == "sequence" and is_missing(r.get("noise_label")):
        notes.append("sequence-level label: the animal may be absent from this frame")

    if labelled and r.get("label_status") != "verified":
        issues.append((REVIEW, "species label not verified"))
    if labelled and r.get("species_level") is False:
        issues.append((REVIEW, "label is not species-level"))
    if labelled and not is_missing(r.get("noise_label")):
        issues.append((REVIEW, "record has both a species and a noise label"))
    if not labelled and is_missing(r.get("noise_label")):
        notes.append("unlabelled")

    lat, lon = r.get("latitude"), r.get("longitude")
    if is_missing(lat) != is_missing(lon):
        issues.append((REVIEW, "only one coordinate present"))
    elif not is_missing(lat) and (not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0)):
        issues.append((REVIEW, "invalid coordinates"))
    elif (r.get("coordinate_uncertainty_m") or 0) > v.max_coordinate_uncertainty_m:
        notes.append("coordinates too uncertain for fine-scale ecology")
    if not is_missing(r.get("timestamp")):
        ts = pd.to_datetime(r["timestamp"], errors="coerce", utc=True)
        if pd.isna(ts) or ts > pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1):
            issues.append((REVIEW, "invalid or future timestamp"))
    else:
        notes.append("timestamp missing")

    status = REJECT if any(s == REJECT for s, _ in issues) else REVIEW if issues else Status.ACCEPTED.value
    return status, [m for _, m in issues], notes
