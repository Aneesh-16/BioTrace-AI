"""Data validation engine: raw manifest -> validated manifest, reports, groups and splits."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import Config
from common.io import get_logger, is_missing, utcnow, write_json
from common.schema import Status, season_for, to_manifest
from data_collection.provenance import write_provenance
from preprocessing.splits import assign_groups, make_splits, save_split_manifest

from .duplicates import exact_duplicates, near_duplicate_audio, near_duplicate_images
from .integrity import inspect_media
from .manifests import write_manifest
from .quality import validate_record
from .taxonomy import TaxonomyResolver

log = get_logger(__name__)


def _resolve_taxonomy(df: pd.DataFrame, resolver: TaxonomyResolver) -> pd.DataFrame:
    level: list = [None] * len(df)
    extra: list[list[str]] = []
    for i, (name, sid, also) in enumerate(zip(df["scientific_name"], df["species_id"], df["additional_species"])):
        if not is_missing(name):
            t = resolver.resolve(name)
            level[i] = t["species_level"]
            df.at[df.index[i], "species_id"] = t["species_id"] if t["species_level"] else None
            df.at[df.index[i], "scientific_name"] = t["accepted_name"]
            df.at[df.index[i], "taxonomy"] = t["taxonomy"]
        elif not is_missing(sid):
            level[i] = True
        extra.append([resolver.resolve(s)["species_id"] for s in also])
    df["species_level"], df["additional_species_ids"] = level, extra
    return df


def run_validation(manifest: pd.DataFrame, cfg: Config, out_dir: str | Path | None = None, workers: int = 4) -> dict:
    out = Path(out_dir or Path(cfg.paths.manifest).parent)
    out.mkdir(parents=True, exist_ok=True)
    df = to_manifest(manifest).reset_index(drop=True)
    for c in ("species_id", "scientific_name", "taxonomy", "season", "timestamp"):
        df[c] = df[c].astype(object).where(df[c].notna(), None)
    resolver = TaxonomyResolver(out / "taxonomy.json")
    df = _resolve_taxonomy(df, resolver)
    resolver.save()

    with ThreadPoolExecutor(workers) as pool:
        media = list(pool.map(lambda t: inspect_media(t[0], t[1], cfg), zip(df["file_path"], df["modality"])))
    df["file_checksum"] = [m["checksum"] for m in media]
    df["quality_metrics"] = [m["metrics"] for m in media]
    df["quality_score"] = [m["metrics"].get("quality_score") for m in media]
    df["native_sample_rate"] = [m["metrics"].get("native_sample_rate") for m in media]
    df["duration_seconds"] = [m["metrics"].get("duration_seconds") for m in media]
    df["season"] = [s if not is_missing(s) else season_for(t, a, b)
                    for s, t, a, b in zip(df["season"], df["timestamp"], df["latitude"], df["longitude"])]

    status, reasons, notes = [], [], []
    for rec, m in zip(df.to_dict("records"), media):
        s, why, info = validate_record(rec, m, cfg)
        status.append(s), reasons.append(why), notes.append(info)

    exact = exact_duplicates(df["file_checksum"].tolist())
    for idx in exact.values():
        labels = {str(df["species_id"].iloc[i]) + str(df["noise_label"].iloc[i]) for i in idx}
        if len(labels) > 1:
            for i in idx:
                status[i] = Status.QUARANTINE.value if status[i] != Status.REJECTED.value else status[i]
                reasons[i].append("identical file carries conflicting labels")
        else:
            for i in idx[1:]:
                status[i] = Status.REJECTED.value
                reasons[i].append(f"exact duplicate of {df['media_id'].iloc[idx[0]]}")
    df["validation_status"], df["validation_reasons"], df["validation_notes"] = status, reasons, notes

    v = cfg.validation
    is_audio = df["modality"].eq("audio").tolist()
    sig = [m["signature"] for m in media]
    near = near_duplicate_images([None if a else s for a, s in zip(is_audio, sig)], v.phash_distance)
    near += near_duplicate_audio([s if a else None for a, s in zip(is_audio, sig)], df["duration_seconds"].tolist(),
                                 v.audio_fingerprint_similarity)
    df["group_id"] = assign_groups(df, near, cfg.splits.group_by_site, cfg.splits.session_window_minutes)
    df = make_splits(df, cfg.splits, cfg.project.seed)

    write_manifest(df, out / "validated_manifest.parquet")
    save_split_manifest(df, out / "split_manifest.parquet")
    flat = df.drop(columns=["quality_metrics", "taxonomy"]).copy()
    for c in ("validation_reasons", "validation_notes", "additional_species", "additional_species_ids", "background_noise_labels"):
        flat[c] = ["; ".join(map(str, x)) for x in flat[c]]
    metrics = pd.DataFrame(df["quality_metrics"].tolist()).drop(columns=["quality_score", "duration_seconds", "native_sample_rate"],
                                                               errors="ignore")
    pd.concat([flat, metrics], axis=1).to_csv(out / "dataset_quality_report.csv", index=False)
    flat[flat["validation_status"] == Status.REJECTED.value].to_csv(out / "rejected_samples.csv", index=False)
    _review_sample(flat, v.manual_review_samples, cfg.project.seed).to_csv(out / "manual_review_samples.csv", index=False)
    write_provenance(df, out)
    audit = _summary(df, exact, near)
    write_json(out / "dataset_audit.json", audit)
    log.info("validation: %s", audit["status_counts"])
    return audit


def _review_sample(flat: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Quarantined records first, then a per-class random sample of accepted ones for spot checks."""
    quarantine = flat[flat["validation_status"] == Status.QUARANTINE.value].head(n)
    accepted = flat[flat["validation_status"] == Status.ACCEPTED.value].sample(frac=1, random_state=seed)
    rank = accepted.groupby(accepted["species_id"].fillna(accepted["noise_label"]).fillna("unlabelled")).cumcount()
    accepted = accepted.assign(_r=rank).sort_values("_r").drop(columns="_r").head(max(10, n - len(quarantine)))
    out = pd.concat([quarantine, accepted])
    return out.assign(reviewer="", review_decision="", review_comment="")


def _summary(df: pd.DataFrame, exact: dict, near: list) -> dict:
    reasons = pd.Series([x for lst in df["validation_reasons"] for x in lst], dtype=object)
    reasons = reasons.str.replace(r"exact duplicate of .*", "exact duplicate", regex=True) if len(reasons) else reasons
    audit: dict = {
        "created": utcnow(), "records": len(df),
        "status_counts": {k: int(x) for k, x in df["validation_status"].value_counts().items()},
        "reasons": {k: int(x) for k, x in reasons.value_counts().items()},
        "exact_duplicate_sets": len(exact), "near_duplicate_pairs": len(near),
        "independent_groups": int(df["group_id"].nunique()),
        "splits": {k: int(x) for k, x in df["split"].value_counts().items()},
        "missing_metadata_fraction": {c: round(float(df[c].isna().mean()), 3) for c in
                                      ("timestamp", "latitude", "elevation", "temperature", "humidity", "habitat", "license")},
        "modalities": {},
        "absence_note": "Missing occurrence records are never interpreted as evidence that a species is absent.",
    }
    ok = df[df["validation_status"] == Status.ACCEPTED.value]
    for m, g in ok.groupby("modality"):
        c = g["species_id"].value_counts()
        audit["modalities"][m] = {
            "accepted": len(g), "species": int(len(c)), "unlabelled": int((g["species_id"].isna() & g["noise_label"].isna()).sum()),
            "noise": int(g["noise_label"].notna().sum()), "samples_per_species": {k: int(x) for k, x in c.items()},
            "imbalance_ratio": round(float(c.max() / c.min()), 2) if len(c) else None}
    both = [set(g["species_id"].dropna()) for _, g in ok.groupby("modality")]
    audit["species_in_both_modalities"] = len(set.intersection(*both)) if len(both) == 2 else 0
    coverage = df["label_completeness"].fillna("unknown").value_counts()
    audit["annotation_completeness"] = {k: int(x) for k, x in coverage.items()}
    audit["median_quality"] = None if df["quality_score"].isna().all() else round(float(np.nanmedian(df["quality_score"])), 3)
    return audit
