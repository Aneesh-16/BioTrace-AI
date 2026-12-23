"""License normalisation and dataset version / provenance records."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from common import __version__
from common.io import stable_hash, utcnow, write_json


def normalise_license(value: str | None) -> str | None:
    """Map license names or Creative Commons URLs to one code; unknown text is returned lower-cased."""
    if not value or str(value).lower() in ("nan", "none"):
        return None
    v = str(value).strip().lower()
    if "publicdomain/zero" in v or v in ("cc0", "cc0_1_0", "cc0-1.0"):
        return "cc0"
    if "publicdomain" in v:
        return "public-domain"
    m = re.search(r"licenses/([a-z\-]+)", v)
    if m:
        return "cc-" + m.group(1).strip("-")
    m = re.match(r"cc[\s_\-]+(by(?:[\s_\-]+(?:nc|sa|nd))*)", v)
    if m:
        return "cc-" + re.sub(r"[\s_]+", "-", m.group(1))
    return v


def write_provenance(manifest: pd.DataFrame, out_dir: str | Path, sources: dict | None = None) -> dict:
    by_source = {}
    for source, g in manifest.groupby("source", dropna=False):
        by_source[str(source)] = {
            "records": int(len(g)),
            "licenses": {str(k): int(v) for k, v in g["license"].value_counts(dropna=False).items()},
            "species": int(g["species_id"].nunique()),
        }
    checksums = sorted(str(c) for c in manifest["file_checksum"].dropna())
    record = {
        "created": utcnow(), "biotrace_version": __version__,
        "dataset_version": stable_hash(checksums), "media_files": len(checksums),
        "sources": by_source, "collection": sources or {},
        "attribution": "Per-record attribution and source URLs are stored in validated_manifest.parquet.",
    }
    write_json(Path(out_dir) / "dataset_provenance.json", record)
    return record
