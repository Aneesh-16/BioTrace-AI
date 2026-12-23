"""Manifest loading and saving (CSV, JSON, Parquet)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from common.io import clean
from common.schema import to_manifest


def read_manifest(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
    elif path.suffix == ".json":
        df = pd.read_json(path)
    else:
        raise ValueError(f"unsupported manifest format: {path.suffix}")
    df = to_manifest(df)
    root = path.resolve().parent.parent
    # Relative paths are relative to the data set folder, so a data set can move between Windows and Kaggle.
    df["file_path"] = [None if p is None or p != p else str(p) if Path(p).is_absolute() else str(root / p) for p in df["file_path"]]
    return df


def relative_to(p, root: Path):
    if p is None or p != p:
        return None
    full = Path(p).resolve()
    return full.relative_to(root).as_posix() if full.is_relative_to(root) else str(p)


def write_manifest(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out, root = df.copy(), path.resolve().parent.parent
    out["file_path"] = [relative_to(p, root) for p in out["file_path"]]
    for c in ("quality_metrics", "taxonomy"):
        if c in out:
            out[c] = [json.dumps(clean(v)) if isinstance(v, dict) else v for v in out[c]]
    for c in ("timestamp", "source_id", "source_quality", "captive"):      # mixed source types -> text
        if c in out:
            out[c] = [None if pd.isna(v) else str(v) for v in out[c]]
    out["official_fold"] = pd.to_numeric(out["official_fold"], errors="coerce")
    out.to_parquet(path) if path.suffix == ".parquet" else out.to_csv(path, index=False)
    return path
