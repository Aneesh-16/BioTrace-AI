"""Supervision targets and masks. Unknown annotations are masked, never assumed."""
from __future__ import annotations

import numpy as np
import pandas as pd

from common.io import is_missing
from common.schema import as_list


def species_targets(rows: pd.DataFrame, species: list[str], presumed_negative_weight: float) -> tuple[np.ndarray, np.ndarray]:
    """Recording-level targets Y and weights M, both (rows, species)."""
    pos = {s: i for i, s in enumerate(species)}
    Y, M = np.zeros((len(rows), len(species)), np.float32), np.zeros((len(rows), len(species)), np.float32)
    for i, r in enumerate(rows.to_dict("records")):
        if not is_missing(r["noise_label"]):
            M[i] = 1.0                                  # verified non-biological clip: every species is absent
            continue
        if is_missing(r["species_id"]):
            continue                                    # identity unknown: no species supervision
        complete = r["label_completeness"] == "complete"
        M[i] = 1.0 if complete else presumed_negative_weight
        for s in as_list(r.get("additional_species_ids")):
            if s in pos:
                Y[i, pos[s]], M[i, pos[s]] = (1, 1) if complete else (0, 0)
        for s in (r["species_id"], r.get("mixed_species_id")):
            if not is_missing(s) and s in pos:
                Y[i, pos[s]] = M[i, pos[s]] = 1
    return Y, M


def presence_targets(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    noise = rows["noise_label"].notna().to_numpy()
    bio = (rows["species_id"].notna() | rows["biological_label"].isin([True, "True", 1])).to_numpy()
    return (bio & ~noise)[:, None].astype(np.float32), (bio | noise)[:, None].astype(np.float32)


def noise_targets(rows: pd.DataFrame, classes: list[str], presumed_negative_weight: float) -> tuple[np.ndarray, np.ndarray]:
    pos = {c: i for i, c in enumerate(classes)}
    Y, M = np.zeros((len(rows), len(classes)), np.float32), np.zeros((len(rows), len(classes)), np.float32)
    mixed = rows["mixed_noise_label"] if "mixed_noise_label" in rows else pd.Series([None] * len(rows))
    for i, (label, completeness, mix) in enumerate(zip(rows["noise_label"], rows["label_completeness"], mixed)):
        M[i] = 1.0 if completeness == "complete" else presumed_negative_weight   # field recordings may hold unlisted noise
        for name in (label, mix):
            if not is_missing(name) and name in pos:
                Y[i, pos[name]] = M[i, pos[name]] = 1
    return Y, M
