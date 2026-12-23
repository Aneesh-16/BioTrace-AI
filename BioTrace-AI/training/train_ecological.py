"""Stage 10: optional CatBoost ecological model, with a check for site shortcuts."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from common.io import get_logger
from preprocessing.ecological import CATEGORICAL, build_context, ecological_frame

log = get_logger(__name__)


def train_ecological(manifest: pd.DataFrame, cfg, out: Path) -> dict:
    """Trains only when labelled, located and dated observations are sufficient; otherwise rules alone are used."""
    m = manifest[(manifest["split"] == "train") & manifest["species_id"].notna() & manifest["latitude"].notna() & manifest["timestamp"].notna()]
    counts = m["species_id"].value_counts()
    species = sorted(counts.index[counts >= cfg.ecology.min_samples_per_species])
    if cfg.ecology.train_classifier == "never" or len(species) < 3:
        return {"trained": False, "reason": "fewer than 3 species have enough located and dated training observations"}
    from catboost import CatBoostClassifier
    from sklearn.model_selection import GroupKFold, StratifiedKFold
    m = m[m["species_id"].isin(species)]
    X, y = ecological_frame([build_context(r) for r in m.to_dict("records")]), m["species_id"].to_numpy().astype(str)
    place = (m["latitude"].round(1).astype(str) + "," + m["longitude"].round(1).astype(str)).to_numpy()

    def model():
        return CatBoostClassifier(iterations=200, depth=4, learning_rate=0.08, l2_leaf_reg=6, loss_function="MultiClass",
                                  auto_class_weights="Balanced", random_seed=cfg.project.seed, verbose=False, allow_writing_files=False)

    def cv(splitter, groups=None) -> float:
        scores = []
        for tr, te in splitter.split(X, y, groups):
            seen = np.isin(y[te], y[tr])
            if len(np.unique(y[tr])) > 1 and seen.any():
                pred = model().fit(X.iloc[tr], y[tr], cat_features=CATEGORICAL).predict(X.iloc[te[seen]]).ravel()
                scores.append(float(np.mean(pred == y[te[seen]])))
        return float(np.mean(scores)) if scores else float("nan")

    random_cv = cv(StratifiedKFold(3, shuffle=True, random_state=cfg.project.seed))
    n_places = len(np.unique(place))
    site_cv = cv(GroupKFold(3), place) if n_places >= 3 else float("nan")
    chance = 1 / len(species)
    useful = np.isfinite(site_cv) and site_cv > 1.5 * chance
    report = {"trained": bool(useful), "species": species, "samples": len(m), "random_cv_accuracy": random_cv,
              "new_place_cv_accuracy": site_cv, "chance": chance, "places": n_places,
              "shortcut_gap": random_cv - site_cv if np.isfinite(site_cv) else None,
              "interpretation": "A large gap means the model memorises places instead of learning ecology."}
    if useful:
        model().fit(X, y, cat_features=CATEGORICAL).save_model(str(Path(out) / "ecological_model.cbm"))
    else:
        report["reason"] = "the model does not generalise to new places, so rules alone are used"
    return report
