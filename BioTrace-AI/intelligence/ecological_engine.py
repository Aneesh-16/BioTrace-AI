"""Explainable ecological plausibility from occurrence references. Supporting evidence only: it never vetoes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from common.io import get_logger
from preprocessing.ecological import CATEGORICAL, ecological_frame
from preprocessing.integration import haversine_km

log = get_logger(__name__)
FLOOR = 0.05      # documented ranges are incomplete, so no component can reach zero


class EcologicalEngine:
    def __init__(self, reference: pd.DataFrame, cfg, model=None, model_species: list[str] | None = None):
        self.cfg, self.model, self.model_species = cfg, model, model_species or []
        self.by_species = {s: g.reset_index(drop=True) for s, g in reference.groupby("species_id")} if len(reference) else {}

    @classmethod
    def load(cls, directory: str | Path, cfg) -> "EcologicalEngine":
        d, model, species = Path(directory), None, None
        ref = pd.read_parquet(d / "ecological_reference.parquet")
        if (d / "ecological_model.cbm").exists():
            from catboost import CatBoostClassifier
            model = CatBoostClassifier()
            model.load_model(str(d / "ecological_model.cbm"))
            species = [str(c) for c in model.classes_]
        return cls(ref, cfg, model, species)

    def _geographic(self, g: pd.DataFrame, c: dict):
        pts = g.dropna(subset=["latitude", "longitude"])
        if c["latitude"] is None or len(pts) < self.cfg.min_occurrences:
            return None, []
        d = haversine_km(c["latitude"], c["longitude"], pts["latitude"].to_numpy(float), pts["longitude"].to_numpy(float))
        order = np.argsort(d)[:3]
        refs = [{"reference": str(pts["reference"].iloc[i]), "distance_km": round(float(d[i]), 1)} for i in order]
        # Mean of the three nearest distances: one misplaced record cannot make a location look normal.
        return float(max(FLOOR, np.exp(-d[order].mean() / self.cfg.geographic_scale_km))), refs

    def _seasonal(self, g: pd.DataFrame, c: dict):
        months = g["month"].dropna().astype(int)
        if c["month"] is None or len(months) < self.cfg.min_seasonal_occurrences:
            return None
        h = np.bincount(months, minlength=13)[1:].astype(float)
        h = (np.roll(h, 1) + 2 * h + np.roll(h, -1)) / 4
        return float(max(FLOOR, h[c["month"] - 1] / h.max()))

    def _habitat(self, g: pd.DataFrame, c: dict):
        seen = g["habitat"].dropna().astype(str).str.lower().str.strip()
        if c["habitat"] is None or len(seen) < self.cfg.min_occurrences:
            return None
        share = seen.value_counts(normalize=True)
        return float(max(FLOOR, min(1.0, share.get(str(c["habitat"]).lower().strip(), 0.0) / share.iloc[0])))

    def _range(self, g: pd.DataFrame, c: dict, field: str):
        v = pd.to_numeric(g[field], errors="coerce").dropna()
        if c[field] is None or len(v) < self.cfg.min_occurrences:
            return None
        lo, hi = np.quantile(v, [0.05, 0.95])
        width = max(hi - lo, 1e-6 + 0.1 * abs(hi), 1.0)
        outside = max(lo - c[field], c[field] - hi, 0.0)
        return float(max(FLOOR, np.exp(-2 * outside / width)))

    def assess(self, species_id: str | None, context: dict) -> dict:
        """Component scores are None when evidence is missing; None is neutral and never counts against a species."""
        g = self.by_species.get(species_id) if species_id else None
        out = {"species_id": species_id, "habitat_compatibility": None, "geographic_plausibility": None,
               "seasonal_plausibility": None, "elevation_plausibility": None, "temperature_plausibility": None,
               "humidity_plausibility": None, "plausibility": None, "ecological_unusualness": None,
               "supporting_references": [], "n_occurrences": 0 if g is None else len(g), "flags": [], "missing": [],
               "model_probability": None}
        if g is not None:
            out["geographic_plausibility"], out["supporting_references"] = self._geographic(g, context)
            out["seasonal_plausibility"] = self._seasonal(g, context)
            out["habitat_compatibility"] = self._habitat(g, context)
            for f in ("elevation", "temperature", "humidity"):
                out[f"{f}_plausibility"] = self._range(g, context, f)
        parts = {k: out[k] for k in ("geographic_plausibility", "seasonal_plausibility", "habitat_compatibility",
                                     "elevation_plausibility", "temperature_plausibility", "humidity_plausibility")}
        known = {k: v for k, v in parts.items() if v is not None}
        out["missing"] = [k for k, v in parts.items() if v is None]
        if known:
            p = float(np.exp(np.mean(np.log(list(known.values())))))       # geometric mean
            out["plausibility"], out["ecological_unusualness"] = p, 1 - p
            for k, v in known.items():
                if v < 0.2:
                    out["flags"].append(f"low {k.replace('_', ' ')} ({v:.2f}) compared with documented records")
        if self.model is not None and species_id in self.model_species:
            proba = self.model.predict_proba(ecological_frame([context]))[0]
            out["model_probability"] = float(proba[self.model_species.index(species_id)])
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}

    def shap_explanation(self, species_id: str, context: dict) -> list[dict]:
        """CatBoost's exact TreeSHAP values for one species (log-odds contributions)."""
        if self.model is None or species_id not in self.model_species:
            return []
        from catboost import Pool
        X = ecological_frame([context])
        sv = np.asarray(self.model.get_feature_importance(Pool(X, cat_features=CATEGORICAL), type="ShapValues"))
        sv = sv[0, self.model_species.index(species_id)] if sv.ndim == 3 else \
            sv[0] * (1 if self.model_species.index(species_id) == 1 else -1)
        rank = np.argsort(-np.abs(sv[:-1]))[:5]
        return [{"feature": X.columns[i], "value": None if pd.isna(X.iloc[0, i]) else X.iloc[0, i],
                 "shap": round(float(sv[i]), 4)} for i in rank]
