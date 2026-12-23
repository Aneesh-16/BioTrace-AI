"""Loads the bundle once and registers its species, version and shipped clusters."""
from __future__ import annotations

from sqlalchemy.orm import Session

from backend.config import Settings
from backend.errors import ApiError
from backend.models import ModelVersion, Species, UnknownCluster
from common.config import load_config
from common.io import clean, get_logger
from intelligence.engine import InferenceEngine

log = get_logger("backend.model")


class ModelService:
    def __init__(self, settings: Settings):
        self.settings, self.engine, self.error = settings, None, "model not loaded yet"

    def load(self, engine: InferenceEngine | None = None) -> None:
        try:
            self.engine = engine or InferenceEngine(self.settings.bundle, load_config(self.settings.config))
            self.error = None
            log.info("model %s loaded", self.version)
        except Exception as exc:        # the API stays up and /ready explains what is missing
            self.engine, self.error = None, f"{type(exc).__name__}: {exc}"
            log.error("model bundle not loaded: %s", self.error)

    @property
    def version(self) -> str | None:
        return self.engine.bundle.version if self.engine else None

    def require(self) -> InferenceEngine:
        if self.engine is None:
            raise ApiError(503, "MODEL_NOT_READY", "no model bundle is loaded, so predictions are unavailable", self.error)
        return self.engine

    def name(self, species_id: str | None) -> str | None:
        return self.engine.bundle.names.get(species_id, species_id) if self.engine and species_id else species_id

    def register(self, s: Session) -> None:
        if self.engine is None:
            return
        b, info = self.engine.bundle, self.engine.info()
        s.merge(ModelVersion(id=b.version, info=clean(info)))
        for sid in {x for names in info["species"].values() for x in names}:
            s.merge(Species(id=sid, scientific_name=b.names.get(sid, sid), taxonomy=b.taxonomy.get(sid),
                            modalities=[m for m, names in info["species"].items() if sid in names]))
        s.flush()
        for c in b.clusters:
            if s.get(UnknownCluster, c["cluster_id"]) is None:
                s.add(UnknownCluster(id=c["cluster_id"], model_version_id=b.version, modality=c["modality"], origin="training",
                                     independent_events=c["independent_events"], data=c))
