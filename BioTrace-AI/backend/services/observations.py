"""Observation lifecycle: store, analyse, persist, present."""
from __future__ import annotations

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.errors import ApiError
from backend.models import (ClusterMembership, Embedding, EnvironmentalRecord, EvidenceUnit, InferenceJob, InvestigationPriority,
                            MediaFile, Observation, Prediction, UnknownCluster)
from backend.schemas import EnvironmentIn
from common.io import clean
from common.schema import Decision, season_for

from .storage import StoredFile

INLINE = ("modality", "decision", "species_id", "closest_species_id", "confidence", "novelty", "biological_presence", "noise_score",
          "quality", "intervals", "bounding_box")
DETAILS = ("species_name", "closest_species_name", "uncertainty", "novelty_components", "nearest_references", "nearest_prototype",
           "detector_confidence", "ecology", "explanation", "corroboration")


def create(s: Session, files: list[StoredFile], env: EnvironmentIn, association: str, event_id: str | None) -> tuple[Observation, InferenceJob, list[str]]:
    """Identical media joins the event it was first seen in, so re-uploads never count as recurrence."""
    obs, duplicates = Observation(association=association, site_id=env.site_id, sensor_id=env.sensor_id, event_id=""), []
    s.add(obs)
    s.flush()
    original_event = None
    for i, f in enumerate(files):
        twin = s.scalars(select(MediaFile).where(MediaFile.sha256 == f.sha256).limit(1)).first()
        if twin:
            duplicates.append(f.original_name)
            original_event = original_event or twin.observation.event_id
        s.add(MediaFile(observation_id=obs.id, position=i, duplicate_of=(twin.duplicate_of or twin.id) if twin else None, **f.__dict__))
    obs.event_id = original_event or event_id or obs.id
    values = env.model_dump(exclude={"timestamp", "site_id", "sensor_id"})
    values["season"] = env.season or season_for(env.timestamp, env.latitude, env.longitude)
    offset = env.timestamp.utcoffset() if env.timestamp else None
    obs.environment = EnvironmentalRecord(recorded_at=env.timestamp, utc_offset_minutes=None if offset is None else int(offset.total_seconds() // 60), **values)
    job = InferenceJob(kind="inference", observation_id=obs.id)
    s.add(job)
    s.flush()
    return obs, job, duplicates


class ObservationProcessor:
    """Job handler for one observation."""

    def __init__(self, db, models, store, settings, recluster):
        self.db, self.models, self.store, self.settings, self.recluster = db, models, store, settings, recluster

    def __call__(self, job: InferenceJob) -> dict:
        engine = self.models.require()
        with self.db.session() as s:
            obs = s.get(Observation, job.observation_id)
            media, e = list(obs.media), obs.environment
            meta = {k: getattr(e, k) for k in ("latitude", "longitude", "elevation", "temperature", "humidity", "habitat", "season")}
            meta["timestamp"] = e.local_time
            clusters = [{**c.data, "independent_events": c.independent_events} for c in
                        s.scalars(select(UnknownCluster).where(UnknownCluster.model_version_id == engine.bundle.version))]
            association = obs.association
        audio = [m for m in media if m.modality == "audio"]
        images = [m for m in media if m.modality == "image"]
        result = engine.analyse(self.store.resolve(audio[0].path) if audio else None, [self.store.resolve(m.path) for m in images],
                                meta, association, clusters)
        with self.db.session.begin() as s:
            obs = s.get(Observation, job.observation_id)
            obs.units.clear()           # a retried job replaces partial output
            s.flush()
            touched = set()
            for i, sub in enumerate(result["subjects"]):
                media_id = audio[0].id if sub["modality"] == "audio" else images[sub["image_index"]].id
                unit = EvidenceUnit(observation_id=obs.id, media_id=media_id, position=i, **clean({k: sub.get(k) for k in INLINE}),
                                    details=clean({k: sub.get(k) for k in DETAILS}))
                unit.predictions = [Prediction(species_id=p["species_id"], rank=r, confidence=p["confidence"]) for r, p in enumerate(sub["top_species"])]
                if sub["embedding"] is not None:
                    z = getattr(engine.bundle, sub["modality"]).m.open_set.transform(sub["embedding"][None])[0].astype(np.float32)
                    unit.embedding = Embedding(model_version_id=engine.bundle.version, dim=len(z), vector=z.tobytes())
                if sub["priority"]:
                    unit.priority = InvestigationPriority(score=sub["priority"]["score"], band=sub["priority"]["band"], breakdown=sub["priority"])
                if sub["cluster"]:
                    unit.membership = ClusterMembership(cluster_id=sub["cluster"]["cluster_id"], distance=sub["cluster"]["distance"])
                    touched.add(sub["cluster"]["cluster_id"])
                s.add(unit)
            obs.decision, obs.model_version_id = result["decision"], engine.bundle.version
            obs.result = clean({k: result[k] for k in ("summary", "audio", "images", "fusion", "warnings", "latency_seconds")})
            s.flush()
            self.recluster.refresh(s, touched)
            unassigned = s.scalar(select(func.count()).select_from(EvidenceUnit).outerjoin(ClusterMembership).where(
                EvidenceUnit.decision == Decision.UNKNOWN.value, ClusterMembership.unit_id.is_(None)))
        every = self.settings.recluster_every
        if every and unassigned and unassigned % every == 0 and any(x["decision"] == Decision.UNKNOWN.value for x in result["subjects"]):
            self.recluster.rebuild()
        return {"decision": result["decision"], "subjects": len(result["subjects"])}


def media_out(m: MediaFile) -> dict:
    return {"media_id": m.id, "modality": m.modality, "original_name": m.original_name, "size_bytes": m.size_bytes,
            "duplicate_of": m.duplicate_of, "url": f"/v1/media/{m.id}",
            "spectrogram_url": f"/v1/media/{m.id}/spectrogram" if m.modality == "audio" else None}


def unit_out(u: EvidenceUnit, name) -> dict:
    d = u.details
    return {"unit_id": u.id, "media_id": u.media_id, **{k: getattr(u, k) for k in INLINE}, **{k: d.get(k) for k in DETAILS},
            "top_species": [{"species_id": p.species_id, "scientific_name": name(p.species_id), "confidence": p.confidence} for p in u.predictions],
            "cluster_id": u.membership.cluster_id if u.membership else None, "priority": u.priority.breakdown if u.priority else None}


def review_out(r) -> dict:
    return {"review_id": r.id, **{k: getattr(r, k) for k in ("unit_id", "reviewer", "verdict", "scientific_name", "comment", "created_at")}}


def observation_out(s: Session, obs_id: str, name) -> dict:
    obs = s.get(Observation, obs_id)
    if obs is None:
        raise ApiError(404, "NOT_FOUND", f"observation {obs_id} does not exist")
    e, r = obs.environment, obs.result or {}
    job = s.scalars(select(InferenceJob).where(InferenceJob.observation_id == obs.id).order_by(InferenceJob.created_at.desc())).first()
    return {"observation_id": obs.id, "event_id": obs.event_id, "status": obs.status, "error": job.error if job else None,
            "model_version": obs.model_version_id, "created_at": obs.created_at, "media": [media_out(m) for m in obs.media],
            "environment": {"timestamp": e.local_time, "site_id": obs.site_id, "sensor_id": obs.sensor_id,
                            **{k: getattr(e, k) for k in ("latitude", "longitude", "elevation", "temperature", "humidity", "habitat", "season")}},
            "decision": obs.decision, "summary": r.get("summary"), "decisions": [unit_out(u, name) for u in obs.units],
            "audio": r.get("audio"), "images": r.get("images") or [], "fusion": r.get("fusion"), "warnings": r.get("warnings") or [],
            "latency_seconds": r.get("latency_seconds"), "reviews": [review_out(x) for x in obs.reviews]}
