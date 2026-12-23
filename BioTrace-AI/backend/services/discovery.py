"""Clusters of unfamiliar subjects: rebuild, incremental statistics and cross-modal links."""
from __future__ import annotations

import threading

import numpy as np
import pandas as pd
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from backend.errors import ApiError
from backend.models import ClusterMembership, Embedding, EvidenceUnit, InvestigationPriority, Observation, UnknownCluster
from backend.models.tables import now
from common.schema import Decision
from intelligence.clustering import assign_to_cluster, build_clusters, cross_modal_links, project_2d
from intelligence.priority import discovery_priority, recurrence_score


class DiscoveryService:
    def __init__(self, db, models):
        self.db, self.models, self._lock = db, models, threading.Lock()

    def _units(self, s: Session, version: str, cluster_id: str | None = None) -> tuple[pd.DataFrame, list[np.ndarray]]:
        q = select(EvidenceUnit, Observation, Embedding).join(Observation, EvidenceUnit.observation_id == Observation.id).join(
            Embedding, Embedding.unit_id == EvidenceUnit.id).where(Embedding.model_version_id == version,
                                                                  EvidenceUnit.decision == Decision.UNKNOWN.value)
        if cluster_id:
            q = q.join(ClusterMembership, ClusterMembership.unit_id == EvidenceUnit.id).where(ClusterMembership.cluster_id == cluster_id)
        rows, vectors = [], []
        for u, o, e in s.execute(q.order_by(Observation.created_at, EvidenceUnit.position)):
            env = o.environment
            rows.append({"item_id": u.id, "modality": u.modality, "event_id": o.event_id, "site_id": o.site_id, "latitude": env.latitude,
                         "longitude": env.longitude, "timestamp": env.recorded_at, "novelty": u.novelty, "quality": u.quality,
                         "noise_score": u.noise_score, "closest_species_id": u.closest_species_id, "habitat": env.habitat,
                         "cluster_id": u.membership.cluster_id if u.membership else None})
            vectors.append(np.frombuffer(e.vector, np.float32))
        return pd.DataFrame(rows), vectors

    def rebuild(self) -> dict:
        """Units close to a shipped cluster join it; the rest are clustered again from scratch."""
        engine = self.models.require()
        version, cfg = engine.bundle.version, engine.cfg.discovery
        with self._lock, self.db.session.begin() as s:
            items, vectors = self._units(s, version)
            s.execute(delete(ClusterMembership))
            s.execute(delete(UnknownCluster).where(UnknownCluster.origin == "observations"))
            shipped = [c.data for c in s.scalars(select(UnknownCluster).where(UnknownCluster.model_version_id == version))]
            s.expire_all()
            created = assigned = 0
            for modality in ("audio", "image"):
                pos = [i for i in range(len(items)) if items["modality"].iloc[i] == modality]
                rest = []
                for i in pos:
                    hit = assign_to_cluster(vectors[i], shipped, modality)
                    if hit:
                        s.add(ClusterMembership(unit_id=items["item_id"].iloc[i], cluster_id=hit["cluster_id"], distance=hit["distance"]))
                        assigned += 1
                    else:
                        rest.append(i)
                if not rest:
                    continue
                for c in build_clusters(items.iloc[rest], np.stack([vectors[i] for i in rest]), modality, cfg)[0]:
                    s.add(UnknownCluster(id=c["cluster_id"], model_version_id=version, modality=modality, origin="observations",
                                         independent_events=c["independent_events"], data=c))
                    s.flush()
                    s.add_all(ClusterMembership(unit_id=m["item_id"], cluster_id=c["cluster_id"], distance=m["medoid_distance"]) for m in c["members"])
                    created, assigned = created + 1, assigned + c["size"]
            s.flush()
            self.refresh(s, {c for c, in s.execute(select(UnknownCluster.id))}, set(items["item_id"]) if len(items) else set())
            return {"candidates": len(items), "clusters_created": created, "assigned": assigned, "unassigned": len(items) - assigned}

    def refresh(self, s: Session, cluster_ids: set[str], unit_ids: set[str] = frozenset()) -> None:
        """Recount independent events, then recompute the recurrence part of every affected priority."""
        s.flush()
        for cid in cluster_ids:
            c = s.get(UnknownCluster, cid)
            members = s.execute(select(EvidenceUnit.id, Observation.event_id).join(Observation, EvidenceUnit.observation_id == Observation.id)
                                .join(ClusterMembership, ClusterMembership.unit_id == EvidenceUnit.id).where(ClusterMembership.cluster_id == cid)).all()
            shipped = c.data["independent_events"] if c.origin == "training" else 0
            c.independent_events, c.updated_at = shipped + len({ev for _, ev in members}), now()
            for uid, _ in members:
                self._reprioritise(s, uid, c.independent_events)
            unit_ids = set(unit_ids) - {uid for uid, _ in members}
        for uid in unit_ids:
            self._reprioritise(s, uid, 1)

    def _reprioritise(self, s: Session, unit_id: str, events: int) -> None:
        p = s.get(InvestigationPriority, unit_id)
        if p is None:
            return
        cfg = self.models.require().cfg.priority
        values = {k: v["value"] for k, v in p.breakdown["components"].items()}
        values["recurrence"] = recurrence_score(events, cfg["recurrence_saturation"])
        p.breakdown = discovery_priority(values, cfg)
        p.score, p.band = p.breakdown["score"], p.breakdown["band"]

    def summary_row(self, s: Session, c: UnknownCluster) -> dict:
        """Statistics from current members; a shipped cluster also keeps its training statistics."""
        d, version = dict(c.data), c.model_version_id
        items, _ = self._units(s, version, c.id)
        out = {k: d[k] for k in ("size", "locations", "distinct_dates", "first_seen", "last_seen", "mean_novelty", "mean_quality",
                                 "mean_noise", "closest_species_id", "artefact_risk", "status")}
        if len(items):
            dates = pd.to_datetime(items["timestamp"], errors="coerce", utc=True).dropna().dt.date.astype(str)
            places = set(items["site_id"].dropna()) | {(round(a, 2), round(b, 2)) for a, b, site in
                                                      zip(items["latitude"], items["longitude"], items["site_id"]) if site is None and a is not None and a == a}
            base = d if c.origin == "training" else {"size": 0, "locations": 0, "distinct_dates": 0}
            out.update(size=base["size"] + len(items), locations=base["locations"] + len(places), distinct_dates=base["distinct_dates"] + dates.nunique(),
                       mean_novelty=round(float(items["novelty"].mean()), 4), mean_quality=round(float(items["quality"].mean()), 4))
            seen = [x for x in (out["first_seen"], out["last_seen"], *dates) if x]
            out["first_seen"], out["last_seen"] = (min(seen), max(seen)) if seen else (None, None)
        return {"cluster_id": c.id, "modality": c.modality, "origin": c.origin, "independent_events": c.independent_events, **out,
                "closest_species_name": self.models.name(out["closest_species_id"])}

    def detail(self, s: Session, cluster_id: str) -> dict:
        c = s.get(UnknownCluster, cluster_id)
        if c is None:
            raise ApiError(404, "NOT_FOUND", f"cluster {cluster_id} does not exist")
        items, vectors = self._units(s, c.model_version_id, c.id)
        xy, method = project_2d(np.stack(vectors)) if vectors else (np.zeros((0, 2)), None)
        dist = {m.unit_id: m.distance for m in c.memberships}
        units = {u.id: u for u in s.scalars(select(EvidenceUnit).where(EvidenceUnit.id.in_(list(dist))))}
        members = [{"unit_id": i, "observation_id": units[i].observation_id, "media_id": units[i].media_id, "distance": dist[i],
                    "novelty": units[i].novelty, "quality": units[i].quality, "x": float(a), "y": float(b)} for i, (a, b) in zip(items.get("item_id", []), xy)]
        return {**self.summary_row(s, c), "members": members, "projection": method, "habitats": c.data["habitats"],
                "reference_members": [m["item_id"] for m in c.data["members"]] if c.origin == "training" else [],
                "representative_ids": c.data["representatives"], "medoid_id": c.data["medoid_item_id"], "linked_clusters": self._links(s, c)}

    def _links(self, s: Session, c: UnknownCluster) -> list[dict]:
        items, _ = self._units(s, c.model_version_id)
        if not len(items):
            return []
        items = items[items["cluster_id"].notna()]
        a, b = items[items["modality"] == "audio"].reset_index(drop=True), items[items["modality"] == "image"].reset_index(drop=True)
        if not len(a) or not len(b) or self.models.engine is None:
            return []
        return [x for x in cross_modal_links(a, b, self.models.engine.cfg.discovery) if c.id in (x["audio_cluster"], x["image_cluster"])]
