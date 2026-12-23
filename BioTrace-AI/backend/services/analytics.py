"""Dashboard aggregates."""
from __future__ import annotations

from collections import Counter, defaultdict

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from backend.models import EnvironmentalRecord, EvidenceUnit, ExpertReview, InvestigationPriority, Observation, UnknownCluster
from common.schema import Decision

KNOWN, UNKNOWN = Decision.KNOWN.value, Decision.UNKNOWN.value


def counts(s: Session, column) -> dict[str, int]:
    return {str(k): n for k, n in s.execute(select(column, func.count()).group_by(column)) if k is not None}


def rounded(v) -> float | None:
    return None if v is None else round(float(v), 4)


def summary(s: Session) -> dict:
    months = Counter((e.local_time or c).strftime("%Y-%m") for e, c in s.execute(
        select(EnvironmentalRecord, Observation.created_at).join(Observation, EnvironmentalRecord.observation_id == Observation.id)))
    decisions = counts(s, EvidenceUnit.decision)
    return {"observations": s.scalar(select(func.count()).select_from(Observation)), "by_status": counts(s, Observation.status),
            "subjects_by_decision": {d.value: decisions.get(d.value, 0) for d in Decision},
            "distinct_known_species": s.scalar(select(func.count(func.distinct(EvidenceUnit.species_id))).where(EvidenceUnit.decision == KNOWN)),
            "unfamiliar_candidates": decisions.get(UNKNOWN, 0), "clusters": s.scalar(select(func.count()).select_from(UnknownCluster)),
            "priority_bands": counts(s, InvestigationPriority.band),
            "mean_confidence_known": rounded(s.scalar(select(func.avg(EvidenceUnit.confidence)).where(EvidenceUnit.decision == KNOWN))),
            "mean_quality": rounded(s.scalar(select(func.avg(EvidenceUnit.quality)))), "reviews": s.scalar(select(func.count()).select_from(ExpertReview)),
            "observations_per_month": dict(sorted(months.items()))}


def species_distribution(s: Session, name) -> list[dict]:
    """Accepted known species only. Counts reflect sampling effort, not abundance."""
    groups: dict[str, list] = defaultdict(list)
    for u, o, e in s.execute(select(EvidenceUnit, Observation, EnvironmentalRecord).join(Observation, EvidenceUnit.observation_id == Observation.id).join(
            EnvironmentalRecord, EnvironmentalRecord.observation_id == Observation.id).where(EvidenceUnit.decision == KNOWN)):
        groups[u.species_id].append((u, o, e))
    out = [{"species_id": sid, "scientific_name": name(sid), "subjects": len(g), "independent_events": len({o.event_id for _, o, _ in g}),
            "by_modality": dict(Counter(u.modality for u, _, _ in g)),
            "by_month": dict(sorted(Counter(e.local_time.strftime("%Y-%m") for _, _, e in g if e.recorded_at).items())),
            "by_habitat": dict(Counter(e.habitat for _, _, e in g if e.habitat)),
            "mean_confidence": rounded(sum(u.confidence for u, _, _ in g) / len(g))} for sid, g in groups.items()]
    return sorted(out, key=lambda x: -x["independent_events"])


def geographic(s: Session, decimals: int, name, decision: str | None, limit: int) -> list[dict]:
    q = select(Observation, EnvironmentalRecord).join(EnvironmentalRecord).where(
        EnvironmentalRecord.latitude.is_not(None), EnvironmentalRecord.longitude.is_not(None)).options(
        selectinload(Observation.units).selectinload(EvidenceUnit.priority)).order_by(Observation.created_at.desc()).limit(limit)
    if decision:
        q = q.where(Observation.units.any(EvidenceUnit.decision == decision))
    return [{"observation_id": o.id, "latitude": round(e.latitude, decimals), "longitude": round(e.longitude, decimals), "decision": o.decision,
             "species": sorted({name(u.species_id) for u in o.units if u.species_id}), "recorded_at": e.local_time,
             "max_priority": max((u.priority.score for u in o.units if u.priority), default=None)} for o, e in s.execute(q)]
