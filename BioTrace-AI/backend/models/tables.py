"""Database entities. Media files stay on disk; only their metadata is stored here."""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import JSON, DateTime as SADateTime, Float, ForeignKey, Index, Integer, LargeBinary, String, Text, UniqueConstraint
from sqlalchemy.types import TypeDecorator
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base


class DateTime(TypeDecorator):
    """Always UTC and timezone-aware, on SQLite as well as PostgreSQL."""
    impl, cache_ok = SADateTime(timezone=True), True

    def __init__(self, timezone: bool = True):
        super().__init__()

    def process_bind_param(self, value, dialect):
        return None if value is None else (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)

    def process_result_value(self, value, dialect):
        return None if value is None else value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def new_id() -> str:
    return uuid.uuid4().hex


def now() -> datetime:
    return datetime.now(timezone.utc)


class Species(Base):
    __tablename__ = "species"
    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    scientific_name: Mapped[str] = mapped_column(String(256))
    taxonomy: Mapped[dict | None] = mapped_column(JSON)
    modalities: Mapped[list] = mapped_column(JSON, default=list)


class ModelVersion(Base):
    __tablename__ = "model_versions"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    info: Mapped[dict] = mapped_column(JSON)
    loaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Observation(Base):
    __tablename__ = "observations"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    event_id: Mapped[str] = mapped_column(String(256), index=True)
    site_id: Mapped[str | None] = mapped_column(String(256), index=True)
    sensor_id: Mapped[str | None] = mapped_column(String(256))
    association: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)      # queued | running | completed | failed
    decision: Mapped[str | None] = mapped_column(String(32), index=True)
    model_version_id: Mapped[str | None] = mapped_column(ForeignKey("model_versions.id"))
    result: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
    media: Mapped[list["MediaFile"]] = relationship(back_populates="observation", order_by="MediaFile.position", cascade="all, delete-orphan")
    environment: Mapped["EnvironmentalRecord | None"] = relationship(cascade="all, delete-orphan", uselist=False)
    units: Mapped[list["EvidenceUnit"]] = relationship(back_populates="observation", order_by="EvidenceUnit.position", cascade="all, delete-orphan")
    reviews: Mapped[list["ExpertReview"]] = relationship(order_by="ExpertReview.created_at", cascade="all, delete-orphan")


class MediaFile(Base):
    __tablename__ = "media_files"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    observation_id: Mapped[str] = mapped_column(ForeignKey("observations.id", ondelete="CASCADE"), index=True)
    position: Mapped[int] = mapped_column(Integer)
    modality: Mapped[str] = mapped_column(String(8))
    path: Mapped[str] = mapped_column(Text)                    # relative to the media directory
    original_name: Mapped[str] = mapped_column(String(256))
    content_type: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    duplicate_of: Mapped[str | None] = mapped_column(String(32))
    observation: Mapped[Observation] = relationship(back_populates="media")


class EnvironmentalRecord(Base):
    __tablename__ = "environmental_records"
    observation_id: Mapped[str] = mapped_column(ForeignKey("observations.id", ondelete="CASCADE"), primary_key=True)
    recorded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    latitude: Mapped[float | None] = mapped_column(Float)
    longitude: Mapped[float | None] = mapped_column(Float)
    elevation: Mapped[float | None] = mapped_column(Float)
    temperature: Mapped[float | None] = mapped_column(Float)
    humidity: Mapped[float | None] = mapped_column(Float)
    habitat: Mapped[str | None] = mapped_column(String(128))
    season: Mapped[str | None] = mapped_column(String(32))
    utc_offset_minutes: Mapped[int | None] = mapped_column(Integer)      # None when the client sent no time zone

    @property
    def local_time(self) -> datetime | None:
        """Time at the recording site. Time of day and season depend on it, so it is never replaced by UTC."""
        if self.recorded_at is None:
            return None
        if self.utc_offset_minutes is None:
            return self.recorded_at.replace(tzinfo=None)
        return self.recorded_at.astimezone(timezone(timedelta(minutes=self.utc_offset_minutes)))


class EvidenceUnit(Base):
    """One subject: an animal region in an image, or a group of sound windows."""
    __tablename__ = "evidence_units"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    observation_id: Mapped[str] = mapped_column(ForeignKey("observations.id", ondelete="CASCADE"), index=True)
    media_id: Mapped[str | None] = mapped_column(ForeignKey("media_files.id"))
    position: Mapped[int] = mapped_column(Integer)
    modality: Mapped[str] = mapped_column(String(8))
    decision: Mapped[str] = mapped_column(String(32), index=True)
    species_id: Mapped[str | None] = mapped_column(String(128), index=True)
    closest_species_id: Mapped[str | None] = mapped_column(String(128))
    confidence: Mapped[float | None] = mapped_column(Float)
    novelty: Mapped[float | None] = mapped_column(Float)
    biological_presence: Mapped[float | None] = mapped_column(Float)
    noise_score: Mapped[float | None] = mapped_column(Float)
    quality: Mapped[float] = mapped_column(Float)
    bounding_box: Mapped[list | None] = mapped_column(JSON)
    intervals: Mapped[list | None] = mapped_column(JSON)
    details: Mapped[dict] = mapped_column(JSON)
    observation: Mapped[Observation] = relationship(back_populates="units")
    embedding: Mapped["Embedding | None"] = relationship(cascade="all, delete-orphan", uselist=False)
    priority: Mapped["InvestigationPriority | None"] = relationship(cascade="all, delete-orphan", uselist=False)
    membership: Mapped["ClusterMembership | None"] = relationship(cascade="all, delete-orphan", uselist=False)
    predictions: Mapped[list["Prediction"]] = relationship(cascade="all, delete-orphan", order_by="Prediction.rank")


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    unit_id: Mapped[str] = mapped_column(ForeignKey("evidence_units.id", ondelete="CASCADE"), index=True)
    species_id: Mapped[str] = mapped_column(String(128), index=True)
    rank: Mapped[int] = mapped_column(Integer)
    confidence: Mapped[float] = mapped_column(Float)


class Embedding(Base):
    """Standardised float32 vector. Only comparable within one model version and modality."""
    __tablename__ = "embeddings"
    unit_id: Mapped[str] = mapped_column(ForeignKey("evidence_units.id", ondelete="CASCADE"), primary_key=True)
    model_version_id: Mapped[str] = mapped_column(ForeignKey("model_versions.id"), index=True)
    dim: Mapped[int] = mapped_column(Integer)
    vector: Mapped[bytes] = mapped_column(LargeBinary)


class UnknownCluster(Base):
    __tablename__ = "unknown_clusters"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_version_id: Mapped[str] = mapped_column(ForeignKey("model_versions.id"), index=True)
    modality: Mapped[str] = mapped_column(String(8))
    origin: Mapped[str] = mapped_column(String(16))             # training (shipped in the bundle) | observations
    independent_events: Mapped[int] = mapped_column(Integer)
    data: Mapped[dict] = mapped_column(JSON)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    memberships: Mapped[list["ClusterMembership"]] = relationship(cascade="all, delete-orphan", back_populates="cluster")


class ClusterMembership(Base):
    __tablename__ = "cluster_memberships"
    unit_id: Mapped[str] = mapped_column(ForeignKey("evidence_units.id", ondelete="CASCADE"), primary_key=True)
    cluster_id: Mapped[str] = mapped_column(ForeignKey("unknown_clusters.id", ondelete="CASCADE"), index=True)
    distance: Mapped[float] = mapped_column(Float)
    cluster: Mapped[UnknownCluster] = relationship(back_populates="memberships")


class InvestigationPriority(Base):
    __tablename__ = "investigation_priorities"
    unit_id: Mapped[str] = mapped_column(ForeignKey("evidence_units.id", ondelete="CASCADE"), primary_key=True)
    score: Mapped[float] = mapped_column(Float, index=True)
    band: Mapped[str] = mapped_column(String(16), index=True)
    breakdown: Mapped[dict] = mapped_column(JSON)


class ExpertReview(Base):
    __tablename__ = "expert_reviews"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    observation_id: Mapped[str] = mapped_column(ForeignKey("observations.id", ondelete="CASCADE"), index=True)
    unit_id: Mapped[str | None] = mapped_column(ForeignKey("evidence_units.id"))
    reviewer: Mapped[str] = mapped_column(String(128))
    verdict: Mapped[str] = mapped_column(String(32))
    scientific_name: Mapped[str | None] = mapped_column(String(256))
    comment: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class InferenceJob(Base):
    __tablename__ = "inference_jobs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    kind: Mapped[str] = mapped_column(String(16))               # inference | recluster
    observation_id: Mapped[str | None] = mapped_column(ForeignKey("observations.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    error: Mapped[str | None] = mapped_column(Text)
    result: Mapped[dict | None] = mapped_column(JSON)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


Index("ix_units_decision_modality", EvidenceUnit.decision, EvidenceUnit.modality)
UniqueConstraint(Prediction.unit_id, Prediction.rank)
