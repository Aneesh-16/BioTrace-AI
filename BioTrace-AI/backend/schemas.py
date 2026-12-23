"""Request and response contracts."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

DecisionName = Literal["KNOWN_SPECIES", "POTENTIALLY_UNKNOWN", "ENVIRONMENTAL_NOISE", "AMBIGUOUS"]
JobStatus = Literal["queued", "running", "completed", "failed"]
Unit = Field(default=None, ge=0, le=1)


class Schema(BaseModel):
    model_config = ConfigDict(protected_namespaces=())


class ErrorBody(Schema):
    code: str
    message: str
    details: Any | None = None


class ErrorResponse(Schema):
    error: ErrorBody


class Association(str, Enum):
    """How the audio and images are known to belong together."""
    verified_event = "verified_event"
    spatiotemporal = "spatiotemporal"
    unverified = "unverified"


class EnvironmentIn(Schema):
    """All fields are optional. Missing values are treated as neutral, never guessed."""
    model_config = ConfigDict(extra="forbid")
    timestamp: datetime | None = None
    latitude: float | None = Field(None, ge=-90, le=90)
    longitude: float | None = Field(None, ge=-180, le=180)
    elevation: float | None = Field(None, ge=-450, le=9000, description="metres")
    temperature: float | None = Field(None, ge=-60, le=60, description="degrees Celsius")
    humidity: float | None = Field(None, ge=0, le=100, description="percent")
    habitat: str | None = Field(None, max_length=128)
    season: str | None = Field(None, max_length=32)
    site_id: str | None = Field(None, max_length=256)
    sensor_id: str | None = Field(None, max_length=256)


class ObservationAccepted(Schema):
    observation_id: str
    job_id: str
    status: JobStatus
    model_version: str
    duplicate_media: list[str] = Field(default=[], description="names of uploaded files that were already in the database")
    links: dict[str, str]


class SpeciesScore(Schema):
    species_id: str
    scientific_name: str | None = None
    confidence: float


class Reference(Schema):
    species_id: str
    reference_id: str
    cosine_distance: float


class Ecology(Schema):
    species_id: str | None
    plausibility: float | None
    ecological_unusualness: float | None
    habitat_compatibility: float | None
    geographic_plausibility: float | None
    seasonal_plausibility: float | None
    elevation_plausibility: float | None
    temperature_plausibility: float | None
    humidity_plausibility: float | None
    model_probability: float | None
    n_occurrences: int
    supporting_references: list[dict]
    flags: list[str]
    missing: list[str]
    shap: list[dict] | None = Field(None, description="TreeSHAP contributions of the ecological model, when one was trained")


class Explanation(Schema):
    headline: str
    decision_reasons: list[str]
    supporting_evidence: list[str]
    contrary_evidence: list[str]
    missing_evidence: list[str]
    caution: str | None = None
    method: str


class PriorityOut(Schema):
    score: float = Field(ge=0, le=100)
    band: Literal["Critical", "High", "Medium", "Low"]
    components: dict[str, dict[str, float | None]]
    missing_components: list[str]
    note: str


class DecisionOut(Schema):
    """One animal region or one group of sounds."""
    unit_id: str
    modality: Literal["audio", "image"]
    media_id: str | None
    decision: DecisionName
    species_id: str | None = Field(description="set only for KNOWN_SPECIES")
    species_name: str | None
    closest_species_id: str | None
    closest_species_name: str | None
    confidence: float | None
    uncertainty: float | None
    novelty: float | None
    novelty_components: dict[str, float]
    biological_presence: float | None
    noise_score: float | None
    quality: float
    top_species: list[SpeciesScore]
    nearest_references: list[Reference]
    bounding_box: list[float] | None = Field(None, description="[x, y, width, height], normalised to 0-1")
    detector_confidence: float | None = None
    intervals: list[list[float]] | None = Field(None, description="[start, end] in seconds")
    ecology: Ecology
    cluster_id: str | None
    priority: PriorityOut | None
    explanation: Explanation


class AttributionOut(Schema):
    unit_id: str
    species_id: str
    grid: list[list[float]]
    grid_size: int
    crop_size: list[int]
    method: str
    png_url: str


class MediaOut(Schema):
    media_id: str
    modality: Literal["audio", "image"]
    original_name: str
    size_bytes: int
    duplicate_of: str | None
    url: str
    spectrogram_url: str | None


class FusionOut(Schema):
    applied: bool
    association: str
    association_reliability: float
    weights: dict[str, float]
    fused_species: list[dict]
    conflicts: list[dict]
    corroborated_species: list[str]
    missing_modalities: list[str]
    strategy: str
    validated_on_paired_data: bool
    reason: str | None


class ReviewOut(Schema):
    review_id: str
    unit_id: str | None
    reviewer: str
    verdict: str
    scientific_name: str | None
    comment: str | None
    created_at: datetime


class ObservationOut(Schema):
    observation_id: str
    event_id: str
    status: JobStatus
    error: str | None = None
    model_version: str | None
    created_at: datetime
    media: list[MediaOut]
    environment: dict[str, Any]
    decision: DecisionName | None = Field(None, description="most actionable decision; see `decisions` for every subject")
    summary: str | None = None
    decisions: list[DecisionOut] = []
    audio: dict | None = None
    images: list[dict] = []
    fusion: FusionOut | None = None
    warnings: list[str] = []
    latency_seconds: float | None = None
    reviews: list[ReviewOut] = []


class JobOut(Schema):
    job_id: str
    kind: str
    observation_id: str | None
    status: JobStatus
    error: str | None
    result: dict | None
    attempts: int
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class SpeciesOut(Schema):
    species_id: str
    scientific_name: str
    taxonomy: dict | None
    modalities: list[str]
    accepted_observations: int


class ClusterOut(Schema):
    cluster_id: str
    modality: Literal["audio", "image"]
    origin: Literal["training", "observations"]
    size: int
    independent_events: int
    locations: int
    distinct_dates: int
    first_seen: str | None
    last_seen: str | None
    mean_novelty: float | None
    mean_quality: float | None
    mean_noise: float | None
    closest_species_id: str | None
    closest_species_name: str | None
    artefact_risk: str
    status: str


class ClusterMember(Schema):
    unit_id: str
    observation_id: str
    media_id: str | None
    distance: float
    novelty: float | None
    quality: float
    x: float | None
    y: float | None


class ClusterDetail(ClusterOut):
    members: list[ClusterMember]
    reference_members: list[str] = Field(description="training-set media that formed a shipped cluster")
    representative_ids: list[str]
    medoid_id: str
    habitats: dict[str, int]
    projection: str | None
    linked_clusters: list[dict]


class InvestigationOut(Schema):
    unit_id: str
    observation_id: str
    modality: str
    decision: DecisionName
    closest_species_name: str | None
    cluster_id: str | None
    created_at: datetime
    reviewed: bool
    priority: PriorityOut


class Page(Schema):
    total: int
    limit: int
    offset: int


class SpeciesPage(Page):
    items: list[SpeciesOut]


class ClusterPage(Page):
    items: list[ClusterOut]


class InvestigationPage(Page):
    items: list[InvestigationOut]


class SummaryOut(Schema):
    observations: int
    by_status: dict[str, int]
    subjects_by_decision: dict[str, int]
    distinct_known_species: int
    unfamiliar_candidates: int
    clusters: int
    priority_bands: dict[str, int]
    mean_confidence_known: float | None
    mean_quality: float | None
    reviews: int
    observations_per_month: dict[str, int]


class DistributionItem(Schema):
    species_id: str
    scientific_name: str | None
    subjects: int
    independent_events: int
    by_modality: dict[str, int]
    by_month: dict[str, int]
    by_habitat: dict[str, int]
    mean_confidence: float | None


class GeoPoint(Schema):
    observation_id: str
    latitude: float
    longitude: float
    decision: DecisionName | None
    species: list[str]
    max_priority: float | None
    recorded_at: datetime | None


class GeoOut(Schema):
    coordinate_decimals: int
    points: list[GeoPoint]


class ReviewIn(Schema):
    model_config = ConfigDict(extra="forbid")
    reviewer: str = Field(min_length=1, max_length=128)
    verdict: Literal["confirmed_known", "corrected_species", "warrants_investigation", "noise", "inconclusive"]
    unit_id: str | None = None
    scientific_name: str | None = Field(None, max_length=256)
    comment: str | None = Field(None, max_length=4000)


class ModelOut(Schema):
    model_version: str
    created: str
    synthetic_fixture: bool
    audio_encoder: dict | None
    visual_encoder: dict | None
    detector: dict | None
    species_count: int
    species: dict[str, list[str]]
    thresholds: dict
    limitations: list[str]
    load_seconds: float


class HealthOut(Schema):
    status: Literal["ok"]
    version: str


class ReadyOut(Schema):
    ready: bool
    database: bool
    model: bool
    model_version: str | None = None
    reason: str | None = None
