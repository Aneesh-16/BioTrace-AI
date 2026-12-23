"""REST endpoints."""
from __future__ import annotations

import json
import threading
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, Query, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import ValidationError
from sqlalchemy import func, select, text

from backend import schemas as S
from backend.errors import ApiError
from backend.models import ClusterMembership, EvidenceUnit, ExpertReview, InferenceJob, InvestigationPriority, MediaFile, Observation, Species, UnknownCluster
from backend.services import analytics, observations
from common import __version__
from preprocessing.audio import spectrogram_png

from .deps import DB, State, require_key

router = APIRouter()
v1 = APIRouter(prefix="/v1", responses={404: {"model": S.ErrorResponse}, 422: {"model": S.ErrorResponse}})
Limit = Annotated[int, Query(ge=1, le=200)]
Offset = Annotated[int, Query(ge=0)]
_plot_lock = threading.Lock()          # matplotlib is not thread-safe


@router.get("/health", response_model=S.HealthOut, tags=["system"])
def health():
    return {"status": "ok", "version": __version__}


@router.get("/ready", response_model=S.ReadyOut, tags=["system"], responses={503: {"model": S.ReadyOut}})
def ready(st: State, response: Response):
    """200 only when the database answers and a verified model bundle is loaded."""
    try:
        with st.db.session() as s:
            s.execute(text("SELECT 1"))
        database = True
    except Exception:
        database = False
    model = st.models.engine is not None
    if not (database and model):
        response.status_code = 503
    return {"ready": database and model, "database": database, "model": model, "model_version": st.models.version,
            "reason": st.models.error if not model else None if database else "database unavailable"}


@v1.post("/observations", response_model=S.ObservationAccepted, status_code=202, tags=["observations"], dependencies=[Depends(require_key)],
         responses={c: {"model": S.ErrorResponse} for c in (401, 413, 415, 503)})
async def create_observation(
        st: State,
        audio: Annotated[UploadFile | None, File(description="WAV, FLAC, MP3 or OGG")] = None,
        images: Annotated[list[UploadFile] | None, File(description="JPG or PNG")] = None,
        metadata: Annotated[str | None, Form(description="JSON object; see the EnvironmentIn schema",
                                             examples=['{"latitude": 11.41, "longitude": 76.7, "timestamp": "2026-12-19T06:10:00+05:30"}'])] = None,
        association: Annotated[S.Association, Form(description="how the audio and images are known to belong together")] = S.Association.unverified,
        event_id: Annotated[str | None, Form(max_length=256, description="shared by recordings of one event")] = None):
    """Stores the files and queues the analysis. Poll the job, then read the observation."""
    engine = st.models.require()
    images = images or []
    if audio is None and not images:
        raise ApiError(422, "NO_MEDIA", "upload an audio recording, at least one image, or both")
    if len(images) > st.settings.max_images:
        raise ApiError(422, "TOO_MANY_IMAGES", f"at most {st.settings.max_images} images per observation")
    try:
        raw = json.loads(metadata) if metadata else {}
        if not isinstance(raw, dict):
            raise ValueError("metadata must be a JSON object")
        env = S.EnvironmentIn.model_validate(raw)
    except ValidationError as exc:
        raise ApiError(422, "INVALID_METADATA", "metadata is not valid", [{"field": ".".join(map(str, e["loc"])), "problem": e["msg"]} for e in exc.errors()]) from exc
    except ValueError as exc:
        raise ApiError(422, "INVALID_METADATA", f"metadata is not valid JSON: {exc}") from exc
    files = []
    try:
        if audio is not None:
            files.append(await st.store.save(audio, "audio", st.settings.max_audio_mb))
        for im in images:
            files.append(await st.store.save(im, "image", st.settings.max_image_mb))

        def persist():
            with st.db.session.begin() as s:
                obs, job, dup = observations.create(s, files, env, association.value, event_id)
                return obs.id, job.id, dup
        obs_id, job_id, duplicates = await run_in_threadpool(persist)
    except BaseException:
        st.store.delete(files)
        raise
    st.jobs.submit(job_id)
    return {"observation_id": obs_id, "job_id": job_id, "status": "queued", "model_version": engine.bundle.version, "duplicate_media": duplicates,
            "links": {"observation": f"/v1/observations/{obs_id}", "job": f"/v1/jobs/{job_id}"}}


@v1.get("/observations/{id}", response_model=S.ObservationOut, tags=["observations"])
def get_observation(id: str, s: DB, st: State):
    return observations.observation_out(s, id, st.models.name)


@v1.post("/observations/{id}/reviews", response_model=S.ReviewOut, status_code=201, tags=["observations"], dependencies=[Depends(require_key)])
def add_review(id: str, body: S.ReviewIn, s: DB):
    """Records an expert's verdict. Reviews never change stored model output."""
    if s.get(Observation, id) is None:
        raise ApiError(404, "NOT_FOUND", f"observation {id} does not exist")
    if body.unit_id and getattr(s.get(EvidenceUnit, body.unit_id), "observation_id", None) != id:
        raise ApiError(422, "INVALID_UNIT", "unit_id does not belong to this observation")
    if body.verdict == "corrected_species" and not body.scientific_name:
        raise ApiError(422, "NAME_REQUIRED", "corrected_species needs a scientific_name")
    r = ExpertReview(observation_id=id, **body.model_dump())
    s.add(r)
    s.commit()
    return observations.review_out(r)


def _attribution(s, st, id: str, unit_id: str, species_id: str | None):
    u = s.get(EvidenceUnit, unit_id)
    if u is None or u.observation_id != id:
        raise ApiError(404, "NOT_FOUND", f"unit {unit_id} does not belong to observation {id}")
    if u.modality != "image":
        raise ApiError(422, "NOT_IMAGE", "audio evidence is explained by the per-window timeline in the observation's `audio.timeline`")
    sp = species_id or u.species_id or u.closest_species_id
    if sp is None:
        raise ApiError(422, "NO_SPECIES", "this region has no species to explain")
    _, path = _media(s, st, u.media_id)
    try:
        return u, st.models.require().image_attribution(path, u.bounding_box, sp)
    except ValueError as exc:
        raise ApiError(422, "ATTRIBUTION_UNAVAILABLE", str(exc)) from exc


@v1.get("/observations/{id}/units/{unit_id}/attribution", response_model=S.AttributionOut, tags=["observations"])
def get_attribution(id: str, unit_id: str, s: DB, st: State, species_id: str | None = None):
    """Which parts of an animal crop support the species (occlusion, a model-agnostic method). Takes a few seconds."""
    u, r = _attribution(s, st, id, unit_id, species_id)
    r.pop("crop")
    return {"unit_id": u.id, **r, "png_url": f"/v1/observations/{id}/units/{unit_id}/attribution.png?species_id={r['species_id']}"}


@v1.get("/observations/{id}/units/{unit_id}/attribution.png", tags=["observations"], response_class=Response,
        responses={200: {"content": {"image/png": {}}}})
def get_attribution_png(id: str, unit_id: str, s: DB, st: State, species_id: str | None = None):
    """The crop with the attribution overlaid: red supports the species, blue argues against it."""
    import io

    import numpy as np
    from PIL import Image
    _, r = _attribution(s, st, id, unit_id, species_id)
    crop, g = r["crop"].convert("RGB"), np.array(r["grid"])
    m = np.abs(g).max() or 1.0
    rgb = np.zeros((*g.shape, 4), np.uint8)
    rgb[..., 0] = np.where(g > 0, 230, 40)
    rgb[..., 2] = np.where(g > 0, 40, 230)
    rgb[..., 3] = (np.abs(g) / m * 150).astype(np.uint8)
    overlay = Image.fromarray(rgb, "RGBA").resize(crop.size, Image.Resampling.BILINEAR)
    out = Image.alpha_composite(crop.convert("RGBA"), overlay).convert("RGB")
    buf = io.BytesIO()
    out.save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png")


@v1.get("/jobs/{id}", response_model=S.JobOut, tags=["jobs"])
def get_job(id: str, s: DB):
    j = s.get(InferenceJob, id)
    if j is None:
        raise ApiError(404, "NOT_FOUND", f"job {id} does not exist")
    return {"job_id": j.id, **{k: getattr(j, k) for k in ("kind", "observation_id", "status", "error", "result", "attempts", "created_at", "started_at", "finished_at")}}


def _media(s, st, id: str) -> tuple[MediaFile, object]:
    m = s.get(MediaFile, id)
    if m is None or not (path := st.store.resolve(m.path)).exists():
        raise ApiError(404, "NOT_FOUND", f"media {id} does not exist")
    return m, path


@v1.get("/media/{id}", tags=["media"], response_class=FileResponse)
def get_media(id: str, s: DB, st: State):
    m, path = _media(s, st, id)
    return FileResponse(path, media_type=m.content_type, filename=f"{m.id}{path.suffix}", content_disposition_type="inline",
                        headers={"X-Content-Type-Options": "nosniff"})


@v1.get("/media/{id}/spectrogram", tags=["media"], response_class=FileResponse)
def get_spectrogram(id: str, s: DB, st: State):
    """Log-mel spectrogram (PNG) of the first 60 seconds."""
    m, path = _media(s, st, id)
    if m.modality != "audio":
        raise ApiError(422, "NOT_AUDIO", "spectrograms exist for audio only")
    out = st.store.resolve(f"spectrograms/{m.id}.png")
    with _plot_lock:
        if not out.exists():
            spectrogram_png(path, out)
    return FileResponse(out, media_type="image/png")


@v1.get("/species", response_model=S.SpeciesPage, tags=["species"])
def list_species(s: DB, search: str | None = None, limit: Limit = 50, offset: Offset = 0):
    q = select(Species)
    if search:
        q = q.where(func.lower(Species.scientific_name).contains(search.lower(), autoescape=True))
    n = dict(s.execute(select(EvidenceUnit.species_id, func.count(func.distinct(EvidenceUnit.observation_id))).where(
        EvidenceUnit.decision == "KNOWN_SPECIES").group_by(EvidenceUnit.species_id)).all())
    return {"total": s.scalar(select(func.count()).select_from(q.subquery())), "limit": limit, "offset": offset,
            "items": [{"species_id": x.id, "scientific_name": x.scientific_name, "taxonomy": x.taxonomy, "modalities": x.modalities,
                       "accepted_observations": n.get(x.id, 0)} for x in s.scalars(q.order_by(Species.scientific_name).limit(limit).offset(offset))]}


@v1.get("/clusters", response_model=S.ClusterPage, tags=["discovery"])
def list_clusters(s: DB, st: State, modality: Literal["audio", "image"] | None = None, limit: Limit = 50, offset: Offset = 0):
    q = select(UnknownCluster)
    if modality:
        q = q.where(UnknownCluster.modality == modality)
    return {"total": s.scalar(select(func.count()).select_from(q.subquery())), "limit": limit, "offset": offset,
            "items": [st.discovery.summary_row(s, c) for c in s.scalars(q.order_by(UnknownCluster.independent_events.desc(), UnknownCluster.id).limit(limit).offset(offset))]}


@v1.post("/clusters/rebuild", response_model=S.JobOut, status_code=202, tags=["discovery"], dependencies=[Depends(require_key)])
def rebuild_clusters(s: DB, st: State):
    """Queues HDBSCAN over every stored unfamiliar subject."""
    st.models.require()
    j = InferenceJob(kind="recluster", status="queued", attempts=0)
    s.add(j)
    s.commit()
    out = get_job(j.id, s)
    st.jobs.submit(j.id)
    return out


@v1.get("/clusters/{id}", response_model=S.ClusterDetail, tags=["discovery"])
def get_cluster(id: str, s: DB, st: State):
    return st.discovery.detail(s, id)


@v1.get("/investigations", response_model=S.InvestigationPage, tags=["discovery"])
def list_investigations(s: DB, st: State, band: Literal["Critical", "High", "Medium", "Low"] | None = None,
                        decision: S.DecisionName | None = "POTENTIALLY_UNKNOWN", reviewed: bool | None = None, limit: Limit = 50, offset: Offset = 0):
    """Subjects ranked by Discovery Priority Score. By default only unfamiliar candidates are listed."""
    has_review = select(ExpertReview.id).where(ExpertReview.observation_id == EvidenceUnit.observation_id).exists()
    q = select(EvidenceUnit, InvestigationPriority, Observation, ClusterMembership.cluster_id, has_review).join(
        InvestigationPriority, InvestigationPriority.unit_id == EvidenceUnit.id).join(Observation, Observation.id == EvidenceUnit.observation_id).outerjoin(
        ClusterMembership, ClusterMembership.unit_id == EvidenceUnit.id)
    if band:
        q = q.where(InvestigationPriority.band == band)
    if decision:
        q = q.where(EvidenceUnit.decision == decision)
    if reviewed is not None:
        q = q.where(has_review if reviewed else ~has_review)
    total = s.scalar(select(func.count()).select_from(q.with_only_columns(EvidenceUnit.id).subquery()))
    return {"total": total, "limit": limit, "offset": offset, "items": [
        {"unit_id": u.id, "observation_id": o.id, "modality": u.modality, "decision": u.decision, "closest_species_name": st.models.name(u.closest_species_id),
         "cluster_id": cid, "created_at": o.created_at, "reviewed": bool(rev), "priority": p.breakdown}
        for u, p, o, cid, rev in s.execute(q.order_by(InvestigationPriority.score.desc(), EvidenceUnit.id).limit(limit).offset(offset))]}


@v1.get("/analytics/summary", response_model=S.SummaryOut, tags=["analytics"])
def analytics_summary(s: DB):
    return analytics.summary(s)


@v1.get("/analytics/species-distribution", response_model=list[S.DistributionItem], tags=["analytics"])
def analytics_species(s: DB, st: State):
    """Counts reflect where and when people recorded, not animal abundance."""
    return analytics.species_distribution(s, st.models.name)


@v1.get("/analytics/geographic", response_model=S.GeoOut, tags=["analytics"])
def analytics_geographic(s: DB, st: State, decision: S.DecisionName | None = None, limit: Annotated[int, Query(ge=1, le=5000)] = 1000):
    d = st.settings.coordinate_decimals
    return {"coordinate_decimals": d, "points": analytics.geographic(s, d, st.models.name, decision, limit)}


@v1.get("/models/current", response_model=S.ModelOut, tags=["models"])
def current_model(st: State):
    return st.models.require().info()


router.include_router(v1)
