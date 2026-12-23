"""Ghost Population endpoints: genuine change versus detection artefacts."""
from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from backend import schemas as S
from backend.errors import ApiError
from backend.models import InferenceJob

from .deps import DB, State, require_key
from .routes import get_job

router = APIRouter(prefix="/v1/population", tags=["population"], responses={404: {"model": S.ErrorResponse}})
Region = Annotated[str | None, Query(description="CENTRAL, NORTH, SOUTH or ALL")]


class Open(BaseModel):
    model_config = ConfigDict(extra="allow", protected_namespaces=())


class RunIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bootstrap: int | None = Field(None, ge=0, le=500, description="refits for parameter uncertainty")
    budget: float | None = Field(None, gt=0, le=1000, description="field-verification budget in resource units")


class Status(Open):
    data_dir: str
    data_files_present: dict[str, bool]
    results_available: bool
    created: str | None = None


class Trend(Open):
    region: str
    raw_change: float
    corrected_change: float
    corrected_change_ci90: list[float]
    p_decline: float
    p_increase: float
    bias: float
    verdict: str
    expected_losses: float


class SpeciesTrend(Trend):
    species_id: str
    guild: str
    conservation_weight: int


class PlanSite(Open):
    site_id: str
    region: str
    audit_cost: float
    value: float
    likely_losses: int
    top_species: list[str]


class Plan(Open):
    budget: float
    min_sites_per_region: int
    cost: float
    value_share: float
    greedy_value_share: float
    sites_per_region: dict[str, int]
    objective: str
    sites: list[PlanSite]


class Summary(Open):
    created: str
    data: dict[str, Any]
    validation: dict[str, Any]
    regional_trends: list[Trend]
    region_priorities: list[dict[str, Any]]
    verification_plan: Plan
    notes: list[str]


class PresencePage(S.Page):
    items: list[dict[str, Any]]


@router.get("/status", response_model=Status)
def status(st: State):
    """Which mission files are present and whether results exist. Works without a model bundle."""
    return st.population.status()


@router.post("/run", response_model=S.JobOut, status_code=202, dependencies=[Depends(require_key)])
def run_analysis(s: DB, st: State, body: RunIn | None = None):
    """Queues the full analysis on the configured data folder (offline, typically under a minute)."""
    missing = [f for f, ok in st.population.status()["data_files_present"].items() if not ok]
    if missing:
        raise ApiError(422, "MISSING_DATA", f"files missing from the configured data folder: {missing}")
    j = InferenceJob(kind="population", status="queued", attempts=0, result=(body.model_dump(exclude_none=True) if body else None))
    s.add(j)
    s.commit()
    out = get_job(j.id, s)
    st.jobs.submit(j.id)
    return out


@router.get("/summary", response_model=Summary)
def summary(st: State):
    r = st.population.results()
    return {k: r[k] for k in ("created", "data", "validation", "regional_trends", "region_priorities", "verification_plan", "notes")}


@router.get("/regions", response_model=list[Trend])
def regions(st: State):
    """Raw versus corrected occupancy per region and wave, with 90% intervals and a verdict."""
    return st.population.results()["regional_trends"]


@router.get("/species-trends", response_model=list[SpeciesTrend])
def species_trends(st: State, region: Region = None,
                   verdict: Annotated[Literal["genuine", "misleading", "hidden", "no clear change"] | None, Query()] = None):
    rows = st.population.results()["species_trends"]
    if region:
        rows = [r for r in rows if r["region"] == region.strip().upper()]
    if verdict:
        rows = [r for r in rows if verdict in r["verdict"]]
    return sorted(rows, key=lambda r: r["corrected_change"])


@router.get("/presence", response_model=PresencePage)
def presence(st: State, site_id: str | None = None, species_id: str | None = None, split: Literal["CAL", "BLIND"] | None = None,
             limit: Annotated[int, Query(ge=1, le=2000)] = 200, offset: Annotated[int, Query(ge=0)] = 0):
    """P(present) for every site, species and wave (CAL: out-of-fold; BLIND: fitted on CAL only), with P(loss) and raw detections."""
    return st.population.presence(site_id, species_id, split, limit, offset)


@router.get("/sites/{site_id}", response_model=Open)
def site(site_id: str, st: State):
    return st.population.site(site_id)


@router.get("/verification-plan", response_model=Plan)
def verification_plan(st: State, budget: Annotated[float | None, Query(gt=0, le=1000)] = None,
                      min_per_region: Annotated[int | None, Query(ge=0, le=50)] = None):
    """Stored plan, or an exact re-optimisation for another budget or regional minimum (milliseconds)."""
    if budget is None and min_per_region is None:
        return st.population.results()["verification_plan"]
    return st.population.replan(budget, min_per_region)


@router.get("/region-priorities", response_model=list[dict[str, Any]])
def region_priorities(st: State):
    return st.population.results()["region_priorities"]


@router.get("/validation", response_model=dict[str, Any])
def validation(st: State):
    """Out-of-fold accuracy on CAL sites for the full model, raw detections and each correction removed in turn."""
    r = st.population.results()
    return {"methods": r["validation"], "regional_check": r["cal_regional_check"]}


@router.get("/diagnostics", response_model=dict[str, Any])
def diagnostics(st: State):
    """Modelled detection and false-alarm rates and effort, by region and wave and by firmware and modality."""
    return st.population.results()["detection_diagnostics"]


@router.get("/data-quality", response_model=list[dict[str, Any]])
def data_quality(st: State):
    """Every data problem found during cleaning and how it was handled."""
    return st.population.results()["cleaning_log"]


@router.get("/report", response_class=PlainTextResponse)
def report(st: State):
    st.population.results()
    return (st.population.out / "population_report.md").read_text(encoding="utf-8")


@router.get("/chart", response_class=FileResponse)
def chart(st: State):
    """Raw versus corrected regional trends (PNG)."""
    st.population.results()
    return FileResponse(st.population.out / "regional_trends.png", media_type="image/png")
