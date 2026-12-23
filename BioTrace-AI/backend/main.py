"""BioTrace AI API.   uvicorn backend.main:app --port 8000"""
from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from common import __version__
from common.io import get_logger

from . import errors
from .api.population import router as population_router
from .api.routes import router
from .config import Settings, get_settings
from .database import Database
from .services.discovery import DiscoveryService
from .services.jobs import JobRunner
from .services.model_service import ModelService
from .services.observations import ObservationProcessor
from .services.population import PopulationService
from .services.storage import MediaStore

log = get_logger("backend")
DESCRIPTION = """Multimodal open-set biodiversity intelligence.

Every subject gets one decision: `KNOWN_SPECIES`, `POTENTIALLY_UNKNOWN`, `ENVIRONMENTAL_NOISE` or `AMBIGUOUS`.
`POTENTIALLY_UNKNOWN` marks a candidate for expert investigation. It is never a claim that a new species was found.

The `/v1/population` endpoints (Ghost Population mission) separate genuine species loss from changes in detection effort,
firmware and conditions, and plan field verification within a budget. They need no model bundle."""


def create_app(settings: Settings | None = None, engine=None) -> FastAPI:
    """`engine` lets tests share one loaded inference engine."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        st = app.state
        st.settings, st.db, st.store = settings, Database(settings.database_url), MediaStore(settings.media_dir)
        st.db.create_all()
        st.models = ModelService(settings)
        st.models.load(engine)
        with st.db.session.begin() as s:
            st.models.register(s)
        st.discovery, st.jobs = DiscoveryService(st.db, st.models), JobRunner(st.db, settings.workers)
        st.population = PopulationService(settings.population_config)
        st.jobs.handlers = {"inference": ObservationProcessor(st.db, st.models, st.store, settings, st.discovery),
                            "recluster": lambda job: st.discovery.rebuild(), "population": st.population.handle}
        st.jobs.recover(("inference", "recluster", "population") if st.models.engine else ("population",))
        yield
        st.jobs.shutdown()
        st.db.engine.dispose()

    app = FastAPI(title="BioTrace AI", version=__version__, description=DESCRIPTION, lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-API-Key"])

    @app.middleware("http")
    async def request_log(request: Request, call_next):
        rid, t0 = uuid.uuid4().hex[:12], time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        log.info("%s %s %s %d %.0fms", rid, request.method, request.url.path, response.status_code, 1000 * (time.perf_counter() - t0))
        return response

    errors.install(app)
    app.include_router(router)
    app.include_router(population_router)
    return app


app = create_app()
