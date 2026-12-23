"""Background jobs with persisted state. Interrupted jobs are requeued at startup."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from sqlalchemy import select

from backend.database import Database
from backend.models import InferenceJob, Observation
from backend.models.tables import now
from common.io import clean, get_logger

log = get_logger("backend.jobs")
MAX_ATTEMPTS = 3


class JobRunner:
    def __init__(self, db: Database, workers: int = 1):
        self.db, self.pool = db, ThreadPoolExecutor(workers, thread_name_prefix="biotrace-job")
        self.handlers: dict[str, Callable[[InferenceJob], dict | None]] = {}

    def submit(self, job_id: str) -> None:
        self.pool.submit(self._run, job_id)

    def _run(self, job_id: str) -> None:
        with self.db.session.begin() as s:
            job = s.get(InferenceJob, job_id)
            if job is None or job.status not in ("queued", "running"):
                return
            job.status, job.started_at, job.attempts = "running", now(), job.attempts + 1
            if job.observation_id:
                s.get(Observation, job.observation_id).status = "running"
        try:
            result, error = self.handlers[job.kind](job), None
        except Exception as exc:
            log.exception("job %s failed", job_id)
            result, error = None, f"{type(exc).__name__}: {exc}"
        with self.db.session.begin() as s:
            job = s.get(InferenceJob, job_id)
            job.status, job.error, job.result, job.finished_at = "failed" if error else "completed", error, clean(result), now()
            if job.observation_id:
                s.get(Observation, job.observation_id).status = job.status

    def recover(self, kinds: tuple[str, ...]) -> None:
        """Requeue interrupted jobs whose handler can run now; the rest wait for a later start."""
        with self.db.session.begin() as s:
            pending = s.scalars(select(InferenceJob).where(InferenceJob.status.in_(("queued", "running")), InferenceJob.kind.in_(kinds))).all()
            retry = []
            for j in pending:
                if j.attempts >= MAX_ATTEMPTS:
                    j.status, j.error, j.finished_at = "failed", "interrupted repeatedly", now()
                    if j.observation_id:
                        s.get(Observation, j.observation_id).status = "failed"
                else:
                    j.status = "queued"
                    retry.append(j.id)
        for job_id in retry:
            self.submit(job_id)

    def shutdown(self) -> None:
        self.pool.shutdown(wait=True, cancel_futures=True)
