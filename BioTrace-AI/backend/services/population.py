"""Ghost Population results: run the analysis as a job, serve its outputs, re-plan verification on demand."""
from __future__ import annotations

import threading
from pathlib import Path

import pandas as pd

from backend.errors import ApiError
from common.io import clean, read_json
from population.analysis import load_cfg, run
from population.verification import plan_verification


class PopulationService:
    def __init__(self, config_path: str):
        self.config_path, self._lock, self._cache = config_path, threading.Lock(), None

    @property
    def cfg(self) -> dict:
        return load_cfg(self.config_path)

    @property
    def out(self) -> Path:
        return Path(self.cfg["output_dir"])

    def handle(self, job) -> dict:
        """Job handler. Parameters stored on the job never include a data path: only the configured folder is read."""
        params = job.result or {}
        over = {k: v for k, v in (("uncertainty", {"bootstrap": params.get("bootstrap")} if params.get("bootstrap") is not None else None),
                                  ("verification", {"budget": params.get("budget")} if params.get("budget") is not None else None)) if v}
        with self._lock:
            r = run(load_cfg(self.config_path, over))
            self._cache = None
        return {"created": r["created"], "seconds": r["seconds"], "blind_sites": r["data"]["blind_sites"]}

    def results(self) -> dict:
        path = self.out / "population_results.json"
        if not path.exists():
            raise ApiError(404, "NO_POPULATION_RESULTS", "the Ghost Population analysis has not been run yet; POST /v1/population/run")
        mtime = path.stat().st_mtime
        if self._cache is None or self._cache[0] != mtime:
            self._cache = (mtime, read_json(path))
        return self._cache[1]

    def table(self, name: str) -> pd.DataFrame:
        self.results()
        return pd.read_csv(self.out / name)

    def status(self) -> dict:
        cfg = self.cfg
        data = Path(cfg["data_dir"])
        files = ["species", "sites", "surveys", "detector_outputs", "habitat_by_wave", "reference_occupancy"]
        out = {"data_dir": str(data), "data_files_present": {f: (data / f"{f}.csv").exists() for f in files},
               "results_available": (self.out / "population_results.json").exists()}
        if out["results_available"]:
            r = self.results()
            out.update(created=r["created"], seconds=r["seconds"], data=r["data"])
        return out

    def presence(self, site_id: str | None, species_id: str | None, split: str | None, limit: int, offset: int) -> dict:
        df = self.table("presence_probabilities.csv")
        for col, val in (("site_id", site_id), ("species_id", species_id), ("split", split)):
            if val:
                df = df[df[col] == val.strip().upper()]
        return {"total": len(df), "limit": limit, "offset": offset, "items": clean(df.iloc[offset:offset + limit].to_dict("records"))}

    def site(self, site_id: str) -> dict:
        sid = site_id.strip().upper()
        p = self.table("presence_probabilities.csv")
        rows = p[p.site_id == sid]
        if rows.empty:
            raise ApiError(404, "NOT_FOUND", f"site {site_id} is not in the analysed data")
        r = self.results()
        values = self.table("site_priorities.csv")
        v = values[values.site_id == sid]
        plan = {s["site_id"] for s in r["verification_plan"]["sites"]}
        return clean({"site_id": sid, "region": rows.region.iloc[0], "split": rows.split.iloc[0], "selected_for_verification": sid in plan,
                      "verification_value": v.iloc[0].to_dict() if len(v) else None,
                      "species": rows.sort_values("p_loss", ascending=False).to_dict("records")})

    def replan(self, budget: float | None, min_per_region: int | None) -> dict:
        cells = self.table("blind_cells.csv")
        try:
            plan, _ = plan_verification(cells, self.cfg["verification"], budget, min_per_region)
        except ValueError as exc:
            raise ApiError(422, "INFEASIBLE_PLAN", str(exc)) from exc
        return clean(plan)
