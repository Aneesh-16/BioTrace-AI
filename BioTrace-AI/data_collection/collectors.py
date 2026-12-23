"""Runs every enabled source, downloads media and writes the raw (unvalidated) manifest."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from common.io import get_logger, utcnow, write_json
from common.schema import to_manifest
from data_validation.manifests import write_manifest
from data_validation.taxonomy import TaxonomyResolver

from .downloader import Downloader, StopCondition
from .sources import ESC50, GBIF, LILA, INaturalist, MissingCredential, Organiser, XenoCanto, species_slug

log = get_logger(__name__)
# Rough per-file sizes used only for the pre-download estimate; actual bytes are reported afterwards.
ESTIMATED_MB = {"xeno-canto": 1.5, "inaturalist": 0.1, "lila": 1.0}


class CollectionRun:
    def __init__(self, sources: dict, out_dir: str | Path, profile: str = "lightweight", region: str | None = None,
                 species: list[str] | None = None, max_gb: float | None = None, max_minutes: float | None = None):
        self.cfg, self.out, self.profile_name = sources, Path(out_dir), profile
        self.profile = sources["profiles"][profile]
        region = region or sources.get("default_region")
        self.region = sources["regions"][region] if region and region != "global" else None
        self.species = (species or sources["target_species"])[: self.profile["max_species"]]
        limits = sources.get("limits", {})
        self.stop = StopCondition(max_gb or limits.get("max_storage_gb"), max_minutes or limits.get("max_minutes"))
        self.report: dict = {"started": utcnow(), "profile": profile, "region": region, "sources": {}}

    def _downloader(self, cfg: dict) -> Downloader:
        return Downloader(cfg.get("requests_per_second", 1), cfg.get("parallel_downloads", 2),
                          cfg.get("max_gb_per_hour"), self.stop)

    def _fetch(self, records: list[dict], source: str, dl: Downloader, estimate_only: bool) -> list[dict]:
        records = list({r["media_id"]: r for r in records}.values())
        estimate = len(records) * ESTIMATED_MB.get(source, 1.0)
        info = {"candidates": len(records), "estimated_mb": round(estimate, 1)}
        self.report["sources"][source] = info
        log.info("%s: %d candidates, about %.0f MB", source, len(records), estimate)
        if estimate_only:
            return []
        for r in records:
            folder = species_slug(r.get("scientific_name") or r.get("noise_label") or "unlabelled")
            r["file_path"] = str(self.out / "media" / source / folder / r["_filename"])
        results = {str(x.path): x for x in dl.download_many([(r["_download_url"], Path(r["file_path"])) for r in records],
                                                            source)}
        kept = []
        for r in records:
            res = results[r["file_path"]]
            if res.ok:
                r["file_checksum"] = res.sha256
                kept.append({k: v for k, v in r.items() if not k.startswith("_")})
        failed = [r for r in results.values() if not r.ok]
        info.update(downloaded=len(kept), failed=len(failed), bytes=sum(r.bytes for r in results.values() if r.ok),
                    failure_examples=sorted({str(f.error) for f in failed})[:5])
        return kept

    def run(self, estimate_only: bool = False) -> pd.DataFrame:
        records: list[dict] = []
        organiser = Organiser(self.cfg["organiser"])
        if organiser.available():
            found = organiser.collect()
            records += found
            self.report["sources"]["organiser"] = {"downloaded": len(found)}

        gbif_cfg = self.cfg["gbif"]
        gbif = GBIF(gbif_cfg, self._downloader(gbif_cfg)) if gbif_cfg["enabled"] else None
        resolver = TaxonomyResolver(self.out / "manifests" / "taxonomy.json", gbif.match if gbif else None)

        for key, build in (("xeno_canto", lambda c, d: XenoCanto(c, d, os.getenv(c["api_key_env"]))),
                           ("inaturalist", INaturalist)):
            cfg = self.cfg[key]
            if not cfg["enabled"]:
                continue
            try:
                dl = self._downloader(cfg)
                adapter = build(cfg, dl)
            except MissingCredential as exc:
                log.warning("skipping %s: %s", key, exc)
                self.report["sources"][key] = {"skipped": str(exc)}
                continue
            found = []
            for sp in self.species:
                if self.stop.reason():
                    break
                try:
                    found += adapter.search(sp, self.profile["per_species"], self.region)
                except Exception as exc:  # one species failing must not end the run
                    log.warning("%s: %s failed (%s)", key, sp, exc)
            records += self._fetch(found, adapter.name, dl, estimate_only)

        if self.cfg["lila"]["enabled"]:
            cfg = self.cfg["lila"]
            dl = self._downloader(cfg)
            try:
                found = LILA(cfg, dl, self.out / "cache").collect(self.species, self.profile["per_species"])
                records += self._fetch(found, "lila", dl, estimate_only)
            except RuntimeError as exc:
                self.report["sources"]["lila"] = {"error": str(exc)}
        if self.cfg["esc50"]["enabled"] and self.profile.get("esc50") and not estimate_only:
            try:
                found = ESC50(self.cfg["esc50"], self._downloader({"parallel_downloads": 1}), self.out / "cache").collect()
                records += found
                self.report["sources"]["esc50"] = {"downloaded": len(found)}
            except RuntimeError as exc:
                self.report["sources"]["esc50"] = {"error": str(exc)}

        manifest = to_manifest(records)
        if not estimate_only:
            for name in dict.fromkeys(list(self.species) + [n for n in manifest["scientific_name"].dropna()]):
                resolver.resolve(name)
            resolver.save()
            if gbif:
                self._occurrences(gbif, resolver)
            write_manifest(manifest, self.out / "manifests" / "raw_manifest.parquet")
        self.report.update(finished=utcnow(), records=len(manifest), stopped_because=self.stop.reason())
        write_json(self.out / "manifests" / "collection_report.json", self.report)
        return manifest

    def _occurrences(self, gbif: GBIF, resolver: TaxonomyResolver) -> None:
        rows: list[dict] = []
        for sp in self.species:
            taxon = resolver.resolve(sp)
            if taxon["gbif_key"] is None or self.stop.reason():
                continue
            try:
                rows += gbif.occurrences(taxon["species_id"], taxon["gbif_key"],
                                         self.profile["occurrences_per_species"], self.region)
            except Exception as exc:
                log.warning("gbif occurrences for %s failed (%s)", sp, exc)
        df = pd.DataFrame(rows)
        if len(df):
            df = df.drop_duplicates(["species_id", "latitude", "longitude", "event_date"])
            path = self.out / "manifests" / "gbif_occurrences.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path)
        self.report["sources"]["gbif"] = {"occurrences": len(df)}
