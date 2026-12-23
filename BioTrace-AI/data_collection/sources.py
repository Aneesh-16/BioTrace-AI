"""Source adapters. Each turns a provider's documented response into canonical records plus a download job."""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import pandas as pd

from common.io import get_logger, is_missing
from common.schema import AUDIO_EXT, IMAGE_EXT

from .downloader import Downloader
from .provenance import normalise_license

log = get_logger(__name__)


class MissingCredential(RuntimeError):
    """A source needs a key the user has not supplied. It is never bypassed."""


def species_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def is_species_name(name) -> bool:
    """True for a binomial (or trinomial); genus-only, 'sp.' and 'cf.' labels are not species-level."""
    if is_missing(name):
        return False
    parts = str(name).split()
    return len(parts) >= 2 and all(re.fullmatch(r"[A-Za-z\-]+", p) for p in parts[:2]) and \
        parts[1].lower() not in {"sp", "spp", "cf", "aff", "x"} and parts[1].islower()


def _url(u: str | None) -> str | None:
    return None if is_missing(u) else ("https:" + u if str(u).startswith("//") else str(u))


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


class XenoCanto:
    name, modality = "xeno-canto", "audio"

    def __init__(self, cfg: dict, downloader: Downloader, api_key: str | None):
        if not api_key:
            raise MissingCredential(
                f"Xeno-canto API v3 requires a personal key. Create one on your xeno-canto account page and set "
                f"{cfg.get('api_key_env', 'XENO_CANTO_API_KEY')}.")
        self.cfg, self.dl, self._key = cfg, downloader, api_key

    @staticmethod
    def _seconds(length: str | None) -> float | None:
        try:
            parts = [float(p) for p in str(length).split(":")]
            return sum(p * 60**i for i, p in enumerate(reversed(parts)))
        except ValueError:
            return None

    def search(self, species: str, limit: int, region: dict | None = None) -> list[dict]:
        genus, epithet = species.split()[:2]
        query = f"gen:{genus} sp:{epithet}" + (f' cnt:"{region["country_name"]}"' if region else "")
        out, page = [], 1
        while len(out) < limit:
            data = self.dl.get_json(self.cfg["endpoint"], {"query": query, "key": self._key, "page": page,
                                                           "per_page": self.cfg.get("per_page", 100)})
            for rec in data.get("recordings", []):
                if str(rec.get("id")) in {str(i) for i in self.cfg.get("exclude_ids", [])}:
                    continue
                if rec.get("q") not in self.cfg.get("qualities", ["A", "B"]) or not rec.get("file"):
                    continue
                seconds = self._seconds(rec.get("length"))
                if seconds and seconds > self.cfg.get("max_length_seconds", 1e9):
                    continue
                out.append(self.parse(rec))
                if len(out) >= limit:
                    break
            if page >= int(data.get("numPages") or 1):
                break
            page += 1
        return out

    @staticmethod
    def parse(rec: dict) -> dict:
        xc = str(rec["id"])
        name = f"{rec.get('gen', '')} {rec.get('sp', '')}".strip()
        resolved = is_species_name(name) and rec.get("gen", "").lower() not in {"mystery", "sonus"}
        date, clock = rec.get("date") or "", rec.get("time") or ""
        valid_date = bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", date)) and "-00" not in date
        timestamp = None
        if valid_date:
            timestamp = f"{date}T{clock.zfill(5)}" if re.fullmatch(r"\d{1,2}:\d{2}", clock) else date
        site = rec.get("loc")
        # One recordist at one place on one day is treated as a single, non-independent session.
        event = "|".join(str(rec.get(k) or "") for k in ("rec", "loc", "date"))
        ext = Path(rec.get("file-name") or "x.mp3").suffix.lower()
        lon = rec.get("lon") if rec.get("lon") is not None else rec.get("lng")
        return {
            "observation_id": f"xc-{xc}", "event_id": f"xc-session:{event}", "media_id": f"xc-{xc}", "source_id": xc,
            "site_id": f"xc:{site}" if site else None, "modality": "audio", "timestamp": timestamp,
            "latitude": _num(rec.get("lat")), "longitude": _num(lon), "elevation": _num(rec.get("alt")),
            "scientific_name": name if resolved else None,
            "label_status": "verified" if resolved else "unlabelled", "label_scope": "recording",
            "label_completeness": "primary_only",
            "additional_species": [s for s in rec.get("also") or [] if s],
            "source": "xeno-canto", "license": normalise_license(rec.get("lic")), "source_quality": rec.get("q"),
            "source_url": _url(rec.get("url")), "attribution": f"{rec.get('rec')}, XC{xc}",
            "annotation_provenance": "xeno-canto community identification",
            "_download_url": _url(rec.get("file")), "_filename": f"XC{xc}{ext if ext in AUDIO_EXT else '.mp3'}",
        }


class INaturalist:
    name, modality = "inaturalist", "image"

    def __init__(self, cfg: dict, downloader: Downloader):
        self.cfg, self.dl = cfg, downloader

    def search(self, species: str, limit: int, region: dict | None = None) -> list[dict]:
        out, last_id = [], 0
        while len(out) < limit:
            params = {"taxon_name": species, "quality_grade": "research", "captive": "false", "photos": "true",
                      "photo_license": ",".join(self.cfg["photo_licenses"]), "per_page": 200,
                      "order_by": "id", "order": "asc", "id_above": last_id}
            if region and region.get("bbox"):
                s, w, n, e = region["bbox"]
                params.update(swlat=s, swlng=w, nelat=n, nelng=e)
            results = self.dl.get_json(self.cfg["endpoint"], params).get("results", [])
            if not results:
                break
            for obs in results:
                out.extend(self.parse(obs, self.cfg))
            last_id = results[-1]["id"]
        return out[:limit]

    @staticmethod
    def parse(obs: dict, cfg: dict) -> list[dict]:
        taxon = obs.get("taxon") or {}
        name = " ".join((taxon.get("name") or "").split()[:2])
        species_level = taxon.get("rank") in ("species", "subspecies") and is_species_name(name)
        lat = lon = None
        if obs.get("location"):
            lat, lon = (_num(x) for x in str(obs["location"]).split(","))
        records = []
        for photo in (obs.get("photos") or [])[: cfg.get("photos_per_observation", 1)]:
            lic = normalise_license(photo.get("license_code"))
            if lic not in cfg["photo_licenses"] or not photo.get("url"):
                continue
            url = re.sub(r"/square\.", f"/{cfg.get('photo_size', 'medium')}.", photo["url"])
            ext = Path(url.split("?")[0]).suffix.lower()
            records.append({
                "observation_id": f"inat-{obs['id']}", "event_id": f"inat-{obs['id']}",
                "media_id": f"inat-photo-{photo['id']}", "source_id": str(obs["id"]), "modality": "image",
                "timestamp": obs.get("time_observed_at") or obs.get("observed_on"),
                "latitude": lat, "longitude": lon, "coordinate_uncertainty_m": _num(obs.get("positional_accuracy")),
                "scientific_name": name if species_level else None, "captive": obs.get("captive"),
                "label_status": "verified" if species_level and obs.get("quality_grade") == "research" else "unverified",
                "label_scope": "image", "label_completeness": "primary_only", "source": "inaturalist", "license": lic,
                "source_quality": obs.get("quality_grade"), "source_url": obs.get("uri"),
                "attribution": photo.get("attribution"),
                "annotation_provenance": "iNaturalist community identification",
                "_download_url": url, "_filename": f"inat_{photo['id']}{ext if ext in IMAGE_EXT else '.jpg'}",
            })
        return records


class GBIF:
    name = "gbif"
    BAD_ISSUES = {"ZERO_COORDINATE", "COORDINATE_INVALID", "COORDINATE_OUT_OF_RANGE", "COUNTRY_COORDINATE_MISMATCH",
                  "PRESUMED_SWAPPED_COORDINATE", "TAXON_MATCH_HIGHERRANK", "TAXON_MATCH_NONE"}

    def __init__(self, cfg: dict, downloader: Downloader):
        self.cfg, self.dl = cfg, downloader

    def match(self, name: str) -> dict:
        return self.dl.get_json(self.cfg["match_endpoint"], {"name": name})

    def occurrences(self, species_id: str, taxon_key: int, limit: int, region: dict | None = None) -> list[dict]:
        out, offset = [], 0
        while len(out) < limit and offset < 100_000 - self.cfg["page_size"]:
            params = {"taxonKey": taxon_key, "hasCoordinate": "true", "hasGeospatialIssue": "false",
                      "limit": self.cfg["page_size"], "offset": offset}
            if region:
                params["country"] = region["country"]
            data = self.dl.get_json(self.cfg["occurrence_endpoint"], params)
            for r in data.get("results", []):
                if (rec := self.parse(r, species_id)) is not None:
                    out.append(rec)
            offset += self.cfg["page_size"]
            if data.get("endOfRecords", True):
                break
        return out[:limit]

    @classmethod
    def parse(cls, r: dict, species_id: str) -> dict | None:
        lat, lon = r.get("decimalLatitude"), r.get("decimalLongitude")
        if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
            return None
        if cls.BAD_ISSUES & set(r.get("issues") or []) or r.get("occurrenceStatus") == "ABSENT":
            return None
        return {"species_id": species_id, "gbif_id": str(r.get("key")), "latitude": lat, "longitude": lon,
                "event_date": r.get("eventDate"), "month": r.get("month"), "elevation": r.get("elevation"),
                "habitat": r.get("habitat"), "coordinate_uncertainty_m": r.get("coordinateUncertaintyInMeters"),
                "basis_of_record": r.get("basisOfRecord"), "license": normalise_license(r.get("license")),
                "dataset_key": r.get("datasetKey"), "reference": f"https://www.gbif.org/occurrence/{r.get('key')}"}


class LILA:
    """Streams LILA's combined label CSV; downloads only datasets whose license the team has listed."""
    name, modality = "lila", "image"

    def __init__(self, cfg: dict, downloader: Downloader, cache_dir: Path):
        self.cfg, self.dl, self.cache = cfg, downloader, Path(cache_dir)

    def collect(self, species: list[str], per_species: int) -> list[dict]:
        archive = self.cache / "lila_image_urls_and_labels.csv.zip"
        res = self.dl.download(self.cfg["labels_url"], archive)
        if not res.ok:
            raise RuntimeError(f"LILA label file unavailable: {res.error}")
        with zipfile.ZipFile(archive) as z, z.open(z.namelist()[0]) as fh:
            return self.select(pd.read_csv(fh, chunksize=200_000, dtype=str), species, per_species)

    def select(self, chunks, species: list[str], per_species: int) -> list[dict]:
        wanted = {s.lower(): 0 for s in species}
        licenses, blanks, out = self.cfg["datasets"], 0, []
        for chunk in chunks:
            chunk = chunk[chunk["dataset_name"].isin(licenses)]
            for r in chunk.to_dict("records"):
                sci = str(r.get("scientific_name") or "").lower()
                blank = str(r.get("original_label") or "").lower() in ("empty", "blank")
                if blank and blanks < self.cfg.get("include_blank_images", 0):
                    blanks += 1
                elif sci in wanted and wanted[sci] < per_species:
                    wanted[sci] += 1
                else:
                    continue
                out.append(self.parse(r, blank))
            if wanted and all(v >= per_species for v in wanted.values()):
                break
        return out

    def parse(self, r: dict, blank: bool) -> dict:
        level = r.get("annotation_level") or "unknown"
        seq = None if is_missing(r.get("sequence_id")) or "unknown" in str(r["sequence_id"]) else r["sequence_id"]
        url = r[f"url_{self.cfg['cloud']}"]
        sci = None if blank else str(r["scientific_name"]).capitalize()
        ext = Path(url).suffix.lower()
        image_id = r["image_id"]
        # A sequence-level "animal" label does not prove the animal is in every frame.
        verified = level == "image" or blank
        return {"observation_id": f"lila-{seq or image_id}", "event_id": f"lila-{seq or image_id}",
                "media_id": f"lila-{image_id}", "source_id": image_id, "sequence_id": seq,
                "site_id": r.get("location_id"), "sensor_id": r.get("location_id"), "modality": "image",
                "timestamp": r.get("datetime"), "scientific_name": sci, "noise_label": "empty_frame" if blank else None,
                "label_status": "verified" if verified else "unverified",
                "label_scope": "image" if level == "image" else "sequence",
                "label_completeness": "complete" if level == "image" else "unknown",
                "source": f"lila:{r['dataset_name']}", "license": normalise_license(self.cfg["datasets"][r["dataset_name"]]),
                "source_url": url, "attribution": r["dataset_name"], "annotation_provenance": f"LILA {level}-level label",
                "_download_url": url, "_filename": species_slug(image_id) + (ext if ext in IMAGE_EXT else ".jpg")}


class ESC50:
    name, modality = "esc-50", "audio"

    def __init__(self, cfg: dict, downloader: Downloader, cache_dir: Path):
        self.cfg, self.dl, self.cache = cfg, downloader, Path(cache_dir)

    def collect(self, include_animals_as_labels: bool = False) -> list[dict]:
        root = self.cache / "ESC-50-master"
        if not (root / "meta" / "esc50.csv").exists():
            archive = self.cache / "esc50.zip"
            res = self.dl.download(self.cfg["archive_url"], archive)
            if not res.ok:
                raise RuntimeError(f"ESC-50 unavailable: {res.error}")
            with zipfile.ZipFile(archive) as z:
                safe_extract(z, self.cache)
        return self.parse_dir(root, include_animals_as_labels)

    def parse_dir(self, root: str | Path, include_animals_as_labels: bool = False) -> list[dict]:
        """`include_animals_as_labels` creates pseudo-species from sound classes for the ESC-50 benchmark only;
        it is off for real collections because a class such as 'insects' is not a species identification."""
        root, out = Path(root), []
        for r in pd.read_csv(root / "meta" / "esc50.csv").to_dict("records"):
            animal, noise = r["category"] in self.cfg["animals"], r["category"] in self.cfg["noise"]
            if not animal and not noise:
                continue
            rec = {"observation_id": f"esc50-{r['filename']}", "event_id": f"esc50-src-{r['src_file']}",
                   "media_id": f"esc50-{r['filename']}", "source_id": str(r["src_file"]), "modality": "audio",
                   "file_path": str(root / "audio" / r["filename"]), "official_fold": int(r["fold"]),
                   "parent_media_id": f"esc50-src-{r['src_file']}", "label_scope": "recording", "source": "esc-50",
                   "license": "cc-by" if r["esc10"] else "cc-by-nc", "source_url": "https://github.com/karolpiczak/ESC-50",
                   "attribution": f"ESC-50 / freesound {r['src_file']}", "annotation_provenance": "ESC-50 category label",
                   "source_quality": r["category"]}
            if noise:
                rec.update(noise_label=r["category"], label_status="verified", label_completeness="complete",
                           background_noise_labels=[r["category"]])
            elif include_animals_as_labels:
                rec.update(species_id=f"esc50:{r['category']}", scientific_name=None, label_status="verified",
                           label_completeness="complete")
            else:
                # Verified as an animal, but not to species: trains biological presence, never species identity.
                rec.update(biological_label=True, label_status="verified", label_completeness="unknown")
            out.append(rec)
        return out


class Organiser:
    """Maps the organisers' metadata CSV (or a bare folder of media) to canonical records."""
    name = "organiser"

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def available(self) -> bool:
        return bool(self.cfg.get("enabled") and self.cfg.get("directory") and Path(self.cfg["directory"]).is_dir())

    def collect(self) -> list[dict]:
        root = Path(self.cfg["directory"])
        rows: list[dict] = []
        if self.cfg.get("metadata_csv"):
            meta = pd.read_csv(root / self.cfg["metadata_csv"])
            missing = [c for c in [self.cfg["columns"]["file_path"]] if c not in meta]
            if missing:
                raise ValueError(f"organiser metadata lacks column(s) {missing}; found {list(meta.columns)}")
            for r in meta.to_dict("records"):
                rows.append({k: r.get(v) for k, v in self.cfg["columns"].items() if not is_missing(r.get(v))})
        else:
            rows = [{"file_path": str(p.relative_to(root))} for p in sorted(root.rglob("*"))
                    if p.suffix.lower() in AUDIO_EXT | IMAGE_EXT]
        out = []
        for r in rows:
            path = root / str(r["file_path"])
            stem = str(r["file_path"]).replace("\\", "/")
            named = is_species_name(r.get("scientific_name"))
            out.append({"observation_id": f"org-{stem}", "event_id": f"org-{stem}", "media_id": f"org-{stem}",
                        "source_id": stem, "modality": "audio" if path.suffix.lower() in AUDIO_EXT else "image",
                        "label_status": "verified" if named or r.get("noise_label") else "unlabelled",
                        "label_scope": "recording", "label_completeness": "primary_only", "source": "organiser",
                        "license": self.cfg.get("license"), "annotation_provenance": "organiser metadata",
                        **r, "file_path": str(path)})
        return out


def safe_extract(z: zipfile.ZipFile, dest: Path) -> None:
    dest = Path(dest).resolve()
    for member in z.namelist():
        if not (dest / member).resolve().is_relative_to(dest):
            raise ValueError(f"unsafe path in archive: {member}")
    z.extractall(dest)
