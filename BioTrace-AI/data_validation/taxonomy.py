"""Maps names to stable accepted taxon identifiers, with a JSON cache for offline use."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from common.io import get_logger, read_json, write_json
from data_collection.sources import is_species_name, species_slug

log = get_logger(__name__)


class TaxonomyResolver:
    """`matcher` is GBIF's species-match call. Without it, names get a local identifier flagged as unresolved."""

    def __init__(self, cache_path: str | Path | None = None, matcher: Callable[[str], dict] | None = None):
        self.path = Path(cache_path) if cache_path else None
        self.cache: dict = read_json(self.path) if self.path and self.path.exists() else {}
        self.matcher = matcher

    def resolve(self, name: str) -> dict:
        key = " ".join(str(name).split()[:2])
        cached = self.cache.get(key)
        if cached and (cached["resolved"] or self.matcher is None):
            return cached
        result = {"species_id": f"local:{species_slug(key)}", "accepted_name": key, "gbif_key": None, "taxonomy": None,
                  "resolved": False, "species_level": is_species_name(key), "note": "not matched to a taxonomic backbone"}
        if self.matcher and result["species_level"]:
            try:
                m = self.matcher(key)
                if m.get("matchType") in ("EXACT", "FUZZY") and m.get("speciesKey") and (
                        m["matchType"] == "EXACT" or m.get("confidence", 0) >= 90):
                    # speciesKey is the accepted species; usageKey may point at a synonym.
                    result.update(
                        species_id=f"gbif:{m['speciesKey']}", accepted_name=m.get("species", key),
                        gbif_key=m["speciesKey"], resolved=True,
                        taxonomy={k: m.get(k) for k in ("kingdom", "phylum", "class", "order", "family", "genus")},
                        note="synonym" if m.get("synonym") else m["matchType"].lower())
                else:
                    result["note"] = f"GBIF matchType={m.get('matchType')}"
            except Exception as exc:
                log.warning("taxonomy lookup failed for %s: %s", key, exc)
                return result    # not cached: try again next time
        self.cache[key] = result
        return result

    def save(self) -> None:
        if self.path:
            write_json(self.path, self.cache)
