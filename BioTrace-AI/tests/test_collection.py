"""Collection adapters against recorded-shape responses. No network access."""
import io
import zipfile

import pandas as pd
import pytest
import requests

from common.config import load_yaml
from data_collection.downloader import Downloader, RateLimiter, StopCondition
from data_collection.provenance import normalise_license
from data_collection.sources import ESC50, GBIF, LILA, INaturalist, MissingCredential, Organiser, XenoCanto, is_species_name, safe_extract
from data_validation.taxonomy import TaxonomyResolver

SOURCES = load_yaml("configs/dataset_sources.yaml")


class FakeResponse:
    def __init__(self, body=b"", status=200, headers=None, json=None):
        self.body, self.status_code, self.headers, self._json = body, status, headers or {}, json

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code), response=self)

    def iter_content(self, n):
        for i in range(0, len(self.body), n):
            yield self.body[i:i + n]

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return None


class FakeSession:
    def __init__(self, handler):
        self.handler, self.headers, self.calls = handler, {}, []

    def get(self, url, **kw):
        self.calls.append((url, kw))
        return self.handler(url, kw)


def dl(handler, **kw):
    return Downloader(1e6, 2, session=FakeSession(handler), backoff=0, **kw)


def xc(**kw):
    return {"id": "1", "gen": "Pavo", "sp": "cristatus", "rec": "A. Person", "loc": "Ooty", "date": "2024-03-00", "time": "06:10", "lat": "11.4",
            "lon": "76.7", "q": "A", "file": "https://xeno-canto.org/1/download", "file-name": "a.mp3", "length": "0:30", "also": ["Corvus splendens"],
            "lic": "//creativecommons.org/licenses/by-nc-sa/4.0/", **kw}


def test_xeno_canto_requires_key():
    with pytest.raises(MissingCredential):
        XenoCanto(SOURCES["xeno_canto"], None, None)


def test_xeno_canto_search_filters_and_parses():
    recs = [xc(), xc(id="2", q="D"), xc(id="3", length="59:00"), xc(id="4", gen="Mystery", sp="mystery")]
    d = dl(lambda u, k: FakeResponse(json={"numPages": 1, "recordings": recs}))
    out = XenoCanto(SOURCES["xeno_canto"], d, "secret").search("Pavo cristatus", 10)
    assert [r["source_id"] for r in out] == ["1", "4"]
    assert out[0]["scientific_name"] == "Pavo cristatus" and out[0]["license"] == "cc-by-nc-sa"
    assert out[0]["timestamp"] is None                        # an unknown day is not invented
    assert out[0]["label_completeness"] == "primary_only" and out[0]["additional_species"] == ["Corvus splendens"]
    assert out[1]["scientific_name"] is None and out[1]["label_status"] == "unlabelled"      # unidentified stays usable for discovery
    assert "secret" not in str(out)


def test_inaturalist_parse():
    obs = {"id": 5, "quality_grade": "research", "location": "11.4,76.7", "taxon": {"name": "Axis axis", "rank": "species"}, "captive": False,
           "photos": [{"id": 9, "license_code": "cc-by-nc", "url": "https://x/photos/9/square.jpg"}, {"id": 10, "license_code": None, "url": "u"}]}
    cfg = {**SOURCES["inaturalist"], "photos_per_observation": 5}
    out = INaturalist.parse(obs, cfg)
    assert len(out) == 1 and out[0]["_download_url"].endswith("/medium.jpg") and out[0]["latitude"] == 11.4
    obs["taxon"] = {"name": "Axis", "rank": "genus"}
    assert INaturalist.parse(obs, cfg)[0]["scientific_name"] is None


def test_gbif_rejects_bad_coordinates():
    good = {"key": 1, "decimalLatitude": 11.0, "decimalLongitude": 76.0, "month": 3}
    assert GBIF.parse(good, "gbif:1")["species_id"] == "gbif:1"
    for bad in ({**good, "decimalLatitude": 0, "decimalLongitude": 0}, {**good, "issues": ["COUNTRY_COORDINATE_MISMATCH"]},
                {**good, "occurrenceStatus": "ABSENT"}, {"key": 2}):
        assert GBIF.parse(bad, "gbif:1") is None


def test_lila_distinguishes_sequence_labels_and_unlisted_datasets(tmp_path):
    row = {"dataset_name": "SWG Camera Traps", "url_gcp": "https://h/a.jpg", "image_id": "SWG : 1", "sequence_id": "SWG : s1", "location_id": "SWG : L1",
           "original_label": "deer", "scientific_name": "rusa unicolor", "datetime": "2020-01-01 10:00:00", "annotation_level": "sequence"}
    rows = [row, {**row, "image_id": "SWG : 2", "annotation_level": "image"}, {**row, "image_id": "SWG : 3", "original_label": "empty", "scientific_name": ""},
            {**row, "dataset_name": "Other"}]
    out = LILA(SOURCES["lila"], None, tmp_path).select([pd.DataFrame(rows)], ["Rusa unicolor"], 10)
    assert [r["label_status"] for r in out] == ["unverified", "verified", "verified"]
    assert out[2]["noise_label"] == "empty_frame" and out[0]["sequence_id"] == "SWG : s1"


def test_esc50_roles(tmp_path):
    (tmp_path / "meta").mkdir()
    pd.DataFrame({"filename": ["a.wav", "b.wav", "c.wav"], "fold": [1, 2, 3], "category": ["dog", "rain", "laughing"], "esc10": [True, True, False],
                  "src_file": [1, 2, 3]}).to_csv(tmp_path / "meta" / "esc50.csv", index=False)
    out = ESC50(SOURCES["esc50"], None, tmp_path).parse_dir(tmp_path)
    assert len(out) == 2
    assert out[0].get("species_id") is None and out[0]["biological_label"] is True      # "dog" is a sound class, not a species label
    assert out[1]["noise_label"] == "rain" and out[1]["official_fold"] == 2


def test_organiser_folder_without_metadata(tmp_path):
    (tmp_path / "x.wav").write_bytes(b"1")
    (tmp_path / "notes.txt").write_text("ignored")
    out = Organiser({"enabled": True, "directory": str(tmp_path), "metadata_csv": None, "columns": {"file_path": "f"}}).collect()
    assert len(out) == 1 and out[0]["label_status"] == "unlabelled"


def test_download_resumes_partial_file(tmp_path):
    dest = tmp_path / "f.bin"
    (tmp_path / "f.bin.part").write_bytes(b"hello ")

    def handler(url, kw):
        assert kw["headers"]["Range"] == "bytes=6-"
        return FakeResponse(b"world", 206, {"Content-Length": "5"})
    r = dl(handler).download("https://h/f", dest)
    assert r.ok and dest.read_bytes() == b"hello world"
    assert dl(lambda *a: pytest.fail("must not download twice")).download("https://h/f", dest).skipped


def test_download_retries_then_reports_without_query_string(tmp_path):
    n = []
    d = dl(lambda u, k: n.append(1) or FakeResponse(status=503), retries=2)
    r = d.download("https://h/f?key=secret", tmp_path / "x")
    assert not r.ok and len(n) == 3 and "secret" not in r.error


def test_truncated_download_is_not_accepted(tmp_path):
    r = dl(lambda u, k: FakeResponse(b"abc", 200, {"Content-Length": "10"})).download("https://h/f", tmp_path / "x")
    assert not r.ok and not (tmp_path / "x").exists() and (tmp_path / "x.part").exists()


def test_stop_condition(tmp_path):
    stop = StopCondition(max_gb=1e-9)
    stop.add(10)
    assert dl(lambda *a: None, stop=stop).download("https://h/f", tmp_path / "x").error == "storage limit reached"
    assert StopCondition(max_minutes=0).reason() == "time limit reached"


def test_rate_limiter_spaces_calls():
    import time
    lim, t0 = RateLimiter(50), time.monotonic()
    for _ in range(6):
        lim.wait()
    assert time.monotonic() - t0 >= 0.09


@pytest.mark.parametrize("raw,code", [("//creativecommons.org/licenses/by-nc-nd/4.0/", "cc-by-nc-nd"), ("CC_BY_NC_4_0", "cc-by-nc"), ("cc0", "cc0"),
                                      ("http://creativecommons.org/publicdomain/zero/1.0/legalcode", "cc0"), ("cc-by-sa", "cc-by-sa"), (None, None)])
def test_license_normalisation(raw, code):
    assert normalise_license(raw) == code


def test_species_level_names():
    assert is_species_name("Pavo cristatus") and not is_species_name("Pavo") and not is_species_name("Pavo sp.") and not is_species_name(None)


def test_synonyms_resolve_to_accepted_taxon(tmp_path):
    reply = {"matchType": "EXACT", "synonym": True, "usageKey": 11, "speciesKey": 99, "species": "Accepted name"}
    r = TaxonomyResolver(tmp_path / "t.json", lambda n: reply)
    assert r.resolve("Old name")["species_id"] == "gbif:99"
    r.save()
    assert TaxonomyResolver(tmp_path / "t.json").resolve("Old name")["accepted_name"] == "Accepted name"      # offline, from cache
    assert TaxonomyResolver().resolve("Other name")["resolved"] is False


def test_archive_path_traversal_blocked(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../evil.txt", "x")
    with pytest.raises(ValueError), zipfile.ZipFile(buf) as z:
        safe_extract(z, tmp_path)
