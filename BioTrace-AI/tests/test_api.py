import io
import json

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from conftest import wait_for
from scripts.make_synthetic_fixture import SR, call

META = {"latitude": 11.41234, "longitude": 76.71234, "timestamp": "2025-06-10T05:30:00+05:30", "habitat": "forest"}


def wav(x):
    b = io.BytesIO()
    sf.write(b, x, SR, format="WAV")
    return b.getvalue()


def post(client, audio=None, images=(), meta=None, **form):
    files = ([("audio", ("a.wav", audio, "audio/wav"))] if audio else []) + [("images", (f"{i}.png", b, "image/png")) for i, b in enumerate(images)]
    data = {**form, **({"metadata": json.dumps(meta)} if meta is not None else {})}
    return client.post("/v1/observations", files=files, data=data)


def run(client, **kw):
    r = post(client, **kw)
    assert r.status_code == 202, r.text
    job = wait_for(client, r.json()["job_id"])
    assert job["status"] == "completed", job
    return r.json(), client.get(f"/v1/observations/{r.json()['observation_id']}").json()


def media(trained, name):
    return (trained["media"] / name).read_bytes()


def test_health_ready_model(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/ready").json()["ready"] is True
    m = client.get("/v1/models/current").json()
    assert m["synthetic_fixture"] is True and any("no biological meaning" in x for x in m["limitations"])


def test_observation_lifecycle(client, trained, engine):
    audio, image = media(trained, "audio/a0_0.wav"), media(trained, "images/i0_0.png")
    accepted, obs = run(client, audio=audio, images=[image], meta=META, association="verified_event", event_id="walk-1")
    assert obs["status"] == "completed" and obs["event_id"] == "walk-1" and obs["environment"]["season"] == "monsoon"
    assert obs["environment"]["timestamp"] == "2025-06-10T05:30:00+05:30" and obs["created_at"].endswith(("Z", "+00:00"))
    assert {d["modality"] for d in obs["decisions"]} == {"audio", "image"} and obs["model_version"] == engine.bundle.version
    for d in obs["decisions"]:
        assert d["explanation"]["headline"] and d["ecology"] and d["top_species"]
    # Same file, same numbers as the engine used in the notebooks.
    direct = engine.analyse(trained["media"] / "audio/a0_0.wav")
    via_api = sorted(d["novelty"] for d in obs["decisions"] if d["modality"] == "audio")
    assert via_api == pytest.approx(sorted(s["novelty"] for s in direct["subjects"]), abs=1e-6)
    a = next(m for m in obs["media"] if m["modality"] == "audio")
    assert client.get(a["url"]).content == audio
    png = client.get(a["spectrogram_url"])
    assert png.headers["content-type"] == "image/png" and Image.open(io.BytesIO(png.content)).width > 300
    i = next(m for m in obs["media"] if m["modality"] == "image")
    assert i["spectrogram_url"] is None and client.get(f"/v1/media/{i['media_id']}/spectrogram").status_code == 422


def test_reviews(client, trained):
    _, obs = run(client, audio=media(trained, "audio/a1_0.wav"))
    url = f"/v1/observations/{obs['observation_id']}/reviews"
    assert client.post(url, json={"reviewer": "Dr. Test", "verdict": "inconclusive", "unit_id": obs["decisions"][0]["unit_id"]}).status_code == 201
    assert client.post(url, json={"reviewer": "x", "verdict": "new_species"}).status_code == 422          # the API cannot declare a new species
    assert client.post(url, json={"reviewer": "x", "verdict": "corrected_species"}).status_code == 422
    assert client.post(url, json={"reviewer": "x", "verdict": "noise", "unit_id": "nope"}).json()["error"]["code"] == "INVALID_UNIT"
    again = client.get(f"/v1/observations/{obs['observation_id']}").json()
    assert len(again["reviews"]) == 1 and again["decisions"] == obs["decisions"]


@pytest.mark.parametrize("name,content,code,status", [
    ("a.exe", b"MZ", "UNSUPPORTED_FORMAT", 415), ("a.wav", b"not audio at all", "CONTENT_MISMATCH", 415), ("a.wav", b"", "EMPTY_FILE", 422),
    ("a.wav", b"RIFF" + b"x" * 60, "UNREADABLE_MEDIA", 422), ("a.wav", b"RIFF" + b"x" * (3 * 2**20), "FILE_TOO_LARGE", 413)])
def test_invalid_uploads(client, name, content, code, status):
    r = client.post("/v1/observations", files={"audio": (name, content)})
    assert r.status_code == status and r.json()["error"]["code"] == code
    store = client.app.state.store.root
    assert not [p for p in store.rglob("*") if p.is_file()]            # nothing is left behind


def test_path_traversal_name_is_harmless(client, trained):
    r = client.post("/v1/observations", files={"audio": ("../../evil.wav", media(trained, "audio/a0_0.wav"))})
    assert r.status_code == 202
    wait_for(client, r.json()["job_id"])
    obs = client.get(r.json()["links"]["observation"]).json()
    assert obs["media"][0]["original_name"] == "evil.wav"
    assert all(p.resolve().is_relative_to(client.app.state.store.root) for p in client.app.state.store.root.rglob("*"))


def test_invalid_requests(client, trained):
    assert client.post("/v1/observations").json()["error"]["code"] == "NO_MEDIA"
    a = media(trained, "audio/a0_0.wav")
    for meta in ({"latitude": 200}, {"unknown_field": 1}, [1]):
        assert post(client, audio=a, meta=meta).json()["error"]["code"] == "INVALID_METADATA"
    r = client.post("/v1/observations", files={"audio": ("a.wav", a)}, data={"metadata": "{bad"})
    assert r.status_code == 422
    assert post(client, audio=a, association="same_species").json()["error"]["code"] == "VALIDATION_ERROR"
    for url in ("/v1/observations/x", "/v1/jobs/x", "/v1/media/x", "/v1/clusters/x"):
        assert client.get(url).status_code == 404
    assert client.get("/v1/species?limit=0").json()["error"]["code"] == "VALIDATION_ERROR"


def unfamiliar(i):
    rng = np.random.default_rng(100 + i)
    return wav(call(3, rng)[::-1] * np.sign(np.sin(2 * np.pi * 37 * np.arange(4 * SR) / SR)).astype(np.float32))


def test_discovery_recurrence_and_duplicates(client):
    """Independent events raise recurrence. Re-uploading the same file does not."""
    first = unfamiliar(0)
    _, a = run(client, audio=first, meta=META)
    subject = next(d for d in a["decisions"] if d["decision"] == "POTENTIALLY_UNKNOWN")
    assert subject["cluster_id"] and subject["priority"] and "not a claim" in subject["explanation"]["caution"]
    cid = subject["cluster_id"]
    n1 = client.get(f"/v1/clusters/{cid}").json()["independent_events"]
    accepted, _ = run(client, audio=first, meta=META)
    assert accepted["duplicate_media"] == ["a.wav"] and client.get(f"/v1/clusters/{cid}").json()["independent_events"] == n1
    run(client, audio=unfamiliar(1), meta=META)
    detail = client.get(f"/v1/clusters/{cid}").json()
    assert detail["independent_events"] == n1 + 1 and len(detail["members"]) == 3 and detail["reference_members"]
    job = client.post("/v1/clusters/rebuild").json()
    done = wait_for(client, job["job_id"])
    assert done["status"] == "completed" and done["result"]["candidates"] >= 3
    inv = client.get("/v1/investigations").json()
    scores = [x["priority"]["score"] for x in inv["items"]]
    assert inv["total"] >= 3 and scores == sorted(scores, reverse=True) and all(x["decision"] == "POTENTIALLY_UNKNOWN" for x in inv["items"])


def test_rebuild_creates_clusters_when_none_are_shipped(client):
    from backend.models import UnknownCluster
    with client.app.state.db.session.begin() as s:
        for c in s.query(UnknownCluster):
            s.delete(c)
    for i in range(8):
        run(client, audio=unfamiliar(i), meta={**META, "site_id": f"s{i % 2}"})
    assert wait_for(client, client.post("/v1/clusters/rebuild").json()["job_id"])["status"] == "completed"
    page = client.get("/v1/clusters?modality=audio").json()
    assert page["total"] == 1 and page["items"][0]["origin"] == "observations" and page["items"][0]["independent_events"] >= 5
    assert page["items"][0]["locations"] == 2


def test_analytics(client, trained):
    run(client, audio=media(trained, "audio/a0_0.wav"), meta=META)
    s = client.get("/v1/analytics/summary").json()
    assert s["observations"] == 1 and s["by_status"] == {"completed": 1} and sum(s["subjects_by_decision"].values()) >= 1
    assert s["observations_per_month"] == {"2025-06": 1}
    geo = client.get("/v1/analytics/geographic").json()
    assert geo["points"][0]["latitude"] == 11.41            # rounded to protect the exact location
    assert isinstance(client.get("/v1/analytics/species-distribution").json(), list)
    assert client.get("/v1/species?search=synthetica").json()["total"] == len(client.app.state.models.engine.bundle.audio.m.species)


def test_failed_job_is_persisted(client, trained, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("simulated failure")
    monkeypatch.setattr(type(client.app.state.models.engine), "analyse", broken)
    r = post(client, audio=media(trained, "audio/a0_0.wav")).json()
    job = wait_for(client, r["job_id"])
    assert job["status"] == "failed" and "simulated failure" in job["error"]
    assert client.get(f"/v1/observations/{r['observation_id']}").json()["status"] == "failed"


def test_without_bundle_and_with_api_key(tmp_path, trained):
    from fastapi.testclient import TestClient

    from backend.config import Settings
    from backend.main import create_app
    s = Settings(_env_file=None, database_url=f"sqlite:///{tmp_path / 'x.db'}", media_dir=tmp_path / "m", bundle=tmp_path / "missing.zip", api_key="k")
    with TestClient(create_app(s)) as c:
        assert c.get("/health").status_code == 200 and c.get("/ready").status_code == 503 and "not found" in c.get("/ready").json()["reason"]
        assert c.post("/v1/observations").status_code == 401
        r = c.post("/v1/observations", headers={"X-API-Key": "k"}, files={"audio": ("a.wav", media(trained, "audio/a0_0.wav"))})
        assert r.status_code == 503 and r.json()["error"]["code"] == "MODEL_NOT_READY"


def test_interrupted_job_is_recovered(engine, trained, tmp_path):
    from fastapi.testclient import TestClient

    from backend.config import Settings
    from backend.main import create_app
    from backend.models import InferenceJob
    s = Settings(_env_file=None, database_url=f"sqlite:///{tmp_path / 'r.db'}", media_dir=tmp_path / "m")
    with TestClient(create_app(s, engine)) as c:
        r = post(c, audio=media(trained, "audio/a0_0.wav")).json()
        wait_for(c, r["job_id"])
        with c.app.state.db.session.begin() as db:
            db.get(InferenceJob, r["job_id"]).status = "running"         # as if the server had died mid-job
    with TestClient(create_app(s, engine)) as c:
        assert wait_for(c, r["job_id"])["attempts"] == 2
        assert len({d["unit_id"] for d in c.get(f"/v1/observations/{r['observation_id']}").json()["decisions"]}) >= 1


def test_openapi_lists_required_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    for p in ("/health", "/ready", "/v1/observations", "/v1/observations/{id}", "/v1/jobs/{id}", "/v1/media/{id}", "/v1/media/{id}/spectrogram", "/v1/species",
              "/v1/clusters", "/v1/clusters/{id}", "/v1/clusters/rebuild", "/v1/investigations", "/v1/analytics/summary", "/v1/analytics/species-distribution",
              "/v1/analytics/geographic", "/v1/observations/{id}/reviews", "/v1/models/current"):
        assert p in paths, p


def test_image_attribution(client, trained):
    _, obs = run(client, images=[media(trained, "images/i0_0.png")])
    unit = next(d for d in obs["decisions"] if d["modality"] == "image")
    r = client.get(f"/v1/observations/{obs['observation_id']}/units/{unit['unit_id']}/attribution")
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["grid"]) == body["grid_size"] and body["species_id"]
    png = client.get(body["png_url"])
    assert png.headers["content-type"] == "image/png" and Image.open(io.BytesIO(png.content)).size == tuple(body["crop_size"])
    assert client.get(f"/v1/observations/{obs['observation_id']}/units/nope/attribution").status_code == 404
    _, a = run(client, audio=media(trained, "audio/a0_0.wav"))
    au = a["decisions"][0]["unit_id"]
    assert client.get(f"/v1/observations/{a['observation_id']}/units/{au}/attribution").json()["error"]["code"] == "NOT_IMAGE"
