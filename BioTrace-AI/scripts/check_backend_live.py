"""End-to-end check of the running API with a real model bundle, real weights and real collected files.

Uploads held-out test files through POST /v1/observations, waits for each job, and compares the API's decision, species
and novelty with what the offline evaluation recorded for the same file (predictions.parquet). Then exercises the other
endpoints (spectrogram, attribution, media, clusters, analytics, models) and the error handling.

    python -m scripts.check_backend_live --bundle outputs/biotrace_bundle.zip --predictions outputs/predictions.parquet \
        --manifest datasets/manifests/validated_manifest.parquet --config configs/kaggle.yaml --per-group 6
"""

from __future__ import annotations

import argparse
import io
import json
import tempfile
import time
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import Settings
from backend.main import create_app
from data_validation.manifests import read_manifest

KNOWN = "KNOWN_SPECIES"


def headline(decisions: list[dict]) -> dict:
    """The file-level rule of the offline evaluation: the most confident known subject, else the most novel one."""
    known = [d for d in decisions if d["decision"] == KNOWN]
    return max(known, key=lambda d: d["confidence"] or 0) if known else max(decisions, key=lambda d: d["novelty"] or 0)


def wait(c: TestClient, job: str, seconds: float = 600) -> dict:
    end = time.time() + seconds
    while time.time() < end:
        j = c.get(f"/v1/jobs/{job}").json()
        if j["status"] in ("completed", "failed"):
            return j
        time.sleep(0.2)
    raise TimeoutError(job)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bundle", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--config", default="configs/kaggle.yaml", help="weights folder and device")
    p.add_argument("--per-group", type=int, default=6, help="files per modality and truth group")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-examples", help="folder for real API responses (one observation per modality and decision, plus lists)")
    a = p.parse_args()

    fails: list[str] = []

    def check(name, ok, detail=""):
        print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""), flush=True)
        if not ok:
            fails.append(name)

    pred = pd.read_parquet(a.predictions)
    files = read_manifest(a.manifest).drop_duplicates("media_id").set_index("media_id")["file_path"]
    pred = pred[pred.media_id.isin(files.index)]
    sample = pd.concat([g.sample(min(a.per_group, len(g)), random_state=a.seed) for _, g in pred.groupby(["modality", "truth_group"])])
    print(f"{len(sample)} held-out files: " + ", ".join(f"{m}/{g} {n}" for (m, g), n in sample.groupby(["modality", "truth_group"]).size().items()))

    tmp = Path(tempfile.mkdtemp())
    st = Settings(database_url=f"sqlite:///{tmp}/live.db", bundle=Path(a.bundle), config=a.config, media_dir=tmp / "media",
                  recluster_every=0)
    rows, last, examples = [], {}, {}
    with TestClient(create_app(st)) as c:
        ready = c.get("/ready")
        check("model loaded and ready", ready.status_code == 200 and ready.json().get("ready"), ready.json())
        model = c.get("/v1/models/current").json()
        check("bundle is a real model, not the synthetic fixture", not model.get("synthetic_fixture"), model.get("model_version"))
        for lim in model.get("limitations", []):
            print("   limitation:", lim)

        for r in sample.itertuples():
            path = Path(files[r.media_id])
            field = "audio" if r.modality == "audio" else "images"
            t0 = time.perf_counter()
            resp = c.post("/v1/observations", files=[(field, (path.name, path.read_bytes()))])
            if resp.status_code != 202:
                rows.append({"media_id": r.media_id, "error": f"{resp.status_code} {resp.text[:200]}"})
                continue
            job = wait(c, resp.json()["job_id"])
            obs = c.get(f"/v1/observations/{resp.json()['observation_id']}").json()
            if job["status"] != "completed" or not obs.get("decisions"):
                rows.append({"media_id": r.media_id, "error": f"{job['status']}: {obs.get('error') or job.get('error')}"})
                continue
            h = headline(obs["decisions"])
            rows.append({"media_id": r.media_id, "modality": r.modality, "group": r.truth_group, "seconds": time.perf_counter() - t0,
                         "offline": r.decision, "api": h["decision"],
                         "offline_species": r.species_id if isinstance(r.species_id, str) else None, "api_species": h["species_id"],
                         "novelty_diff": abs((h["novelty"] or 0) - (r.novelty if r.novelty == r.novelty else 0)),
                         "has_explanation": bool(h.get("explanation", {}).get("headline")), "error": None})
            last[r.modality] = (obs, h)
            examples.setdefault(f"observation_{r.modality}_{obs['decision'].lower()}", obs)

        res = pd.DataFrame(rows)
        errors = res[res["error"].notna()] if "error" in res else res.iloc[0:0]
        check("every upload analysed without error", errors.empty, f"{len(errors)} errors" + (f": {errors.iloc[0]['error']}" if len(errors) else ""))
        ok = res[res["error"].isna()]
        if len(ok):
            same = (ok.offline == ok.api).mean()
            same_sp = (ok.offline_species.fillna("-") == ok.api_species.fillna("-")).mean()
            check("API decision = offline evaluation decision", same >= 0.95, f"{same:.0%} of {len(ok)} files")
            check("API species = offline evaluation species", same_sp >= 0.95, f"{same_sp:.0%}")
            check("API novelty = offline novelty (|diff| < 0.02)", (ok.novelty_diff < 0.02).mean() >= 0.95, f"max diff {ok.novelty_diff.max():.4f}")
            check("every decision has an explanation", ok.has_explanation.all())
            for m, g in ok.groupby("modality"):
                print(f"   {m}: median {g.seconds.median():.2f}s per upload, slowest {g.seconds.max():.2f}s")
            diff = ok[ok.offline != ok.api]
            if len(diff):
                print("   differing files:\n" + diff[["media_id", "group", "offline", "api", "novelty_diff"]].to_string(index=False))

        if "audio" in last:
            obs, h = last["audio"]
            a_media = next(m for m in obs["media"] if m["modality"] == "audio")
            png = c.get(a_media["spectrogram_url"])
            check("spectrogram endpoint", png.status_code == 200 and Image.open(io.BytesIO(png.content)).width > 300)
            check("audio decision has time intervals", bool(h.get("intervals")))
            check("audio attribution is refused clearly", c.get(f"/v1/observations/{obs['observation_id']}/units/{h['unit_id']}/attribution").status_code == 422)
        if "image" in last:
            obs, h = last["image"]
            check("image decision has an animal box", h.get("bounding_box") is not None, h.get("detector_confidence"))
            att = c.get(f"/v1/observations/{obs['observation_id']}/units/{h['unit_id']}/attribution.png")
            check("image attribution heatmap", att.status_code == 200 and att.content[:4] == b"\x89PNG")
            examples["attribution"] = c.get(f"/v1/observations/{obs['observation_id']}/units/{h['unit_id']}/attribution").json()
            i_media = next(m for m in obs["media"] if m["modality"] == "image")
            check("original media download", c.get(i_media["url"]).status_code == 200)
        if "audio" in last and "image" in last:
            pa, pi = (Path(files[sample[sample.modality == m].media_id.iloc[0]]) for m in ("audio", "image"))
            r = c.post("/v1/observations", files=[("audio", (pa.name, pa.read_bytes())), ("images", (pi.name, pi.read_bytes()))],
                       data={"association": "unverified"})
            j = wait(c, r.json()["job_id"])
            obs = c.get(f"/v1/observations/{r.json()['observation_id']}").json()
            check("audio + image observation", j["status"] == "completed" and {d["modality"] for d in obs["decisions"]} == {"audio", "image"})
            check("fusion is not applied to unverified pairs", obs["fusion"] is None or not obs["fusion"]["applied"])
            examples["observation_audio_and_image"] = obs

        bad = c.post("/v1/observations", files=[("audio", ("x.wav", b"not audio"))])
        check("corrupt audio is rejected with a clear code", bad.status_code in (415, 422), f"{bad.status_code} {bad.json()['error']['code']}")
        check("wrong file type is a clear 4xx", 400 <= c.post("/v1/observations", files=[("images", ("x.txt", b"hello"))]).status_code < 500)
        check("empty request is a clear 422", c.post("/v1/observations").status_code == 422)
        for ep in ("/v1/species", "/v1/clusters", "/v1/investigations", "/v1/analytics/summary",
                   "/v1/analytics/species-distribution", "/v1/analytics/geographic"):
            r = c.get(ep)
            check(f"GET {ep}", r.status_code == 200, f"{len(r.content)} bytes")
            examples[ep.removeprefix("/v1/").replace("/", "_").replace("-", "_")] = r.json()
        examples["model_current"], examples["error"] = model, bad.json()
        rb = c.post("/v1/clusters/rebuild")
        if rb.status_code == 202:
            check("cluster rebuild job", wait(c, rb.json()["job_id"])["status"] == "completed")
    if a.save_examples:
        out = Path(a.save_examples)
        out.mkdir(parents=True, exist_ok=True)
        for name, obj in examples.items():
            (out / f"{name}.json").write_text(json.dumps(obj, indent=1))
        print(f"saved {len(examples)} example responses to {out}")
    print("\nALL PASSED" if not fails else f"\n{len(fails)} FAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
