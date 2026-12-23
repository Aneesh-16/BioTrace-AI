"""End-to-end software check on SYNTHETIC data: generate, validate, train, export, reload, serve, query.
It says nothing about performance on real wildlife.

  python -m scripts.smoke_test
  python -m scripts.smoke_test --save-examples docs/examples      # refresh the example API responses
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--save-examples")
    a = p.parse_args()
    from fastapi.testclient import TestClient

    from backend.config import Settings
    from backend.main import create_app
    from common.config import load_config
    from data_validation.audit import run_validation
    from training.pipeline import run

    from .make_synthetic_fixture import generate
    t0 = time.time()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        cfg = load_config("configs/fixture.yaml", {"paths": {
            "datasets": str(root / "d"), "manifest": str(root / "d/manifests/validated_manifest.parquet"), "occurrences": str(root / "d/manifests/occurrences.parquet"),
            "embeddings": str(root / "e"), "checkpoints": str(root / "c"), "outputs": str(root / "o")}})
        run_validation(generate(root / "d"), cfg)
        run(cfg)
        s = Settings(_env_file=None, database_url=f"sqlite:///{(root / 'x.db').as_posix()}", media_dir=root / "m", bundle=root / "o/biotrace_bundle.zip",
                     config="configs/fixture.yaml")
        examples = {}
        with TestClient(create_app(s)) as c:
            media = root / "d/media"

            def observe(name, audio=None, image=None, **form):
                files = [("audio", (audio, (media / "audio" / audio).read_bytes()))] if audio else []
                files += [("images", (image, (media / "images" / image).read_bytes()))] if image else []
                meta = {"latitude": 11.41, "longitude": 76.7, "timestamp": "2025-06-10T05:30:00+05:30", "habitat": "forest", "site_id": "demo-site"}
                r = c.post("/v1/observations", files=files, data={"metadata": json.dumps(meta), **form})
                r.raise_for_status()
                job = r.json()["job_id"]
                while (j := c.get(f"/v1/jobs/{job}").json())["status"] in ("queued", "running"):
                    time.sleep(0.05)
                if j["status"] != "completed":
                    raise RuntimeError(j["error"])
                examples.setdefault("observation_accepted", r.json())
                examples.setdefault("job", j)
                examples[f"observation_{name}"] = o = c.get(r.json()["links"]["observation"]).json()
                return o
            known = observe("known_multimodal", "a0_0.wav", "i0_0.png", association="verified_event")
            noise = observe("environmental_noise", "n_synthetic_rain_0.wav")
            unknown = observe("potentially_unknown", "u_0.wav")
            for name, url in (("ready", "/ready"), ("model_current", "/v1/models/current"), ("species", "/v1/species?limit=3"), ("clusters", "/v1/clusters"),
                              ("investigations", "/v1/investigations"), ("analytics_summary", "/v1/analytics/summary"),
                              ("analytics_species_distribution", "/v1/analytics/species-distribution"), ("analytics_geographic", "/v1/analytics/geographic")):
                r = c.get(url)
                r.raise_for_status()
                examples[name] = r.json()
            if examples["clusters"]["items"]:
                examples["cluster_detail"] = c.get(f"/v1/clusters/{examples['clusters']['items'][0]['cluster_id']}").json()
            examples["error"] = c.get("/v1/observations/unknown-id").json()
            spectrogram = c.get(next(m for m in known["media"] if m["modality"] == "audio")["spectrogram_url"])
            checks = {"known species recognised": known["decision"] == "KNOWN_SPECIES", "noise separated": noise["decision"] == "ENVIRONMENTAL_NOISE",
                      "unfamiliar pattern flagged": unknown["decision"] == "POTENTIALLY_UNKNOWN", "spectrogram served": spectrogram.status_code == 200,
                      "investigation queue filled": examples["investigations"]["total"] >= 1}
    for name, ok in checks.items():
        print(("PASS  " if ok else "FAIL  ") + name)
    print(f"{time.time() - t0:.0f} s. Synthetic data: this verifies software only.")
    if a.save_examples:
        out = Path(a.save_examples)
        out.mkdir(parents=True, exist_ok=True)
        for name, body in examples.items():
            (out / f"{name}.json").write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
