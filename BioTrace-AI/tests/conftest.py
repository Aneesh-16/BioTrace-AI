"""Session fixtures. All media here is synthetic and only exercises software behaviour."""
from __future__ import annotations

import copy
import time

import numpy as np
import pytest

from common.config import load_config
from data_validation.audit import run_validation
from data_validation.manifests import read_manifest
from scripts.make_synthetic_fixture import generate


@pytest.fixture(scope="session")
def base_cfg():
    return load_config("configs/fixture.yaml")


@pytest.fixture()
def cfg(base_cfg):
    return copy.deepcopy(base_cfg)


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """Generate -> validate -> split -> train -> export, once per test session."""
    from training.pipeline import run
    root = tmp_path_factory.mktemp("biotrace")
    cfg = load_config("configs/fixture.yaml", {"paths": {
        "datasets": str(root / "data"), "manifest": str(root / "data/manifests/validated_manifest.parquet"),
        "occurrences": str(root / "data/manifests/occurrences.parquet"), "embeddings": str(root / "emb"),
        "checkpoints": str(root / "ckpt"), "outputs": str(root / "out")}, "runtime": {"device": "cpu"}})
    raw = generate(root / "data")
    audit = run_validation(raw, cfg)
    report = run(cfg)
    return {"root": root, "cfg": cfg, "raw": raw, "audit": audit, "report": report, "bundle": root / "out" / "biotrace_bundle.zip",
            "manifest": read_manifest(cfg.paths.manifest), "media": root / "data" / "media"}


@pytest.fixture(scope="session")
def engine(trained):
    from intelligence.engine import InferenceEngine
    return InferenceEngine(trained["bundle"], trained["cfg"])


@pytest.fixture()
def client(engine, tmp_path):
    from fastapi.testclient import TestClient

    from backend.config import Settings
    from backend.main import create_app
    settings = Settings(_env_file=None, database_url=f"sqlite:///{tmp_path / 'test.db'}", media_dir=tmp_path / "media",
                        max_audio_mb=2, max_image_mb=1, recluster_every=0)
    with TestClient(create_app(settings, engine)) as c:
        yield c


def wait_for(client, job_id: str, seconds: float = 60) -> dict:
    end = time.time() + seconds
    while time.time() < end:
        job = client.get(f"/v1/jobs/{job_id}").json()
        if job["status"] in ("completed", "failed"):
            return job
        time.sleep(0.05)
    raise TimeoutError(job_id)


@pytest.fixture()
def rng():
    return np.random.default_rng(0)
