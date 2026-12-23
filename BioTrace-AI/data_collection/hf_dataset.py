"""Fetch a collected data set (the `datasets` folder from notebook 00) from a Hugging Face dataset repository.

The repository may hold the folder itself or a ZIP of it. A private repository needs a token with read access:
on Kaggle store it under Add-ons -> Secrets as HF_TOKEN.

    python -m data_collection.hf_dataset --repo user/biotrace-datasets --dest /kaggle/tmp/biotrace_data
"""

from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path

from common.io import get_logger

from .sources import safe_extract

log = get_logger(__name__)
MANIFEST = "validated_manifest.parquet"


def kaggle_secret(name: str) -> str | None:
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret(name)
    except Exception:  # not on Kaggle, or the secret is not attached
        return None


def find_manifest(root: Path) -> Path | None:
    found = sorted(Path(root).rglob(MANIFEST), key=lambda p: len(p.parts))
    return found[0] if found else None


def fetch(repo: str, dest: str | Path, token: str | None = None, revision: str | None = None) -> Path:
    """Downloads the repository into `dest`, extracts any ZIP in it, and returns the path of the validated manifest."""
    from huggingface_hub import snapshot_download

    dest = Path(dest)
    hit = find_manifest(dest) if dest.exists() else None
    if hit and not any(dest.rglob("*.zip")):
        log.info("using the data set already in %s", dest)
        return hit
    dest.mkdir(parents=True, exist_ok=True)
    token = token or os.getenv("HF_TOKEN") or kaggle_secret("HF_TOKEN")
    snapshot_download(repo_id=repo, repo_type="dataset", revision=revision, local_dir=dest, token=token)
    for z in sorted(dest.rglob("*.zip")):
        if "cache" in z.relative_to(dest).parts:
            continue  # source archives inside the data set are not ours to unpack
        log.info("extracting %s", z.name)
        with zipfile.ZipFile(z) as f:
            safe_extract(f, z.parent)
        z.unlink()  # frees the disk space; the repository still has it
    hit = find_manifest(dest)
    if hit is None:
        raise FileNotFoundError(f"no {MANIFEST} in {repo}. Upload the whole 'datasets' folder from notebook 00, or a ZIP of it.")
    for sub in ("media", "cache"):
        if not (hit.parent.parent / sub).exists():
            log.warning("%s has no '%s' folder beside 'manifests'; media paths in the manifest may not resolve", hit.parent.parent, sub)
    return hit


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--dest", required=True)
    p.add_argument("--revision")
    a = p.parse_args()
    print(fetch(a.repo, a.dest, revision=a.revision))


if __name__ == "__main__":
    main()
