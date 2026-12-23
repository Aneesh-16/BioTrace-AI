"""Registry and integrity checks for external pretrained weights."""
from __future__ import annotations

import os
from pathlib import Path

from common.config import load_yaml
from common.io import md5_file, read_json, sha256_file, stable_hash, utcnow, write_json


class WeightsUnavailable(FileNotFoundError):
    """Required pretrained weights are absent. They are never replaced silently."""


def registry() -> dict:
    return load_yaml("configs/model_weights.yaml")


def entry_for_file(filename: str) -> tuple[str, dict]:
    for key, e in registry().items():
        if e["file"] == filename:
            return key, e
    raise KeyError(f"{filename} is not listed in configs/model_weights.yaml")


def lock_path(weights_dir: str | Path) -> Path:
    return Path(weights_dir) / "weights.lock.json"


def file_hash(path: Path) -> str:
    if path.is_dir():
        return stable_hash({str(p.relative_to(path)): sha256_file(p) for p in sorted(path.rglob("*")) if p.is_file()}, 64)
    return sha256_file(path)


def verify(path: str | Path, entry: dict, lock: dict | None = None) -> dict:
    """Check published hashes first, then the hash recorded when the file was first acquired."""
    path = Path(path)
    if not path.exists():
        raise WeightsUnavailable(f"{path} not found. {entry.get('instructions') or entry.get('url') or ''}".strip())
    digest = file_hash(path)
    if entry.get("sha256") and entry["sha256"] != digest:
        raise ValueError(f"{path.name}: SHA-256 does not match the published value")
    if entry.get("md5") and md5_file(path) != entry["md5"]:
        raise ValueError(f"{path.name}: MD5 does not match the published value")
    recorded = (lock or {}).get(path.name, {}).get("sha256")
    if recorded and recorded != digest:
        raise ValueError(f"{path.name}: file changed since it was recorded in weights.lock.json")
    basis = "published checksum" if entry.get("sha256") or entry.get("md5") else \
        "matches recorded checksum" if recorded else "no published checksum; hash recorded on first use"
    return {"sha256": digest, "basis": basis}


def record(weights_dir: str | Path, filename: str, entry: dict, info: dict) -> None:
    p = lock_path(weights_dir)
    lock = read_json(p) if p.exists() else {}
    lock.setdefault(filename, {"sha256": info["sha256"], "version": entry["version"], "license": entry["license"],
                               "source": entry.get("url") or entry.get("page"), "recorded": utcnow()})
    write_json(p, lock)


def resolve(weights_dir: str | Path, filename: str) -> tuple[Path, dict, dict]:
    """Verified path, registry entry and checksum info. Also looks inside attached Kaggle inputs."""
    _, entry = entry_for_file(filename)
    path = Path(weights_dir) / filename
    # Also searched: attached Kaggle inputs and any folders in BIOTRACE_WEIGHT_SEARCH (e.g. a data set fetched from Hugging Face).
    roots = [Path("/kaggle/input"), *(Path(r) for r in os.getenv("BIOTRACE_WEIGHT_SEARCH", "").split(os.pathsep) if r)]
    for root in roots:
        if path.exists():
            break
        if root.is_dir():
            path = next(iter(sorted(root.rglob(filename))), None) or path
    p = lock_path(weights_dir)
    info = verify(path, entry, read_json(p) if p.exists() else {})
    record(weights_dir, filename, entry, info)
    return path, entry, info
