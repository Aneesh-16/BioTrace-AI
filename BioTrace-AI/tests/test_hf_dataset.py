"""Fetching notebook 00's data set from a Hugging Face repository (the download itself is replaced by a local copy)."""

from __future__ import annotations

import zipfile

import pandas as pd
import pytest

from common.schema import to_manifest
from data_collection import hf_dataset
from data_validation.manifests import read_manifest, write_manifest


def make_dataset(root):
    media = root / "datasets" / "media" / "x"
    media.mkdir(parents=True)
    (media / "a.jpg").write_bytes(b"jpg")
    write_manifest(to_manifest(pd.DataFrame({"media_id": ["a"], "file_path": [str(media / "a.jpg")], "modality": ["image"]})),
                   root / "datasets" / "manifests" / "validated_manifest.parquet")


@pytest.mark.parametrize("zipped", [False, True])
def test_fetch_resolves_media_paths(tmp_path, monkeypatch, zipped):
    src = tmp_path / "repo"
    make_dataset(src)
    if zipped:
        with zipfile.ZipFile(tmp_path / "biotrace_datasets.zip", "w") as z:
            for f in (src / "datasets").rglob("*"):
                z.write(f, f.relative_to(src))

    def fake_download(repo_id, repo_type, revision, local_dir, token):
        import shutil

        assert repo_type == "dataset"
        if zipped:
            shutil.copy(tmp_path / "biotrace_datasets.zip", local_dir)
        else:
            shutil.copytree(src / "datasets", local_dir / "datasets", dirs_exist_ok=True)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    dest = tmp_path / "dest"
    m = hf_dataset.fetch("user/data", dest)
    assert m == dest / "datasets" / "manifests" / "validated_manifest.parquet"
    assert not list(dest.rglob("*.zip"))
    path = read_manifest(m)["file_path"].iloc[0]
    assert path == str(dest / "datasets" / "media" / "x" / "a.jpg") and open(path, "rb").read() == b"jpg"
    assert hf_dataset.fetch("user/data", dest) == m  # second call reuses the extracted copy


def test_fetch_without_manifest_explains(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **k: (k["local_dir"] / "readme.txt").write_text("x"))
    with pytest.raises(FileNotFoundError, match="Upload the whole 'datasets' folder"):
        hf_dataset.fetch("user/data", tmp_path / "d")


def test_weights_are_found_in_extra_search_folders(tmp_path, monkeypatch):
    from intelligence.weights import resolve

    extra = tmp_path / "hf" / "weights"
    extra.mkdir(parents=True)
    (extra / "BEATs_iter3_plus_AS2M.pt").write_bytes(b"stand-in")
    monkeypatch.setenv("BIOTRACE_WEIGHT_SEARCH", str(tmp_path / "hf"))
    path, entry, info = resolve(tmp_path / "w", "BEATs_iter3_plus_AS2M.pt")
    assert path == extra / "BEATs_iter3_plus_AS2M.pt" and info["sha256"]
