"""Deployment bundle: everything the project trained, with integrity and encoder-compatibility checks."""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

from common import __version__
from common.config import Config
from common.io import read_json, sha256_file, stable_hash, utcnow, write_json

from .audio_classifier import AudioClassifier, SpeciesModel
from .biological_detector import BiologicalDetector
from .ecological_engine import EcologicalEngine
from .heads import Calibrator, load_head
from .noise_detector import NoiseDetector
from .open_set import HybridOpenSet
from .visual_classifier import VisualClassifier

FORMAT = 1
REQUIRED = ("config.json", "class_mapping.json", "calibration.json", "thresholds.json", "fusion_config.json",
            "novelty_model.json", "species_prototypes.npz", "reference_embeddings.npz", "encoders.json",
            "ecological_reference.parquet", "clusters.json")
PREFIX = {"audio": "audio", "image": "visual"}


class BundleError(RuntimeError):
    pass


def finalise(directory: str | Path, synthetic: bool) -> dict:
    """Write manifest.json after all artifacts are in place."""
    d = Path(directory)
    missing = [f for f in REQUIRED if not (d / f).exists()]
    if missing:
        raise BundleError(f"bundle is incomplete: {missing}")
    files = {p.relative_to(d).as_posix(): sha256_file(p) for p in sorted(d.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    manifest = {"format": FORMAT, "biotrace_version": __version__, "created": utcnow(), "model_version": stable_hash(files, 12),
                "synthetic_fixture": synthetic, "files": files, "encoders": read_json(d / "encoders.json")}
    write_json(d / "manifest.json", manifest)
    return manifest


def zip_bundle(directory: str | Path, target: str | Path) -> Path:
    d, target = Path(directory), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(d.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(d).as_posix())
    return target


def open_bundle(path: str | Path, extract_to: str | Path | None = None) -> Path:
    """Directory of a verified bundle; zip files are extracted next to the archive."""
    path = Path(path)
    if not path.exists():
        raise BundleError(f"model bundle not found: {path}")
    if path.is_file():
        from data_collection.sources import safe_extract
        target = Path(extract_to or path.parent) / f"{path.stem}_{sha256_file(path)[:10]}"
        if not (target / "manifest.json").exists():
            target.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(path) as z:
                safe_extract(z, target)
        path = target
    verify_files(path)
    return path


def verify_files(d: Path) -> dict:
    if not (d / "manifest.json").exists():
        raise BundleError("manifest.json is missing")
    m = read_json(d / "manifest.json")
    if m.get("format") != FORMAT:
        raise BundleError(f"unsupported bundle format {m.get('format')}")
    for name, digest in m["files"].items():
        if not (d / name).exists() or sha256_file(d / name) != digest:
            raise BundleError(f"bundle file is missing or altered: {name}")
    return m


class Bundle:
    """Loaded artifacts, without encoders."""

    def __init__(self, path: str | Path):
        self.dir = open_bundle(path)
        self.manifest = read_json(self.dir / "manifest.json")
        self.cfg = Config(read_json(self.dir / "config.json"))
        mapping = read_json(self.dir / "class_mapping.json")
        self.names: dict[str, str] = mapping["names"]
        self.taxonomy = mapping.get("taxonomy", {})
        self.encoders = read_json(self.dir / "encoders.json")
        self.thresholds = read_json(self.dir / "thresholds.json")
        self.fusion_cfg = read_json(self.dir / "fusion_config.json")
        self.clusters = read_json(self.dir / "clusters.json")
        self.version = self.manifest["model_version"]
        calib, novelty = read_json(self.dir / "calibration.json"), read_json(self.dir / "novelty_model.json")
        self.audio: AudioClassifier | None = None
        self.image: VisualClassifier | None = None
        with np.load(self.dir / "species_prototypes.npz", allow_pickle=False) as P, \
                np.load(self.dir / "reference_embeddings.npz", allow_pickle=False) as R:
            for m in mapping["modalities"]:
                def part(z, prefix=f"{m}_"):
                    return {k[len(prefix):]: z[k] for k in z.files if k.startswith(prefix)}
                head, meta = load_head(self.dir / f"{PREFIX[m]}_classifier.pt")
                bio = self.dir / f"biological_detector_{m}.pt"
                model = SpeciesModel(
                    species=mapping["modalities"][m], head=head, calibrator=Calibrator.from_dict(calib[m]["species"]),
                    open_set=HybridOpenSet.load(novelty[m], part(P), part(R)), thresholds=self.thresholds[m],
                    presence=BiologicalDetector.load(bio, calib[m]["presence"]) if bio.exists() else None,
                    noise=NoiseDetector.load(self.dir / "noise_classifier.pt", calib[m]["noise"])
                    if m == "audio" and (self.dir / "noise_classifier.pt").exists() else None,
                    reliability=self.fusion_cfg["reliability"][m])
                if list(meta["classes"]) != model.species or model.open_set.species != model.species:
                    raise BundleError(f"{m}: class order differs between artifacts")
                if m == "audio":
                    self.audio = AudioClassifier(model)
                else:
                    self.image = VisualClassifier(model, self.cfg.image.detection_threshold)
        self.ecology = EcologicalEngine.load(self.dir, self.cfg.ecology)

    def check_encoder(self, modality: str, encoder) -> None:
        """Refuse a classifier/encoder mismatch rather than return meaningless scores."""
        want, have = self.encoders[modality]["encoder"], encoder.fingerprint()
        if have != want:
            diff = {k: {"bundle": want.get(k), "loaded": have.get(k)} for k in set(want) | set(have) if want.get(k) != have.get(k)}
            raise BundleError(f"{modality} encoder is incompatible with this bundle: {diff}")
