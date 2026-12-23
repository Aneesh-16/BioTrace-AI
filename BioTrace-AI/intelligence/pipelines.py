"""File -> evidence (quality + embeddings). The only route from media to features, for training and serving alike."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from common.io import sha256_file, stable_hash
from preprocessing.audio import AUDIO_PREPROCESS_VERSION, Audio, assess_audio, load_audio, prepare_windows
from preprocessing.image import IMAGE_PREPROCESS_VERSION, assess_image, crop_box, load_image

from .visual_detector import Detection, boxes_to_detections


@dataclass
class AudioEvidence:
    embeddings: np.ndarray
    intervals: list[tuple[float, float]]
    quality: dict
    provenance: dict
    warnings: list[str] = field(default_factory=list)


@dataclass
class ImageEvidence:
    embeddings: np.ndarray                # one row per analysed animal region
    detections: list[Detection]           # every reported detection, including people and vehicles
    region_index: list[int]               # detection index for each embedding row
    quality: dict
    backend: str
    localised: bool
    max_animal_confidence: float | None
    warnings: list[str] = field(default_factory=list)


class EmbeddingCache:
    """Content-addressed npz files, so interrupted extraction resumes and stale features are never reused."""

    def __init__(self, root: str | Path | None):
        self.root = Path(root) if root else None

    def path(self, key: dict) -> Path | None:
        h = stable_hash(key, 32)
        return self.root / h[:2] / f"{h}.npz" if self.root else None

    def load(self, key: dict) -> dict | None:
        p = self.path(key)
        if p is None or not p.exists():
            return None
        try:
            with np.load(p, allow_pickle=False) as z:
                hit = {k: z[k] for k in z.files}
        except (OSError, ValueError, EOFError):
            return None
        if any(v.dtype.kind == "f" and not np.isfinite(v).all() for v in hit.values()):
            return None          # e.g. written by an older version that let NaN through: recomputed
        return hit

    def save(self, key: dict, **arrays) -> None:
        p = self.path(key)
        if p is None:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, **arrays)
        tmp.replace(p)


class AudioPipeline:
    def __init__(self, cfg, encoder, cache: EmbeddingCache | None = None):
        self.cfg, self.encoder, self.cache = cfg, encoder, cache or EmbeddingCache(None)
        a = cfg.audio
        self.params = {"version": AUDIO_PREPROCESS_VERSION, "window": a.window_seconds, "overlap": a.overlap,
                       "max_seconds": a.max_seconds, "target_rms": a.target_rms_dbfs, "max_gain": a.max_gain_db,
                       "hf": a.high_frequency.to_dict()}

    def spec(self) -> dict:
        return {"encoder": self.encoder.fingerprint(), "preprocessing": self.params}

    def process(self, path: str | Path, checksum: str | None = None) -> AudioEvidence:
        import json
        key = {"file": checksum or sha256_file(path), **self.spec()} if self.cache.root else {}
        if (hit := self.cache.load(key) if key else None) is not None:
            meta = json.loads(str(hit["meta"]))
            return AudioEvidence(hit["E"], [tuple(i) for i in hit["intervals"].tolist()], **meta)
        ev = self.process_samples(load_audio(path, self.cfg.audio.max_seconds))
        if key:
            self.cache.save(key, E=ev.embeddings, intervals=np.array(ev.intervals),
                            meta=json.dumps({"quality": ev.quality, "provenance": ev.provenance, "warnings": ev.warnings}))
        return ev

    def process_samples(self, audio: Audio) -> AudioEvidence:
        quality = assess_audio(audio, self.cfg.audio)
        windows, info = prepare_windows(audio, self.cfg.audio, self.encoder.sample_rate)
        warnings = []
        if audio.truncated:
            warnings.append(f"only the first {self.cfg.audio.max_seconds:.0f} s were analysed")
        if quality["is_silent"]:
            warnings.append("the recording is effectively silent")
        if quality["clipping_fraction"] > 0.01:
            warnings.append("the recording is clipped, which distorts call structure")
        if info["high_frequency_policy"] == "flag":
            warnings.append(f"{info['high_band_energy_fraction']:.0%} of signal energy lies above the encoder's "
                            f"{self.encoder.sample_rate / 2000:.0f} kHz limit and was not analysed")
        return AudioEvidence(self.encoder.embed(windows), windows.intervals(), quality, info, warnings)


class ImagePipeline:
    def __init__(self, cfg, encoder, detector, cache: EmbeddingCache | None = None):
        self.cfg, self.encoder, self.detector, self.cache = cfg, encoder, detector, cache or EmbeddingCache(None)
        i = cfg.image
        self.params = {"version": IMAGE_PREPROCESS_VERSION, "padding": i.crop_padding, "max_crops": i.max_crops,
                       "input_size": i.input_size, "tta_flip": bool(i.get("tta_flip", False))}

    def spec(self) -> dict:
        return {"encoder": self.encoder.fingerprint(), "detector": self.detector.fingerprint(), "preprocessing": self.params}

    def process(self, path: str | Path, checksum: str | None = None, boxes=None) -> ImageEvidence:
        """`boxes`: verified annotation boxes, used for training only."""
        import json
        boxes = None if boxes is None or len(boxes) == 0 else [list(map(float, b)) for b in boxes]
        key = {"file": checksum or sha256_file(path), "boxes": boxes, **self.spec()} if self.cache.root else {}
        if (hit := self.cache.load(key) if key else None) is not None:
            meta = json.loads(str(hit["meta"]))
            meta["detections"] = [Detection(**d) for d in meta["detections"]]
            return ImageEvidence(embeddings=hit["E"], **meta)
        ev = self.process_image(load_image(path), boxes)
        if key:
            meta = {k: getattr(ev, k) for k in ("region_index", "quality", "backend", "localised",
                                                "max_animal_confidence", "warnings")}
            self.cache.save(key, E=ev.embeddings, meta=json.dumps({**meta, "detections": [d.to_dict() for d in ev.detections]}))
        return ev

    def embed_crops(self, crops) -> np.ndarray:
        """Embeddings of animal crops; with test-time augmentation, averaged with their mirror images."""
        if not crops:
            return np.zeros((0, self.encoder.dim), np.float32)
        E = self.encoder.embed(crops)
        if self.params["tta_flip"]:
            from PIL import ImageOps
            E = (E + self.encoder.embed([ImageOps.mirror(c) for c in crops])) / 2
        return E

    def process_image(self, img, boxes=None) -> ImageEvidence:
        quality, warnings = assess_image(img, self.cfg.image), []
        if boxes:
            dets, backend, localised, top = boxes_to_detections(boxes), "annotation", True, 1.0
        else:
            res = self.detector.detect(img)
            dets, backend, localised, top = res.detections, res.backend, res.localised, res.max_animal_confidence
            warnings += res.warnings
        if quality["is_blurred"]:
            warnings.append("the image is blurred")
        idx = [i for i, d in enumerate(dets) if d.category == "animal"]
        if len(idx) > self.cfg.image.max_crops:
            warnings.append(f"{len(idx)} animals detected; the {self.cfg.image.max_crops} strongest were identified")
            idx = idx[: self.cfg.image.max_crops]
        crops = [crop_box(img, dets[i].bbox, self.cfg.image.crop_padding) if dets[i].source != "full_frame" else img for i in idx]
        return ImageEvidence(self.embed_crops(crops), dets, idx, quality, backend, localised, top, warnings)
