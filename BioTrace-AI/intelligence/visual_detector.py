"""Animal localisation. MegaDetector finds animals, people and vehicles; it does not identify species."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from PIL import Image

from common.hardware import resolve_device
from common.io import get_logger
from preprocessing.image import iou, valid_box

from .weights import WeightsUnavailable, resolve

log = get_logger(__name__)
CATEGORIES = {"1": "animal", "2": "person", "3": "vehicle"}
FULL_FRAME_LIMITATION = ("Animal detector not active: the whole frame was classified as one region, so individual animals "
                         "cannot be separated or counted and background may influence the result.")


@dataclass
class Detection:
    category: str
    confidence: float | None
    bbox: list[float]                     # normalised [x, y, width, height]
    source: str = "detector"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DetectionResult:
    detections: list[Detection]
    backend: str
    localised: bool
    max_animal_confidence: float | None
    warnings: list[str] = field(default_factory=list)

    @property
    def animals(self) -> list[Detection]:
        return [d for d in self.detections if d.category == "animal"]


class FullFrameDetector:
    name = "full_frame"

    def __init__(self, reason: str = ""):
        self.warning = FULL_FRAME_LIMITATION + (f" Reason: {reason}" if reason else "")

    def fingerprint(self) -> dict:
        return {"name": self.name}

    def detect(self, img: Image.Image) -> DetectionResult:
        return DetectionResult([Detection("animal", None, [0.0, 0.0, 1.0, 1.0], "full_frame")], self.name, False, None,
                               [self.warning])


class MegaDetector:
    name = "megadetector"

    def __init__(self, cfg):
        path, entry, info = resolve(cfg.paths.weights, cfg.image.detector_checkpoint)
        try:
            from megadetector.detection.run_detector import load_detector
        except ImportError as exc:
            # The real cause (often a missing dependency of the package, not the package itself) is kept in the message.
            raise RuntimeError(f"MegaDetector could not be imported ({type(exc).__name__}: {exc}). "
                               "Install it with: pip install -r requirements-vision.txt") from exc
        self.model = load_detector(str(path), force_cpu=resolve_device(cfg.runtime.device) == "cpu")
        self.cfg, self.version, self.checksum = cfg.image, entry["version"], info["sha256"]

    def fingerprint(self) -> dict:
        return {"name": self.name, "version": self.version, "checksum": self.checksum,
                "threshold": self.cfg.detection_threshold}

    def detect(self, img: Image.Image) -> DetectionResult:
        raw = self.model.generate_detections_one_image(img, detection_threshold=self.cfg.candidate_threshold)
        if raw.get("failure"):
            return DetectionResult([], self.name, True, None, [f"detector failure: {raw['failure']}"])
        return postprocess(raw.get("detections") or [], self.cfg, self.name)


def postprocess(raw: list[dict], cfg, backend: str) -> DetectionResult:
    """Validate boxes, suppress duplicates and apply the operating threshold."""
    found = []
    for d in sorted(raw, key=lambda d: -d["conf"]):
        box = valid_box(d["bbox"], cfg.min_box_side)
        cat = CATEGORIES.get(str(d["category"]))
        if box and cat and not any(f.category == cat and iou(f.bbox, box) > 0.7 for f in found):
            found.append(Detection(cat, float(d["conf"]), box))
    animal = [f.confidence for f in found if f.category == "animal"]
    kept = [f for f in found if f.confidence >= cfg.detection_threshold]
    warnings = []
    if not any(f.category == "animal" for f in kept):
        warnings.append("No animal passed the detection threshold. This does not prove that the frame is empty.")
    if any(f.category == "person" for f in kept):
        warnings.append("A person was detected; person regions are not analysed. Handle this image as private data.")
    return DetectionResult(kept, backend, True, max(animal) if animal else 0.0, warnings)


def presence_from_detector(conf: float | None, threshold: float) -> float | None:
    """Maps a detector score to 0-1 with the operating threshold at 0.5. A rescaled score, not a probability."""
    if conf is None:
        return None
    return float(0.5 + 0.5 * (conf - threshold) / (1 - threshold) if conf >= threshold else 0.5 * conf / threshold)


def boxes_to_detections(boxes) -> list[Detection]:
    return [Detection("animal", 1.0, list(map(float, b)), "annotation") for b in (np.asarray(boxes, float).reshape(-1, 4)
            if boxes is not None and len(boxes) else []) if valid_box(b)]


def build_detector(cfg):
    """The fallback only runs when the configuration permits it, and is always visible in the output."""
    if cfg.image.detector == "full_frame":
        return FullFrameDetector("configured")
    if cfg.image.detector == "megadetector":
        try:
            return MegaDetector(cfg)
        except (WeightsUnavailable, RuntimeError) as exc:
            if not cfg.image.allow_full_frame_fallback:
                raise
            log.warning("MegaDetector unavailable, using full-frame analysis: %s", exc)
            return FullFrameDetector(str(exc))
    raise ValueError(f"unknown detector: {cfg.image.detector}")
