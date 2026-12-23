"""Visual model: each detected animal region is its own subject."""
from __future__ import annotations

import numpy as np

from common.schema import Decision

from .audio_classifier import SpeciesModel, top_species
from .heads import pool_logits, predict_logits
from .open_set import Evidence, decide
from .pipelines import ImageEvidence
from .visual_detector import presence_from_detector


class VisualClassifier:
    modality = "image"

    def __init__(self, model: SpeciesModel, detection_threshold: float = 0.2):
        self.m, self.detection_threshold = model, detection_threshold

    def region_scores(self, E: np.ndarray) -> dict:
        logits = predict_logits(self.m.head, E)
        probs = self.m.calibrator(logits)
        return {"logits": logits, "probs": probs, **self.m.open_set.score(E, probs.max(1), logits),
                "presence": self.m.presence.score(E) if self.m.presence else None}

    def _presence(self, ev: ImageEvidence, i: int, s: dict) -> float | None:
        det = ev.detections[ev.region_index[i]]
        if det.source == "full_frame":       # no localisation: rely on the empty-frame head when one was trained
            return None if s["presence"] is None else float(s["presence"][i])
        return presence_from_detector(det.confidence, self.detection_threshold)

    def analyse(self, ev: ImageEvidence) -> dict:
        m, t, quality = self.m, self.m.thresholds, ev.quality["quality_score"]
        subjects: list[dict] = []
        if len(ev.embeddings):
            s = self.region_scores(ev.embeddings)
            for i, p in enumerate(s["probs"]):
                det, c, pres = ev.detections[ev.region_index[i]], int(p.argmax()), self._presence(ev, i, s)
                noise = None if pres is None or det.source != "full_frame" else 1 - pres
                e = Evidence(quality, float(p[c]), float(s["novelty"][i]), pres, noise, m.species[c])
                decision, reasons = decide(e, t)
                E1 = ev.embeddings[i:i + 1]
                proto, dist = m.open_set.nearest_prototype(E1)
                subjects.append({
                    "modality": "image", "decision": decision.value, "reasons": reasons,
                    "species_id": m.species[c] if decision == Decision.KNOWN else None, "closest_species_id": m.species[c],
                    "confidence": e.confidence, "novelty": e.novelty,
                    "uncertainty": round(1 - abs(2 * e.confidence - 1), 4),
                    "novelty_components": {k: round(float(s[k][i]), 4) for k in m.open_set.scaling},
                    "biological_presence": pres, "noise_score": noise, "quality": quality,
                    "top_species": top_species(p, m.species), "bounding_box": det.bbox if det.source != "full_frame" else None,
                    "detector_confidence": det.confidence,
                    "nearest_prototype": {"species_id": proto, "cosine_distance": round(dist, 4)},
                    "nearest_references": m.open_set.nearest_references(E1), "embedding": ev.embeddings[i]})
            pooled = m.calibrator(pool_logits(s["logits"]))[0]
            novelty = float(s["novelty"].max())
        else:
            pooled, novelty = np.zeros(len(m.species)), None
            pres = presence_from_detector(ev.max_animal_confidence, self.detection_threshold)
            subjects.append({
                "modality": "image", "decision": Decision.AMBIGUOUS.value, "species_id": None, "closest_species_id": None,
                "reasons": ["no animal region passed the detection threshold; the frame may be empty or the animal missed"],
                "confidence": None, "novelty": None, "uncertainty": 1.0, "novelty_components": {}, "biological_presence": pres,
                "noise_score": None, "quality": quality, "top_species": [], "bounding_box": None, "detector_confidence": None,
                "nearest_prototype": None, "nearest_references": [], "embedding": None})
        seen = [x["biological_presence"] for x in subjects if x["biological_presence"] is not None]
        return {"subjects": subjects, "pooled_species": dict(zip(m.species, map(float, pooled))) if len(ev.embeddings) else {},
                "presence": max(seen) if seen else None, "novelty": novelty,
                "detections": [d.to_dict() for d in ev.detections if d.source != "full_frame"]}


def occlusion_map(pipeline, classifier: VisualClassifier, img, species_index: int, grid: int = 6) -> np.ndarray:
    """Model-agnostic attribution for one region: the drop in log-odds when each cell is greyed out."""
    from PIL import Image, ImageDraw
    crops, mean = [img], tuple(int(v) for v in np.asarray(img).reshape(-1, 3).mean(0))
    W, H = img.size
    for r in range(grid):
        for c in range(grid):
            im = Image.Image.copy(img)
            ImageDraw.Draw(im).rectangle([c * W // grid, r * H // grid, (c + 1) * W // grid, (r + 1) * H // grid], fill=mean)
            crops.append(im)
    logits = predict_logits(classifier.m.head, pipeline.encoder.embed(crops))[:, species_index]
    return (logits[0] - logits[1:]).reshape(grid, grid)
