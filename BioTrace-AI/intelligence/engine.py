"""Inference engine used unchanged by the notebooks, the CLI and FastAPI."""
from __future__ import annotations

import copy
import time
from pathlib import Path

from common.config import Config
from common.io import get_logger
from common.schema import Decision
from preprocessing.ecological import build_context

from .audio_encoder import build_audio_encoder
from .bundle import Bundle
from .clustering import assign_to_cluster
from .explainability import explain_subject, summarise
from .finetuned import apply_finetuned
from .fusion import fuse
from .pipelines import AudioPipeline, ImagePipeline
from .priority import discovery_priority, recurrence_score
from .visual_detector import FULL_FRAME_LIMITATION, build_detector
from .visual_encoder import build_visual_encoder

log = get_logger(__name__)
ORDER = [Decision.UNKNOWN.value, Decision.KNOWN.value, Decision.AMBIGUOUS.value, Decision.NOISE.value]
ASSOCIATIONS = ("verified_event", "spatiotemporal", "unverified")


class InferenceEngine:
    """Model settings come from the bundle; only paths and runtime come from the local configuration."""

    def __init__(self, bundle_path: str | Path, local_cfg: Config):
        t0 = time.perf_counter()
        self.bundle = Bundle(bundle_path)
        cfg = copy.deepcopy(self.bundle.cfg)
        cfg["paths"], cfg["runtime"] = local_cfg.paths, local_cfg.runtime
        self.cfg, self.audio, self.image = cfg, None, None
        self.limitations: list[str] = []
        if self.bundle.audio:
            enc = apply_finetuned(build_audio_encoder(cfg), self.bundle.dir / "encoder_finetuned_audio.pt")
            self.bundle.check_encoder("audio", enc)
            self.audio = AudioPipeline(cfg, enc)
        if self.bundle.image:
            enc = apply_finetuned(build_visual_encoder(cfg), self.bundle.dir / "encoder_finetuned_image.pt")
            self.bundle.check_encoder("image", enc)
            detector = build_detector(cfg)
            trained_with = self.bundle.encoders["image"]["detector"]["name"]
            if detector.name != trained_with:
                self.limitations.append(f"The visual model was trained with {trained_with} regions but {detector.name} is active.")
            if detector.name == "full_frame":
                self.limitations.append(FULL_FRAME_LIMITATION)
            self.image = ImagePipeline(cfg, enc, detector)
        if self.bundle.manifest["synthetic_fixture"]:
            self.limitations.append("This bundle was trained on a synthetic software fixture; its outputs have no biological meaning.")
        self.load_seconds = round(time.perf_counter() - t0, 2)

    def info(self) -> dict:
        b = self.bundle
        return {"model_version": b.version, "created": b.manifest["created"], "synthetic_fixture": b.manifest["synthetic_fixture"],
                "audio_encoder": self.audio.encoder.fingerprint() if self.audio else None,
                "visual_encoder": self.image.encoder.fingerprint() if self.image else None,
                "detector": self.image.detector.fingerprint() if self.image else None,
                "species_count": len(b.names), "species": {"audio": b.audio.m.species if b.audio else [],
                                                           "image": b.image.m.species if b.image else []},
                "thresholds": b.thresholds, "limitations": self.limitations, "load_seconds": self.load_seconds}

    def analyse(self, audio_path: str | Path | None = None, image_paths: list[str | Path] | None = None,
                metadata: dict | None = None, association: str = "unverified", clusters: list[dict] | None = None) -> dict:
        """One observation. `association` states how the audio and images are known to belong together."""
        if association not in ASSOCIATIONS:
            raise ValueError(f"association must be one of {ASSOCIATIONS}")
        if not audio_path and not image_paths:
            raise ValueError("an observation needs an audio recording or at least one image")
        t0, b, context = time.perf_counter(), self.bundle, build_context(metadata or {})
        clusters = b.clusters if clusters is None else clusters
        warnings, subjects, modalities = list(self.limitations), [], {}
        if context["invalid_fields"]:
            warnings.append(f"ignored invalid metadata: {', '.join(context['invalid_fields'])}")
        out: dict = {"audio": None, "images": []}

        if audio_path:
            if self.audio is None:
                warnings.append("this model bundle has no acoustic model; the recording was not analysed")
            else:
                ev = self.audio.process(audio_path)
                r = b.audio.analyse(ev.embeddings, ev.intervals, ev.quality["quality_score"])
                warnings += ev.warnings
                subjects += r["subjects"]
                modalities["audio"] = {"species": r["pooled_species"], "quality": ev.quality["quality_score"],
                                       "reliability": b.audio.m.reliability, "subjects": r["subjects"]}
                out["audio"] = {"quality": ev.quality, "preprocessing": ev.provenance,
                                **{k: r[k] for k in ("presence", "noise", "noise_labels", "novelty", "timeline")}}
        image_subjects, pooled, qualities = [], {}, []
        for i, path in enumerate(image_paths or []):
            if self.image is None:
                warnings.append("this model bundle has no visual model; the images were not analysed")
                break
            ev = self.image.process(path)
            r = b.image.analyse(ev)
            warnings += [w for w in ev.warnings if w not in warnings and FULL_FRAME_LIMITATION not in w]
            for s in r["subjects"]:
                s["image_index"] = i
            image_subjects += r["subjects"]
            # Frames of one event are alternative views: keep each species' best score, do not add them up.
            for sp, p in r["pooled_species"].items():
                pooled[sp] = max(p, pooled.get(sp, 0.0))
            qualities.append(ev.quality["quality_score"])
            out["images"].append({"image_index": i, "quality": ev.quality, "detections": r["detections"], "backend": ev.backend,
                                  "localised": ev.localised, "presence": r["presence"], "novelty": r["novelty"]})
        if image_subjects:
            subjects += image_subjects
            modalities["image"] = {"species": pooled, "quality": max(qualities), "reliability": b.image.m.reliability,
                                   "subjects": image_subjects}

        fusion = fuse(modalities, association, b.fusion_cfg, lambda c: b.ecology.assess(c, context)["plausibility"])
        unknown_in = {s["modality"] for s in subjects if s["decision"] == Decision.UNKNOWN.value}
        for n, s in enumerate(subjects):
            m = getattr(b, s["modality"])
            s["subject_id"] = n
            s["species_name"] = b.names.get(s["species_id"]) if s["species_id"] else None
            s["closest_species_name"] = b.names.get(s["closest_species_id"]) if s["closest_species_id"] else None
            eco = b.ecology.assess(s["closest_species_id"], context)
            eco["shap"] = b.ecology.shap_explanation(s["closest_species_id"], context) if b.ecology.model is not None else None
            s["ecology"] = eco
            s["cluster"] = None
            if s["embedding"] is not None and s["decision"] == Decision.UNKNOWN.value:
                z = m.m.open_set.transform(s["embedding"][None])[0]
                s["cluster"] = assign_to_cluster(z, clusters, s["modality"])
            s["corroboration"] = self._corroboration(s, fusion, unknown_in, len(modalities))
            s["priority"] = priority_for(s, events_for(s["cluster"], clusters), self.cfg.priority,
                                         b.thresholds[s["modality"]]["min_presence"])
            s["explanation"] = explain_subject(s, b.thresholds[s["modality"]], b.names, eco)
            if eco["flags"]:
                warnings.append(f"ecologically unusual for {s['closest_species_name'] or s['closest_species_id']}; flagged for review, not rejected")
        warnings = list(dict.fromkeys(warnings))
        subjects.sort(key=lambda s: (ORDER.index(s["decision"]), -(s["priority"]["score"] if s["priority"] else 0)))
        out.update(model_version=b.version, context=context, subjects=subjects, fusion=fusion, warnings=warnings,
                   decision=subjects[0]["decision"] if subjects else Decision.AMBIGUOUS.value,
                   summary=summarise(subjects, fusion, b.names) if subjects else "No modality could be analysed.",
                   latency_seconds=round(time.perf_counter() - t0, 3))
        return out

    def image_attribution(self, image_path, bounding_box, species_id: str, grid: int = 6) -> dict:
        """Occlusion attribution for one animal region: which parts of the crop support the given species."""
        from preprocessing.image import crop_box, load_image

        from .visual_classifier import occlusion_map
        if self.image is None:
            raise ValueError("this bundle has no visual model")
        species = self.bundle.image.m.species
        if species_id not in species:
            raise ValueError(f"{species_id} is not in the visual model's species list")
        img = load_image(image_path)
        crop = crop_box(img, bounding_box, self.cfg.image.crop_padding) if bounding_box else img
        heat = occlusion_map(self.image, self.bundle.image, crop, species.index(species_id), grid)
        return {"species_id": species_id, "grid": heat.round(4).tolist(), "grid_size": grid, "crop_size": list(crop.size),
                "method": "occlusion: drop in the species logit when each cell is greyed out (positive = supports the species)",
                "crop": crop}

    @staticmethod
    def _corroboration(s: dict, fusion: dict, unknown_in: set, n_modalities: int) -> float | None:
        """None (neutral) unless two modalities are reliably associated."""
        if n_modalities < 2 or fusion["association_reliability"] == 0:
            return None
        agree = s["species_id"] in fusion["corroborated_species"] if s["species_id"] else \
            s["decision"] == Decision.UNKNOWN.value and len(unknown_in) == 2
        return fusion["association_reliability"] if agree else 0.0


def events_for(cluster: dict | None, clusters: list[dict]) -> int:
    """Independent events including this observation."""
    if not cluster:
        return 1
    return 1 + next((c["independent_events"] for c in clusters if c["cluster_id"] == cluster["cluster_id"]), 0)


def priority_for(s: dict, independent_events: int, cfg, min_presence: float = 0.5) -> dict | None:
    """None for noise or for observations without usable biological evidence."""
    if s["novelty"] is None or s["decision"] == Decision.NOISE.value or \
            (s["biological_presence"] is not None and s["biological_presence"] < min_presence):
        return None
    signal = s["quality"] * (1.0 if s["biological_presence"] is None else s["biological_presence"])
    return discovery_priority({"novelty": s["novelty"], "recurrence": recurrence_score(independent_events, cfg["recurrence_saturation"]),
                               "quality": signal, "multimodal": s["corroboration"],
                               "ecological": s["ecology"]["ecological_unusualness"]}, cfg)
