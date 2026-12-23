"""Stages 4-6: resumable, cached embedding extraction, including train-only audio augmentation.

  python -m training.extract_embeddings --config configs/local.yaml --modality audio
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from common.io import get_logger, is_missing
from common.schema import as_list
from data_validation.manifests import read_manifest
from intelligence.audio_encoder import HandcraftedAudioEncoder, build_audio_encoder
from intelligence.pipelines import AudioEvidence, AudioPipeline, EmbeddingCache, ImagePipeline
from intelligence.visual_detector import build_detector
from intelligence.visual_encoder import HandcraftedVisualEncoder, build_visual_encoder
from preprocessing.audio import Audio, augment, load_audio, mix_noise, resample

log = get_logger(__name__)


@dataclass
class FeatureSet:
    """Windows/regions of many media files. `bag[i]` is the row of `rows` that window i came from."""
    E: np.ndarray
    bag: np.ndarray
    rows: pd.DataFrame
    evidence: list

    def subset(self, mask) -> "FeatureSet":
        idx = np.flatnonzero(np.asarray(mask))
        remap = np.full(len(self.rows), -1)
        remap[idx] = np.arange(len(idx))
        keep = remap[self.bag] >= 0 if len(self.bag) else np.zeros(0, bool)
        return FeatureSet(self.E[keep], remap[self.bag[keep]], self.rows.iloc[idx].reset_index(drop=True),
                          [self.evidence[i] for i in idx])

    def split(self, *names: str) -> "FeatureSet":
        return self.subset(self.rows["split"].isin(names))

    def nonempty(self) -> "FeatureSet":
        return self.subset(np.bincount(self.bag, minlength=len(self.rows)) > 0)

    def bag_means(self) -> np.ndarray:
        s = np.zeros((len(self.rows), self.E.shape[1]))
        np.add.at(s, self.bag, self.E)
        return s / np.maximum(np.bincount(self.bag, minlength=len(self.rows)), 1)[:, None]


def drop_non_finite(evidence: list, rows: pd.DataFrame) -> int:
    """Removes windows/crops whose embedding is NaN or infinite. Returns how many were removed."""
    removed = 0
    for ev, mid in zip(evidence, rows["media_id"]):
        E = np.asarray(ev.embeddings)
        if not len(E):
            continue
        ok = np.isfinite(E).all(1)
        if ok.all():
            continue
        removed += int((~ok).sum())
        log.warning("%s: %d of %d embeddings were not finite and were dropped", mid, int((~ok).sum()), len(E))
        ev.embeddings = E[ok]
        for name in ("region_index", "intervals"):               # keep per-row metadata aligned with the embeddings
            if hasattr(ev, name) and len(getattr(ev, name)) == len(ok):
                setattr(ev, name, [r for r, k in zip(getattr(ev, name), ok) if k])
    return removed


def build_set(rows: pd.DataFrame, evidence: list, dim: int) -> FeatureSet:
    drop_non_finite(evidence, rows)
    sizes = [len(e.embeddings) for e in evidence]
    E = np.concatenate([e.embeddings for e in evidence if len(e.embeddings)]) if sum(sizes) else np.zeros((0, dim), np.float32)
    return FeatureSet(E.astype(np.float32), np.repeat(np.arange(len(rows)), sizes), rows.reset_index(drop=True), evidence)


def concat(a: FeatureSet, b: FeatureSet) -> FeatureSet:
    return FeatureSet(np.concatenate([a.E, b.E]), np.concatenate([a.bag, b.bag + len(a.rows)]),
                      pd.concat([a.rows, b.rows], ignore_index=True), a.evidence + b.evidence)


def make_pipeline(cfg, modality: str, handcrafted: bool = False, encoder=None, detector=None):
    cache = EmbeddingCache(cfg.paths.embeddings)
    if modality == "audio":
        return AudioPipeline(cfg, encoder or (HandcraftedAudioEncoder(cfg) if handcrafted else build_audio_encoder(cfg)), cache)
    enc = encoder or (HandcraftedVisualEncoder() if handcrafted else build_visual_encoder(cfg))
    return ImagePipeline(cfg, enc, detector or build_detector(cfg), cache)


def usable_rows(manifest: pd.DataFrame, modality: str) -> pd.DataFrame:
    return manifest[(manifest["modality"] == modality) & (manifest["split"] != "excluded")].reset_index(drop=True)


def extract(pipeline, rows: pd.DataFrame, modality: str) -> FeatureSet:
    """Files that fail are logged and dropped; they are never replaced by zeros."""
    evidence, keep = [], []
    for i, r in enumerate(rows.to_dict("records")):
        try:
            if modality == "audio":
                ev = pipeline.process(r["file_path"], r["file_checksum"])
            else:
                boxes = parse_boxes(r.get("boxes")) if r["split"] == "train" else None
                ev = pipeline.process(r["file_path"], r["file_checksum"], boxes)
        except Exception as exc:
            log.warning("skipping %s: %s", r["media_id"], exc)
            continue
        evidence.append(ev), keep.append(i)
        if (i + 1) % 200 == 0:
            log.info("%s embeddings: %d/%d files", modality, i + 1, len(rows))
    return build_set(rows.iloc[keep], evidence, pipeline.encoder.dim)


def parse_boxes(value) -> list | None:
    import json
    if is_missing(value):
        return None
    return json.loads(value) if isinstance(value, str) else [list(b) for b in value]


def extract_augmented(pipeline: AudioPipeline, rows: pd.DataFrame, cfg) -> FeatureSet | None:
    """Augmented copies of training recordings. Noise sources also come from the training split only."""
    a = cfg.audio.augmentation
    train = rows[rows["split"] == "train"].reset_index(drop=True)
    if not a.enabled or a.copies < 1 or not len(train):
        return None
    noise_rows = train[train["noise_label"].notna()].to_dict("records")
    callers = train[train["species_id"].notna()].to_dict("records")
    out_rows, evidence = [], []
    for r in train[train["noise_label"].isna()].to_dict("records"):
        for copy_no in range(a.copies):
            rng = np.random.default_rng([cfg.project.seed, copy_no, int(r["file_checksum"][:8], 16)])
            src = noise_rows[int(rng.integers(len(noise_rows)))] if noise_rows else None
            # Overlapping calls: a second training recording of another species, with both labels kept.
            other = None
            if not is_missing(r["species_id"]) and rng.random() < a.call_mix_prob:
                pool = [c for c in callers if c["species_id"] != r["species_id"]]
                other = pool[int(rng.integers(len(pool)))] if pool else None
            key = {"other": other["file_checksum"] if other else None, "file": r["file_checksum"], "copy": copy_no, "seed": cfg.project.seed, "augmentation": a.to_dict(),
                   "noise": src["file_checksum"] if src else None, **pipeline.spec()}
            hit = pipeline.cache.load(key)
            if hit is not None:
                ev, mixed = AudioEvidence(hit["E"], [], {"quality_score": float(hit["q"])}, {}), bool(hit["mixed"])
            else:
                try:
                    audio = load_audio(r["file_path"], cfg.audio.max_seconds)
                    noise = None
                    if src:
                        n = load_audio(src["file_path"], 30)
                        noise = resample(n.samples, n.sample_rate, audio.sample_rate)
                    x = audio.samples
                    if other:
                        o = load_audio(other["file_path"], cfg.audio.max_seconds)
                        x = mix_noise(x, resample(o.samples, o.sample_rate, audio.sample_rate), rng.uniform(-5, 5), rng)
                    y, mixed = augment(x, audio.sample_rate, a, rng, noise)
                    ev = pipeline.process_samples(Audio(y, audio.sample_rate))
                except Exception as exc:
                    log.warning("augmentation skipped for %s: %s", r["media_id"], exc)
                    continue
                pipeline.cache.save(key, E=ev.embeddings, mixed=mixed, q=ev.quality["quality_score"])
            out_rows.append({**r, "media_id": f"{r['media_id']}#aug{copy_no}", "augmented": True,
                             "mixed_species_id": other["species_id"] if other else None,
                             "additional_species_ids": [*as_list(r["additional_species_ids"]), *(as_list(other["additional_species_ids"]) if other else [])],
                             "mixed_noise_label": src["noise_label"] if mixed and src else None})
            evidence.append(ev)
    return build_set(pd.DataFrame(out_rows), evidence, pipeline.encoder.dim) if out_rows else None


def extract_augmented_images(pipeline: ImagePipeline, fs: FeatureSet, cfg) -> FeatureSet | None:
    """Camera-trap-style copies of training crops. Reuses each image's detections, so no detector call is repeated."""
    from preprocessing.image import camera_trap_augment, crop_box, load_image
    a = cfg.image.get("augmentation")
    tr = fs.split("train")
    if not a or not a.enabled or a.copies < 1 or not len(tr.rows):
        return None
    rows, evidence = [], []
    for r, ev in zip(tr.rows.to_dict("records"), tr.evidence):
        if not len(ev.region_index) or is_missing(r["species_id"]):
            continue
        for copy_no in range(a.copies):
            key = {"file": r["file_checksum"], "copy": copy_no, "seed": cfg.project.seed, "image_aug": a.to_dict(), **pipeline.spec()}
            hit = pipeline.cache.load(key)
            if hit is None:
                rng = np.random.default_rng([cfg.project.seed, copy_no, int(r["file_checksum"][:8], 16)])
                try:
                    img = load_image(r["file_path"])
                except Exception as exc:
                    log.warning("augmentation skipped for %s: %s", r["media_id"], exc)
                    break
                crops = [img if ev.detections[i].source == "full_frame" else crop_box(img, ev.detections[i].bbox, cfg.image.crop_padding)
                         for i in ev.region_index]
                E = pipeline.embed_crops([camera_trap_augment(c, a, rng) for c in crops])
                pipeline.cache.save(key, E=E)
            else:
                E = hit["E"]
            rows.append({**r, "media_id": f"{r['media_id']}#aug{copy_no}", "augmented": True})
            evidence.append(type(ev)(E, ev.detections, ev.region_index, ev.quality, ev.backend, ev.localised, ev.max_animal_confidence, []))
    return build_set(pd.DataFrame(rows), evidence, pipeline.encoder.dim) if rows else None


def main() -> None:
    from common.config import load_config
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/local.yaml")
    p.add_argument("--modality", choices=["audio", "image"], required=True)
    p.add_argument("--device")
    a = p.parse_args()
    cfg = load_config(a.config, {"runtime": {"device": a.device}} if a.device else None)
    rows = usable_rows(read_manifest(cfg.paths.manifest), a.modality)
    if not len(rows):
        return
    pipe = make_pipeline(cfg, a.modality)
    fs = extract(pipe, rows, a.modality)
    if a.modality == "audio":
        extract_augmented(pipe, rows, cfg)
    log.info("%s: %d files, %d windows/regions cached", a.modality, len(fs.rows), len(fs.E))


if __name__ == "__main__":
    main()
