"""Trains the complete species / presence / open-set stack for one modality."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from pathlib import Path

from common.io import get_logger
from intelligence.audio_classifier import AudioClassifier, SpeciesModel
from intelligence.visual_classifier import VisualClassifier

from .calibrate import accept_threshold, calibrate_head, fit_open_set, pooled_logits
from .extract_embeddings import FeatureSet, concat, extract, extract_augmented, extract_augmented_images, make_pipeline, usable_rows
from .select_model import choose, train_candidates
from .targets import species_targets
from .train_noise import min_noise_threshold, min_presence_threshold, train_noise_classifier, train_presence

log = get_logger(__name__)


@dataclass
class ModalityResult:
    modality: str
    mode: str
    classifier: object
    model: SpeciesModel
    data: FeatureSet
    pipeline: object
    selected: str
    table: list[dict]
    histories: dict
    open_set_report: dict
    finetune: dict = field(default_factory=lambda: {"attempted": False})
    finetuned_path: Path | None = None
    seconds: float = 0.0


def label_space(data: FeatureSet) -> list[str]:
    rows = data.split("train").nonempty().rows
    return sorted(rows["species_id"].dropna().unique())


def species_mode(modality: str, rows) -> str:
    """Audio is always multilabel. Images use softmax per animal unless images really carry several species."""
    return "sigmoid" if modality == "audio" or rows["additional_species_ids"].map(len).gt(0).any() else "softmax"


def train_modality(cfg, manifest, modality: str, encoder=None, detector=None, allow_finetune: bool = True) -> ModalityResult | None:
    t0, rows = time.perf_counter(), usable_rows(manifest, modality)
    if not len(rows) or not rows["species_id"].notna().any():
        log.warning("no labelled %s data: this modality is skipped", modality)
        return None
    ckpt, seeds = Path(cfg.paths.checkpoints), cfg.open_set
    pipe = make_pipeline(cfg, modality, encoder=encoder, detector=detector)
    data = extract(pipe, rows, modality)
    train = data.split("train").nonempty()
    species = label_space(data)
    if len(species) < 2:
        log.warning("%s has fewer than two trainable species: skipped", modality)
        return None
    mode = species_mode(modality, rows)
    aug = extract_augmented(pipe, rows, cfg) if modality == "audio" else extract_augmented_images(pipe, data, cfg)
    train_all = concat(train, aug) if aug is not None else train
    histories: dict = {}

    presence, histories["presence"] = train_presence(train_all, data, cfg, ckpt, modality)
    noise, histories["noise"] = train_noise_classifier(train_all, data, cfg, ckpt) if modality == "audio" else (None, None)

    def for_species(fs: FeatureSet) -> FeatureSet:
        fs = fs.nonempty()
        return fs.subset(fs.rows["species_id"].isin(species)) if mode == "softmax" else fs

    sp_train, sp_val = for_species(train_all), for_species(data.split("validation"))
    if not sp_val.rows["species_id"].isin(species).any():
        raise ValueError(f"{modality}: the validation split has no known species; collect more independent recordings")
    names = {s: n for s, n in zip(rows["species_id"], rows["scientific_name"]) if not (n is None or n != n)}
    table, heads = train_candidates(sp_train, sp_val, species, mode, cfg, ckpt, modality, pipe.encoder.name, encoder=pipe.encoder, names=names)
    if cfg.training.compare_handcrafted_baseline and not pipe.encoder.name.startswith("handcrafted"):
        base = extract(make_pipeline(cfg, modality, handcrafted=True, detector=getattr(pipe, "detector", None)), rows, modality)
        table += train_candidates(for_species(base.split("train")), for_species(base.split("validation")), species, mode, cfg,
                                  ckpt, modality, "handcrafted", baseline_only=True)[0]
    selected = choose(heads, cfg.training.selection_margin)
    head = heads[selected][0]
    histories["species_mlp"], histories["species_linear"] = heads["mlp"][1], heads["linear"][1]
    histories["species_mlp_balanced"] = heads["mlp_balanced"][1]
    for r in table:
        r["selected"] = r["features"] == pipe.encoder.name and r["model"] == selected

    pw = cfg.training.presumed_negative_weight
    cal_set = data.split("calibration").nonempty()
    calibrator = calibrate_head(head, cal_set, *species_targets(cal_set.rows, species, pw), mode)
    Yv, Mv = species_targets(sp_val.rows, species, pw)
    accept = accept_threshold(calibrator(pooled_logits(head, sp_val)), Yv, Mv)
    reliability = heads[selected][2]["val_f1_macro"]
    min_presence = seeds.min_presence
    if min_presence == "auto":
        # Detector-based presence is rescaled so that its operating threshold sits at 0.5.
        uses_head = presence is not None and (modality == "audio" or pipe.detector.name == "full_frame")
        min_presence = min_presence_threshold(presence, data) if uses_head else 0.5
    thresholds = {"accept_confidence": accept, "min_presence": min_presence, "min_quality": seeds.min_quality,
                  "min_noise": min_noise_threshold(noise, data, seeds.min_noise) if noise else seeds.min_noise,
                  "conflict_confidence": 0.9}
    model = SpeciesModel(species, head, calibrator, None, thresholds, presence, noise, float(max(0.05, reliability)))
    report = fit_open_set(model, train, data, cfg)
    clf = AudioClassifier(model) if modality == "audio" else VisualClassifier(model, cfg.image.detection_threshold)
    result = ModalityResult(modality, mode, clf, model, data, pipe, selected, table, histories, report,
                            seconds=time.perf_counter() - t0)
    if allow_finetune and cfg.training.finetune_encoder:
        result = _try_finetune(result, cfg, manifest, species, sp_train if modality == "image" else for_species(train))
    return result


def _try_finetune(frozen: ModalityResult, cfg, manifest, species, train: FeatureSet) -> ModalityResult:
    """Stage 15. Retrains everything on the adapted encoder and keeps it only if validation improves enough."""
    from intelligence.finetuned import apply_finetuned

    from .finetune import finetune_encoder
    if not frozen.pipeline.encoder.pretrained or not hasattr(frozen.pipeline.encoder, "finetune_blocks"):
        frozen.finetune = {"attempted": False, "reason": f"{frozen.pipeline.encoder.name} has no trainable encoder layers"}
        return frozen
    path = Path(cfg.paths.checkpoints) / f"encoder_finetuned_{frozen.modality}.pt"
    encoder = copy.deepcopy(frozen.pipeline.encoder)
    history = finetune_encoder(encoder, frozen.pipeline, train, species, frozen.mode, cfg, path)
    tuned_encoder = apply_finetuned(copy.deepcopy(frozen.pipeline.encoder), path)
    cfg2 = copy.deepcopy(cfg)
    cfg2.paths["checkpoints"] = str(Path(cfg.paths.checkpoints) / "finetuned")
    tuned = train_modality(cfg2, manifest, frozen.modality, tuned_encoder, getattr(frozen.pipeline, "detector", None), False)
    gain = tuned.model.reliability - frozen.model.reliability
    info = {"attempted": True, "val_f1_gain": gain, "adopted": gain >= cfg.training.finetune_min_gain, "history": history}
    for r in tuned.table:
        r["features"] += " (partially fine-tuned)"
    keep = tuned if info["adopted"] else frozen
    if info["adopted"]:
        keep.finetuned_path = path
        for r in frozen.table:
            r["selected"] = False
        keep.table = frozen.table + tuned.table
    else:
        for r in tuned.table:
            r["selected"] = False
        keep.table = frozen.table + tuned.table
    keep.finetune = info
    return keep
