"""Optional partial fine-tuning of the last encoder blocks at a very low learning rate."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from common.io import get_logger
from intelligence.finetuned import save_finetuned
from intelligence.heads import LinearHead
from preprocessing.audio import load_audio, prepare_windows
from preprocessing.image import crop_box, load_image

from .extract_embeddings import FeatureSet

log = get_logger(__name__)


def finetune_encoder(encoder, pipeline, train: FeatureSet, species: list[str], mode: str, cfg, out: Path,
                     blocks: int = 2, epochs: int = 3, batch: int = 16) -> list[dict]:
    """Only verified single-species training files are used, with one window or crop per file and epoch."""
    rows = train.rows[train.rows["species_id"].isin(species)].to_dict("records")
    index, rng = {s: i for i, s in enumerate(species)}, np.random.default_rng(cfg.project.seed)
    layers = encoder.finetune_blocks(blocks)
    for b in layers:
        b.requires_grad_(True)
    params = [p for b in layers for p in b.parameters()]
    head = LinearHead(encoder.dim, len(species))
    head.scale.fit(train.E)
    head.to(encoder.device)
    opt = torch.optim.AdamW([{"params": params, "lr": cfg.training.encoder_learning_rate},
                             {"params": head.parameters(), "lr": cfg.training.learning_rate}], weight_decay=cfg.training.weight_decay)
    amp = getattr(encoder, "amp", False)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history = []

    def embed(items):
        if pipeline.__class__.__name__ == "AudioPipeline":
            xs, ps = [], []
            for r in items:
                w, _ = prepare_windows(load_audio(r["file_path"], cfg.audio.max_seconds), cfg.audio, encoder.sample_rate)
                # Pick among the louder half of the windows: a silent one carries no call.
                energy = (w.samples**2).sum(1) / np.maximum(w.valid, 1)
                i = int(rng.choice(np.flatnonzero(energy >= np.median(energy))))
                xs.append(w.samples[i]), ps.append(w.padding_mask[i])
            return encoder.forward(torch.as_tensor(np.stack(xs), device=encoder.device), torch.as_tensor(np.stack(ps), device=encoder.device))
        crops = []
        for r in items:
            img = load_image(r["file_path"])
            ev = pipeline.process(r["file_path"], r["file_checksum"])
            det = ev.detections[int(rng.choice(ev.region_index))]
            crops.append(img if det.source == "full_frame" else crop_box(img, det.bbox, cfg.image.crop_padding))
        return encoder.forward(encoder.preprocess(crops))

    encoder.model.eval()             # normalisation and dropout stay in inference mode for such small data
    for epoch in range(epochs):
        order, total = rng.permutation(len(rows)), 0.0
        for s in range(0, len(order), batch):
            items = [rows[i] for i in order[s:s + batch]]
            y = torch.as_tensor([index[r["species_id"]] for r in items], device=encoder.device)
            opt.zero_grad()
            with torch.autocast("cuda", enabled=amp):
                loss = torch.nn.functional.cross_entropy(head(embed(items).float()), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            total += float(loss.detach()) * len(items)
        history.append({"epoch": epoch + 1, "train_loss": total / len(rows)})
        log.info("fine-tuning epoch %d: loss %.4f", epoch + 1, total / len(rows))
    save_finetuned(encoder, layers, out)
    return history
