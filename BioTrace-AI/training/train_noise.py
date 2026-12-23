"""Stage 9: biological-presence and environmental-noise heads."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common.hardware import resolve_device
from common.io import get_logger
from intelligence.biological_detector import BiologicalDetector
from intelligence.noise_detector import NoiseDetector

from .calibrate import calibrate_head
from .extract_embeddings import FeatureSet
from .targets import noise_targets, presence_targets
from .trainer import train_torch_head

log = get_logger(__name__)


def _fit(train: FeatureSet, data: FeatureSet, targets, cfg, ckpt: Path):
    val, cal = data.split("validation").nonempty(), data.split("calibration").nonempty()
    (Y, M), (Yv, Mv), (Yc, Mc) = targets(train.rows), targets(val.rows), targets(cal.rows)
    head, hist, _ = train_torch_head("mlp", train, Y, M, val, Yv, Mv, "sigmoid", cfg, ckpt, resolve_device(cfg.runtime.device))
    return head, calibrate_head(head, cal, Yc, Mc, "sigmoid"), hist


def train_presence(train: FeatureSet, data: FeatureSet, cfg, ckpt: Path, modality: str):
    """None when verified negatives are missing: presence is then reported as not assessed."""
    Y, M = presence_targets(train.rows)
    neg, pos = int(((Y == 0) & (M > 0)).sum()), int((Y > 0).sum())
    if neg < 10 or pos < 10:
        log.warning("%s presence head not trained (%d animal, %d non-biological training files)", modality, pos, neg)
        return None, None
    head, cal, hist = _fit(train, data, presence_targets, cfg, ckpt / f"{modality}_presence.ckpt")
    return BiologicalDetector(head, cal), hist


def train_noise_classifier(train: FeatureSet, data: FeatureSet, cfg, ckpt: Path):
    counts = train.rows["noise_label"].value_counts()
    classes = sorted(counts.index[counts >= 4])
    if len(classes) < 1:
        log.warning("noise classifier not trained: no labelled environmental recordings")
        return None, None
    head, cal, hist = _fit(train, data, lambda r: noise_targets(r, classes, cfg.training.presumed_negative_weight), cfg,
                           ckpt / "audio_noise.ckpt")
    return NoiseDetector(head, cal, classes), hist


def min_noise_threshold(noise: NoiseDetector, fs: FeatureSet, default: float) -> float:
    """Lowest threshold (never above the default) that keeps 80% of verified development noise supported."""
    rows = fs.split("validation", "calibration")
    rows = rows.subset(rows.rows["noise_label"].isin(noise.classes)).nonempty()
    if not len(rows.rows):
        return default
    S = noise.scores(rows.E).max(1)
    best = np.zeros(len(rows.rows))
    np.maximum.at(best, rows.bag, S)
    return float(np.clip(np.quantile(best, 0.2), 0.2, default))


def min_presence_threshold(presence: BiologicalDetector, fs: FeatureSet) -> float:
    """Threshold with the best balanced accuracy on development files, including the withheld development species:
    animals the presence head never met matter most for discovery."""
    rows = fs.split("validation", "calibration", "unknown_dev").nonempty()
    Y, M = presence_targets(rows.rows)
    best = np.zeros(len(rows.rows))
    np.maximum.at(best, rows.bag, presence.score(rows.E))
    y, p = Y[M[:, 0] > 0, 0] > 0, best[M[:, 0] > 0]
    if y.sum() < 10 or (~y).sum() < 10:
        return 0.5
    grid = np.round(np.arange(0.2, 0.71, 0.02), 2)
    return float(grid[int(np.argmax([(p[y] >= t).mean() + (p[~y] < t).mean() for t in grid]))])
