"""Stages 7-8: train candidate species heads, compare them on validation data and pick one."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from common.hardware import resolve_device
from common.io import get_logger

from .calibrate import pooled_logits
from .extract_embeddings import FeatureSet
from .metrics import classification, multilabel
from .targets import species_targets
from .trainer import fit_extratrees, fit_knn, fit_logistic, train_torch_head

log = get_logger(__name__)
COMPLEXITY = ["zero_shot", "logistic_regression", "linear", "knn", "mlp", "mlp_balanced"]       # ties go to the earlier entry


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def validation_score(logits: np.ndarray, rows, Y, M, species: list[str], mode: str) -> dict:
    known = rows["species_id"].isin(species).to_numpy()
    y = rows["species_id"].map({s: i for i, s in enumerate(species)}).to_numpy()[known].astype(int)
    c = classification(y, logits[known].argmax(1)) or {"f1_macro": float("nan"), "accuracy": float("nan")}
    ml = multilabel(Y, sigmoid(logits), M, 0.5) if mode == "sigmoid" else None
    # Multilabel use needs both the right species and good detection against other sounds, hence F1 and mAP together.
    return {"val_f1_macro": c["f1_macro"], "val_accuracy": c["accuracy"], "val_mAP": ml["mAP"] if ml else None,
            "selection_score": (c["f1_macro"] + ml["mAP"]) / 2 if ml else c["f1_macro"]}


def train_candidates(train: FeatureSet, val: FeatureSet, species: list[str], mode: str, cfg, ckpt: Path, modality: str,
                     features: str, baseline_only: bool = False, encoder=None, names: dict | None = None) -> tuple[list[dict], dict]:
    """Every candidate sees the same training rows and is scored the same way. Returns the table and the fitted heads."""
    pw = cfg.training.presumed_negative_weight
    (Y, M), (Yv, Mv) = species_targets(train.rows, species, pw), species_targets(val.rows, species, pw)
    table, heads = [], {}

    def add(name, head, seconds, exportable=True, logits=None, history=None, params=None):
        logits = pooled_logits(head, val) if logits is None else logits
        row = {"modality": modality, "features": features, "model": name, "exportable": exportable,
               "train_seconds": round(seconds, 2), **validation_score(logits, val.rows, Yv, Mv, species, mode), "params": params}
        table.append(row)
        log.info("%s/%s/%s: val macro-F1 %.3f, selection score %.3f", modality, features, name, row["val_f1_macro"], row["selection_score"])
        if head is not None:
            heads[name] = (head, history, row)

    t0, best = time.perf_counter(), None
    labelled = train.subset(M.sum(1) > 0)
    Yl, Ml = Y[M.sum(1) > 0], M[M.sum(1) > 0]
    for C in (0.003, 0.03, 0.3):
        h = fit_logistic(labelled, Yl, Ml, mode, C, cfg.project.seed)
        s = validation_score(pooled_logits(h, val), val.rows, Yv, Mv, species, mode)["val_f1_macro"]
        if best is None or s > best[0]:
            best = (s, h, C)
    add("logistic_regression", best[1], time.perf_counter() - t0, params={"C": best[2]})
    if baseline_only:
        return table, heads
    t0 = time.perf_counter()
    positive = train.subset(Y.sum(1) > 0)
    add("knn", fit_knn(positive, Y[Y.sum(1) > 0], mode, cfg.training.knn_k), time.perf_counter() - t0, params={"k": cfg.training.knn_k})
    t0 = time.perf_counter()
    et = fit_extratrees(positive, Y[Y.sum(1) > 0], cfg.project.seed)
    P = np.full((len(val.rows), len(species)), 1e-6)
    P[:, et.classes_] = np.maximum(et.predict_proba(val.bag_means()), 1e-6)
    add("extra_trees", None, time.perf_counter() - t0, exportable=False, logits=np.log(P))
    device = resolve_device(cfg.runtime.device)
    for kind in ("linear", "mlp"):
        h, hist, sec = train_torch_head(kind, labelled, Yl, Ml, val, Yv, Mv, mode, cfg, ckpt / f"{modality}_{features}_{kind}.ckpt", device)
        add(kind, h, sec, history=hist, params={"epochs": len(hist)})
    # Class-balanced sampling (and label smoothing for single-label data): helps rare species at some cost to common ones.
    smoothing = 0.1 if mode == "softmax" else 0.0
    h, hist, sec = train_torch_head("mlp", labelled, Yl, Ml, val, Yv, Mv, mode, cfg, ckpt / f"{modality}_{features}_mlp_balanced.ckpt", device,
                                    balanced=True, smoothing=smoothing)
    add("mlp_balanced", h, sec, history=hist, params={"epochs": len(hist), "label_smoothing": smoothing})
    if encoder is not None and hasattr(encoder, "text_embed") and mode == "softmax":
        t0 = time.perf_counter()
        add("zero_shot", zero_shot_head(encoder, species, names or {}), time.perf_counter() - t0, params={"prompts": "scientific names"})
    return table, heads


def zero_shot_head(encoder, species: list[str], names: dict):
    """No training: cosine similarity between image and species-name embeddings (needs a vision-language encoder)."""
    import torch

    from intelligence.heads import CosineHead
    T = encoder.text_embed([names.get(s, s.split(":")[-1].replace("_", " ")) for s in species])
    head = CosineHead(T.shape[1], len(species), scale=encoder.logit_scale)
    with torch.no_grad():
        head.classes.copy_(torch.as_tensor(T, dtype=torch.float32))
    return head.eval()


def choose(heads: dict, margin: float) -> str:
    """Best validation selection score, unless a simpler head is within `margin`."""
    score = {n: h[2]["selection_score"] for n, h in heads.items()}
    top = np.nanmax(list(score.values()))
    return next(n for n in COMPLEXITY if n in score and score[n] >= top - margin)
