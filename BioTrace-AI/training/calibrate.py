"""Stages 11-12: confidence calibration, acceptance threshold and open-set optimisation (development data only)."""
from __future__ import annotations

import numpy as np

from common.io import get_logger
from intelligence.audio_classifier import SpeciesModel
from intelligence.heads import Calibrator, pool_logits, predict_logits
from intelligence.open_set import HybridOpenSet, select_thresholds, tune_all

from .extract_embeddings import FeatureSet
from .metrics import ranking

log = get_logger(__name__)
DEV = ("validation", "calibration")


def pooled_logits(head, fs: FeatureSet) -> np.ndarray:
    return pool_logits(predict_logits(head, fs.E), fs.bag)


def accept_threshold(P: np.ndarray, Y: np.ndarray, M: np.ndarray) -> float:
    """Confidence threshold that maximises development F1 of 'report this species', kept in a sane range."""
    grid = np.round(np.arange(0.20, 0.91, 0.02), 2)
    best, best_f = 0.5, -1.0
    for t in grid:
        pred = P >= t
        tp, fp, fn = ((pred & (Y > 0)) * M).sum(), ((pred & (Y == 0)) * M).sum(), ((~pred & (Y > 0)) * M).sum()
        f = 2 * tp / max(2 * tp + fp + fn, 1e-9)
        if f > best_f + 1e-9:
            best, best_f = float(t), float(f)
    return best


def reference_windows(head, fs: FeatureSet, labels: np.ndarray, presence: np.ndarray | None) -> np.ndarray:
    """Windows used as references: in a weakly labelled recording, only those that support its own label."""
    own = predict_logits(head, fs.E)[np.arange(len(fs.E)), labels[fs.bag]]
    keep = np.zeros(len(fs.E), bool)
    for b in np.unique(fs.bag):
        w = np.flatnonzero(fs.bag == b)
        ok = w[own[w] >= np.median(own[w])]
        if presence is not None and (presence[ok] >= 0.5).any():
            ok = ok[presence[ok] >= 0.5]
        keep[ok] = True
    return keep


def bag_components(model: SpeciesModel, fs: FeatureSet, min_presence: float) -> dict[str, np.ndarray]:
    """Recording-level raw novelty components: the mean over biological windows, as in inference."""
    logits = predict_logits(model.head, fs.E)
    raw = model.open_set.raw_components(fs.E, model.calibrator(logits).max(1), logits)
    use = np.ones(len(fs.E), bool)
    if model.presence is not None:
        p = model.presence.score(fs.E) >= min_presence
        has = np.bincount(fs.bag, weights=p, minlength=len(fs.rows)) > 0
        use = p | ~has[fs.bag]
    n = np.bincount(fs.bag[use], minlength=len(fs.rows))
    return {c: np.bincount(fs.bag[use], weights=v[use], minlength=len(fs.rows)) / np.maximum(n, 1) for c, v in raw.items()}


def fit_open_set(model: SpeciesModel, train: FeatureSet, data: FeatureSet, cfg) -> dict:
    """Chooses the embedding space on development unknowns, then keeps that fit."""
    if cfg.open_set.space != "auto":
        return _fit_space(model, train, data, cfg, cfg.open_set.space)
    initial, trials = dict(model.thresholds), {}
    for space in ("raw", "whitened"):
        model.thresholds = dict(initial)
        report = _fit_space(model, train, data, cfg, space)
        trials[space] = (report, model.open_set, model.thresholds)
        if not report["dev_unknown"]:
            break                       # nothing to choose by: stay with the raw space
    auc = {s: (t[0]["methods"].get("hybrid") or {"auroc": 0.5})["auroc"] for s, t in trials.items()}
    best = "whitened" if auc.get("whitened", 0) > auc["raw"] + 0.01 else "raw"
    report, model.open_set, model.thresholds = trials[best]
    return {**report, "space": best, "space_dev_auroc": auc}


def _fit_space(model: SpeciesModel, train: FeatureSet, data: FeatureSet, cfg, space: str) -> dict:
    """Fits references on training data, then scaling, weights and thresholds on development data.
    Unknown test species are not touched."""
    o, index = cfg.open_set, {s: i for i, s in enumerate(model.species)}
    tr = train.subset(train.rows["species_id"].isin(index)).nonempty()
    labels = tr.rows["species_id"].map(index).to_numpy()
    keep = reference_windows(model.head, tr, labels, model.presence.score(tr.E) if model.presence else None)
    model.open_set = HybridOpenSet(o.k).fit(tr.E[keep], labels[tr.bag[keep]], tr.rows["group_id"].to_numpy()[tr.bag[keep]],
                                            tr.rows["media_id"].to_numpy()[tr.bag[keep]], model.species, seed=cfg.project.seed, space=space)
    if o.use_isolation_forest:
        model.open_set.fit_isolation_forest(cfg.project.seed)

    known = data.subset(data.rows["split"].isin(DEV) & data.rows["species_id"].isin(index)).nonempty()
    unknown = data.split("unknown_dev").nonempty()
    if not len(known.rows):
        raise ValueError("no known-species development samples: the open-set thresholds cannot be set")
    min_presence = model.thresholds["min_presence"]
    raw_k = bag_components(model, known, min_presence)
    model.open_set.fit_scaling(raw_k)
    norm_k = model.open_set.normalise(raw_k)
    norm_u = model.open_set.normalise(bag_components(model, unknown, min_presence)) if len(unknown.rows) else None
    report: dict = {"dev_known": len(known.rows), "dev_unknown": len(unknown.rows), "methods": {}, "learned": "not enough data"}

    default = {c: float(w) for c, w in o.default_weights.items()}
    if o.use_isolation_forest:
        default = {c: 0.85 * w for c, w in default.items()} | {"iforest": 0.15}
    model.open_set.weights = default
    if norm_u is not None:
        for c in norm_k:
            report["methods"][c] = ranking(norm_k[c], norm_u[c])
        report["methods"]["default hybrid"] = ranking(model.open_set.combine(norm_k), model.open_set.combine(norm_u))
        if len(unknown.rows) >= o.min_dev_unknown_for_tuning:
            # Candidates: the default hybrid, a tuned hybrid over every component, or one component alone.
            # Anything other than the default must beat it on development unknowns by a margin.
            options = {"default hybrid": default, "tuned hybrid": tune_all(norm_k, norm_u, default)}
            options |= {c: {c: 1.0} for c in norm_k}
            auc = {}
            for name, w in options.items():
                model.open_set.weights = w
                auc[name] = ranking(model.open_set.combine(norm_k), model.open_set.combine(norm_u))["auroc"]
            best = max(auc, key=auc.get)
            choice = best if auc[best] >= auc["default hybrid"] + o.get("method_margin", 0.01) else "default hybrid"
            model.open_set.weights = options[choice]
            report["method_selection"] = {"chosen": choice, "dev_auroc": auc}
        report["methods"]["hybrid"] = ranking(model.open_set.combine(norm_k), model.open_set.combine(norm_u))
        if len(unknown.rows) >= o.min_dev_unknown_for_learned and unknown.rows["species_id"].nunique() >= 3:
            report["learned"] = _learned(model.open_set, norm_k, norm_u, unknown, report["methods"]["hybrid"]["auroc"], cfg)
    novelty_k = model.open_set.combine(norm_k)
    novelty_u = None if norm_u is None else model.open_set.combine(norm_u)
    model.thresholds.update(select_thresholds(novelty_k, novelty_u, o.known_rejection_target))
    report.update(weights=model.open_set.weights, thresholds=dict(model.thresholds), known_novelty=novelty_k, unknown_novelty=novelty_u)
    return report


def _learned(open_set: HybridOpenSet, nk: dict, nu: dict, unknown: FeatureSet, hybrid_auc: float, cfg) -> dict:
    """Regularised logistic novelty model; adopted only if it wins when the dev unknown species is left out."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    names = list(nk)
    K, U, sp = np.stack([nk[c] for c in names], 1), np.stack([nu[c] for c in names], 1), unknown.rows["species_id"].to_numpy()
    folds, rng = [], np.random.default_rng(cfg.project.seed)
    for s in np.unique(sp):
        hold = rng.random(len(K)) < 0.3
        lr = LogisticRegression(C=0.5, class_weight="balanced").fit(np.r_[K[~hold], U[sp != s]], np.r_[np.zeros((~hold).sum()), np.ones((sp != s).sum())])
        if hold.any():
            folds.append(roc_auc_score(np.r_[np.zeros(hold.sum()), np.ones((sp == s).sum())], lr.decision_function(np.r_[K[hold], U[sp == s]])))
    cv = float(np.mean(folds)) if folds else 0.0
    if cv > hybrid_auc + 0.01:
        lr = LogisticRegression(C=0.5, class_weight="balanced").fit(np.r_[K, U], np.r_[np.zeros(len(K)), np.ones(len(U))])
        open_set.learned = {"intercept": float(lr.intercept_[0]), "coef": dict(zip(names, map(float, lr.coef_[0])))}
    return {"leave_species_out_auroc": cv, "adopted": open_set.learned is not None}


def calibrate_head(head, fs: FeatureSet, Y, M, mode: str) -> Calibrator:
    """Platt/temperature scaling on the calibration split, which no head was trained or selected on."""
    sel = (np.bincount(fs.bag, minlength=len(fs.rows)) > 0) & ((Y if mode == "softmax" else M).sum(1) > 0)
    if not sel.any():
        return Calibrator(mode)
    cal = Calibrator(mode).fit(pooled_logits(head, fs.subset(sel)), Y[sel], M[sel])
    if not cal.fitted:
        log.warning("too few calibration samples (%d): scores are uncalibrated", cal.n)
    return cal
