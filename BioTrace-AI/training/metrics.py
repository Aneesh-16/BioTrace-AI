"""Evaluation metrics with confidence intervals. Returns None when a metric is undefined."""
from __future__ import annotations

import numpy as np
from sklearn import metrics as sk


def classification(y: np.ndarray, pred: np.ndarray, n_boot: int = 0, seed: int = 0) -> dict | None:
    if not len(y):
        return None
    p, r, f, _ = sk.precision_recall_fscore_support(y, pred, labels=np.unique(y), average="macro", zero_division=0)
    out = {"n": len(y), "classes": int(len(np.unique(y))), "accuracy": float(np.mean(y == pred)), "precision_macro": float(p),
           "recall_macro": float(r), "f1_macro": float(f)}
    if n_boot:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(y), (n_boot, len(y)))
        acc = [(y[i] == pred[i]).mean() for i in idx]
        f1 = [sk.f1_score(y[i], pred[i], average="macro", labels=np.unique(y[i]), zero_division=0) for i in idx]
        out["accuracy_ci95"] = [float(v) for v in np.quantile(acc, [0.025, 0.975])]
        out["f1_macro_ci95"] = [float(v) for v in np.quantile(f1, [0.025, 0.975])]
    return out


def multilabel(Y: np.ndarray, P: np.ndarray, M: np.ndarray, threshold: float) -> dict | None:
    """Entries with zero mask are excluded; classes without both outcomes are skipped for AP."""
    ap = [sk.average_precision_score(Y[M[:, c] > 0, c], P[M[:, c] > 0, c]) for c in range(Y.shape[1])
          if 0 < Y[M[:, c] > 0, c].sum() < (M[:, c] > 0).sum()]
    if not ap:
        return None
    keep, pred = M > 0, P >= threshold
    tp, fp, fn = ((pred & (Y > 0) & keep).sum(0), (pred & (Y == 0) & keep).sum(0), (~pred & (Y > 0) & keep).sum(0))
    has = (tp + fn) > 0
    return {"mAP": float(np.mean(ap)), "f1_micro": float(2 * tp.sum() / max(1, 2 * tp.sum() + fp.sum() + fn.sum())),
            "f1_macro": float(np.mean(2 * tp[has] / np.maximum(1, 2 * tp[has] + fp[has] + fn[has]))), "threshold": float(threshold)}


def ranking(negative: np.ndarray, positive: np.ndarray, n_boot: int = 0, seed: int = 0) -> dict | None:
    """AUROC/AUPRC with unknown samples as the positive class."""
    if not len(negative) or not len(positive):
        return None
    y, s = np.r_[np.zeros(len(negative)), np.ones(len(positive))], np.r_[negative, positive]
    out = {"auroc": float(sk.roc_auc_score(y, s)), "auprc": float(sk.average_precision_score(y, s)),
           "n_known": len(negative), "n_unknown": len(positive), "auprc_chance": float(len(positive) / len(y))}
    if n_boot:
        rng = np.random.default_rng(seed)
        v = [sk.roc_auc_score(y, np.r_[rng.choice(negative, len(negative)), rng.choice(positive, len(positive))]) for _ in range(n_boot)]
        out["auroc_ci95"] = [float(x) for x in np.quantile(v, [0.025, 0.975])]
    return out


def binary(y: np.ndarray, pred: np.ndarray) -> dict | None:
    if not len(y):
        return None
    p, r, f, _ = sk.precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return {"precision": float(p), "recall": float(r), "f1": float(f), "n": len(y), "positives": int(y.sum())}


def ece(confidence: np.ndarray, correct: np.ndarray, bins: int = 10) -> float | None:
    """Expected calibration error with equal-mass bins."""
    if len(confidence) < bins:
        return None
    parts = np.array_split(np.argsort(confidence), bins)
    return float(sum(len(b) / len(confidence) * abs(confidence[b].mean() - correct[b].mean()) for b in parts if len(b)))


def clustering(labels: np.ndarray, truth: np.ndarray, groups: np.ndarray) -> dict | None:
    if not len(labels):
        return None
    inside = labels >= 0
    recurrence = [len(np.unique(groups[labels == c])) for c in np.unique(labels[inside])]
    return {"n": len(labels), "clusters": int(len(np.unique(labels[inside]))), "coverage": float(inside.mean()),
            "outlier_rate": float(1 - inside.mean()), "ari_all": float(sk.adjusted_rand_score(truth, labels)),
            "nmi_all": float(sk.normalized_mutual_info_score(truth, labels)),
            "ari_clustered": float(sk.adjusted_rand_score(truth[inside], labels[inside])) if inside.sum() > 1 else None,
            "nmi_clustered": float(sk.normalized_mutual_info_score(truth[inside], labels[inside])) if inside.sum() > 1 else None,
            "median_independent_events_per_cluster": float(np.median(recurrence)) if recurrence else 0.0}
