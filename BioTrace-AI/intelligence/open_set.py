"""Hybrid open-set recognition: confidence + prototype distance + KNN distance, then a four-way decision."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.schema import Decision

COMPONENTS = ("confidence", "prototype", "knn", "mahalanobis", "energy")


def l2(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def within_class_whitening(Z: np.ndarray, labels: np.ndarray, shrinkage: float = 0.3) -> np.ndarray:
    """Down-weights directions that vary within a species (recordist, background), so distance reflects species."""
    R = np.concatenate([Z[labels == c] - Z[labels == c].mean(0) for c in np.unique(labels)])
    S = R.T @ R / max(1, len(R) - len(np.unique(labels)))
    S = (1 - shrinkage) * S + shrinkage * np.trace(S) / len(S) * np.eye(len(S))
    w, V = np.linalg.eigh(S)
    return (V / np.sqrt(np.maximum(w, 1e-8))) @ V.T


class HybridOpenSet:
    """Fitted on known training embeddings only. Distances are cosine distances in standardised feature space.

    Raw components are mapped to 0-1 against known *development* samples: the known median maps to 0.2 and the
    known 95th percentile to about 0.69, so scores stay comparable and do not saturate."""

    def __init__(self, k: int = 5):
        self.k = k
        self.mean = self.std = self.prototypes = self.refs = self.whiten = None
        self.ref_labels = self.ref_groups = self.ref_ids = None
        self.species: list[str] = []
        self.scaling: dict[str, list[float]] = {}
        self.weights = {"confidence": 1 / 3, "prototype": 1 / 3, "knn": 1 / 3}
        self.maha_means = self.maha_precision = None
        self.learned: dict | None = None
        self.iforest = None

    # --- fitting -------------------------------------------------------------------------------------------------
    def fit(self, E: np.ndarray, labels: np.ndarray, groups: np.ndarray, ids: np.ndarray, species: list[str],
            max_refs_per_species: int = 300, seed: int = 42, space: str = "raw") -> "HybridOpenSet":
        self.mean, self.std = E.mean(0), np.maximum(E.std(0), 1e-4)
        self.whiten = within_class_whitening((E - self.mean) / self.std, labels) if space == "whitened" else None
        Z, rng = self.transform(E), np.random.default_rng(seed)
        protos, keep = [], []
        for c in range(len(species)):
            idx = np.flatnonzero(labels == c)
            if not len(idx):
                raise ValueError(f"no reference embeddings for {species[c]}")
            # Average within each independent group first, so one long recording cannot dominate its species.
            protos.append(np.mean([Z[idx[groups[idx] == g]].mean(0) for g in np.unique(groups[idx])], axis=0))
            keep.append(idx if len(idx) <= max_refs_per_species else rng.choice(idx, max_refs_per_species, replace=False))
        keep = np.concatenate(keep)
        self.prototypes, self.species = l2(np.stack(protos)), list(species)
        self.refs, self.ref_labels = Z[keep].astype(np.float32), labels[keep].astype(np.int64)
        self.ref_groups, self.ref_ids = groups[keep].astype(str), ids[keep].astype(str)
        self._fit_mahalanobis(Z, labels, groups)
        return self

    def _fit_mahalanobis(self, Z: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> None:
        """Class means and a shared, shrunk covariance (Ledoit-Wolf), in the same space as the other distances."""
        from sklearn.covariance import LedoitWolf
        means = np.stack([Z[labels == c].mean(0) for c in range(len(self.species))])
        R = Z - means[labels]
        lw = LedoitWolf(assume_centered=True).fit(R[np.random.default_rng(0).permutation(len(R))[:20000]])
        self.maha_means, self.maha_precision = means.astype(np.float32), lw.precision_.astype(np.float32)

    def mahalanobis(self, Z: np.ndarray) -> np.ndarray:
        """Squared Mahalanobis distance to the nearest class mean."""
        P, mu = self.maha_precision.astype(np.float64), self.maha_means.astype(np.float64)
        zp = Z @ P
        d = (zp * Z).sum(1)[:, None] - 2 * zp @ mu.T + ((mu @ P) * mu).sum(1)[None, :]
        return d.min(1)

    def fit_isolation_forest(self, seed: int = 42) -> None:
        """Optional fourth signal. Refitted from the reference bank on load, so no pickle is needed."""
        from sklearn.ensemble import IsolationForest
        self.iforest = IsolationForest(n_estimators=200, random_state=seed).fit(self.refs)

    def transform(self, E: np.ndarray) -> np.ndarray:
        Z = (np.asarray(E, np.float64) - self.mean) / self.std
        return l2(Z if self.whiten is None else Z @ self.whiten)

    def neighbours(self, E: np.ndarray, k: int | None = None, batch: int = 1024) -> tuple[np.ndarray, np.ndarray]:
        """Indices and distances of the k nearest references, at most one per independent source group."""
        k, Z = k or self.k, self.transform(E)
        _, inv = np.unique(self.ref_groups, return_inverse=True)
        n_groups = inv.max() + 1
        kk = min(k, n_groups)
        idx_out, dist_out = [], []
        for s in range(0, len(Z), batch):
            sim = Z[s:s + batch] @ self.refs.T
            for row in sim:
                order = np.argsort(-row)
                _, first = np.unique(inv[order], return_index=True)
                chosen = order[np.sort(first)[:kk]]
                idx_out.append(chosen), dist_out.append(1 - row[chosen])
        return np.array(idx_out).reshape(-1, kk), np.array(dist_out).reshape(-1, kk)

    def raw_components(self, E: np.ndarray, max_confidence: np.ndarray, logits: np.ndarray | None = None) -> dict[str, np.ndarray]:
        Z = self.transform(E)
        sim = Z @ self.prototypes.T
        _, dist = self.neighbours(E)
        out = {"confidence": 1 - np.asarray(max_confidence, float), "prototype": 1 - sim.max(1), "knn": dist.mean(1)}
        if self.maha_precision is not None:
            out["mahalanobis"] = self.mahalanobis(Z)
        if logits is not None:
            from scipy.special import logsumexp
            out["energy"] = -logsumexp(np.asarray(logits, np.float64), axis=1)       # low total evidence = unfamiliar
        if self.iforest is not None:
            out["iforest"] = -self.iforest.score_samples(self.transform(E).astype(np.float32))
        return out

    def fit_scaling(self, raw_known: dict[str, np.ndarray]) -> None:
        self.scaling = {c: [float(np.median(v)), float(max(np.quantile(v, 0.95), np.median(v) + 1e-4))]
                        for c, v in raw_known.items()}

    def normalise(self, raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = {}
        for c, v in raw.items():
            mid, hi = self.scaling[c]
            z = np.clip(2.19 * (v - mid) / (hi - mid) - 1.386, -30, 30)
            out[c] = 1 / (1 + np.exp(-z))
        return out

    # --- scoring -------------------------------------------------------------------------------------------------
    def combine(self, norm: dict[str, np.ndarray]) -> np.ndarray:
        if self.learned:
            z = self.learned["intercept"] + sum(w * norm[c] for c, w in self.learned["coef"].items())
            return 1 / (1 + np.exp(-z))
        used = {c: w for c, w in self.weights.items() if c in norm and w > 0}
        return sum(w * norm[c] for c, w in used.items()) / sum(used.values())

    def score(self, E: np.ndarray, max_confidence: np.ndarray, logits: np.ndarray | None = None) -> dict[str, np.ndarray]:
        raw = self.raw_components(E, max_confidence, logits)
        norm = self.normalise(raw)
        return {"novelty": self.combine(norm), **{f"raw_{c}": v for c, v in raw.items()}, **norm}

    def nearest_references(self, E: np.ndarray, k: int = 3) -> list[dict]:
        """Evidence for one subject: nearest verified references, by mean embedding distance to its windows."""
        idx, dist = self.neighbours(E.mean(0, keepdims=True), k)
        return [{"species_id": self.species[self.ref_labels[i]], "reference_id": str(self.ref_ids[i]),
                 "cosine_distance": round(float(d), 4)} for i, d in zip(idx[0], dist[0])]

    def nearest_prototype(self, E: np.ndarray) -> tuple[str, float]:
        sim = self.transform(E.mean(0, keepdims=True)) @ self.prototypes.T
        c = int(sim[0].argmax())
        return self.species[c], float(1 - sim[0, c])

    # --- persistence ---------------------------------------------------------------------------------------------
    def config(self) -> dict:
        return {"space": "raw" if self.whiten is None else "whitened", "k": self.k, "species": self.species, "scaling": self.scaling, "weights": self.weights,
                "learned": self.learned, "isolation_forest": self.iforest is not None}

    @classmethod
    def load(cls, config: dict, prototypes: dict, references: dict) -> "HybridOpenSet":
        o = cls(config["k"])
        o.species, o.scaling, o.weights, o.learned = (config[k] for k in ("species", "scaling", "weights", "learned"))
        o.prototypes, o.mean, o.std = (prototypes[k] for k in ("prototypes", "mean", "std"))
        o.whiten = prototypes.get("whiten")
        o.maha_means, o.maha_precision = prototypes.get("maha_means"), prototypes.get("maha_precision")
        o.refs, o.ref_labels, o.ref_groups, o.ref_ids = (references[k] for k in ("refs", "labels", "groups", "ids"))
        if config["isolation_forest"]:
            o.fit_isolation_forest()
        return o


def tune_all(norm_known: dict, norm_unknown: dict, default: dict, step: float = 0.25) -> dict:
    """Grid over every available component, shrunk halfway towards the default (dev unknown species are few)."""
    from itertools import product

    from sklearn.metrics import roc_auc_score
    names = list(norm_known)
    y = np.r_[np.zeros(len(norm_known[names[0]])), np.ones(len(norm_unknown[names[0]]))]
    cols = {c: np.r_[norm_known[c], norm_unknown[c]] for c in names}
    n, best, best_auc = round(1 / step), None, -1.0
    for parts in product(range(n + 1), repeat=len(names)):
        if sum(parts) != n:
            continue
        w = {c: p / n for c, p in zip(names, parts)}
        auc = roc_auc_score(y, sum(w[c] * cols[c] for c in names))
        if auc > best_auc + 1e-6:
            best, best_auc = w, auc
    return {c: round(0.5 * best[c] + 0.5 * default.get(c, 0.0), 4) for c in names}


def tune_weights(norm_known: dict, norm_unknown: dict, default: dict, step: float = 0.1) -> tuple[dict, float]:
    """Grid search on development AUROC, shrunk halfway to the default because dev unknown species are few."""
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.zeros(len(norm_known["knn"])), np.ones(len(norm_unknown["knn"]))]
    cols = {c: np.r_[norm_known[c], norm_unknown[c]] for c in default}
    names, best, best_auc = list(default), dict(default), -1.0
    grid = np.arange(0, 1 + 1e-9, step)
    for a in grid:
        for b in grid:
            if a + b > 1 + 1e-9:
                continue
            w = dict(zip(names, (a, b, 1 - a - b)))
            auc = roc_auc_score(y, sum(w[c] * cols[c] for c in names))
            if auc > best_auc + 1e-6:
                best, best_auc = w, auc
    return {c: round(0.5 * best[c] + 0.5 * default[c], 4) for c in names}, float(best_auc)


def select_thresholds(known: np.ndarray, unknown: np.ndarray | None, rejection_target: float = 0.05) -> dict:
    """Two novelty cut-offs from development data. Between them the answer is AMBIGUOUS."""
    if unknown is None or len(unknown) == 0:
        return {"known_max": float(np.quantile(known, 0.90)), "unknown_min": float(np.quantile(known, 0.98)),
                "basis": "known development samples only; unknown detection is untested"}
    q = float(np.quantile(known, 1 - rejection_target))
    grid = np.unique(np.r_[known, unknown])
    balanced = [((known <= t).mean() + (unknown > t).mean()) / 2 for t in grid]
    cut = float(grid[int(np.argmax(balanced))])
    return {"known_max": min(cut, q), "unknown_min": max(cut, q),
            "basis": f"{len(known)} known and {len(unknown)} withheld-species development samples"}


@dataclass
class Evidence:
    """Inputs to one decision. None means the evidence is unavailable, not zero."""
    quality: float
    confidence: float | None
    novelty: float | None
    presence: float | None
    noise: float | None = None
    top_species: str | None = None


def decide(e: Evidence, t: dict) -> tuple[Decision, list[str]]:
    """Decision policy. Low confidence alone never produces POTENTIALLY_UNKNOWN."""
    if e.quality < t["min_quality"]:
        return Decision.AMBIGUOUS, [f"observation quality {e.quality:.2f} is below {t['min_quality']:.2f}"]
    if e.presence is not None and e.presence < t["min_presence"]:
        if e.noise is not None and e.noise >= t["min_noise"]:
            return Decision.NOISE, [f"biological presence is weak ({e.presence:.2f} < {t['min_presence']:.2f})",
                                    f"non-biological evidence is supported ({e.noise:.2f} >= {t['min_noise']:.2f})"]
        return Decision.AMBIGUOUS, [f"biological presence is weak ({e.presence:.2f})",
                                    "no supported non-biological explanation either"]
    if e.confidence is None or e.novelty is None:
        return Decision.AMBIGUOUS, ["no species model is available for this modality"]
    accepted = e.confidence >= t["accept_confidence"]
    if accepted and e.novelty <= t["known_max"]:
        return Decision.KNOWN, [f"confidence {e.confidence:.2f} meets the acceptance threshold {t['accept_confidence']:.2f}",
                                f"novelty {e.novelty:.2f} is within the known range (<= {t['known_max']:.2f})"]
    if e.novelty >= t["unknown_min"]:
        if e.confidence >= t["conflict_confidence"]:
            return Decision.AMBIGUOUS, [f"classifier is confident ({e.confidence:.2f}) but the pattern is far from known "
                                        f"references (novelty {e.novelty:.2f})"]
        if e.presence is None:
            return Decision.AMBIGUOUS, [f"novelty is high ({e.novelty:.2f}) but biological presence was not assessed"]
        return Decision.UNKNOWN, [f"novelty {e.novelty:.2f} exceeds the unfamiliar threshold {t['unknown_min']:.2f}",
                                  f"the best match (confidence {e.confidence:.2f}) is not accepted this far from known references" if accepted
                                  else "no known species match was accepted", f"biological presence is supported ({e.presence:.2f})"]
    why = f"novelty {e.novelty:.2f} lies between the known and unfamiliar ranges" if e.novelty > t["known_max"] else \
        f"confidence {e.confidence:.2f} is below the acceptance threshold {t['accept_confidence']:.2f}, without strong novelty"
    return Decision.AMBIGUOUS, [why]
