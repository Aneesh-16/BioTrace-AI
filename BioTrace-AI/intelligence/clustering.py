"""Discovery engine: recurring unfamiliar patterns, kept separate for audio and images."""
from __future__ import annotations

import numpy as np
import pandas as pd

from common.io import get_logger, is_missing, stable_hash
from preprocessing.integration import spatiotemporal_links

from .open_set import l2

log = get_logger(__name__)


def reduce_dims(Z: np.ndarray, dims: int) -> np.ndarray:
    """PCA before density clustering; HDBSCAN degrades in hundreds of dimensions."""
    from sklearn.decomposition import PCA
    k = min(dims, Z.shape[1], len(Z) - 1)
    return Z if k < 2 or k == Z.shape[1] else PCA(k, random_state=0).fit_transform(Z)


def hdbscan_labels(E: np.ndarray, cfg) -> tuple[np.ndarray, np.ndarray]:
    """Labels and membership strength; -1 means unassigned, which is not the same as noise."""
    n = len(E)
    if n < max(cfg.min_cluster_size, cfg.min_samples + 1):
        return np.full(n, -1), np.zeros(n)
    import hdbscan
    Z = reduce_dims(l2(E.astype(np.float64)), cfg.pca_dims)
    def run(single: bool):
        return hdbscan.HDBSCAN(min_cluster_size=cfg.min_cluster_size, min_samples=cfg.min_samples, metric="euclidean",
                               allow_single_cluster=single, cluster_selection_method="eom").fit(Z)
    h = run(False)
    if (h.labels_ >= 0).any():
        return h.labels_, h.probabilities_
    # HDBSCAN cannot return one lone cluster by default. Accept one only if its members are mutually similar.
    h = run(True)
    inside = h.labels_ >= 0
    U = l2(E[inside].astype(np.float64))
    if inside.sum() >= cfg.min_cluster_size and float((U @ U.mean(0)).mean()) >= 0.5:
        return h.labels_, h.probabilities_
    return np.full(n, -1), np.zeros(n)


def project_2d(E: np.ndarray, seed: int = 42) -> tuple[np.ndarray, str]:
    """UMAP for display only, PCA when UMAP is unavailable or there are too few points."""
    from sklearn.decomposition import PCA
    Z = l2(E.astype(np.float64))
    if len(Z) >= 10:
        try:
            import umap
            xy = umap.UMAP(n_neighbors=min(15, len(Z) - 1), min_dist=0.1, metric="cosine", random_state=seed).fit_transform(Z)
            return np.asarray(xy, float), "umap"
        except Exception as exc:
            log.warning("UMAP failed, using PCA: %s", exc)
    if len(Z) < 3:
        return np.c_[np.arange(len(Z), dtype=float), np.zeros(len(Z))], "index"
    return PCA(2, random_state=seed).fit_transform(Z), "pca"


def build_clusters(items: pd.DataFrame, E: np.ndarray, modality: str, cfg) -> tuple[list[dict], np.ndarray]:
    """items columns: item_id, event_id, site_id, latitude, longitude, timestamp, novelty, quality, noise_score,
    closest_species_id, habitat. Rows align with E. Standardised embeddings are expected."""
    labels, strength = hdbscan_labels(E, cfg)
    Z = l2(E.astype(np.float64))
    clusters = []
    for lab in sorted(set(labels) - {-1}):
        idx = np.flatnonzero(labels == lab)
        g = items.iloc[idx]
        medoid = idx[int((Z[idx] @ Z[idx].T).sum(1).argmax())]
        dist = 1 - Z[idx] @ Z[medoid]
        events = g["event_id"].fillna(g["item_id"]).nunique()
        located = g.dropna(subset=["latitude", "longitude"])
        sites = set(g["site_id"].dropna()) or set(zip(located["latitude"].astype(float).round(2), located["longitude"].astype(float).round(2)))
        dates = pd.to_datetime(g["timestamp"], errors="coerce", utc=True, format="mixed").dropna().dt.date
        closest = g["closest_species_id"].dropna()
        noise = pd.to_numeric(g["noise_score"], errors="coerce")
        habitat = g["habitat"].dropna()
        single_site = len(sites) == 1 and len(idx) >= 3
        clusters.append({
            "cluster_id": f"{modality}-" + stable_hash(sorted(g["item_id"].astype(str)), 10), "modality": modality,
            "members": [{"item_id": str(items["item_id"].iloc[i]), "strength": round(float(strength[i]), 4),
                         "medoid_distance": round(float(1 - Z[i] @ Z[medoid]), 4)} for i in idx],
            "size": len(idx), "medoid_item_id": str(items["item_id"].iloc[medoid]),
            "representatives": [str(items["item_id"].iloc[i]) for i in idx[np.argsort(dist)[:5]]],
            "centroid": E[medoid].astype(float).tolist(), "radius": round(float(np.quantile(dist, 0.95)), 4),
            "mean_novelty": _mean(g["novelty"]), "mean_quality": _mean(g["quality"]),
            "mean_noise": None if noise.isna().all() else round(float(noise.mean()), 4),
            "independent_events": int(events), "locations": len(sites), "distinct_dates": int(dates.nunique()),
            "first_seen": str(dates.min()) if len(dates) else None, "last_seen": str(dates.max()) if len(dates) else None,
            "closest_species_id": closest.mode().iloc[0] if len(closest) else None,
            "habitats": habitat.value_counts().head(3).to_dict(),
            # One site plus strong noise suggests equipment or background rather than an animal.
            "artefact_risk": "high" if single_site and noise.mean() >= 0.5 else "moderate" if single_site or noise.mean() >= 0.5 else "low",
            "status": "candidate pattern requiring expert review"})
    return clusters, labels


def _mean(s) -> float | None:
    v = pd.to_numeric(s, errors="coerce")
    return None if v.isna().all() else round(float(v.mean()), 4)


def assign_to_cluster(e: np.ndarray, clusters: list[dict], modality: str, slack: float = 1.25) -> dict | None:
    """Nearest medoid, provided the new item lies within that cluster's own radius."""
    z, best = l2(e[None].astype(np.float64))[0], None
    for c in clusters:
        if c["modality"] != modality or len(c["centroid"]) != len(z):
            continue
        d = float(1 - z @ l2(np.array(c["centroid"])[None])[0])
        if d <= c["radius"] * slack + 1e-9 and (best is None or d < best["distance"]):
            best = {"cluster_id": c["cluster_id"], "distance": round(d, 4)}
    return best


def cross_modal_links(audio: pd.DataFrame, image: pd.DataFrame, cfg) -> list[dict]:
    """Connects candidate clusters by shared events, or by place and time. Embeddings are never compared across
    modalities. Frames need `cluster_id`; unassigned rows must be removed first."""
    counts: dict[tuple[str, str], dict[str, int]] = {}
    for i, j in spatiotemporal_links(audio, image, cfg.link_max_km, cfg.link_max_hours):
        counts.setdefault((audio["cluster_id"].iloc[i], image["cluster_id"].iloc[j]), {"event": 0, "space_time": 0})["space_time"] += 1
    events: dict = {}
    for cid, ev in zip(image["cluster_id"], image["event_id"]):
        if not is_missing(ev):
            events.setdefault(ev, set()).add(cid)
    for cid, ev in zip(audio["cluster_id"], audio["event_id"]):
        for other in events.get(ev, ()):
            counts.setdefault((cid, other), {"event": 0, "space_time": 0})["event"] += 1
    return [{"audio_cluster": a, "image_cluster": b, "shared_events": n["event"], "space_time_matches": n["space_time"],
             "basis": "shared observation event" if n["event"] else "proximity in place and time (correlation only)"}
            for (a, b), n in sorted(counts.items(), key=lambda kv: -(kv[1]["event"] * 10 + kv[1]["space_time"]))]
