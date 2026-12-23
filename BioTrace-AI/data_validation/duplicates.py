"""Exact and near-duplicate detection. Near-duplicates are grouped, not deleted."""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def exact_duplicates(checksums: list[str | None]) -> dict[str, list[int]]:
    groups = defaultdict(list)
    for i, c in enumerate(checksums):
        if c:
            groups[c].append(i)
    return {c: idx for c, idx in groups.items() if len(idx) > 1}


def near_duplicate_images(hashes: list[int | None], max_distance: int = 4) -> list[tuple[int, int]]:
    idx = [i for i, h in enumerate(hashes) if h is not None]
    if not idx:
        return []
    h = np.array([hashes[i] for i in idx], dtype=np.uint64)
    pairs = []
    for a in range(len(idx) - 1):
        x = (h[a + 1:] ^ h[a]).view(np.uint8).reshape(-1, 8)
        d = np.unpackbits(x, axis=1).sum(1)
        pairs += [(idx[a], idx[a + 1 + int(b)]) for b in np.flatnonzero(d <= max_distance)]
    return pairs


def near_duplicate_audio(signatures: list[np.ndarray | None], durations: list[float | None],
                         min_similarity: float = 0.999) -> list[tuple[int, int]]:
    idx = [i for i, s in enumerate(signatures) if s is not None]
    if len(idx) < 2:
        return []
    X = np.stack([signatures[i] for i in idx])
    dur = np.array([durations[i] or 0 for i in idx], float)
    pairs = []
    for start in range(0, len(idx), 512):
        sim = X[start:start + 512] @ X.T
        for r, c in zip(*np.nonzero(sim >= min_similarity)):
            a, b = start + int(r), int(c)
            if a < b and abs(dur[a] - dur[b]) <= 0.02 * max(dur[a], dur[b], 1e-6) + 0.05:
                pairs.append((idx[a], idx[b]))
    return pairs
