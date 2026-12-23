"""Acoustic model: window scores -> one or more biological subjects per recording."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.schema import Decision

from .biological_detector import BiologicalDetector
from .heads import Calibrator, pool_logits, predict_logits
from .noise_detector import NoiseDetector
from .open_set import Evidence, HybridOpenSet, decide

MAX_SPECIES_PER_RECORDING = 6


@dataclass
class SpeciesModel:
    """Trained artifacts of one modality."""
    species: list[str]
    head: object
    calibrator: Calibrator
    open_set: HybridOpenSet
    thresholds: dict
    presence: BiologicalDetector | None = None
    noise: NoiseDetector | None = None
    reliability: float = 0.5


def top_species(p: np.ndarray, species: list[str], n: int = 5) -> list[dict]:
    return [{"species_id": species[i], "confidence": round(float(p[i]), 4)} for i in np.argsort(-p)[:n]]


def merge_intervals(intervals) -> list[list[float]]:
    out: list[list[float]] = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1] + 1e-6:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [[round(a, 2), round(b, 2)] for a, b in out]


class AudioClassifier:
    modality = "audio"

    def __init__(self, model: SpeciesModel):
        self.m = model

    def window_scores(self, E: np.ndarray) -> dict:
        m = self.m
        logits = predict_logits(m.head, E)
        probs = m.calibrator(logits)
        return {"logits": logits, "probs": probs, **m.open_set.score(E, probs.max(1), logits),
                "presence": m.presence.score(E) if m.presence else None,
                "noise": m.noise.scores(E) if m.noise else None}

    def analyse(self, E: np.ndarray, intervals: list[tuple[float, float]], quality: float) -> dict:
        m, t, s = self.m, self.m.thresholds, self.window_scores(E)
        n = len(E)
        bio = np.ones(n, bool) if s["presence"] is None else s["presence"] >= t["min_presence"]
        noise_max = None if s["noise"] is None else s["noise"].max(1)
        used = np.flatnonzero(bio) if bio.any() else np.arange(n)
        pooled = m.calibrator(pool_logits(s["logits"][used]))[0]
        accepted_per_window = (s["probs"] >= t["accept_confidence"]).sum(1)

        def subject(windows: np.ndarray, species_index: int | None) -> dict:
            conf_all = m.calibrator(pool_logits(s["logits"][windows]))[0]
            c = int(conf_all.argmax()) if species_index is None else species_index
            presence = None if s["presence"] is None else float(s["presence"][windows].max())
            noise = None if noise_max is None else float(noise_max[windows].max())
            ev = Evidence(quality, float(conf_all[c]), float(s["novelty"][windows].mean()), presence, noise, m.species[c])
            decision, reasons = decide(ev, t)
            if decision == Decision.UNKNOWN and (accepted_per_window[windows] >= 2).mean() > 0.5:
                # A mixture of two known calls is also far from every single-species reference.
                decision, reasons = Decision.AMBIGUOUS, ["several known species were accepted in the same interval, so overlapping calls may "
                                                         "explain the high novelty", *reasons[:1]]
            proto, dist = m.open_set.nearest_prototype(E[windows])
            return {"modality": "audio", "decision": decision.value, "reasons": reasons,
                    "species_id": m.species[c] if decision == Decision.KNOWN else None,
                    "closest_species_id": m.species[c], "confidence": ev.confidence, "novelty": ev.novelty,
                    "uncertainty": round(1 - abs(2 * ev.confidence - 1), 4),
                    "novelty_components": {k: round(float(s[k][windows].mean()), 4) for k in m.open_set.scaling},
                    "biological_presence": presence, "noise_score": noise, "quality": quality,
                    "top_species": top_species(conf_all, m.species), "intervals": merge_intervals([intervals[i] for i in windows]),
                    "nearest_prototype": {"species_id": proto, "cosine_distance": round(dist, 4)},
                    "nearest_references": m.open_set.nearest_references(E[windows]),
                    "embedding": E[windows].mean(0), "windows": windows.tolist()}

        subjects: list[dict] = []
        if not bio.any():
            subjects.append(subject(np.arange(n), None))
        else:
            matched = np.zeros(n, bool)
            candidates = [c for c in np.argsort(-pooled)[:MAX_SPECIES_PER_RECORDING] if pooled[c] >= t["accept_confidence"]]
            for c in candidates:
                w = np.flatnonzero(bio & (s["probs"][:, c] >= t["accept_confidence"]))
                if not len(w):
                    w = used[[int(s["logits"][used, c].argmax())]]
                matched[w] = True
                subjects.append(subject(w, int(c)))
            rest = np.flatnonzero(bio & ~matched)
            if len(rest) and (not candidates or s["novelty"][rest].mean() >= t["unknown_min"]):
                subjects.append(subject(rest, None))     # biological sound that no accepted species explains
            subjects = _deduplicate(subjects)
        return {"subjects": subjects, "pooled_species": dict(zip(m.species, map(float, pooled))),
                "presence": None if s["presence"] is None else float(s["presence"].max()),
                "noise": None if noise_max is None else float(noise_max.max()),
                "noise_labels": m.noise.summarise(s["noise"]) if m.noise else [],
                "novelty": float(s["novelty"][used].mean()),
                "timeline": [{"start": round(a, 2), "end": round(b, 2),
                              "presence": None if s["presence"] is None else round(float(s["presence"][i]), 4),
                              "noise": None if noise_max is None else round(float(noise_max[i]), 4),
                              "novelty": round(float(s["novelty"][i]), 4),
                              "top_species_id": m.species[int(s["probs"][i].argmax())],
                              "confidence": round(float(s["probs"][i].max()), 4)} for i, (a, b) in enumerate(intervals)]}


def _deduplicate(subjects: list[dict]) -> list[dict]:
    """Two weak species claims on one unfamiliar sound are one unfamiliar sound, so report it once."""
    out: list[dict] = []
    for s in subjects:
        twin = next((o for o in out if s["decision"] == Decision.UNKNOWN.value and o["decision"] == s["decision"]
                     and o["windows"] == s["windows"]), None)
        if twin is None:
            out.append(s)
    return out
