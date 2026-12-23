"""Deterministic explanations assembled only from computed evidence."""
from __future__ import annotations

from common.schema import Decision

HEADLINE = {
    Decision.KNOWN.value: "Matches the known species {name}.",
    Decision.UNKNOWN.value: "Unfamiliar biological pattern: a candidate that requires expert scientific investigation.",
    Decision.NOISE.value: "Environmental or other non-biological signal.",
    Decision.AMBIGUOUS.value: "The evidence is not sufficient for a decision.",
}
CAUTION = "This is not a claim that a new species has been discovered. Expert verification is required."


def explain_subject(s: dict, thresholds: dict, names: dict[str, str], ecology: dict | None = None) -> dict:
    def label(sid):
        return names.get(sid, sid) if sid else None

    supporting, against, missing = [], [], []
    if s["confidence"] is not None and s["closest_species_id"]:
        line = f"{label(s['closest_species_id'])} has calibrated confidence {s['confidence']:.2f} (threshold {thresholds['accept_confidence']:.2f})"
        unfamiliar = s["decision"] == Decision.UNKNOWN.value
        (supporting if (s["confidence"] >= thresholds["accept_confidence"]) != unfamiliar else against).append(line)
    if s["novelty"] is not None:
        parts = ", ".join(f"{k} {v:.2f}" for k, v in s["novelty_components"].items())
        line = f"novelty {s['novelty']:.2f} (known up to {thresholds['known_max']:.2f}, unfamiliar from {thresholds['unknown_min']:.2f}; {parts})"
        (supporting if s["decision"] == Decision.UNKNOWN.value or s["novelty"] <= thresholds["known_max"] else against).append(line)
    if s.get("nearest_prototype"):
        p = s["nearest_prototype"]
        supporting.append(f"closest reference species is {label(p['species_id'])} at cosine distance {p['cosine_distance']:.2f}")
    if s["biological_presence"] is None:
        missing.append("biological presence could not be assessed for this modality")
    else:
        (supporting if s["biological_presence"] >= thresholds["min_presence"] else against).append(
            f"biological presence score {s['biological_presence']:.2f}")
    if s.get("noise_score") is not None and s["noise_score"] >= thresholds["min_noise"]:
        against.append(f"environmental noise score {s['noise_score']:.2f}")
    if s["quality"] < 0.5:
        against.append(f"limited observation quality ({s['quality']:.2f})")
    if s.get("intervals"):
        supporting.append("evidence at " + ", ".join(f"{a:.1f}-{b:.1f} s" for a, b in s["intervals"][:5]))
    if ecology:
        if ecology["plausibility"] is None:
            missing.append("no ecological assessment: context or occurrence records are missing (treated as neutral)")
        else:
            line = f"ecological plausibility {ecology['plausibility']:.2f} for {label(ecology['species_id'])} from {ecology['n_occurrences']} occurrence records"
            (supporting if ecology["plausibility"] >= 0.5 else against).append(line)
            against += ecology["flags"]
    out = {"headline": HEADLINE[s["decision"]].format(name=label(s["species_id"])), "decision_reasons": s["reasons"],
           "supporting_evidence": supporting, "contrary_evidence": against, "missing_evidence": missing,
           "method": "deterministic template over model outputs"}
    if s["decision"] == Decision.UNKNOWN.value:
        out["caution"] = CAUTION
    return out


def summarise(subjects: list[dict], fusion: dict, names: dict[str, str]) -> str:
    parts = []
    for s in subjects:
        where = "image" if s["modality"] == "image" else "audio"
        if s["decision"] == Decision.KNOWN.value:
            parts.append(f"{where}: {names.get(s['species_id'], s['species_id'])} ({s['confidence']:.2f})")
        else:
            parts.append(f"{where}: {s['decision'].replace('_', ' ').lower()}")
    if fusion["conflicts"]:
        parts.append("modalities disagree; both results kept")
    return "; ".join(parts) + "."
