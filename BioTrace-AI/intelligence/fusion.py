"""Quality-aware late fusion that preserves independent and conflicting evidence."""
from __future__ import annotations

import itertools

from common.schema import Decision


def modality_weight(quality: float, reliability: float, association: float) -> float:
    return float(max(0.0, quality) * max(0.0, reliability) * max(0.0, association))


def ecological_adjustment(score: float, plausibility: float | None, max_adjustment: float, enabled: bool) -> float:
    """Bounded multiplicative adjustment. Missing plausibility leaves the score unchanged."""
    if not enabled or plausibility is None:
        return score
    return float(min(1.0, max(0.0, score * (1 + max_adjustment * (2 * plausibility - 1)))))


def fuse(modalities: dict[str, dict], association: str, cfg: dict, plausibility=None) -> dict:
    """modalities: name -> {species: {id: score}, quality, reliability, subjects}.

    score(c) = sum_m w_m * s_m(c) / sum_m w_m over modalities whose label space contains c."""
    assoc = cfg["association_reliability"].get(association, 0.0)
    available = {m: v for m, v in modalities.items() if v.get("species")}
    out = {"applied": False, "association": association, "association_reliability": assoc, "weights": {},
           "fused_species": [], "conflicts": [], "missing_modalities": [m for m in ("audio", "image") if m not in available],
           "corroborated_species": [], "strategy": cfg.get("strategy", "quality x development reliability (heuristic)"),
           "validated_on_paired_data": cfg.get("validated_on_paired_data", False), "reason": None}
    out["weights"] = {m: round(modality_weight(v["quality"], v["reliability"], 1.0 if len(available) < 2 else assoc), 4)
                      for m, v in available.items()}

    accepted = {m: {s["species_id"] for s in v["subjects"] if s["decision"] == Decision.KNOWN.value}
                for m, v in available.items()}
    for a, b in itertools.combinations(available, 2):
        shared = accepted[a] & accepted[b]
        out["corroborated_species"] += sorted(shared) if assoc > 0 else []
        if accepted[a] and accepted[b] and not shared:
            out["conflicts"].append({
                "modalities": [a, b], "species": {a: sorted(accepted[a]), b: sorted(accepted[b])},
                "explanation": "The modalities support different species. They may have recorded different animals, so both "
                               "predictions are kept."})
    if len(available) < 2:
        out["reason"] = "fewer than two modalities produced species evidence"
        return out
    if assoc == 0:
        out["reason"] = "the audio and images are not reliably linked to the same event"
        return out
    common = set.intersection(*(set(v["species"]) for v in available.values()))
    if not common:
        out["reason"] = "the modality models share no species labels"
        return out
    if out["conflicts"]:
        out["reason"] = "conflicting confident predictions were kept separate"
        return out
    total = sum(out["weights"].values())
    if total <= 0:
        out["reason"] = "no modality has usable quality"
        return out
    rows = []
    for c in common:
        base = sum(out["weights"][m] * available[m]["species"][c] for m in available) / total
        p = plausibility(c) if plausibility else None
        rows.append({"species_id": c, "score": round(ecological_adjustment(
            base, p, cfg["ecology_max_adjustment"], cfg.get("ecology_adjustment_enabled", False)), 4),
            "before_ecology": round(base, 4), "ecological_plausibility": p,
            "per_modality": {m: round(available[m]["species"][c], 4) for m in available}})
    out.update(applied=True, fused_species=sorted(rows, key=lambda r: -r["score"])[:5],
               reason="label spaces overlap and the event association is reliable")
    return out
