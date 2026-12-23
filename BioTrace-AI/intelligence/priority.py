"""Discovery Priority Score: how worthwhile expert follow-up is. It is not a probability of a new species."""
from __future__ import annotations

import math

DISCLAIMER = "Scientific investigation priority, not the probability that a new species was found."


def recurrence_score(independent_events: int | None, saturation: int = 10) -> float | None:
    """One event gives 0 (no recurrence); grows logarithmically to 1 at `saturation` independent events."""
    if independent_events is None:
        return None
    return float(min(1.0, math.log(max(1, independent_events)) / math.log(max(2, saturation))))


def discovery_priority(components: dict[str, float | None], cfg: dict) -> dict:
    """Components: novelty, recurrence, quality, multimodal, ecological, each 0-1 or None when unavailable."""
    weights, bands = cfg["weights"], cfg["bands"]
    for name, v in components.items():
        if v is not None and not 0 <= v <= 1:
            raise ValueError(f"priority component {name}={v} is outside 0-1")
    used = {k: components.get(k) for k in weights if components.get(k) is not None}
    total = sum(weights[k] for k in used)
    score = 100 * sum(weights[k] * v for k, v in used.items()) / total if total else 0.0
    band = "critical" if score >= bands["critical"] else "high" if score >= bands["high"] else \
        "medium" if score >= bands["medium"] else "low"
    return {"score": round(score, 2), "band": band.capitalize(),
            "components": {k: {"value": None if components.get(k) is None else round(components[k], 4),
                               "weight": weights[k], "effective_weight": round(weights[k] / total, 4) if k in used else 0.0,
                               "points": round(100 * weights[k] * components[k] / total, 2) if k in used else 0.0}
                           for k in weights},
            "missing_components": [k for k in weights if k not in used], "note": DISCLAIMER}
