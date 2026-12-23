"""Field-verification site selection: maximise information about likely losses within the audit budget."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp


def site_values(cells: pd.DataFrame, loss_weight: float) -> pd.DataFrame:
    """Value of auditing a site = conservation-weighted uncertainty about losses + loss_weight x expected weighted losses."""
    c = cells.assign(w_unc=cells.conservation_weight * cells.p_loss * (1 - cells.p_loss), w_loss=cells.conservation_weight * cells.p_loss)
    rows = []
    for (s, r, cost), g in c.groupby(["site_id", "region", "audit_cost"]):
        top = g.sort_values("w_loss", ascending=False)
        rows.append(
            {
                "site_id": s,
                "region": r,
                "audit_cost": float(cost),
                "weighted_uncertainty": float(g.w_unc.sum()),
                "expected_weighted_losses": float(g.w_loss.sum()),
                "likely_losses": int((g.p_loss > 0.5).sum()),
                "uncertain_cells": int(g.p_loss.between(0.2, 0.8).sum()),
                "top_species": top[top.p_loss > 0.2].species_id.head(3).tolist(),
            }
        )
    v = pd.DataFrame(rows)
    v["value"] = v.weighted_uncertainty + loss_weight * v.expected_weighted_losses
    return v


def optimise(values: pd.DataFrame, budget: float, min_per_region: int) -> np.ndarray:
    """0/1 knapsack with a minimum number of sites per region, solved exactly by mixed-integer programming."""
    regions = sorted(values.region.unique())
    A = [values.audit_cost.to_numpy()] + [values.region.eq(r).to_numpy(float) for r in regions]
    lo, hi = [0] + [min_per_region] * len(regions), [budget] + [np.inf] * len(regions)
    res = milp(-values.value.to_numpy(), constraints=LinearConstraint(np.array(A), lo, hi), integrality=np.ones(len(values)), bounds=Bounds(0, 1))
    if not res.success:
        raise ValueError(f"no feasible verification plan: {res.message}. Raise the budget or lower the per-region minimum.")
    return res.x.round().astype(bool)


def greedy(values: pd.DataFrame, budget: float) -> np.ndarray:
    pick, cost = np.zeros(len(values), bool), 0.0
    for i in (values.value / values.audit_cost).sort_values(ascending=False).index:
        if cost + values.audit_cost[i] <= budget:
            pick[i], cost = True, cost + values.audit_cost[i]
    return pick


def plan_verification(cells: pd.DataFrame, cfg: dict, budget: float | None = None, min_per_region: int | None = None) -> tuple[dict, pd.DataFrame]:
    budget = cfg["budget"] if budget is None else budget
    min_per_region = cfg["min_sites_per_region"] if min_per_region is None else min_per_region
    v = site_values(cells, cfg["loss_weight"]).reset_index(drop=True)
    v["selected"] = optimise(v, budget, min_per_region)
    total, chosen = v.value.sum(), v[v.selected].sort_values("value", ascending=False)
    plan = {
        "budget": budget,
        "min_sites_per_region": min_per_region,
        "cost": float(chosen.audit_cost.sum()),
        "value": float(chosen.value.sum()),
        "value_share": float(chosen.value.sum() / total),
        "greedy_value_share": float(v.value[greedy(v, budget)].sum() / total),
        "sites_per_region": chosen.region.value_counts().sort_index().to_dict(),
        "expected_losses_checked": float(chosen.expected_weighted_losses.sum()),
        "objective": "conservation-weighted loss uncertainty + loss_weight x expected weighted losses",
        "sites": chosen.round(4).to_dict("records"),
    }
    return plan, v
