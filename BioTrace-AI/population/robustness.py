"""Do the conclusions survive other reasonable choices? Refits with other seeds, regularisation and observation models,
and re-labels with other verdict thresholds. Reports how often each region's and species' verdict holds."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from .model import Options


def coarse(verdict: str) -> str:
    """The conclusion about the real trend; how raw detections misrepresent it is secondary."""
    if "corrected trend is a genuine decline" in verdict:
        return "genuine decline"
    if "corrected trend is a genuine increase" in verdict:
        return "genuine increase"
    for k in ("misleading", "genuine decline", "genuine increase"):
        if verdict.startswith(k):
            return k
    return "no clear change"


def settings(cfg: dict) -> list[tuple[str, dict, dict | None]]:
    """(name, config override, model option override or None for 'no refit')."""
    v = cfg["verdicts"]
    out = [(f"bootstrap seed {s}", {"seed": s}, {}) for s in (7, 99)]
    out += [("regularisation C=0.1", {}, {"C": 0.1}), ("regularisation C=2", {}, {"C": 2.0}), ("flag only (no scores)", {}, {"use_score": False})]
    for name, key, factor in (("smaller", "decline_size", 0.6), ("larger", "decline_size", 1.6), ("smaller", "misleading_bias", 0.6),
                              ("larger", "misleading_bias", 1.5)):
        out.append((f"{name} {key.replace('_', ' ')} ({v[key] * factor:.3f})", {"verdicts": {key: v[key] * factor}}, None))
    return out


def run_checks(cfg: dict, main_cells: pd.DataFrame, main_Z: np.ndarray, prepare, refit, trend_tables, waves: list[str],
               main_regions: pd.DataFrame, main_species: pd.DataFrame) -> dict:
    """`refit(cfg, options)` -> (cells, Z) for BLIND sites; `prepare(cells)` adds region/species columns."""
    from common.config import deep_merge
    base_opts = Options.from_cfg(cfg["model"])
    runs = []
    for name, over, opt in settings(cfg):
        c = deep_merge(copy.deepcopy(cfg), over)
        if opt is None:
            cells, Z = main_cells, main_Z
        else:
            c["uncertainty"] = {**c["uncertainty"], "bootstrap": min(10, c["uncertainty"]["bootstrap"])}
            cells, Z = refit(c, Options(**{**base_opts.__dict__, **opt}))
            cells = prepare(cells)
        reg, sp = trend_tables(cells, Z, waves, c)
        runs.append((name, reg, sp))

    def table(main: pd.DataFrame, keys: list[str], idx: int) -> list[dict]:
        rows = []
        for _, m in main.iterrows():
            key = tuple(m[k] for k in keys)
            seen = []
            for name, *tabs in runs:
                t = tabs[idx]
                hit = t[np.logical_and.reduce([t[k] == v for k, v in zip(keys, key)])]
                if len(hit):
                    seen.append((name, hit.iloc[0]["verdict"], hit.iloc[0]["corrected_change"]))
            agree = [coarse(v) == coarse(m["verdict"]) for _, v, _ in seen]
            changes = [c for *_, c in seen] + [m["corrected_change"]]
            rows.append({**dict(zip(keys, key)), "verdict": m["verdict"], "agreement": round(float(np.mean(agree)), 3) if agree else None,
                         "corrected_change_range": [round(float(min(changes)), 4), round(float(max(changes)), 4)],
                         "disagreements": [{"setting": n, "verdict": v} for (n, v, _), a in zip(seen, agree) if not a]})
        return rows

    regions = table(main_regions, ["region"], 0)
    species = table(main_species, ["region", "species_id"], 1)
    flagged = [s for s in species if s["verdict"] != "no clear change"]
    return {"settings": [n for n, *_ in runs], "regions": regions, "species": species,
            "stable_share_of_flagged_species": round(float(np.mean([s["agreement"] >= 0.8 for s in flagged])), 3) if flagged else None}
