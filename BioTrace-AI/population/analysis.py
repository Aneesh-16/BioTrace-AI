"""Ghost Population analysis: clean -> validate on CAL -> analyse BLIND -> trends, priorities, verification plan.

python -m population.analysis --data D:\\Ooty_hacks\\ghost_data
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from common.config import ROOT, deep_merge, load_yaml
from common.io import clean, get_logger, utcnow, write_json

from .cleaning import load_tables, summary
from .model import GhostModel, Options, detection_frame, habitat_frame, sample_paths, survey_features
from .verification import plan_verification

log = get_logger(__name__)
VARIANTS = {
    "full model": {},
    "flag only (no scores)": {"use_score": False},
    "no firmware correction": {"use_firmware": False},
    "no effort correction": {"use_effort": False},
    "static (no wave-to-wave model)": {"dynamic": False},
}


def load_cfg(path: str | None = None, overrides: dict | None = None) -> dict:
    cfg = deep_merge(load_yaml(path or "configs/population.yaml"), overrides or {})
    for k in ("data_dir", "output_dir"):
        if not Path(cfg[k]).is_absolute():
            cfg[k] = str(ROOT / cfg[k])
    return cfg


def naive_occupancy(d: pd.DataFrame, waves: list[str]) -> pd.DataFrame:
    """What a raw dashboard shows: any reported detection in the wave."""
    return d.groupby(["site_id", "species_id", "wave"]).reported_detection.max().unstack().reindex(columns=waves).add_prefix("naive_").reset_index()


def truth_wide(ref: pd.DataFrame, waves: list[str]) -> pd.DataFrame:
    return ref.pivot_table("occupied", ["site_id", "species_id"], "wave").reindex(columns=waves).add_prefix("true_").reset_index()


def score_cells(X: pd.DataFrame, waves: list[str], prob_prefix: str) -> dict:
    """Occupancy and loss accuracy against CAL truth."""
    out = {"per_wave": []}
    for w in waves:
        y, p = X["true_" + w], X[prob_prefix + w].fillna(0)
        out["per_wave"].append({"wave": w, "auc": roc_auc_score(y, p) if prob_prefix == "p_" else None, "brier": brier_score_loss(y, p), "accuracy": float(((p > 0.5) == y).mean())})
    early = waves[: max(1, len(waves) // 2)]
    true_loss = X[["true_" + w for w in early]].fillna(0).max(1).eq(1) & X["true_" + waves[-1]].eq(0)
    if prob_prefix == "p_":
        flagged, out["loss_auc"] = X.p_loss > 0.5, roc_auc_score(true_loss, X.p_loss)
    else:
        flagged = X[[prob_prefix + w for w in early]].fillna(0).max(1).eq(1) & X[prob_prefix + waves[-1]].eq(0)
    out["loss_precision"] = float(true_loss[flagged].mean()) if flagged.any() else None
    out["loss_recall"] = float(flagged[true_loss].mean())
    out["true_losses"] = int(true_loss.sum())
    sr = X.groupby(["region", "species_id"])
    sp_change = sr[prob_prefix + waves[-1]].mean() - sr[prob_prefix + waves[0]].mean()
    sp_true = sr["true_" + waves[-1]].mean() - sr["true_" + waves[0]].mean()
    out["species_change_error"] = float((sp_change - sp_true).abs().mean())
    out["species_direction_agreement"] = float((np.sign(sp_change.round(3)) == np.sign(sp_true.round(3))).mean())
    reg = X.groupby("region")
    change = reg[prob_prefix + waves[-1]].mean() - reg[prob_prefix + waves[0]].mean()
    true_change = reg["true_" + waves[-1]].mean() - reg["true_" + waves[0]].mean()
    out["regional_change_error"] = float((change - true_change).abs().mean())
    out["mean_auc"] = float(np.mean([r["auc"] for r in out["per_wave"]])) if prob_prefix == "p_" else None
    out["mean_brier"] = float(np.mean([r["brier"] for r in out["per_wave"]]))
    return out


def cross_validate(tb, d, h, cfg, options: Options) -> pd.DataFrame:
    """Out-of-fold predictions for CAL sites, folds grouped by site."""
    cal = np.array(sorted(tb["reference"].site_id.unique()))
    preds = []
    for tr, te in GroupKFold(min(cfg["uncertainty"]["cv_folds"], len(cal))).split(cal, groups=cal):
        train, test = set(cal[tr]), set(cal[te])
        m = GhostModel(options).fit(tb, d[d.site_id.isin(train)], h, tb["reference"][tb["reference"].site_id.isin(train)])
        preds.append(m.predict(d[d.site_id.isin(test)].reset_index(drop=True), h).cells)
    return pd.concat(preds, ignore_index=True)


def bootstrap_draws(tb, d, h, cfg, options: Options, targets: list[str]) -> tuple[pd.DataFrame, np.ndarray, GhostModel]:
    """Point estimates from a fit on all CAL sites, and occupancy draws that include parameter uncertainty."""
    rng = np.random.default_rng(cfg["seed"])
    u, ref = cfg["uncertainty"], tb["reference"]
    dt = d[d.site_id.isin(targets)].reset_index(drop=True)
    full = GhostModel(options).fit(tb, d[d.site_id.isin(set(ref.site_id))], h, ref)
    point = full.predict(dt, h)
    cal = np.array(sorted(ref.site_id.unique()))
    draws = []
    for b in range(u["bootstrap"]):
        pick = rng.choice(cal, len(cal), replace=True)
        # Resampled sites are renamed so duplicates count as separate training sites.
        rename = {f"{s}#{i}": s for i, s in enumerate(pick)}
        inv = pd.DataFrame({"boot": list(rename), "site_id": list(rename.values())})
        db = inv.merge(d, on="site_id").drop(columns="site_id").rename(columns={"boot": "site_id"})
        rb = inv.merge(ref, on="site_id").drop(columns="site_id").rename(columns={"boot": "site_id"})
        hb = inv.merge(h, on="site_id").drop(columns="site_id").rename(columns={"boot": "site_id"})
        try:
            m = GhostModel(options).fit(tb, db, pd.concat([h, hb]), rb)
        except ValueError as exc:  # a resample without both outcomes for some model
            log.warning("bootstrap %d skipped: %s", b, exc)
            continue
        pr = m.predict(dt, h)
        if not pr.cells[["site_id", "species_id"]].equals(point.cells[["site_id", "species_id"]]):
            raise RuntimeError("cell order changed between fits")
        draws.append(sample_paths(pr.alpha, pr.trans, u["draws_per_fit"], rng))
    Z = np.concatenate(draws) if draws else sample_paths(point.alpha, point.trans, 2000, rng)
    return point.cells, Z, full


def interval(x: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in np.quantile(x, [0.05, 0.95])]


def trend_tables(cells: pd.DataFrame, Z: np.ndarray, waves: list[str], cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    v, first, last = cfg["verdicts"], 0, len(waves) - 1

    def summarise(idx: np.ndarray, g: pd.DataFrame) -> dict:
        occ = Z[:, idx].mean(1)  # (draws, T)
        ch = occ[:, last] - occ[:, first]
        raw = g["naive_" + waves[-1]].mean() - g["naive_" + waves[0]].mean()
        out = {
            **{f"raw_{w}": round(float(g["naive_" + w].mean()), 4) for w in waves},
            **{f"corrected_{w}": round(float(occ[:, i].mean()), 4) for i, w in enumerate(waves)},
            **{f"corrected_{w}_ci90": interval(occ[:, i]) for i, w in enumerate(waves)},
            "raw_change": round(float(raw), 4),
            "corrected_change": round(float(ch.mean()), 4),
            "corrected_change_ci90": interval(ch),
            "p_decline": round(float((ch < 0).mean()), 4),
            "p_increase": round(float((ch > 0).mean()), 4),
            "expected_losses": round(float(g.p_loss.sum()), 2),
            "expected_gains": round(float(g.p_gain.sum()), 2),
            "cells": len(g),
        }
        out["bias"] = round(out["raw_change"] - out["corrected_change"], 4)
        corr, bias = out["corrected_change"], out["bias"]
        misleading = abs(bias) >= v["misleading_bias"] and abs(raw) >= v["misleading_bias"] and (np.sign(raw) != np.sign(corr) or abs(raw) >= 2 * abs(corr))
        real_decline = out["p_decline"] >= v["decline_probability"] and corr <= -v["decline_size"]
        real_increase = out["p_increase"] >= v["decline_probability"] and corr >= v["decline_size"]
        if misleading and np.sign(raw) != np.sign(corr):
            verdict = (
                "misleading "
                + ("increase" if raw > 0 else "decline")
                + ("; the corrected trend is a genuine decline" if real_decline else "; the corrected trend is a genuine increase" if real_increase else "")
            )
        elif real_decline:
            verdict = "genuine decline" + (
                (" hidden in raw detections" if raw > -v["decline_size"] else ", understated by raw detections")
                if raw > corr + v["misleading_bias"]
                else ", exaggerated by raw detections"
                if raw < corr - v["misleading_bias"]
                else ""
            )
        elif real_increase:
            verdict = "genuine increase" + (", exaggerated by raw detections" if raw > corr + v["misleading_bias"] else "")
        elif misleading:
            verdict = "misleading " + ("increase" if raw > 0 else "decline")
        else:
            verdict = "no clear change"
        out["verdict"] = verdict
        return out

    regions = [{"region": r, **summarise(g.index.to_numpy(), g)} for r, g in cells.groupby("region")]
    regions.append({"region": "ALL", **summarise(cells.index.to_numpy(), cells)})
    species = [
        {"region": r, "species_id": s, "guild": g.guild.iloc[0], "conservation_weight": int(g.conservation_weight.iloc[0]), **summarise(g.index.to_numpy(), g)}
        for (r, s), g in cells.groupby(["region", "species_id"])
    ]
    return pd.DataFrame(regions), pd.DataFrame(species)


def detection_diagnostics(model: GhostModel, d: pd.DataFrame, sites: pd.DataFrame) -> dict:
    """How the observation system changed: modelled detection and false-alarm rates, and effort, by region and wave."""
    X = survey_features(d, model.o, model.guilds)
    rates = pd.concat([d[["wave", "firmware", "modality", "site_id", "effort"]], model.det.detection_rates(X)], axis=1).merge(sites[["site_id", "region"]])

    def by(keys):
        return [
            {
                **dict(zip(keys, k)),
                **{c: round(float(v), 4) for c, v in g[["p_detect_if_present", "p_false_alarm_if_absent", "effort"]].mean().items()},
                "share_firmware": g.firmware.value_counts(normalize=True).round(3).to_dict(),
            }
            for k, g in rates.groupby(keys)
        ]

    return {"by_region_wave": by(["region", "wave"]), "by_firmware_modality": by(["firmware", "modality"])}


def region_priorities(cells: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame:
    c = cells.assign(weighted_loss=cells.conservation_weight * cells.p_loss, weighted_uncertainty=cells.conservation_weight * cells.p_loss * (1 - cells.p_loss))
    g = (
        c.groupby("region")
        .agg(
            expected_weighted_losses=("weighted_loss", "sum"),
            weighted_uncertainty=("weighted_uncertainty", "sum"),
            likely_losses=("p_loss", lambda s: int((s > 0.5).sum())),
            uncertain_cells=("p_loss", lambda s: int(s.between(0.2, 0.8).sum())),
        )
        .reset_index()
    )
    g["priority_rank"] = g.expected_weighted_losses.rank(ascending=False).astype(int)
    return g.sort_values("priority_rank")


def run(cfg: dict, data_dir: str | None = None, out_dir: str | None = None) -> dict:
    t0 = time.perf_counter()
    data_dir, out = Path(data_dir or cfg["data_dir"]), Path(out_dir or cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    tb, cleaning_log = load_tables(data_dir)
    if tb["reference"].empty:
        raise ValueError("reference_occupancy.csv is required: CAL sites provide the labelled development data")
    d, h = detection_frame(tb), habitat_frame(tb)
    waves, sites, species = sorted(d.wave.unique()), tb["sites"], tb["species"]
    opts = Options.from_cfg(cfg["model"])
    naive = naive_occupancy(d, waves)

    # 1. Validation on CAL sites only (out-of-fold), including the contribution of each correction
    truth = truth_wide(tb["reference"], waves)
    validation, cal_preds = {}, None
    for name, change in VARIANTS.items():
        o = Options(**{**opts.__dict__, **change})
        pr = cross_validate(tb, d, h, cfg, o)
        X = pr.merge(truth, on=["site_id", "species_id"]).merge(naive, on=["site_id", "species_id"]).merge(sites[["site_id", "region"]])
        validation[name] = score_cells(X, waves, "p_")
        if name == "full model":
            cal_preds = X
            validation["raw detections"] = score_cells(X, waves, "naive_")
    cal_regions = cal_preds.groupby("region")[[f"{p}{w}" for w in waves for p in ("true_", "p_", "naive_")]].mean().round(4).reset_index()

    # 2. BLIND sites: fit on every CAL site, never look at BLIND truth
    blind = sorted(sites[sites.split == "BLIND"].site_id)
    cells, Z, model = bootstrap_draws(tb, d, h, cfg, opts, blind)
    def prepare(c: pd.DataFrame) -> pd.DataFrame:
        return c.merge(naive, on=["site_id", "species_id"]).merge(sites[["site_id", "region", "audit_cost"]]).merge(species, on="species_id")

    cells = prepare(cells)
    regions, species_trends = trend_tables(cells, Z, waves, cfg)
    robustness = None
    if cfg["uncertainty"].get("robustness", True):
        from .robustness import run_checks

        def refit(c, o):
            cl, z, _ = bootstrap_draws(tb, d, h, c, o, blind)
            return cl, z
        robustness = run_checks(cfg, cells, Z, prepare, refit, trend_tables, waves, regions, species_trends)
    priorities = region_priorities(cells, sites)
    plan, site_values = plan_verification(cells, cfg["verification"])

    # 3. Presence probabilities for every site and wave (CAL: out-of-fold, BLIND: fit on CAL)
    keep = ["site_id", "species_id", *[f"p_{w}" for w in waves], "p_loss", "p_gain"]
    presence = pd.concat([cal_preds[keep].assign(split="CAL"), cells[keep].assign(split="BLIND")], ignore_index=True)
    presence = presence.merge(naive, on=["site_id", "species_id"]).merge(sites[["site_id", "region"]])

    # 4. Write
    presence.to_csv(out / "presence_probabilities.csv", index=False)
    species_trends.to_csv(out / "species_trends.csv", index=False)
    regions.to_csv(out / "regional_trends.csv", index=False)
    site_values.to_csv(out / "site_priorities.csv", index=False)
    cells[["site_id", "region", "audit_cost", "species_id", "guild", "conservation_weight", "p_loss", "p_gain", *[f"p_{w}" for w in waves]]].to_csv(out / "blind_cells.csv", index=False)
    cleaning_log.to_csv(out / "cleaning_log.csv", index=False)
    result = {
        "created": utcnow(),
        "data_dir": str(data_dir),
        "seconds": round(time.perf_counter() - t0, 1),
        "data": summary(tb),
        "waves": waves,
        "config": cfg,
        "cleaning_log": cleaning_log.to_dict("records"),
        "validation": validation,
        "cal_regional_check": cal_regions.to_dict("records"),
        "regional_trends": regions.to_dict("records"),
        "species_trends": species_trends.to_dict("records"),
        "region_priorities": priorities.to_dict("records"),
        "verification_plan": plan,
        "robustness": robustness,
        "detection_diagnostics": detection_diagnostics(model, d, sites),
        "notes": [
            "Probabilities on BLIND sites come from a model fitted only on CAL sites; BLIND truth is never used.",
            "Intervals combine state uncertainty and parameter uncertainty (bootstrap over CAL sites).",
            "A missing detection is not treated as absence: every survey contributes a likelihood ratio given its conditions.",
        ],
    }
    write_json(out / "population_results.json", result)
    (out / "population_report.md").write_text(report(result), encoding="utf-8")
    plots(result, out)
    log.info("population analysis finished in %.0f s -> %s", result["seconds"], out)
    return clean(result)


def report(r: dict) -> str:
    v = r["validation"]
    L = [
        "# Ghost Population: corrected biodiversity trends",
        "",
        f"Generated {r['created']} from `{r['data_dir']}`.",
        "",
        "## Validation on CAL sites (out-of-fold)",
        "",
        "| Method | Mean AUC | Mean Brier | Loss precision | Loss recall | Regional change error | Species-region change error |",
        "|---|---|---|---|---|---|---|",
    ]

    def f(x):
        return "n/a" if x is None else f"{x:.3f}"

    for name, m in v.items():
        L.append(
            f"| {name} | {f(m['mean_auc'])} | {f(m['mean_brier'])} | {f(m['loss_precision'])} | {f(m['loss_recall'])} | {f(m['regional_change_error'])} | {f(m['species_change_error'])} |"
        )
    L += ["", "## BLIND regions", "", "| Region | Raw change | Corrected change (90% interval) | P(decline) | Verdict |", "|---|---|---|---|---|"]
    for x in r["regional_trends"]:
        L.append(
            f"| {x['region']} | {x['raw_change']:+.3f} | {x['corrected_change']:+.3f} "
            f"({x['corrected_change_ci90'][0]:+.3f} to {x['corrected_change_ci90'][1]:+.3f}) | {x['p_decline']:.2f} | {x['verdict']} |"
        )
    L += ["", "## Species and regions needing attention", ""]
    for x in sorted(r["species_trends"], key=lambda x: x["corrected_change"]):
        if x["verdict"] != "no clear change":
            L.append(
                f"- {x['region']} {x['species_id']} ({x['guild']}, weight {x['conservation_weight']}): raw {x['raw_change']:+.2f}, corrected "
                f"{x['corrected_change']:+.2f} [{x['corrected_change_ci90'][0]:+.2f}, {x['corrected_change_ci90'][1]:+.2f}] -> **{x['verdict']}**"
            )
    p = r["verification_plan"]
    L += [
        "",
        "## Field verification plan",
        "",
        f"Budget {p['budget']} units, {p['cost']} used, {len(p['sites'])} sites "
        f"({', '.join(f'{k} {n}' for k, n in p['sites_per_region'].items())}). Captures {p['value_share']:.0%} of total verification value "
        f"(greedy best-ratio choice: {p['greedy_value_share']:.0%}).",
        "",
        "| Site | Region | Cost | Value | Likely losses | Main species at risk |",
        "|---|---|---|---|---|---|",
    ]
    for s in p["sites"]:
        L.append(f"| {s['site_id']} | {s['region']} | {s['audit_cost']} | {s['value']:.2f} | {s['likely_losses']} | {', '.join(s['top_species'])} |")
    rb = r.get("robustness")
    if rb:
        L += ["", "## Robustness", "", f"Verdicts were recomputed under {len(rb['settings'])} alternative settings ({'; '.join(rb['settings'])}).",
              f"Share of flagged species whose verdict holds in at least 80% of settings: {rb['stable_share_of_flagged_species']:.0%}.", "",
              "| Region | Verdict | Agreement | Corrected change range |", "|---|---|---|---|"]
        for x in rb["regions"]:
            L.append(f"| {x['region']} | {x['verdict']} | {x['agreement']:.0%} | {x['corrected_change_range'][0]:+.3f} to {x['corrected_change_range'][1]:+.3f} |")
    L += ["", "## Notes", ""] + [f"- {n}" for n in r["notes"]]
    return "\n".join(L) + "\n"


def plots(r: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    w = r["waves"]
    regs = [x for x in r["regional_trends"] if x["region"] != "ALL"]
    fig, axes = plt.subplots(1, len(regs), figsize=(4.2 * len(regs), 3.6), sharey=True)
    for ax, x in zip(np.atleast_1d(axes), regs):
        lo = [x[f"corrected_{k}_ci90"][0] for k in w]
        hi = [x[f"corrected_{k}_ci90"][1] for k in w]
        ax.fill_between(range(len(w)), lo, hi, color="#2563eb", alpha=0.15, linewidth=0)
        ax.plot(range(len(w)), [x[f"corrected_{k}"] for k in w], "o-", color="#2563eb", label="corrected")
        ax.plot(range(len(w)), [x[f"raw_{k}"] for k in w], "s--", color="#9ca3af", label="raw detections")
        ax.set(title=f"{x['region']}: {x['verdict']}", xticks=range(len(w)), xticklabels=w)
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("Share of site-species occupied")
    np.atleast_1d(axes)[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "regional_trends.png", dpi=140)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/population.yaml")
    p.add_argument("--data", help="folder with the mission CSV files")
    p.add_argument("--out")
    p.add_argument("--budget", type=float)
    p.add_argument("--bootstrap", type=int)
    a = p.parse_args()
    over = {}
    if a.budget is not None:
        over["verification"] = {"budget": a.budget}
    if a.bootstrap is not None:
        over["uncertainty"] = {"bootstrap": a.bootstrap}
    r = run(load_cfg(a.config, over), a.data, a.out)
    print(report(r))


if __name__ == "__main__":
    main()
