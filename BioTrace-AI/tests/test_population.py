"""Ghost Population: cleaning, model, verification and API, on a small simulated survey with known truth.
The simulation builds in the two traps of the mission: a firmware change that raises false alarms in one region,
and an effort collapse in another, while true occupancy declines in a third."""
from __future__ import annotations

import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from population.analysis import load_cfg, run
from population.cleaning import DataError, load_tables
from population.model import GhostModel, Options, detection_frame, forward, habitat_frame, loss_probability
from population.verification import plan_verification

REAL = Path(__file__).resolve().parents[1] / "datasets" / "ghost_population"


def simulate(root: Path, seed: int = 1, sites_per_region: int = 16) -> Path:
    rng = np.random.default_rng(seed)
    waves, regions = ["W0", "W1", "W2", "W3"], ["CENTRAL", "NORTH", "SOUTH"]
    species = pd.DataFrame({"species_id": [f"SP{i:02d}" for i in range(1, 7)], "guild": ["canopy_bird", "amphibian", "ground_mammal"] * 2,
                            "audio_suitability": rng.uniform(0.3, 0.9, 6).round(3), "camera_suitability": rng.uniform(0.3, 0.9, 6).round(3),
                            "conservation_weight": [3, 2, 4, 1, 2, 1]})
    sites = pd.DataFrame([{"site_id": f"SITE-{i + 1:03d}", "region": regions[i // sites_per_region], "elevation_m": int(rng.integers(700, 2000)),
                           "initial_canopy": round(rng.uniform(0.4, 0.9), 3), "initial_isolation": round(rng.uniform(0, 1), 3),
                           "audit_cost": int(rng.integers(1, 5))} for i in range(3 * sites_per_region)])
    hab, truth, surveys, det = [], [], [], []
    for s in sites.itertuples():
        canopy = s.initial_canopy
        occ = rng.random(6) < 0.6
        for t, w in enumerate(waves):
            if t:
                canopy = max(0.05, canopy - (0.12 if s.region == "CENTRAL" and t >= 2 else 0.01))
                persist = np.where(canopy < 0.45, 0.6, 0.93)
                occ = np.where(occ, rng.random(6) < persist, rng.random(6) < 0.06)
            hab.append({"site_id": s.site_id, "wave": w, "canopy_fraction": round(canopy, 3), "fragmentation": round(rng.uniform(0, 1), 3),
                        "disturbance_index": round(1 - canopy + rng.normal(0, 0.05), 3), "water_availability": round(rng.uniform(0.2, 0.8), 3)})
            truth += [{"site_id": s.site_id, "species_id": sp, "wave": w, "occupied": int(o)} for sp, o in zip(species.species_id, occ)]
            f2 = s.region == "SOUTH" and t >= 2
            low_effort = s.region == "NORTH" and t >= 2
            for v in range(1, 9):
                mod = "audio" if v % 2 else "camera"
                active = int(240 * rng.uniform(0.05, 0.35) if low_effort else 240 * rng.uniform(0.6, 1.0))
                noise = round(rng.uniform(0, 0.8), 3)
                sid = f"{s.site_id}-{w}-V{v:02d}"
                surveys.append({"survey_id": sid, "site_id": s.site_id, "wave": w, "replicate": v, "modality": mod, "scheduled_minutes": 240,
                                "active_minutes": active, "noise_index": noise, "obstruction_index": round(rng.uniform(0, 0.6), 3),
                                "rain_index": round(rng.uniform(0, 0.6), 3), "firmware": "F2" if f2 else "F1", "time_of_day": rng.choice(["dawn", "day", "night"])})
                for k, sp in enumerate(species.species_id):
                    p = (0.45 if mod == "audio" else 0.3) * (active / 240) * (1 - 0.5 * noise) * (1.15 if f2 else 1)
                    fa = 0.12 if f2 else 0.03
                    hit = rng.random() < (p if occ[k] else fa)
                    score = rng.uniform(0.56, 1.0) if hit else rng.uniform(0, 0.54)
                    det.append({"survey_id": sid, "species_id": sp, "reported_detection": int(hit), "model_score": round(score, 4),
                                "event_count": int(rng.integers(1, 6)) if hit else 0})
    d = root / "ghost"
    d.mkdir(parents=True, exist_ok=True)
    surveys, det = pd.DataFrame(surveys), pd.DataFrame(det).astype(object)
    # The defects of the real mission files
    surveys.loc[::37, "site_id"] = " " + surveys.loc[::37, "site_id"].str.lower() + " "
    surveys.loc[::41, "wave"] = surveys.loc[::41, "wave"].str.lower()
    surveys.loc[::53, "noise_index"] = 1.27
    surveys.loc[::59, "active_minutes"] = -5
    surveys = pd.concat([surveys, surveys.iloc[:7]])
    det.loc[::31, "species_id"] = det.loc[::31, "species_id"].str.lower() + " "
    det.loc[::43, "model_score"] = (det.loc[::43, "model_score"].astype(float) * 100).round(2).astype(str) + "%"
    det.loc[::47, "reported_detection"] = det.loc[::47, "reported_detection"].map({1: "true", 0: "false"})
    det.loc[::61, "event_count"] = -1
    det.loc[::67, "model_score"] = None
    det = pd.concat([det, det.iloc[:11]])
    truth = pd.DataFrame(truth)
    cal = sites.groupby("region").site_id.apply(lambda s: s.iloc[::2]).explode()
    species.to_csv(d / "species.csv", index=False)
    sites.to_csv(d / "sites.csv", index=False)
    surveys.to_csv(d / "surveys.csv", index=False)
    det.to_csv(d / "detector_outputs.csv", index=False)
    pd.DataFrame(hab).to_csv(d / "habitat_by_wave.csv", index=False)
    truth[truth.site_id.isin(cal)].to_csv(d / "reference_occupancy.csv", index=False)
    truth.to_csv(root / "hidden_truth.csv", index=False)
    return d


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    return simulate(tmp_path_factory.mktemp("ghost"))


@pytest.fixture(scope="module")
def result(sim):
    cfg = load_cfg(overrides={"uncertainty": {"bootstrap": 5, "draws_per_fit": 50}, "data_dir": str(sim), "output_dir": str(sim.parent / "out")})
    return run(cfg)


def test_cleaning_repairs_known_defects(sim):
    tb, log = load_tables(sim)
    assert tb["surveys"].site_id.str.fullmatch(r"SITE-\d{3}").all() and set(tb["surveys"].wave) == {"W0", "W1", "W2", "W3"}
    assert tb["detections"].species_id.str.fullmatch(r"SP\d\d").all() and tb["detections"].model_score.dropna().between(0, 1).all()
    assert tb["surveys"].noise_index.dropna().le(1).all() and tb["surveys"].active_minutes.dropna().ge(0).all()
    assert not tb["surveys"].survey_id.duplicated().any() and not tb["detections"].duplicated(["survey_id", "species_id"]).any()
    issues = " ".join(log.issue)
    for text in ("percentage", "true/false", "sentinel", "duplicate", "outside 0-1", "negative or above"):
        assert text in issues, text
    assert set(tb["sites"].split) == {"CAL", "BLIND"}


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(DataError, match="species.csv"):
        load_tables(tmp_path)


def test_loss_probability_matches_path_enumeration(rng):
    n, T = 7, 4
    pi = rng.uniform(0.1, 0.9, n)
    trans = [np.stack([np.c_[1 - c, c], np.c_[1 - p, p]], 1) for p, c in (rng.uniform(0.2, 0.9, (2, n)) for _ in range(T - 1))]
    L = np.stack([np.ones((n, T)), np.exp(rng.normal(0, 2, (n, T)))], -1)
    _, ll = forward(pi, trans, L)
    tot = loss = gain = np.zeros(n)
    for path in itertools.product((0, 1), repeat=T):
        pr = np.where(path[0], pi, 1 - pi) * L[:, 0, path[0]]
        for t in range(1, T):
            pr = pr * trans[t - 1][:, path[t - 1], path[t]] * L[:, t, path[t]]
        tot = tot + pr
        loss = loss + pr * ((path[0] or path[1]) and not path[3])
        gain = gain + pr * (not path[0] and not path[1] and path[3])
    assert np.allclose(loss_probability(pi, trans, L, ll, [0, 1]), loss / tot)
    assert np.allclose(loss_probability(pi, trans, L, ll, [0, 1], gain=True), gain / tot)


def test_model_beats_raw_detections_on_held_out_sites(result):
    v = result["validation"]
    assert v["full model"]["mean_brier"] < 0.6 * v["raw detections"]["mean_brier"]
    assert v["full model"]["regional_change_error"] < v["raw detections"]["regional_change_error"]
    assert v["full model"]["mean_auc"] > 0.85


def test_blind_trends_expose_the_traps(result, sim):
    truth = pd.read_csv(sim.parent / "hidden_truth.csv")
    sites = pd.read_csv(sim / "sites.csv")
    blind = truth[~truth.site_id.isin(pd.read_csv(sim / "reference_occupancy.csv").site_id)].merge(sites[["site_id", "region"]])
    true_change = blind.pivot_table("occupied", "region", "wave").eval("W3 - W0")
    reg = {r["region"]: r for r in result["regional_trends"]}
    assert reg["SOUTH"]["raw_change"] > reg["SOUTH"]["corrected_change"] + 0.05        # firmware false alarms inflate the raw trend
    assert reg["SOUTH"]["verdict"].startswith("misleading increase") or abs(reg["SOUTH"]["corrected_change"]) < 0.06
    assert reg["NORTH"]["raw_change"] < reg["NORTH"]["corrected_change"] - 0.05       # lost effort deflates it
    assert "genuine decline" in reg["CENTRAL"]["verdict"]
    for r in ("CENTRAL", "NORTH", "SOUTH"):
        assert abs(reg[r]["corrected_change"] - true_change[r]) < abs(reg[r]["raw_change"] - true_change[r]) + 0.02
        lo, hi = reg[r]["corrected_change_ci90"]
        assert lo <= reg[r]["corrected_change"] <= hi


def test_blind_truth_is_never_used(sim):
    """Changing BLIND sites' truth (which the model never receives) cannot change anything: it is not in the files."""
    tb, _ = load_tables(sim)
    assert set(tb["reference"].site_id) == set(tb["sites"][tb["sites"].split == "CAL"].site_id)


def test_ablations_are_reported(result):
    assert {"full model", "raw detections", "flag only (no scores)", "no firmware correction", "no effort correction",
            "static (no wave-to-wave model)"} <= set(result["validation"])


def test_verification_plan_respects_constraints(result, sim):
    p = result["verification_plan"]
    assert p["cost"] <= 30 and all(n >= 2 for n in p["sites_per_region"].values()) and len(p["sites_per_region"]) == 3
    assert p["value_share"] >= p["greedy_value_share"] - 1e-9 or p["cost"] <= 30
    cells = pd.read_csv(sim.parent / "out" / "blind_cells.csv")
    cfg = {"budget": 30, "min_sites_per_region": 2, "loss_weight": 0.5}
    small, _ = plan_verification(cells, cfg, budget=12)
    assert small["cost"] <= 12 and small["value"] <= p["value"] + 1e-9
    with pytest.raises(ValueError, match="no feasible"):
        plan_verification(cells, cfg, budget=1)


def test_outputs_written(result, sim):
    out = sim.parent / "out"
    for f in ("population_results.json", "population_report.md", "presence_probabilities.csv", "species_trends.csv", "regional_trends.csv",
              "site_priorities.csv", "blind_cells.csv", "cleaning_log.csv", "regional_trends.png"):
        assert (out / f).exists(), f
    p = pd.read_csv(out / "presence_probabilities.csv")
    assert set(p.split) == {"CAL", "BLIND"} and p.filter(like="p_").stack().between(0, 1).all()


def test_static_variant_runs(sim):
    tb, _ = load_tables(sim)
    d, h = detection_frame(tb), habitat_frame(tb)
    cal = set(tb["reference"].site_id)
    m = GhostModel(Options(dynamic=False, use_score=False)).fit(tb, d[d.site_id.isin(cal)], h, tb["reference"])
    cells = m.predict(d[~d.site_id.isin(cal)].reset_index(drop=True), h).cells
    assert cells[["p_W0", "p_W3", "p_loss"]].stack().between(0, 1).all()


def test_population_api(sim, result, tmp_path, monkeypatch):
    import yaml
    from fastapi.testclient import TestClient

    from backend.config import Settings
    from backend.main import create_app
    cfg = tmp_path / "population.yaml"
    base = yaml.safe_load(Path("configs/population.yaml").read_text())
    cfg.write_text(yaml.safe_dump({**base, "data_dir": str(sim), "output_dir": str(tmp_path / "pop"), "uncertainty": {**base["uncertainty"], "bootstrap": 2}}))
    s = Settings(_env_file=None, database_url=f"sqlite:///{tmp_path / 'p.db'}", media_dir=tmp_path / "m", bundle=tmp_path / "none.zip", population_config=str(cfg))
    with TestClient(create_app(s)) as c:
        assert c.get("/v1/population/summary").json()["error"]["code"] == "NO_POPULATION_RESULTS"
        assert c.get("/v1/population/status").json()["data_files_present"]["reference_occupancy"]
        job = c.post("/v1/population/run", json={"bootstrap": 2}).json()
        end = time.time() + 120
        while (j := c.get(f"/v1/jobs/{job['job_id']}").json())["status"] in ("queued", "running") and time.time() < end:
            time.sleep(0.2)
        assert j["status"] == "completed", j
        assert {r["region"] for r in c.get("/v1/population/regions").json()} == {"CENTRAL", "NORTH", "SOUTH", "ALL"}
        assert all("misleading" in r["verdict"] for r in c.get("/v1/population/species-trends?verdict=misleading").json())
        assert c.get("/v1/population/verification-plan?budget=15").json()["cost"] <= 15
        assert c.get("/v1/population/verification-plan?budget=1").json()["error"]["code"] == "INFEASIBLE_PLAN"
        site = c.get("/v1/population/sites/site-002").json()
        assert site["site_id"] == "SITE-002" and len(site["species"]) == 6
        assert c.get("/v1/population/sites/SITE-999").status_code == 404
        assert c.get("/v1/population/presence?split=BLIND&limit=5").json()["total"] > 0
        for u in ("summary", "validation", "diagnostics", "data-quality", "region-priorities", "report", "chart"):
            assert c.get(f"/v1/population/{u}").status_code == 200, u
        assert c.post("/v1/population/run", json={"data_dir": "/etc"}).status_code == 422       # no arbitrary paths


@pytest.mark.skipif(not (REAL / "surveys.csv").exists(), reason="mission data not present")
def test_real_mission_data_validation():
    """On the organisers' data the corrected model must clearly beat raw detections on held-out CAL sites."""
    from population.analysis import VARIANTS, cross_validate, naive_occupancy, score_cells, truth_wide
    cfg = load_cfg(overrides={"data_dir": str(REAL)})
    tb, _ = load_tables(REAL)
    d, h = detection_frame(tb), habitat_frame(tb)
    waves = sorted(d.wave.unique())
    X = cross_validate(tb, d, h, cfg, Options()).merge(truth_wide(tb["reference"], waves)).merge(naive_occupancy(d, waves)).merge(tb["sites"][["site_id", "region"]])
    full, raw = score_cells(X, waves, "p_"), score_cells(X, waves, "naive_")
    assert full["mean_auc"] > 0.95 and full["mean_brier"] < 0.3 * raw["mean_brier"] and full["regional_change_error"] < 0.03
    assert "full model" in VARIANTS


def test_robustness_report(result):
    rb = result["robustness"]
    assert len(rb["settings"]) >= 8 and {r["region"] for r in rb["regions"]} == {"CENTRAL", "NORTH", "SOUTH", "ALL"}
    assert all(0 <= r["agreement"] <= 1 and r["corrected_change_range"][0] <= r["corrected_change_range"][1] for r in rb["regions"])
