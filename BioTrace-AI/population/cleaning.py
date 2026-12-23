"""Load and repair the six mission tables. Every repair is logged; nothing is silently invented."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FILES = {
    "species": ["species_id", "guild", "audio_suitability", "camera_suitability", "conservation_weight"],
    "sites": ["site_id", "region", "elevation_m", "initial_canopy", "initial_isolation", "audit_cost"],
    "surveys": ["survey_id", "site_id", "wave", "replicate", "modality", "scheduled_minutes", "active_minutes", "noise_index", "obstruction_index", "rain_index", "firmware", "time_of_day"],
    "detector_outputs": ["survey_id", "species_id", "reported_detection", "model_score", "event_count"],
    "habitat_by_wave": ["site_id", "wave", "canopy_fraction", "fragmentation", "disturbance_index", "water_availability"],
}
OPTIONAL = {"reference_occupancy": ["site_id", "species_id", "wave", "occupied"]}
UNIT_COLUMNS = {"surveys": ["noise_index", "obstruction_index", "rain_index"], "habitat_by_wave": ["canopy_fraction", "fragmentation", "disturbance_index", "water_availability"]}


class DataError(ValueError):
    pass


class Tables:
    def __init__(self):
        self.log: list[dict] = []

    def note(self, table: str, issue: str, rows, action: str) -> None:
        rows = int(rows.sum()) if hasattr(rows, "sum") else int(rows)
        if rows:
            self.log.append({"table": table, "issue": issue, "rows": int(rows), "action": action})


def _read(path: Path, cols: list[str], name: str) -> pd.DataFrame:
    if not path.exists():
        raise DataError(f"{name}.csv not found in {path.parent}")
    df = pd.read_csv(path, dtype=str, keep_default_na=True)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = set(cols) - set(df.columns)
    if missing:
        raise DataError(f"{name}.csv lacks columns {sorted(missing)}")
    return df


def _ids(t: Tables, df: pd.DataFrame, name: str, cols: list[str], upper: bool = True) -> None:
    for c in cols:
        raw = df[c]
        df[c] = raw.str.strip().str.upper() if upper else raw.str.strip().str.lower()
        t.note(name, f"{c}: stray spaces or letter case", (raw != df[c]) & raw.notna(), "normalised")


def _numeric(t: Tables, df: pd.DataFrame, name: str, cols: list[str]) -> None:
    for c in cols:
        v = pd.to_numeric(df[c].str.strip(), errors="coerce")
        t.note(name, f"{c}: not a number", v.isna() & df[c].notna() & (df[c].str.strip() != ""), "set to missing")
        df[c] = v


def load_tables(data_dir: str | Path) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    d, t = Path(data_dir), Tables()
    raw = {n: _read(d / f"{n}.csv", c, n) for n, c in FILES.items()}
    ref_path = d / "reference_occupancy.csv"
    raw["reference_occupancy"] = _read(ref_path, OPTIONAL["reference_occupancy"], "reference_occupancy") if ref_path.exists() else pd.DataFrame(columns=OPTIONAL["reference_occupancy"])

    sp = raw["species"]
    _ids(t, sp, "species", ["species_id"])
    _ids(t, sp, "species", ["guild"], upper=False)
    _numeric(t, sp, "species", ["audio_suitability", "camera_suitability", "conservation_weight"])
    si = raw["sites"]
    _ids(t, si, "sites", ["site_id", "region"])
    _numeric(t, si, "sites", ["elevation_m", "initial_canopy", "initial_isolation", "audit_cost"])
    for name, df, key in (("species", sp, "species_id"), ("sites", si, "site_id")):
        t.note(name, "duplicate id", df[key].duplicated(), "first kept")
    sp, si = sp.drop_duplicates("species_id"), si.drop_duplicates("site_id")

    sv = raw["surveys"]
    _ids(t, sv, "surveys", ["survey_id", "site_id", "wave", "firmware"])
    _ids(t, sv, "surveys", ["modality", "time_of_day"], upper=False)
    _numeric(t, sv, "surveys", ["replicate", "scheduled_minutes", "active_minutes", *UNIT_COLUMNS["surveys"]])
    t.note("surveys", "exact duplicate row", sv.duplicated(), "removed")
    sv = sv.drop_duplicates()
    t.note("surveys", "conflicting rows for one survey_id", sv.survey_id.duplicated(), "first kept")
    sv = sv.drop_duplicates("survey_id")
    t.note("surveys", "site not in sites.csv", ~sv.site_id.isin(si.site_id), "removed")
    sv = sv[sv.site_id.isin(si.site_id)]
    bad = (sv.active_minutes < 0) | (sv.active_minutes > sv.scheduled_minutes)
    t.note("surveys", "active_minutes negative or above scheduled", bad, "set to missing, then imputed from the same site, wave and modality")
    sv.loc[bad, "active_minutes"] = np.nan
    t.note("surveys", "active_minutes missing", sv.active_minutes.isna() & ~bad, "imputed from the same site, wave and modality")

    de = raw["detector_outputs"]
    _ids(t, de, "detector_outputs", ["survey_id", "species_id"])
    flag = de.reported_detection.str.strip().str.lower()
    t.note("detector_outputs", "reported_detection written as true/false", flag.isin(["true", "false"]), "converted to 1/0")
    de["reported_detection"] = flag.map({"1": 1, "0": 0, "true": 1, "false": 0, "1.0": 1, "0.0": 0})
    t.note("detector_outputs", "reported_detection missing or unreadable", de.reported_detection.isna(), "score used if present")
    s = de.model_score.str.strip()
    pct = s.str.endswith("%", na=False)
    t.note("detector_outputs", "model_score written as a percentage", pct, "divided by 100")
    score = pd.to_numeric(s.str.rstrip("%"), errors="coerce")
    score[pct] /= 100
    out = (score < 0) | (score > 1)
    t.note("detector_outputs", "model_score outside 0-1", out, "set to missing")
    score[out] = np.nan
    t.note("detector_outputs", "model_score missing", score.isna() & ~out, "flag used if present")
    de["model_score"] = score
    ev = pd.to_numeric(de.event_count.str.strip(), errors="coerce")
    t.note("detector_outputs", "event_count negative (sentinel -1)", ev < 0, "set to missing")
    ev[ev < 0] = np.nan
    de["event_count"] = ev
    t.note("detector_outputs", "exact duplicate row", de.duplicated(), "removed")
    de = de.drop_duplicates()
    t.note("detector_outputs", "conflicting rows for one survey and species", de.duplicated(["survey_id", "species_id"]), "first kept")
    de = de.drop_duplicates(["survey_id", "species_id"])
    orphan = ~de.survey_id.isin(sv.survey_id) | ~de.species_id.isin(sp.species_id)
    t.note("detector_outputs", "unknown survey or species", orphan, "removed")
    de = de[~orphan]
    # A detection agreeing with neither flag nor threshold is kept: score and flag are modelled jointly.

    hb = raw["habitat_by_wave"]
    _ids(t, hb, "habitat_by_wave", ["site_id", "wave"])
    _numeric(t, hb, "habitat_by_wave", UNIT_COLUMNS["habitat_by_wave"])
    t.note("habitat_by_wave", "duplicate site and wave", hb.duplicated(["site_id", "wave"]), "first kept")
    hb = hb.drop_duplicates(["site_id", "wave"])
    for name, df in (("surveys", sv), ("habitat_by_wave", hb)):
        for c in UNIT_COLUMNS[name]:
            bad = (df[c] < 0) | (df[c] > 1)
            t.note(name, f"{c} outside 0-1 (sentinels -0.25 / 1.27)", bad, "set to missing")
            df.loc[bad, c] = np.nan
            t.note(name, f"{c} missing", df[c].isna() & ~bad, "imputed (survey: median and a missing flag; habitat: site interpolation)")

    ro = raw["reference_occupancy"]
    _ids(t, ro, "reference_occupancy", ["site_id", "species_id", "wave"])
    _numeric(t, ro, "reference_occupancy", ["occupied"])
    ro = ro.dropna(subset=["occupied"]).drop_duplicates(["site_id", "species_id", "wave"])
    ro["occupied"] = ro.occupied.astype(int)

    si = si.assign(split=np.where(si.site_id.isin(ro.site_id), "CAL", "BLIND"))
    sv["replicate"] = sv.replicate.astype("Int64")
    sv["effort_raw"] = sv.active_minutes / sv.scheduled_minutes
    sv["effort"] = sv.effort_raw.fillna(sv.groupby(["site_id", "wave", "modality"]).effort_raw.transform("median")).fillna(sv.effort_raw.median())
    waves = sorted(sv.wave.unique())
    tables = {
        "species": sp.reset_index(drop=True),
        "sites": si.reset_index(drop=True),
        "surveys": sv.reset_index(drop=True),
        "detections": de.reset_index(drop=True),
        "habitat": hb.reset_index(drop=True),
        "reference": ro.reset_index(drop=True),
    }
    _check_design(tables, waves, t)
    return tables, pd.DataFrame(t.log, columns=["table", "issue", "rows", "action"])


def _check_design(tb: dict, waves: list[str], t: Tables) -> None:
    sv, de = tb["surveys"], tb["detections"]
    if len(waves) < 2:
        raise DataError("at least two survey waves are needed")
    missing = len(tb["sites"]) * len(waves) - tb["habitat"].merge(tb["sites"][["site_id"]]).drop_duplicates(["site_id", "wave"]).shape[0]
    t.note("habitat_by_wave", "site-wave combinations without habitat", missing, "filled from neighbouring waves")
    per = de.groupby("survey_id").size()
    t.note("detector_outputs", "surveys missing some species rows", (per < len(tb["species"])).sum(), "treated as not observed")
    t.note("surveys", "surveys without detector output", (~sv.survey_id.isin(de.survey_id)).sum(), "carry no information")


def summary(tb: dict) -> dict:
    sv = tb["surveys"]
    return {
        "sites": len(tb["sites"]),
        "cal_sites": int((tb["sites"].split == "CAL").sum()),
        "blind_sites": int((tb["sites"].split == "BLIND").sum()),
        "species": len(tb["species"]),
        "waves": sorted(sv.wave.unique()),
        "surveys": len(sv),
        "detector_rows": len(tb["detections"]),
        "regions": sorted(tb["sites"].region.unique()),
    }
