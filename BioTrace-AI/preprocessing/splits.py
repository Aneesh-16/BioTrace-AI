"""Leakage-free grouping, splitting and species holdout."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from common.io import get_logger, is_missing

log = get_logger(__name__)
PARTS = ("train", "validation", "calibration", "test")
UNKNOWN_PARTS = ("unknown_dev", "unknown_test")


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def assign_groups(df: pd.DataFrame, duplicate_pairs: list[tuple[int, int]] = (), by_site: bool = False,
                  session_minutes: float = 30) -> pd.Series:
    """Connected components over every relation that makes two media files non-independent."""
    n = len(df)
    uf = UnionFind(n)
    keys = ["event_id", "observation_id", "parent_media_id", "sequence_id", "file_checksum"] + (["site_id"] if by_site else [])
    for key in keys:
        first: dict = {}
        for i, (src, v) in enumerate(zip(df["source"], df[key])):
            if is_missing(v):
                continue
            k = v if key in ("file_checksum", "event_id") else (src, v)
            uf.union(first.setdefault(k, i), i)
    for a, b in duplicate_pairs:
        uf.union(a, b)
    # Camera bursts: same sensor, frames within the session window of the previous one.
    ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True, format="mixed")
    timed = df["timestamp"].astype(str).str.contains(":") & ts.notna() & df["sensor_id"].notna()
    for _, pos in pd.Series(np.flatnonzero(timed)).groupby(df["sensor_id"].to_numpy()[timed]):
        order = sorted(pos, key=lambda i: ts.iloc[i])
        for a, b in zip(order, order[1:]):
            if (ts.iloc[b] - ts.iloc[a]) <= pd.Timedelta(minutes=session_minutes):
                uf.union(a, b)
    return pd.Series([f"g{uf.find(i):07d}" for i in range(n)], index=df.index)


def _allocate(n: int, fractions: list[float]) -> list[int]:
    """Largest-remainder allocation that favours train first, then test and validation, for tiny classes."""
    raw = np.array(fractions) / sum(fractions) * n
    base = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - base))[: n - base.sum()]:
        base[i] += 1
    for i in (0, 3, 1, 2):
        if base[i] == 0 and fractions[i] > 0 and base.max() > 1:
            base[int(base.argmax())] -= 1
            base[i] += 1
    return base.tolist()


def choose_holdout(df: pd.DataFrame, cfg, rng: np.random.Generator) -> tuple[set, set]:
    species = sorted(df["species_id"].dropna().unique())
    if len(species) < cfg.min_species_for_holdout:
        log.warning("only %d species: no species held out, so unknown detection cannot be evaluated", len(species))
        return set(), set()
    n_dev = max(1, round(len(species) * cfg.unknown_dev_fraction))
    n_test = max(1, round(len(species) * cfg.unknown_test_fraction))
    counts = df.groupby("species_id")["group_id"].nunique()
    # A species with very few groups cannot support evaluation; prefer adequately sampled ones.
    eligible = [s for s in species if counts[s] >= cfg.min_groups_per_known_species]
    pool = eligible if len(eligible) >= n_dev + n_test else species
    chosen = rng.permutation(pool)[: n_dev + n_test]
    return set(chosen[:n_dev]), set(chosen[n_dev:])


def outside_kingdoms(df: pd.DataFrame, kingdoms) -> set:
    """Species whose recorded kingdom is not a target one, e.g. a plant photo returned by a name search."""
    if not kingdoms:
        return set()
    import json
    out = set()
    for sid, tax in df.dropna(subset=["species_id"]).groupby("species_id")["taxonomy"].first().items():
        if isinstance(tax, str):
            try:
                tax = json.loads(tax)
            except ValueError:
                tax = None
        kingdom = tax.get("kingdom") if isinstance(tax, dict) else None
        if kingdom and kingdom not in kingdoms:
            out.add(sid)
    return out


def stratum(g: pd.DataFrame, species: set) -> str:
    noise = g["noise_label"].dropna()
    return str(min(species)) if species else f"noise:{noise.iloc[0]}" if len(noise) else "biological"


def make_splits(df: pd.DataFrame, cfg, seed: int = 42) -> pd.DataFrame:
    """Adds `split`. Values: train/validation/calibration/test, unknown_dev/unknown_test,
    discovery (unlabelled), excluded (not safe to use)."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    usable = (df["validation_status"] == "ACCEPTED") & df["label_status"].eq("verified")
    biological = df["biological_label"].isin([True, "True", 1])
    labelled = usable & (df["species_id"].notna() | df["noise_label"].notna() | biological)
    off_target = outside_kingdoms(df, cfg.get("kingdoms"))
    dev_unknown, test_unknown = choose_holdout(df[labelled & ~df["species_id"].isin(off_target)], cfg, rng)
    # Counted per modality: a species with 100 photos but 2 recordings is not a trainable audio class.
    counts = df[labelled & df["species_id"].notna()].groupby(["modality", "species_id"])["group_id"].nunique()
    too_few = {k for k, n in counts.items() if n < cfg.min_groups_per_known_species and k[1] not in dev_unknown | test_unknown}
    withheld = dev_unknown | test_unknown

    split = pd.Series("excluded", index=df.index)
    reason = pd.Series("", index=df.index)
    licensed = ~df["validation_reasons"].map(lambda r: any("license" in x for x in r))
    discovery = df["validation_status"].ne("REJECTED") & df["species_id"].isna() & df["noise_label"].isna() & licensed & ~biological
    split[discovery] = "discovery"

    strata: dict[str, list[str]] = defaultdict(list)
    groups = df[labelled].groupby("group_id")
    fractions = [cfg[p] for p in PARTS]
    for gid, g in groups:
        species = set(g["species_id"].dropna())
        listed = species | {s for lst in g["additional_species_ids"] for s in lst}
        if species and species <= dev_unknown:
            split[g.index] = "unknown_dev"
        elif species and species <= test_unknown:
            split[g.index] = "unknown_test"
        elif listed & withheld:
            reason[g.index] = "contains a withheld species"
        elif species & off_target:
            reason[g.index] = "taxon outside the target kingdoms"
        elif {(g["modality"].iloc[0], sp) for sp in species} & too_few:
            reason[g.index] = "species has too few independent groups in this modality"
        elif cfg.respect_official_folds and g["official_fold"].notna().all() and g["official_fold"].nunique() == 1:
            fold = int(g["official_fold"].iloc[0])
            if fold <= 3:
                split[g.index] = "train"
            elif fold == 5:
                split[g.index] = "test"
            else:
                strata[f"fold4:{stratum(g, species)}"].append(gid)
        else:
            strata[stratum(g, species)].append(gid)
    index_of = {gid: g.index for gid, g in groups}
    for name in sorted(strata):
        gids = list(rng.permutation(sorted(strata[name])))
        fr = [0, cfg.validation, cfg.calibration, 0] if name.startswith("fold4:") else fractions
        start = 0
        for part, k in zip(PARTS, _allocate(len(gids), fr)):
            for gid in gids[start:start + k]:
                split[index_of[gid]] = part
            start += k
    df["split"], df["split_reason"] = split, reason
    assert_no_leakage(df)
    log.info("splits: %s", df["split"].value_counts().to_dict())
    return df


def assert_no_leakage(df: pd.DataFrame) -> None:
    """Raises if any independence rule is broken. Run on every split and again before evaluation."""
    used = df[~df["split"].isin(["excluded", "discovery"])]
    for key in ("group_id", "file_checksum", "event_id"):
        bad = used.dropna(subset=[key]).groupby(key)["split"].nunique()
        if (bad > 1).any():
            raise AssertionError(f"leakage: {int((bad > 1).sum())} {key} value(s) span several partitions")
    sp = {name: set(g["species_id"].dropna()) for name, g in used.groupby("split")}
    known = set().union(*(sp.get(p, set()) for p in PARTS))
    dev, test = sp.get("unknown_dev", set()), sp.get("unknown_test", set())
    if known & (dev | test) or dev & test:
        raise AssertionError("leakage: a withheld species also appears as known, or in both unknown partitions")
    listed = {s for lst in used[used["split"].isin(PARTS)]["additional_species_ids"] for s in lst}
    if listed & (dev | test):
        raise AssertionError("leakage: a withheld species is listed on a known-species recording")


def save_split_manifest(df: pd.DataFrame, *paths: str | Path) -> None:
    cols = ["media_id", "observation_id", "event_id", "group_id", "modality", "species_id", "noise_label", "source",
            "file_checksum", "split", "split_reason"]
    for p in paths:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        df[cols].to_parquet(p)
