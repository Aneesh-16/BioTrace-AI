import numpy as np
import pandas as pd
import pytest

from common.schema import season_for, to_manifest
from data_validation.duplicates import near_duplicate_audio, near_duplicate_images
from data_validation.integrity import inspect_media
from preprocessing.integration import occurrence_reference, paired_events, spatiotemporal_links
from preprocessing.splits import PARTS, assert_no_leakage, assign_groups
from training.targets import noise_targets, presence_targets, species_targets


def status(trained, media_id):
    r = trained["manifest"].set_index("media_id").loc[media_id]
    return r["validation_status"], list(r["validation_reasons"])


def test_faulty_files_are_caught(trained):
    assert status(trained, "silent") == ("REJECTED", ["recording is silent"])
    assert status(trained, "corrupt")[0] == "REJECTED"
    assert status(trained, "duplicate")[0] == "REJECTED" and "exact duplicate" in status(trained, "duplicate")[1][0]
    assert status(trained, "no_license") == ("QUARANTINE_FOR_REVIEW", ["license missing"])


def test_unfamiliar_recordings_are_kept_for_discovery(trained):
    m = trained["manifest"]
    u = m[m["media_id"].str.startswith("u_")]
    assert (u["validation_status"] == "ACCEPTED").all() and (u["split"] == "discovery").all()


def test_validation_outputs_exist(trained):
    d = trained["root"] / "data/manifests"
    for f in ("dataset_audit.json", "dataset_quality_report.csv", "validated_manifest.parquet", "rejected_samples.csv", "manual_review_samples.csv",
              "dataset_provenance.json", "split_manifest.parquet"):
        assert (d / f).exists(), f


def test_extension_must_match_content(tmp_path, cfg):
    p = tmp_path / "a.wav"
    p.write_bytes(b"\x89PNG" + b"0" * 100)
    assert "does not match" in inspect_media(str(p), "audio", cfg)["error"]
    assert inspect_media(str(tmp_path / "none.wav"), "audio", cfg)["error"] == "file missing"


def test_split_is_leakage_free(trained):
    m = trained["manifest"]
    assert_no_leakage(m)
    used = m[m["split"].isin(PARTS + ("unknown_dev", "unknown_test"))]
    assert used.groupby("event_id")["split"].nunique().max() == 1        # audio and image of one event stay together
    known = set(m[m["split"].isin(PARTS)]["species_id"].dropna())
    dev, test = (set(m[m["split"] == s]["species_id"]) for s in ("unknown_dev", "unknown_test"))
    assert dev and test and not known & (dev | test) and not dev & test


@pytest.mark.parametrize("column", ["group_id", "species_id"])
def test_leakage_assertion_fires(trained, column):
    m = trained["manifest"].copy()
    if column == "group_id":
        a, b = m.index[m["split"] == "train"][0], m.index[m["split"] == "test"][0]
        m.loc[b, "group_id"] = m.loc[a, "group_id"]
    else:
        m.loc[m.index[m["split"] == "train"][0], "species_id"] = m[m["split"] == "unknown_test"]["species_id"].iloc[0]
    with pytest.raises(AssertionError, match="leakage"):
        assert_no_leakage(m)


def test_grouping_joins_bursts_duplicates_and_events():
    df = to_manifest([{"source": "s", "sensor_id": "cam", "timestamp": "2024-01-01 10:00"}, {"source": "s", "sensor_id": "cam", "timestamp": "2024-01-01 10:10"},
                      {"source": "s", "sensor_id": "cam", "timestamp": "2024-01-02 10:00"}, {"source": "s", "event_id": "e"}, {"source": "t", "event_id": "e"},
                      {"source": "s"}])
    g = assign_groups(df, [(2, 5)]).tolist()
    assert g[0] == g[1] != g[2] and g[3] == g[4] and g[2] == g[5]


def test_near_duplicates(rng):
    assert near_duplicate_images([0b1111, 0b1110, 0xFFFF0000, None]) == [(0, 1)]
    a = rng.normal(size=100)
    a /= np.linalg.norm(a)
    assert near_duplicate_audio([a, a * 1.0, -a, None], [5, 5, 5, None]) == [(0, 1)]


def rows(**kw):
    base = {"species_id": None, "noise_label": None, "biological_label": None, "label_completeness": "complete", "additional_species_ids": []}
    return pd.DataFrame([{**base, **kw}])


def test_missing_labels_are_masked_not_negative():
    Y, M = species_targets(rows(species_id="a", label_completeness="primary_only", additional_species_ids=["b"]), ["a", "b", "c"], 0.5)
    assert Y.tolist() == [[1, 0, 0]] and M.tolist() == [[1, 0, 0.5]]      # listed background species: masked; unlisted: weak negative
    assert species_targets(rows(), ["a"], 0.5)[1].sum() == 0              # unlabelled file gives no supervision
    assert species_targets(rows(noise_label="rain"), ["a"], 0.5)[1].sum() == 1
    assert species_targets(rows(species_id="a", mixed_species_id="b"), ["a", "b"], 0.5)[0].tolist() == [[1, 1]]
    assert presence_targets(rows())[1].sum() == 0 and presence_targets(rows(biological_label=True))[0].sum() == 1
    Y, M = noise_targets(rows(species_id="a", label_completeness="primary_only"), ["rain"], 0.5)
    assert Y.sum() == 0 and M.sum() == 0.5


def test_pairs_need_an_event_and_never_a_shared_species():
    m = to_manifest([{"modality": "audio", "species_id": "a", "event_id": "1"}, {"modality": "image", "species_id": "a", "event_id": "2"}])
    assert paired_events(m) == []
    m.loc[1, "event_id"] = "1"
    assert len(paired_events(m)) == 1


def test_spatiotemporal_links_need_coordinates_and_time():
    a = pd.DataFrame({"latitude": [11.0, None], "longitude": [76.0, None], "timestamp": ["2024-01-01", "2024-01-01"]})
    b = pd.DataFrame({"latitude": [11.001, 12.0], "longitude": [76.0, 76.0], "timestamp": ["2024-01-01T05:00", "2024-01-01"]})
    assert spatiotemporal_links(a, b, 2, 48) == [(0, 0)]


def test_occurrence_reference_excludes_evaluation_observations(tmp_path):
    m = to_manifest([{"species_id": "a", "latitude": 11.0, "longitude": 76.0, "split": "train"}, {"species_id": "a", "latitude": 12.0, "longitude": 77.0, "split": "test"}])
    pd.DataFrame({"species_id": ["a", "a"], "latitude": [12.0, 13.0], "longitude": [77.0, 78.0]}).to_parquet(tmp_path / "g.parquet")
    assert sorted(occurrence_reference(m, tmp_path / "g.parquet")["latitude"]) == [11.0, 13.0]


def test_seasons():
    assert season_for("2024-07-01", 11.4, 76.7) == "monsoon" and season_for("2024-07-01", -30, 25) == "winter"
    assert season_for(None, 11, 76) is None and season_for("2024-07-01") is None
