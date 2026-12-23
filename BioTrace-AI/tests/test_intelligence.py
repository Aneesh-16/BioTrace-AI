import pickle

import numpy as np
import pandas as pd
import pytest
import torch

from common.schema import Decision
from intelligence.clustering import assign_to_cluster, build_clusters, cross_modal_links, hdbscan_labels
from intelligence.ecological_engine import EcologicalEngine
from intelligence.fusion import ecological_adjustment, fuse
from intelligence.heads import Calibrator, KNNHead, LinearHead, MLPHead, load_head, pool_logits, predict_logits, save_head
from intelligence.open_set import Evidence, HybridOpenSet, decide, l2, select_thresholds
from intelligence.priority import discovery_priority, recurrence_score
from intelligence.visual_detector import postprocess, presence_from_detector
from preprocessing.ecological import build_context

T = {"accept_confidence": 0.5, "min_presence": 0.5, "min_quality": 0.25, "min_noise": 0.5, "conflict_confidence": 0.9, "known_max": 0.4, "unknown_min": 0.7}


@pytest.mark.parametrize("kw,expected", [
    (dict(quality=0.8, confidence=0.9, novelty=0.2, presence=0.9), Decision.KNOWN),
    (dict(quality=0.8, confidence=0.2, novelty=0.9, presence=0.9), Decision.UNKNOWN),
    (dict(quality=0.8, confidence=0.1, novelty=0.3, presence=0.9), Decision.AMBIGUOUS),        # low confidence alone is not "unknown"
    (dict(quality=0.8, confidence=0.2, novelty=0.9, presence=0.1, noise=0.9), Decision.NOISE),
    (dict(quality=0.8, confidence=0.2, novelty=0.9, presence=0.1, noise=0.1), Decision.AMBIGUOUS),
    (dict(quality=0.1, confidence=0.9, novelty=0.1, presence=0.9), Decision.AMBIGUOUS),
    (dict(quality=0.8, confidence=0.95, novelty=0.9, presence=0.9), Decision.AMBIGUOUS),       # classifier and distance disagree
    (dict(quality=0.8, confidence=0.2, novelty=0.9, presence=None), Decision.AMBIGUOUS),       # presence never assessed
    (dict(quality=0.8, confidence=0.9, novelty=0.55, presence=0.9), Decision.AMBIGUOUS),
])
def test_decision_policy(kw, expected):
    decision, reasons = decide(Evidence(**kw), T)
    assert decision is expected and reasons


def blobs(rng, centres, n=20, s=0.15):
    return np.concatenate([c + s * rng.normal(size=(n, len(c))) for c in centres]), np.repeat(np.arange(len(centres)), n)


@pytest.mark.parametrize("space", ["raw", "whitened"])
def test_open_set_separates_unseen_class(rng, space):
    C = np.eye(8) * 3
    E, y = blobs(rng, C[:3])
    o = HybridOpenSet(5).fit(E, y, np.array([f"g{i // 2}" for i in range(60)]), np.arange(60).astype(str), ["a", "b", "c"], space=space)
    K, U = blobs(rng, C[:3])[0], blobs(rng, C[5:6])[0]
    o.fit_scaling(o.raw_components(K, np.full(60, 0.9)))
    o.weights = {"confidence": 0.0, "prototype": 0.5, "knn": 0.5}
    assert o.score(K, np.full(60, 0.9))["novelty"].mean() < 0.4 < o.score(U, np.full(20, 0.9))["novelty"].min()
    idx, dist = o.neighbours(K[:3])
    assert all(len(set(o.ref_groups[i])) == 5 for i in idx) and (np.diff(dist) >= -1e-9).all()      # independent groups, sorted
    assert o.nearest_references(K[:1])[0]["species_id"] == "a"


def test_threshold_selection():
    t = select_thresholds(np.linspace(0, 0.5, 100), np.linspace(0.6, 1, 50))
    assert t["known_max"] <= t["unknown_min"] and 0.4 < t["unknown_min"] < 0.61
    assert "untested" in select_thresholds(np.linspace(0, 0.5, 100), None)["basis"]


@pytest.mark.parametrize("cls", [LinearHead, MLPHead, KNNHead])
def test_head_roundtrip(tmp_path, rng, cls):
    h = cls(6, 3, n_refs=10)
    if cls is KNNHead:
        with torch.no_grad():
            h.refs.copy_(torch.as_tensor(l2(rng.normal(size=(10, 6)))))
            h.labels[:, 0] = 1
    E = rng.normal(size=(5, 6)).astype(np.float32)
    save_head(h, tmp_path / "h.pt", classes=["a", "b", "c"])
    again, meta = load_head(tmp_path / "h.pt")
    assert np.allclose(predict_logits(h, E), predict_logits(again, E)) and meta["classes"] == ["a", "b", "c"]


def test_unsafe_checkpoint_is_refused(tmp_path):
    class Evil:
        def __reduce__(self):
            return (print, ("executed",))
    torch.save({"arch": Evil()}, tmp_path / "e.pt")
    with pytest.raises(pickle.UnpicklingError):
        load_head(tmp_path / "e.pt")


def test_pooling_lets_one_window_carry_a_recording():
    z = np.array([[-8.0, 1], [6, 1], [-8, 1]], np.float32)
    p = pool_logits(z)[0]
    assert p[0] > 4 and p[1] == pytest.approx(1)
    assert pool_logits(z, np.array([0, 1, 1])).shape == (2, 2)


def test_calibration_reduces_overconfidence(rng):
    p = rng.uniform(0.2, 0.8, 4000)
    Y = (rng.random(4000) < p).astype(float)[:, None]
    z = (np.log(p / (1 - p)) * 4)[:, None]
    c = Calibrator("sigmoid").fit(z, Y)
    assert c.fitted and abs(c.a - 0.25) < 0.05
    assert not Calibrator("sigmoid").fit(z[:5], Y[:5]).fitted
    assert Calibrator("softmax")(np.array([[1.0, 2, 3]])).sum() == pytest.approx(1)


def subject(sp, decision="KNOWN_SPECIES", m="audio"):
    return {"species_id": sp, "decision": decision, "modality": m}


CFG = {"association_reliability": {"verified_event": 1.0, "spatiotemporal": 0.7, "unverified": 0.0}, "ecology_max_adjustment": 0.15}


def mods(a="x", b="x"):
    return {"audio": {"species": {"x": 0.9, "y": 0.1}, "quality": 0.5, "reliability": 0.8, "subjects": [subject(a)]},
            "image": {"species": {"x": 0.5, "z": 0.3}, "quality": 1.0, "reliability": 0.8, "subjects": [subject(b)]}}


def test_fusion_formula():
    f = fuse(mods(), "verified_event", CFG)
    assert f["applied"] and f["fused_species"][0]["score"] == pytest.approx((0.4 * 0.9 + 0.8 * 0.5) / 1.2, abs=1e-3)
    assert [r["species_id"] for r in f["fused_species"]] == ["x"] and f["corroborated_species"] == ["x"]       # shared labels only


def test_conflicts_keep_both_predictions():
    f = fuse(mods("bird", "deer"), "verified_event", CFG)
    assert not f["applied"] and f["conflicts"][0]["species"] == {"audio": ["bird"], "image": ["deer"]}


def test_missing_modality_and_unverified_association():
    f = fuse({"audio": mods()["audio"]}, "verified_event", CFG)
    assert not f["applied"] and f["missing_modalities"] == ["image"] and f["weights"]["audio"] > 0
    assert not fuse(mods(), "unverified", CFG)["applied"]


def test_ecology_is_bounded_and_neutral_when_missing():
    assert ecological_adjustment(0.6, None, 0.15, True) == 0.6 and ecological_adjustment(0.6, 0.0, 0.15, False) == 0.6
    assert ecological_adjustment(0.6, 0.0, 0.15, True) == pytest.approx(0.51) and ecological_adjustment(0.95, 1.0, 0.15, True) == 1.0


def test_ecological_engine(cfg, rng):
    ref = pd.DataFrame({"species_id": "a", "latitude": rng.normal(11, 0.2, 60), "longitude": rng.normal(76, 0.2, 60), "month": rng.integers(5, 8, 60),
                        "habitat": "forest", "elevation": rng.normal(1000, 50, 60), "temperature": np.nan, "humidity": np.nan, "reference": "r", "source": "s"})
    e = EcologicalEngine(ref, cfg.ecology)
    near = e.assess("a", build_context({"latitude": 11, "longitude": 76, "timestamp": "2024-06-01", "habitat": "Forest", "elevation": 1000}))
    far = e.assess("a", build_context({"latitude": 45, "longitude": 10, "timestamp": "2024-12-01"}))
    assert near["plausibility"] > 0.8 and near["supporting_references"] and far["ecological_unusualness"] > 0.8
    assert far["plausibility"] > 0 and far["flags"]                                   # unusual, but never impossible
    assert near["temperature_plausibility"] is None and "temperature_plausibility" in near["missing"]
    assert e.assess("unknown species", build_context({}))["plausibility"] is None


def test_priority_formula_and_renormalisation(cfg):
    p = discovery_priority(dict(novelty=1, recurrence=0.5, quality=0.5, multimodal=1, ecological=0), cfg.priority)
    assert p["score"] == pytest.approx(100 * (0.35 + 0.125 + 0.10 + 0.10)) and p["band"] == "High"
    q = discovery_priority(dict(novelty=0.8, recurrence=0, quality=0.8, multimodal=None, ecological=None), cfg.priority)
    assert q["score"] == pytest.approx(100 * (0.35 * 0.8 + 0.2 * 0.8) / 0.8) and q["missing_components"] == ["multimodal", "ecological"]
    assert sum(c["effective_weight"] for c in q["components"].values()) == pytest.approx(1, abs=1e-3)
    assert "not the probability" in p["note"] and recurrence_score(1) == 0 and recurrence_score(50) == 1
    with pytest.raises(ValueError):
        discovery_priority({"novelty": 1.5}, cfg.priority)


def items(n, **kw):
    return pd.DataFrame({"item_id": [f"i{i}" for i in range(n)], "event_id": [f"e{i // 2}" for i in range(n)], "site_id": [f"s{i % 3}" for i in range(n)],
                         "latitude": None, "longitude": None, "timestamp": "2024-01-01", "novelty": 0.9, "quality": 0.8, "noise_score": 0.1,
                         "closest_species_id": "a", "habitat": "forest", **kw})


def test_clustering_finds_recurring_patterns_and_keeps_outliers(cfg, rng):
    E = np.concatenate([blobs(rng, np.eye(16)[:2] * 4, 12)[0], rng.normal(size=(3, 16)) * 3])
    clusters, labels = build_clusters(items(27), E, "audio", cfg.discovery)
    assert len(clusters) == 2 and len(set(labels[:12])) == 1 and len(labels) == 27
    c = clusters[0]
    assert c["independent_events"] == 6 and c["size"] == 12 and c["locations"] == 3 and c["artefact_risk"] == "low"
    assert assign_to_cluster(E[0], clusters, "audio")["cluster_id"] in {x["cluster_id"] for x in clusters}
    assert assign_to_cluster(E[0], clusters, "image") is None and assign_to_cluster(-E[0], clusters, "audio") is None


def test_single_cluster_and_random_points(cfg, rng):
    assert (hdbscan_labels(blobs(rng, np.eye(16)[:1] * 4, 10)[0], cfg.discovery)[0] >= 0).sum() >= 5
    assert (hdbscan_labels(rng.normal(size=(3, 16)), cfg.discovery)[0] == -1).all()


def test_cross_modal_links_use_events_not_embeddings(cfg):
    a = items(2).assign(cluster_id="A")
    b = items(2).assign(cluster_id="B")
    links = cross_modal_links(a, b, cfg.discovery)
    assert links[0]["shared_events"] >= 1 and "event" in links[0]["basis"]
    assert cross_modal_links(a, b.assign(event_id=None), cfg.discovery) == []


def test_detector_postprocessing(cfg):
    raw = [{"category": "1", "conf": 0.9, "bbox": [0.1, 0.1, 0.3, 0.3]}, {"category": "1", "conf": 0.8, "bbox": [0.1, 0.1, 0.3, 0.31]},
           {"category": "1", "conf": 0.7, "bbox": [0.6, 0.6, 0.3, 0.3]}, {"category": "2", "conf": 0.8, "bbox": [0, 0, 0.2, 0.5]}, {"category": "1", "conf": 0.06, "bbox": [0, 0, 0.1, 0.1]}]
    r = postprocess(raw, cfg.image, "megadetector")
    assert len(r.animals) == 2 and any("person" in w for w in r.warnings)
    empty = postprocess([], cfg.image, "megadetector")
    assert "does not prove" in empty.warnings[0] and presence_from_detector(0.2, 0.2) == pytest.approx(0.5) and presence_from_detector(None, 0.2) is None
