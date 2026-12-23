import copy
import json
import zipfile

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from PIL import Image

from common.io import clean
from intelligence.bundle import Bundle, BundleError
from intelligence.engine import InferenceEngine
from intelligence.visual_detector import Detection, DetectionResult
from scripts.make_synthetic_fixture import SR, SPECIES, call, draw, noise, scene


def test_training_outputs(trained):
    out = trained["root"] / "out"
    for f in ("biotrace_bundle.zip", "metrics.json", "experiment_comparison.csv", "predictions.parquet", "split_manifest.parquet", "model_card.md"):
        assert (out / f).exists(), f
    assert list((out / "training_curves").glob("*.png")) and list((out / "confusion_matrices").glob("*.png"))
    assert "Synthetic software fixture" in (out / "model_card.md").read_text(encoding="utf-8")
    table = pd.read_csv(out / "experiment_comparison.csv")
    assert table.groupby("modality")["selected"].sum().eq(1).all() and {"logistic_regression", "knn", "extra_trees", "linear", "mlp"} <= set(table["model"])


def test_bundle_contents(trained):
    names = set(zipfile.ZipFile(trained["bundle"]).namelist())
    assert {"audio_classifier.pt", "visual_classifier.pt", "noise_classifier.pt", "calibration.json", "class_mapping.json", "species_prototypes.npz",
            "reference_embeddings.npz", "thresholds.json", "fusion_config.json", "external_dependencies.json", "manifest.json"} <= names
    assert not any(n.endswith((".pkl", ".joblib")) for n in names)


def test_references_come_from_training_only(trained):
    m = trained["manifest"].set_index("media_id")
    b = Bundle(trained["bundle"])
    for mod in (b.audio.m, b.image.m):
        assert set(m.loc[sorted(set(mod.open_set.ref_ids)), "split"]) == {"train"}


def test_altered_bundle_is_rejected(trained, tmp_path):
    with zipfile.ZipFile(trained["bundle"]) as z:
        z.extractall(tmp_path / "b")
    t = json.loads((tmp_path / "b/thresholds.json").read_text())
    t["audio"]["accept_confidence"] = 0.0
    (tmp_path / "b/thresholds.json").write_text(json.dumps(t))
    with pytest.raises(BundleError, match="altered"):
        Bundle(tmp_path / "b")


def test_known_species_audio(engine, trained):
    m = trained["manifest"]
    rows = m[(m["split"] == "test") & (m["modality"] == "audio") & m["species_id"].notna()]
    results = [engine.analyse(p) for p in rows["file_path"]]
    hits = [any(s["species_id"] == sp for s in r["subjects"]) for r, sp in zip(results, rows["species_id"])]
    assert np.mean(hits) >= 0.8
    assert all(0 <= s["confidence"] <= 1 and s["intervals"] for r in results for s in r["subjects"])


def test_saved_predictions_match_reloaded_engine(engine, trained):
    """The exported bundle reproduces what evaluation reported for the same files."""
    p = pd.read_parquet(trained["root"] / "out/predictions.parquet").set_index("media_id")
    m = trained["manifest"].set_index("media_id")
    for mid in p.index[:6].tolist() + p.index[-6:].tolist():
        modality, path = m.loc[mid, "modality"], m.loc[mid, "file_path"]
        r = engine.analyse(path) if modality == "audio" else engine.analyse(image_paths=[path])
        assert min(abs(s["novelty"] - p.loc[mid, "novelty"]) for s in r["subjects"]) < 1e-4
        assert p.loc[mid, "decision"] in {s["decision"] for s in r["subjects"]}


def test_noise_only_recording(engine, tmp_path, rng):
    for kind in ("synthetic_rain", "synthetic_engine"):
        sf.write(tmp_path / "n.wav", noise(kind, rng), SR)
        r = engine.analyse(tmp_path / "n.wav")
        assert r["decision"] == "ENVIRONMENTAL_NOISE" and r["subjects"][0]["priority"] is None
        assert r["audio"]["noise_labels"][0]["label"] == kind


def known_indices(engine, modality):
    return [k for k, s in enumerate(SPECIES) if f"local:{s.lower().replace(' ', '_')}" in getattr(engine.bundle, modality).m.species]


def test_overlapping_calls_return_two_species(engine, tmp_path, rng):
    a, b = known_indices(engine, "audio")[1], known_indices(engine, "audio")[-1]
    sf.write(tmp_path / "x.wav", 0.5 * call(a, rng) + 0.5 * call(b, rng), SR)
    r = engine.analyse(tmp_path / "x.wav")
    top = {s["closest_species_name"] for s in r["subjects"]}
    assert {SPECIES[a], SPECIES[b]} <= top and len(r["subjects"]) >= 2


def test_silent_recording_is_ambiguous(engine, tmp_path):
    sf.write(tmp_path / "s.wav", np.zeros(SR * 3, np.float32), SR)
    r = engine.analyse(tmp_path / "s.wav")
    assert r["decision"] == "AMBIGUOUS" and any("silent" in w for w in r["warnings"])


class TwoAnimals:
    name = "stub"

    def __init__(self, boxes):
        self.boxes = boxes

    def fingerprint(self):
        return {"name": "stub"}

    def detect(self, img):
        return DetectionResult([Detection("animal", 0.9, b) for b in self.boxes] + [Detection("person", 0.9, [0, 0, 0.1, 0.1])], "stub", True, 0.9)


def test_multiple_animals_are_separate_subjects(engine, tmp_path, rng):
    a, b = known_indices(engine, "image")[:2]
    left, box1 = draw(scene(rng), a, rng)
    right, box2 = draw(scene(rng), b, rng)
    im = Image.new("RGB", (640, 240))
    im.paste(left, (0, 0)), im.paste(right, (320, 0))
    im.save(tmp_path / "two.png")
    boxes = [[box1[0] / 2, box1[1], box1[2] / 2, box1[3]], [0.5 + box2[0] / 2, box2[1], box2[2] / 2, box2[3]]]
    e = copy.copy(engine)
    e.image = copy.copy(engine.image)
    e.image.detector = TwoAnimals(boxes)
    r = e.analyse(image_paths=[tmp_path / "two.png"])
    assert len(r["subjects"]) == 2 and sorted(s["bounding_box"][0] for s in r["subjects"]) == pytest.approx([boxes[0][0], boxes[1][0]])
    assert len(r["images"][0]["detections"]) == 3                            # the person is reported but never identified
    e.image.detector = TwoAnimals([])
    none = e.analyse(image_paths=[tmp_path / "two.png"])
    assert none["decision"] == "AMBIGUOUS" and "may be empty" in none["subjects"][0]["reasons"][0]


def test_modalities_and_context(engine, trained):
    a, i = trained["media"] / "audio/a0_1.wav", trained["media"] / "images/i0_1.png"
    meta = {"latitude": 9.0, "longitude": 75.0, "timestamp": "2025-02-10T06:00:00", "habitat": "forest", "elevation": 210}
    both = engine.analyse(a, [i], meta, "verified_event")
    assert set(both["fusion"]["weights"]) == {"audio", "image"} and both["fusion"]["association_reliability"] == 1
    assert any(s["ecology"]["plausibility"] is not None for s in both["subjects"])
    alone = engine.analyse(a)
    assert alone["fusion"]["missing_modalities"] == ["image"] and not alone["fusion"]["applied"]
    assert all(s["ecology"]["plausibility"] is None for s in alone["subjects"])
    with pytest.raises(ValueError):
        engine.analyse()
    with pytest.raises(ValueError):
        engine.analyse(a, association="same_species")


def test_unlabelled_pattern_is_discovered(trained):
    """The repeated pattern that matches no species forms a shipped candidate cluster."""
    c = Bundle(trained["bundle"]).clusters
    assert c and max(x["independent_events"] for x in c) >= 5


def test_explanations_only_use_computed_values(engine, trained):
    r = engine.analyse(trained["media"] / "audio/a0_0.wav")
    for s in r["subjects"]:
        text = " ".join(s["explanation"]["supporting_evidence"] + s["explanation"]["contrary_evidence"])
        assert f"{s['confidence']:.2f}" in text and f"{s['novelty']:.2f}" in text
        assert s["decision"] != "POTENTIALLY_UNKNOWN" or "not a claim" in s["explanation"]["caution"]
    json.dumps(clean(r), allow_nan=False)


def test_engine_reload_is_deterministic(engine, trained):
    again = InferenceEngine(trained["bundle"], trained["cfg"])
    p = trained["media"] / "audio/a2_0.wav"
    a, b = engine.analyse(p), again.analyse(p)
    assert [(s["decision"], s["confidence"], s["novelty"]) for s in a["subjects"]] == [(s["decision"], s["confidence"], s["novelty"]) for s in b["subjects"]]


def test_training_is_resumable_from_cache(trained):
    from training.extract_embeddings import extract, make_pipeline, usable_rows
    pipe = make_pipeline(trained["cfg"], "audio")
    pipe.process_samples = lambda *_: pytest.fail("cached embeddings were not reused")
    rows = usable_rows(trained["manifest"], "audio").head(20)
    assert len(extract(pipe, rows, "audio").rows) == 20


def test_occlusion_map(engine, trained):
    from intelligence.visual_classifier import occlusion_map
    from preprocessing.image import load_image
    h = occlusion_map(engine.image, engine.bundle.image, load_image(trained["media"] / "images/i0_0.png"), 0, 4)
    assert h.shape == (4, 4) and np.isfinite(h).all() and h.std() > 0


def test_ecological_model_with_enough_data(cfg, tmp_path, rng):
    from common.schema import to_manifest
    from intelligence.ecological_engine import EcologicalEngine
    from preprocessing.ecological import build_context
    from preprocessing.integration import occurrence_reference
    from training.train_ecological import train_ecological
    rows = [{"species_id": f"s{k}", "split": "train", "latitude": 10 + rng.uniform(0, 5), "longitude": 76 + rng.uniform(0, 2), "elevation": 300 + 700 * k + rng.normal(0, 60),
             "timestamp": "2024-06-01T08:00:00", "source": "x"} for k in range(3) for _ in range(40)]
    m = to_manifest(rows)
    r = train_ecological(m, cfg, tmp_path)
    assert r["trained"] and r["new_place_cv_accuracy"] > 0.8
    occurrence_reference(m).to_parquet(tmp_path / "ecological_reference.parquet")
    e = EcologicalEngine.load(tmp_path, cfg.ecology)
    c = build_context({**rows[0], "elevation": 300})
    assert e.assess("s0", c)["model_probability"] > 0.5
    assert e.shap_explanation("s0", c)[0]["feature"] == "elevation"
