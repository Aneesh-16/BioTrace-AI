"""Accuracy upgrades: biology-specific encoders, joined audio embeddings, new unknown-detection scores, augmentation.
Pretrained weights are replaced by randomly initialised models in the official file formats: these tests prove loading,
shapes and wiring, not accuracy."""
from __future__ import annotations

import copy
import json
import shutil

import numpy as np
import pytest
import torch
from PIL import Image

from intelligence.audio_encoder import CombinedAudioEncoder, HandcraftedAudioEncoder, PerchOnnxEncoder, build_audio_encoder
from intelligence.open_set import HybridOpenSet, tune_all
from intelligence.visual_encoder import BioClipEncoder, build_visual_encoder
from preprocessing.audio import segment
from preprocessing.image import camera_trap_augment
from training.select_model import zero_shot_head


@pytest.fixture(scope="module")
def bioclip_dir(tmp_path_factory):
    """A folder laid out like the Hugging Face BioCLIP repository (open_clip_config.json + weights)."""
    import open_clip
    d = tmp_path_factory.mktemp("w") / "bioclip-2"
    d.mkdir()
    torch.manual_seed(0)
    cfg = open_clip.get_model_config("ViT-B-16")
    (d / "open_clip_config.json").write_text(json.dumps({"model_cfg": cfg, "preprocess_cfg": {
        "mean": [0.48145466, 0.4578275, 0.40821073], "std": [0.26862954, 0.26130258, 0.27577711]}}))
    torch.save(open_clip.create_model("ViT-B-16", pretrained=None).state_dict(), d / "open_clip_pytorch_model.bin")
    return d


@pytest.fixture(scope="module")
def perch_file(tmp_path_factory):
    """An ONNX file with Perch v2's input and output names and shapes."""
    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(400, 1536)

        def forward(self, x):
            return self.fc(x.reshape(x.shape[0], 400, -1).mean(-1)), x[:, :10]
    p = tmp_path_factory.mktemp("p") / "perch_v2.onnx"
    torch.onnx.export(Stub(), torch.zeros(2, 160000), str(p), input_names=["inputs"], output_names=["embedding", "label"],
                      dynamic_axes={"inputs": {0: "b"}, "embedding": {0: "b"}, "label": {0: "b"}}, dynamo=False)
    return p


def test_bioclip_loads_from_local_folder_and_zero_shot(bioclip_dir, cfg, tmp_path):
    shutil.copytree(bioclip_dir, tmp_path / "bioclip-2")
    cfg.paths["weights"], cfg.image["encoder"] = str(tmp_path), "bioclip2"
    enc = build_visual_encoder(cfg)
    assert isinstance(enc, BioClipEncoder) and enc.dim == 512 and enc.checksum
    im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (120, 180, 3), np.uint8))
    E = enc.embed([im, im.rotate(90)])
    assert E.shape == (2, 512) and np.isfinite(E).all()
    head = zero_shot_head(enc, ["gbif:1", "local:axis_axis"], {"gbif:1": "Pavo cristatus"})
    logits = head(torch.as_tensor(E)).detach().numpy()
    assert logits.shape == (2, 2) and np.abs(logits).max() <= enc.logit_scale + 1e-3


def test_perch_onnx_embeds_padded_windows(perch_file, cfg, tmp_path):
    shutil.copy(perch_file, tmp_path / "perch_v2.onnx")
    cfg.paths["weights"], cfg.audio["encoder"] = str(tmp_path), "perch_v2_onnx"
    enc = build_audio_encoder(cfg)
    assert isinstance(enc, PerchOnnxEncoder) and enc.dim == 1536
    x = np.random.default_rng(0).normal(0, 0.1, 32000 * 12).astype(np.float32)
    w = segment(x, 32000, 5.0, 0.5)
    E = enc.embed(w)
    assert E.shape == (len(w.samples), 1536)
    w2 = segment(x, 32000, 4.0, 0.5)
    with pytest.raises(ValueError, match="5-second"):
        enc.embed(w2)


def test_joined_audio_embeddings_resample_each_member(cfg):
    """A 16 kHz member and a 32 kHz member receive the same windows at their own rate."""
    a = HandcraftedAudioEncoder(cfg)
    b = copy.copy(a)
    b.sample_rate, b.name = 16000, "handcrafted-16k"
    both = CombinedAudioEncoder([a, b])
    assert both.sample_rate == 32000 and both.dim == a.dim + b.dim and both.name == f"{a.name}+handcrafted-16k"
    w = segment(np.random.default_rng(1).normal(0, 0.1, 32000 * 7).astype(np.float32), 32000, 5.0, 0.5)
    E = both.embed(w)
    assert E.shape == (len(w.samples), both.dim) and np.allclose(E[:, :a.dim], a.embed(w))


def test_combined_encoder_is_built_from_config(perch_file, cfg, tmp_path):
    shutil.copy(perch_file, tmp_path / "perch_v2.onnx")
    cfg.paths["weights"], cfg.audio["encoder"] = str(tmp_path), "perch_v2_onnx+handcrafted"
    enc = build_audio_encoder(cfg)
    assert isinstance(enc, CombinedAudioEncoder) and enc.fingerprint()["members"][0]["name"] == "perch-v2-onnx"


def test_mahalanobis_and_energy_scores(rng):
    C = np.eye(12) * 3
    E = np.concatenate([c + 0.2 * rng.normal(size=(30, 12)) for c in C[:3]])
    y = np.repeat(np.arange(3), 30)
    o = HybridOpenSet(5).fit(E, y, np.array([f"g{i // 3}" for i in range(90)]), np.arange(90).astype(str), ["a", "b", "c"])
    known = np.concatenate([c + 0.2 * rng.normal(size=(10, 12)) for c in C[:3]])
    unknown = C[7] + 0.2 * rng.normal(size=(10, 12))
    logits_k, logits_u = np.full((30, 3), -5.0), np.full((10, 3), -5.0)
    logits_k[np.arange(30), np.repeat(np.arange(3), 10)] = 5
    rk, ru = o.raw_components(known, np.full(30, 0.9), logits_k), o.raw_components(unknown, np.full(10, 0.9), logits_u)
    assert rk["mahalanobis"].max() < ru["mahalanobis"].min() and rk["energy"].max() < ru["energy"].min()
    o.fit_scaling(rk)
    w = tune_all(o.normalise(rk), o.normalise(ru), {"confidence": 0.3, "prototype": 0.35, "knn": 0.35})
    assert set(w) == {"confidence", "prototype", "knn", "mahalanobis", "energy"} and abs(sum(w.values()) - 1) < 1e-3


def test_camera_trap_augmentation_is_reproducible(cfg):
    im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (100, 150, 3), np.uint8))
    a = cfg.image.augmentation
    x, y = (camera_trap_augment(im, a, np.random.default_rng(5)) for _ in range(2))
    assert np.array_equal(np.asarray(x), np.asarray(y)) and x.mode == "RGB"
    outs = {camera_trap_augment(im, a, np.random.default_rng(s)).size for s in range(30)}
    assert len(outs) > 1                                       # partial crops happen


def test_balanced_sampling_evens_out_classes(trained):
    from training.extract_embeddings import FeatureSet
    from training.trainer import BagBatches
    import pandas as pd
    n = 60
    E = np.random.default_rng(0).normal(size=(n, 4)).astype(np.float32)
    rows = pd.DataFrame({"x": range(n)})
    Y = np.zeros((n, 2), np.float32)
    Y[:50, 0], Y[50:, 1] = 1, 1                              # 50 vs 10
    bb = BagBatches(FeatureSet(E, np.arange(n), rows, [None] * n), Y, np.ones_like(Y), "cpu")
    rng = np.random.default_rng(0)
    seen = np.concatenate([y.argmax(1).numpy() for _ in range(50) for _, _, y, _ in bb.iterate(64, rng, balanced=True)])
    assert 0.4 < (seen == 1).mean() < 0.6


def test_training_reports_new_candidates_and_methods(trained):
    import pandas as pd
    table = pd.read_csv(trained["root"] / "out" / "experiment_comparison.csv")
    assert "mlp_balanced" in set(table.model)
    r = json.loads((trained["root"] / "out" / "metrics.json").read_text())
    for m in r["modalities"].values():
        assert m["open_set"]["method_selection"]["chosen"] and m["per_species"]
        assert {"mahalanobis", "energy"} <= set(m["open_set"]["test_methods"])


def test_bioclip_end_to_end_with_zero_shot_and_perch(trained, bioclip_dir, perch_file, tmp_path):
    """Train and reload a bundle with BioCLIP images and joined Perch + handcrafted audio."""
    from data_validation.manifests import write_manifest
    from intelligence.engine import InferenceEngine
    from training.pipeline import run
    (tmp_path / "w").mkdir()
    shutil.copytree(bioclip_dir, tmp_path / "w" / "bioclip-2")
    shutil.copy(perch_file, tmp_path / "w" / "perch_v2.onnx")
    cfg = copy.deepcopy(trained["cfg"])
    cfg.paths.update(weights=str(tmp_path / "w"), embeddings=str(tmp_path / "e"), checkpoints=str(tmp_path / "c"), outputs=str(tmp_path / "o"),
                     manifest=str(tmp_path / "m" / "validated_manifest.parquet"))
    (tmp_path / "m").mkdir()
    m = trained["manifest"]
    write_manifest(m[m.groupby(["modality", "split", m["species_id"].fillna(m["noise_label"]).fillna("u")]).cumcount() < 3], cfg.paths.manifest)
    cfg.audio["encoder"], cfg.image["encoder"], cfg.image["tta_flip"] = "perch_v2_onnx+handcrafted", "bioclip2", True
    cfg.training["max_epochs"], cfg.evaluation["stress_tests"], cfg.splits["min_groups_per_known_species"] = 2, False, 2
    report = run(cfg)
    table = __import__("pandas").read_csv(tmp_path / "o" / "experiment_comparison.csv")
    assert "zero_shot" in set(table[table.modality == "image"].model)
    assert report["modalities"]["audio"]["encoder"] == "perch-v2-onnx+handcrafted-audio-v1"
    engine = InferenceEngine(tmp_path / "o" / "biotrace_bundle.zip", cfg)
    r = engine.analyse(trained["media"] / "audio/a0_0.wav", [trained["media"] / "images/i0_0.png"])
    assert {s["modality"] for s in r["subjects"]} == {"audio", "image"}


def test_group_minimum_is_per_modality_and_plants_are_excluded(cfg):
    """A species with many photos but two recordings is not a known audio class; a plant is never a class."""
    import pandas as pd

    from preprocessing.splits import assert_no_leakage, make_splits

    rows = []

    def add(modality, sp, n, kingdom="Animalia"):
        for i in range(n):
            rows.append({"media_id": f"{modality}-{sp}-{i}", "observation_id": f"{modality}-{sp}-{i}", "event_id": f"{modality}-{sp}-{i}",
                         "group_id": f"{modality}-{sp}-{i}", "file_checksum": f"{modality}-{sp}-{i}", "modality": modality,
                         "species_id": sp, "noise_label": None, "biological_label": True, "validation_status": "ACCEPTED",
                         "label_status": "verified", "validation_reasons": [], "additional_species_ids": [], "official_fold": None,
                         "source": "test", "taxonomy": json.dumps({"kingdom": kingdom})})
    for k in range(8):
        add("image", f"s{k}", 20)
        add("audio", f"s{k}", 20 if k else 2)
    add("image", "plant", 20, "Plantae")
    s = make_splits(pd.DataFrame(rows), type(cfg.splits)({**cfg.splits.to_dict(), "min_species_for_holdout": 100}), 0)
    assert_no_leakage(s)
    audio_s0 = s[(s.modality == "audio") & (s.species_id == "s0")]
    assert (audio_s0.split == "excluded").all() and audio_s0.split_reason.str.contains("this modality").all()
    assert (s[(s.modality == "image") & (s.species_id == "s0")].split == "train").any()
    plant = s[s.species_id == "plant"]
    assert (plant.split == "excluded").all() and (plant.split_reason == "taxon outside the target kingdoms").all()


def test_non_finite_embeddings_are_dropped_and_recomputed(tmp_path):
    import pandas as pd

    from intelligence.pipelines import AudioEvidence, EmbeddingCache
    from training.extract_embeddings import build_set

    E = np.ones((3, 4), np.float32)
    E[1, 2] = np.nan
    ev = AudioEvidence(E, [(0, 5), (5, 10), (10, 15)], {}, {})
    fs = build_set(pd.DataFrame({"media_id": ["a"]}), [ev], 4)
    assert len(fs.E) == 2 and np.isfinite(fs.E).all() and ev.intervals == [(0, 5), (10, 15)]
    cache = EmbeddingCache(tmp_path)
    cache.save({"k": 1}, E=E)
    assert cache.load({"k": 1}) is None  # a cached NaN is treated as missing, so it is recomputed
    cache.save({"k": 2}, E=np.ones((2, 2), np.float32))
    assert cache.load({"k": 2}) is not None


def test_trainer_explains_non_finite_validation(cfg, tmp_path):
    import pandas as pd

    from training.extract_embeddings import FeatureSet
    from training.trainer import train_torch_head

    n = 30
    E = np.random.default_rng(0).normal(size=(n, 4)).astype(np.float32)
    E[0, 0] = np.inf
    Y = np.zeros((n, 1), np.float32)
    Y[::2] = 1
    fs = FeatureSet(E, np.arange(n), pd.DataFrame({"x": range(n)}), [None] * n)
    with pytest.raises(FloatingPointError, match="finite validation loss"):
        train_torch_head("mlp", fs, Y, np.ones_like(Y), fs, Y, np.ones_like(Y), "sigmoid", cfg, tmp_path / "h.ckpt")
