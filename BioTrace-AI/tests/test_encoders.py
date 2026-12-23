"""Pretrained encoder adapters, exercised with randomly initialised checkpoints in the official file formats.
These tests prove loading, masking and shapes. They say nothing about the quality of the real weights."""
import numpy as np
import pytest
import torch
from PIL import Image

from common.io import read_json
from intelligence.audio_encoder import BeatsEncoder, build_audio_encoder
from intelligence.bundle import Bundle, BundleError
from intelligence.finetuned import apply_finetuned, save_finetuned
from intelligence.visual_detector import build_detector
from intelligence.visual_encoder import DinoV2Encoder, build_visual_encoder
from intelligence.weights import WeightsUnavailable, record, registry, resolve, verify
from preprocessing.audio import segment


@pytest.fixture(scope="module")
def beats_file(tmp_path_factory):
    from intelligence.third_party.beats.BEATs import BEATs, BEATsConfig
    cfg = {"encoder_layers": 2, "encoder_embed_dim": 64, "encoder_ffn_embed_dim": 128, "encoder_attention_heads": 4, "embed_dim": 32,
           "input_patch_size": 16, "relative_position_embedding": True, "num_buckets": 32, "max_distance": 128, "gru_rel_pos": True, "deep_norm": True,
           "layer_norm_first": False, "conv_pos": 16, "conv_pos_groups": 4}
    torch.manual_seed(0)
    p = tmp_path_factory.mktemp("w") / "BEATs_iter3_plus_AS2M.pt"
    torch.save({"cfg": cfg, "model": BEATs(BEATsConfig(cfg)).state_dict()}, p)
    return p


def test_beats_embeddings_ignore_padding(beats_file):
    enc = BeatsEncoder(beats_file)
    x = np.random.default_rng(0).normal(0, 0.1, 16000 * 3).astype(np.float32)
    w = segment(x, 16000, 5.0, 0.5)
    e = enc.embed(w)
    assert e.shape == (1, 64) and np.isfinite(e).all()
    garbage = segment(x, 16000, 5.0, 0.5)
    garbage.samples[0, garbage.valid[0] + 400:] = 0.5          # beyond the last partially valid frame
    masked = np.abs(enc.embed(garbage) - e).max()
    garbage.valid[:] = garbage.samples.shape[1]
    assert masked < 0.2 * np.abs(enc.embed(garbage) - e).max()


def test_beats_rejects_finetuned_classifier_checkpoint(beats_file, tmp_path):
    s = torch.load(beats_file, weights_only=True)
    s["cfg"]["finetuned_model"] = True
    torch.save(s, tmp_path / "f.pt")
    with pytest.raises(ValueError, match="fine-tuned"):
        BeatsEncoder(tmp_path / "f.pt")


@pytest.fixture(scope="module")
def dino_file(tmp_path_factory):
    import timm
    torch.manual_seed(0)
    m = timm.create_model("vit_small_patch14_dinov2", num_classes=0, img_size=518)
    p = tmp_path_factory.mktemp("d") / "dinov2_vits14_pretrain.pth"
    torch.save({**m.state_dict(), "mask_token": torch.zeros(1, 384)}, p)
    return p


def test_dinov2_cls_embeddings_and_finetuned_layers(dino_file, tmp_path):
    enc = DinoV2Encoder("dinov2_vits14", dino_file, checksum="base")
    im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (120, 160, 3), np.uint8))
    e = enc.embed([im, im.resize((300, 200))])
    assert e.shape == (2, 384) and np.isfinite(e).all()
    blocks = enc.finetune_blocks(1)
    with torch.no_grad():
        next(blocks[0].parameters()).add_(0.1)
    save_finetuned(enc, blocks, tmp_path / "ft.pt")
    fresh = apply_finetuned(DinoV2Encoder("dinov2_vits14", dino_file, checksum="base"), tmp_path / "ft.pt")
    assert np.allclose(fresh.embed([im]), enc.embed([im]), atol=1e-5) and fresh.checksum.startswith("base+ft-")
    with pytest.raises(ValueError, match="different base"):
        apply_finetuned(DinoV2Encoder("dinov2_vits14", dino_file, checksum="other"), tmp_path / "ft.pt")


def test_missing_weights_raise_instead_of_switching_encoder(cfg, tmp_path):
    cfg.paths["weights"], cfg.audio["encoder"], cfg.image["encoder"] = str(tmp_path), "beats", "dinov2_vits14"
    for build in (build_audio_encoder, build_visual_encoder):
        with pytest.raises(WeightsUnavailable):
            build(cfg)


def test_detector_fallback_is_reported_or_refused(cfg, tmp_path):
    cfg.paths["weights"], cfg.image["detector"] = str(tmp_path), "megadetector"
    r = build_detector(cfg).detect(Image.new("RGB", (50, 50)))
    assert not r.localised and "cannot be separated" in r.warnings[0]
    cfg.image["allow_full_frame_fallback"] = False
    with pytest.raises(WeightsUnavailable):
        build_detector(cfg)


def test_weight_lock_detects_changed_file(tmp_path):
    f = tmp_path / "dinov2_vits14_pretrain.pth"
    f.write_bytes(b"one")
    resolve(tmp_path, f.name)
    assert read_json(tmp_path / "weights.lock.json")[f.name]["sha256"]
    f.write_bytes(b"two")
    with pytest.raises(ValueError, match="changed"):
        resolve(tmp_path, f.name)


def test_published_checksum_is_enforced(tmp_path):
    e = registry()["megadetector_v5a"]
    (tmp_path / e["file"]).write_bytes(b"not the model")
    with pytest.raises(ValueError, match="MD5"):
        verify(tmp_path / e["file"], e)
    assert callable(record)


def test_bundle_refuses_other_encoder(trained, dino_file):
    with pytest.raises(BundleError, match="incompatible"):
        Bundle(trained["bundle"]).check_encoder("image", DinoV2Encoder("dinov2_vits14", dino_file))


def test_full_pipeline_with_pretrained_formats_and_finetuning(trained, beats_file, dino_file, tmp_path):
    """BEATs + DINOv2 code path end to end, with partial fine-tuning enabled and a bundle reload."""
    import copy
    import shutil

    from intelligence.engine import InferenceEngine
    from training.pipeline import run
    (tmp_path / "w").mkdir()
    shutil.copy(beats_file, tmp_path / "w")
    shutil.copy(dino_file, tmp_path / "w")
    cfg = copy.deepcopy(trained["cfg"])
    cfg.paths.update(weights=str(tmp_path / "w"), embeddings=str(tmp_path / "e"), checkpoints=str(tmp_path / "c"), outputs=str(tmp_path / "o"),
                     manifest=str(tmp_path / "m" / "validated_manifest.parquet"))
    (tmp_path / "m").mkdir()
    m = trained["manifest"]
    keep = m.groupby(["modality", "split", m["species_id"].fillna(m["noise_label"]).fillna("u")]).cumcount() < 3
    m = m[keep]
    from data_validation.manifests import write_manifest
    write_manifest(m, cfg.paths.manifest)
    cfg.audio["encoder"], cfg.image["encoder"] = "beats", "dinov2_vits14"
    cfg.image["input_size"], cfg.training["max_epochs"], cfg.evaluation["stress_tests"] = 56, 2, False
    cfg.training["finetune_encoder"], cfg.training["finetune_min_gain"] = True, -1.0      # force adoption to test the path
    report = run(cfg)
    assert all(r["fine_tuning"]["adopted"] for r in report["modalities"].values())
    engine = InferenceEngine(tmp_path / "o" / "biotrace_bundle.zip", cfg)
    assert "+ft-" in engine.info()["audio_encoder"]["checksum"] and "+ft-" in engine.info()["visual_encoder"]["checksum"]
    r = engine.analyse(trained["media"] / "audio/a0_0.wav", [trained["media"] / "images/i0_0.png"])
    assert {s["modality"] for s in r["subjects"]} == {"audio", "image"}
