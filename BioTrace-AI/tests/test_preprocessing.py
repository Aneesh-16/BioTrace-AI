import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from preprocessing.audio import (Audio, MediaError, assess_audio, augment, high_band_fraction, load_audio, mix_noise, normalise, prepare_windows, segment)
from preprocessing.ecological import build_context
from preprocessing.image import assess_image, blur_image, crop_box, iou, load_image, to_tensor_array, valid_box

SR = 16000


def tone(f, s=3.0, sr=SR, a=0.3):
    return (a * np.sin(2 * np.pi * f * np.arange(int(s * sr)) / sr)).astype(np.float32)


def test_windows_overlap_and_mask_padding():
    w = segment(np.ones(12 * SR, np.float32), SR, 5.0, 0.5)
    assert w.starts.tolist() == [0, 2.5, 5.0, 7.5] and w.valid[-1] == int(4.5 * SR)
    assert w.padding_mask[-1].sum() == 5 * SR - w.valid[-1] and not w.padding_mask[0].any()
    assert w.intervals()[-1] == (7.5, 12.0)
    assert len(segment(np.ones(SR, np.float32), SR, 5.0, 0.5).samples) == 1


@pytest.mark.parametrize("ext", ["wav", "flac", "ogg", "mp3"])
def test_formats_decode(tmp_path, ext):
    sf.write(tmp_path / f"a.{ext}", np.c_[tone(440), tone(440)], SR)
    a = load_audio(tmp_path / f"a.{ext}")
    assert a.sample_rate == SR and a.samples.ndim == 1 and abs(a.duration - 3) < 0.1


def test_corrupt_audio_raises(tmp_path):
    (tmp_path / "x.wav").write_bytes(b"RIFFxxxx")
    with pytest.raises(MediaError):
        load_audio(tmp_path / "x.wav")


def test_quality_flags(cfg, rng):
    c = cfg.audio
    assert assess_audio(Audio(np.zeros(SR * 2, np.float32), SR), c)["is_silent"]
    clipped = np.clip(tone(440, a=5), -1, 1)
    assert assess_audio(Audio(clipped, SR), c)["clipping_fraction"] > 0.5
    good = assess_audio(Audio(tone(2000) + 0.001 * rng.normal(size=3 * SR).astype(np.float32), SR), c)["quality_score"]
    hiss = assess_audio(Audio(0.1 * rng.normal(size=3 * SR).astype(np.float32), SR), c)["quality_score"]
    assert good > hiss


def test_normalise_does_not_amplify_silence(cfg):
    x = np.full(SR, 1e-5, np.float32)
    assert np.array_equal(normalise(x, cfg.audio), x)
    assert np.abs(normalise(tone(440, a=0.01), cfg.audio)).max() <= 1


def test_high_frequency_signal_is_flagged_and_time_expanded(cfg):
    sr = 96000
    x = Audio(tone(30000, 2.0, sr), sr)
    assert high_band_fraction(x.samples, sr, 8000) > 0.9
    _, info = prepare_windows(x, cfg.audio, SR)
    assert info["high_frequency_policy"] == "flag"
    cfg.audio.high_frequency.policy = "time_expand"
    cfg.audio.high_frequency.time_expand_factor = 6
    w, info = prepare_windows(x, cfg.audio, SR)
    spec = np.abs(np.fft.rfft(w.samples[0][: w.valid[0]]))
    assert abs(spec.argmax() * SR / w.valid[0] - 5000) < 50 and info["time_scale"] == 6     # 30 kHz shifted to 5 kHz
    assert w.intervals()[-1][1] <= 2.01                                                      # times still refer to the original recording


def test_noise_mixing_hits_the_requested_snr(rng):
    x, n = tone(1000), rng.normal(size=SR).astype(np.float32)
    added = mix_noise(x, n, 10, rng) - x
    assert abs(10 * np.log10(np.mean(x**2) / np.mean(added**2)) - 10) < 0.1


def test_augmentation_is_reproducible(cfg):
    a = [augment(tone(1000), SR, cfg.audio.augmentation, np.random.default_rng(3))[0] for _ in range(2)]
    assert np.array_equal(*a) and a[0].shape == tone(1000).shape


def test_exif_orientation(tmp_path):
    im = Image.new("RGB", (40, 20))
    ex = im.getexif()
    ex[274] = 6
    im.save(tmp_path / "a.jpg", exif=ex)
    assert load_image(tmp_path / "a.jpg").size == (20, 40)


def test_blur_and_exposure(cfg, rng):
    im = Image.fromarray(rng.integers(0, 255, (200, 200, 3), np.uint8))
    sharp, soft = assess_image(im, cfg.image), assess_image(blur_image(im, 8), cfg.image)
    assert soft["is_blurred"] and not sharp["is_blurred"] and sharp["quality_score"] > soft["quality_score"]
    assert assess_image(Image.new("RGB", (100, 100)), cfg.image)["quality_score"] < 0.1


def test_boxes():
    assert valid_box([-0.1, 0, 0.5, 0.5]) == pytest.approx([0, 0, 0.4, 0.5])
    assert valid_box([0.5, 0.5, 0.0, 0.2]) is None and valid_box([0, 0, float("nan"), 1]) is None and valid_box(None) is None
    assert iou([0, 0, 1, 1], [0, 0, 1, 1]) == pytest.approx(1) and iou([0, 0, 0.1, 0.1], [0.5, 0.5, 0.1, 0.1]) == 0
    crop = crop_box(Image.new("RGB", (400, 200)), [0.0, 0.0, 0.1, 0.1])
    assert crop.width > 0 and crop.height > 0
    assert to_tensor_array(Image.new("RGB", (300, 500)), 224).shape == (3, 224, 224)


def test_context_keeps_missing_values_missing():
    c = build_context({"latitude": 95, "longitude": 76, "humidity": 50, "timestamp": "2024-07-01"})
    assert c["latitude"] is None and c["longitude"] is None and "latitude" in c["invalid_fields"]
    assert c["month"] == 7 and c["hour"] is None and c["temperature"] is None and c["humidity"] == 50
