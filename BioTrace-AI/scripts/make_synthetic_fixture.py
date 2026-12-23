"""Generates a small SYNTHETIC data set for software tests only. It contains no biodiversity evidence.

  python -m scripts.make_synthetic_fixture --out datasets/fixture
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from PIL import Image, ImageDraw

from common.io import write_json
from common.schema import to_manifest

SR = 22050
GREEK = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa"]
SPECIES = [f"Synthetica {g}" for g in GREEK]
NOISES = ["synthetic_rain", "synthetic_wind", "synthetic_engine"]


def call(k: int, rng, seconds: float = 4.0) -> np.ndarray:
    """Species k = a distinct pitch, sweep, pulse rate and harmonic content."""
    n, out = int(seconds * SR), np.zeros(int(seconds * SR))
    base, sweep, rate, dur = 500 * 1.33**k, [0.0, 0.5, -0.35, 0.9, -0.6][k % 5], [1.5, 3, 5][k % 3], [0.3, 0.15, 0.09][k % 3]
    m = int(dur * SR)
    for start in np.arange(rng.uniform(0, 0.4), seconds - dur, 1 / rate * rng.uniform(0.95, 1.05)):
        f = base * rng.uniform(0.97, 1.03) * (1 + sweep * np.linspace(0, 1, m))
        ph = 2 * np.pi * np.cumsum(f) / SR
        s = int(start * SR)
        out[s:s + m] += (np.sin(ph) + (0.5 if k % 2 else 0.1) * np.sin(2 * ph)) * np.hanning(m)
    out = out / np.abs(out).max() * rng.uniform(0.2, 0.6)
    return (out + rng.normal(0, 0.004, n)).astype(np.float32)


def noise(kind: str, rng, seconds: float = 4.0) -> np.ndarray:
    n = int(seconds * SR)
    w = rng.normal(0, 1, n)
    if kind == "synthetic_wind":
        w = np.cumsum(w)
        w = (w - np.convolve(w, np.ones(2000) / 2000, "same")) * (1 + 0.5 * np.sin(np.linspace(0, rng.uniform(5, 15), n)))
    elif kind == "synthetic_engine":
        t, f = np.arange(n) / SR, rng.uniform(60, 90)
        w = sum(np.sin(2 * np.pi * f * h * t + rng.uniform(0, 6)) / h for h in range(1, 12)) + 0.1 * w
    return (w / np.abs(w).max() * rng.uniform(0.2, 0.6)).astype(np.float32)


def scene(rng, w: int = 320, h: int = 240) -> Image.Image:
    low = rng.integers(40, 110, (12, 16, 3))
    low[..., 1] += 25
    a = np.asarray(Image.fromarray(low.astype(np.uint8)).resize((w, h), Image.Resampling.BICUBIC), float)
    return Image.fromarray(np.clip(a + rng.normal(0, 12, a.shape), 0, 255).astype(np.uint8))


def draw(img: Image.Image, k: int, rng) -> tuple[Image.Image, list[float]]:
    """Species k = a distinct shape, colour and stripe pattern. Returns the true box."""
    W, H = img.size
    s = int(rng.uniform(0.42, 0.55) * H)
    x, y = int(rng.integers(4, W - s - 4)), int(rng.integers(4, H - s - 4))
    d, box = ImageDraw.Draw(img), [x, y, x + s, y + s]
    colour = [(200, 60, 40), (60, 60, 200), (230, 200, 60), (240, 240, 240), (30, 30, 30), (200, 110, 220), (250, 140, 30), (90, 220, 220), (140, 80, 40), (250, 120, 160)][k]
    if k % 3 == 0:
        d.ellipse(box, fill=colour)
    elif k % 3 == 1:
        d.polygon([(x + s // 2, y), (x + s, y + s), (x, y + s)], fill=colour)
    else:
        d.rectangle(box, fill=colour)
    for i in range(k % 4):
        d.line([x + s * (i + 1) // 5, y + s // 3, x + s * (i + 1) // 5, y + 2 * s // 3], fill=(0, 0, 0) if sum(colour) > 250 else (255, 255, 255), width=4)
    return img, [x / W, y / H, s / W, s / H]


def generate(out: str | Path, per_species: int = 14, n_species: int = 10, seed: int = 7) -> pd.DataFrame:
    out, rng, records = Path(out), np.random.default_rng(seed), []
    for d in ("audio", "images", "manifests"):
        (out / "media" / d if d != "manifests" else out / d).mkdir(parents=True, exist_ok=True)
    centres = {k: (9 + 1.1 * k, 75 + 0.3 * k) for k in range(n_species)}

    def add(media_id: str, modality: str, **kw) -> Path:
        path = out / "media" / ("audio" if modality == "audio" else "images") / f"{media_id}.{'wav' if modality == 'audio' else 'png'}"
        records.append({"observation_id": f"syn-{media_id}", "event_id": f"syn-{media_id}", "media_id": media_id, "source_id": media_id, "modality": modality,
                        "file_path": str(path), "source": "synthetic", "license": "synthetic", "label_status": "verified", "label_scope": "recording",
                        "label_completeness": "complete", "annotation_provenance": "generator", "attribution": "synthetic fixture", **kw})
        return path

    def context(k: int) -> dict:
        lat, lon = centres[k]
        month, day, hour = 1 + (k + int(rng.integers(0, 4))) % 12, rng.integers(1, 28), rng.integers(0, 24)
        return {"latitude": lat + rng.normal(0, 0.2), "longitude": lon + rng.normal(0, 0.2), "timestamp": f"2025-{month:02d}-{day:02d}T{hour:02d}:15:00",
                "habitat": ["forest", "grassland", "wetland"][k % 3], "elevation": 200 + 150 * k + rng.normal(0, 40)}
    for k in range(n_species):
        for i in range(per_species):
            ctx = context(k)
            event = {"event_id": f"syn-event-{k}-{i}", "observation_id": f"syn-event-{k}-{i}"}       # audio and image of one generated event
            sf.write(add(f"a{k}_{i}", "audio", scientific_name=SPECIES[k], **ctx, **event), call(k, rng), SR)
            img, box = draw(scene(rng), k, rng)
            img.save(add(f"i{k}_{i}", "image", scientific_name=SPECIES[k], boxes=None, **ctx, **event))
    for kind in NOISES:
        for i in range(per_species):
            sf.write(add(f"n_{kind}_{i}", "audio", noise_label=kind), noise(kind, rng), SR)
    for i in range(2 * per_species):
        scene(rng).save(add(f"blank_{i}", "image", noise_label="empty_frame"))
    for i in range(10):        # unlabelled recordings of a pattern that is not in the species list
        x = call(3, rng)[::-1] * np.sign(np.sin(2 * np.pi * 37 * np.arange(4 * SR) / SR)).astype(np.float32)
        sf.write(add(f"u_{i}", "audio", label_status="unlabelled", label_completeness="unknown", latitude=11.4, longitude=76.7,
                     timestamp=f"2025-06-{i + 1:02d}T05:00:00", site_id=f"site{i % 3}"), x, SR)
    # Faults the validation engine must catch.
    sf.write(add("silent", "audio", scientific_name=SPECIES[0]), np.zeros(SR * 2, np.float32), SR)
    add("corrupt", "audio", scientific_name=SPECIES[0]).write_bytes(b"RIFF this is not audio")
    add("duplicate", "audio", scientific_name=SPECIES[1]).write_bytes((out / "media/audio/a1_0.wav").read_bytes())
    sf.write(add("no_license", "audio", scientific_name=SPECIES[2], license=None), call(2, rng), SR)
    occ = [{"species_id": f"local:synthetica_{GREEK[k]}", "latitude": centres[k][0] + rng.normal(0, 0.4), "longitude": centres[k][1] + rng.normal(0, 0.4),
            "month": 1 + (k + int(rng.integers(0, 4))) % 12, "elevation": 200 + 150 * k + rng.normal(0, 60), "habitat": ["forest", "grassland", "wetland"][k % 3],
            "reference": f"synthetic-occurrence-{k}-{j}", "source": "synthetic"} for k in range(n_species) for j in range(40)]
    pd.DataFrame(occ).to_parquet(out / "manifests" / "occurrences.parquet")
    write_json(out / "README.json", {"synthetic": True, "warning": "Computer-generated shapes and tones for software tests. Not biodiversity data."})
    return to_manifest(records)


def main() -> None:
    from common.config import load_config
    from data_validation.audit import run_validation
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="datasets/fixture")
    p.add_argument("--config", default="configs/fixture.yaml")
    a = p.parse_args()
    cfg = load_config(a.config)
    print(run_validation(generate(a.out), cfg)["splits"])


if __name__ == "__main__":
    main()
