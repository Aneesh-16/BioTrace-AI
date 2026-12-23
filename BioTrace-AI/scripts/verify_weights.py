"""Check checksums, and optionally load each encoder and run one forward pass.

  python -m scripts.verify_weights --load
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from common.config import load_config
from common.io import read_json
from intelligence.weights import WeightsUnavailable, lock_path, registry, verify


def load_test(key: str, cfg) -> str:
    from intelligence.audio_encoder import build_audio_encoder
    from intelligence.visual_detector import MegaDetector
    from intelligence.visual_encoder import build_visual_encoder
    from preprocessing.audio import segment
    if registry()[key]["kind"] == "audio_encoder":
        cfg.audio["encoder"] = "perch_v2" if key == "perch_v2" else "beats"
        enc = build_audio_encoder(cfg)
        x = np.random.default_rng(0).normal(0, 0.05, enc.sample_rate * 5).astype(np.float32)
        return f"embedding shape {enc.embed(segment(x, enc.sample_rate, 5.0, 0.5)).shape}"
    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (240, 320, 3), np.uint8))
    if key == "megadetector_v5a":
        return f"{len(MegaDetector(cfg).detect(image).detections)} detections on random pixels"
    cfg.image["encoder"] = key
    return f"embedding shape {build_visual_encoder(cfg).embed([image]).shape}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/local.yaml")
    p.add_argument("--load", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config)
    root, failed = Path(cfg.paths.weights), 0
    lock = read_json(lock_path(root)) if lock_path(root).exists() else {}
    for key, e in registry().items():
        try:
            info = verify(root / e["file"], e, lock)
            print(f"OK       {key}: {info['basis']}" + (f"; {load_test(key, cfg)}" if a.load else ""))
        except WeightsUnavailable:
            print(f"MISSING  {key}{' (optional)' if e.get('optional') else ''}")
            failed += not e.get("optional")
        except Exception as exc:
            print(f"FAILED   {key}: {exc}")
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
