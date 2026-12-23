"""Trains the audio stack on its own (also run as part of training.pipeline).

  python -m training.train_audio --config configs/local.yaml
"""
from __future__ import annotations

import argparse
import json

from common.config import load_config
from common.io import clean
from data_validation.manifests import read_manifest

from .modality import ModalityResult, train_modality


def train_audio(cfg, manifest) -> ModalityResult | None:
    return train_modality(cfg, manifest, "audio")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/local.yaml")
    cfg = load_config(p.parse_args().config)
    r = train_audio(cfg, read_manifest(cfg.paths.manifest))
    print("no trainable audio data" if r is None else json.dumps(clean({"selected": r.selected, "comparison": r.table}), indent=2))


if __name__ == "__main__":
    main()
