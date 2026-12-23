"""Storage of partially fine-tuned encoder layers (only the changed tensors)."""
from __future__ import annotations

from pathlib import Path

import torch

from common.io import sha256_file


def save_finetuned(encoder, blocks: list, path: str | Path) -> None:
    changed = {id(p) for b in blocks for p in b.parameters()}
    state = {n: p.detach().cpu().clone() for n, p in encoder.model.named_parameters() if id(p) in changed}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"base_checksum": encoder.checksum, "state": state}, path)


def apply_finetuned(encoder, path: str | Path):
    """Overlay saved layers and change the encoder identity, so frozen-encoder heads no longer match it."""
    path = Path(path)
    if not path.exists():
        return encoder
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob["base_checksum"] != encoder.checksum:
        raise ValueError("fine-tuned layers belong to a different base checkpoint")
    result = encoder.model.load_state_dict(blob["state"], strict=False)
    if result.unexpected_keys:
        raise ValueError(f"fine-tuned layers do not fit this encoder: {result.unexpected_keys[:3]}")
    encoder.checksum = f"{encoder.checksum}+ft-{sha256_file(path)[:16]}"
    return encoder
