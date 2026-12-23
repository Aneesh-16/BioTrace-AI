"""Visual encoders: DINOv2 (primary) and HOG + colour (baseline)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from common.hardware import adaptive_batches, resolve_device
from preprocessing.image import handcrafted_features, to_tensor_array

from .weights import resolve

BIOCLIP = {"bioclip": ("imageomics/bioclip", "bioclip", 512), "bioclip2": ("imageomics/bioclip-2", "bioclip-2", 768)}
ZERO_SHOT_TEMPLATES = ["a photo of {}.", "a camera trap photo of {}.", "{}"]
DINO = {"dinov2_vits14": ("vit_small_patch14_dinov2", "dinov2_vits14_pretrain.pth", 384),
        "dinov2_vitb14": ("vit_base_patch14_dinov2", "dinov2_vitb14_pretrain.pth", 768)}


class VisualEncoder:
    name: str
    dim: int
    checksum: str | None = None
    pretrained = False

    def fingerprint(self) -> dict:
        return {"name": self.name, "dim": self.dim, "checksum": self.checksum}

    def embed(self, crops: list[Image.Image]) -> np.ndarray:
        raise NotImplementedError


class HandcraftedVisualEncoder(VisualEncoder):
    name = "handcrafted-visual-v1"

    def __init__(self):
        self.dim = len(handcrafted_features(Image.new("RGB", (96, 96))))

    def embed(self, crops):
        return np.stack([handcrafted_features(c) for c in crops])


class DinoV2Encoder(VisualEncoder):
    """CLS embeddings from official DINOv2 weights, loaded strictly into timm's matching architecture."""
    pretrained = True

    def __init__(self, variant: str, checkpoint: str | Path, device: str = "cpu", batch_size: int = 32, amp: bool = True,
                 input_size: int = 224, checksum: str | None = None):
        import timm
        import torch
        arch, _, self.dim = DINO[variant]
        if input_size % 14:
            raise ValueError("DINOv2 input size must be a multiple of 14")
        self.model = timm.create_model(arch, pretrained=False, num_classes=0, img_size=518, dynamic_img_size=True)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = {k: v for k, v in state.items() if k != "mask_token"}     # only used during pretraining
        self.model.load_state_dict(state, strict=True)
        self.model.eval().requires_grad_(False).to(device)
        self.device, self.batch_size, self.amp = device, batch_size, amp and device.startswith("cuda")
        self.input_size, self.name, self.checksum = input_size, variant, checksum

    def fingerprint(self) -> dict:
        return {**super().fingerprint(), "input_size": self.input_size}

    def preprocess(self, crops):
        import torch
        return torch.from_numpy(np.stack([to_tensor_array(c, self.input_size) for c in crops])).to(self.device)

    def forward(self, x):
        return self.model.forward_features(x)[:, 0]

    def embed(self, crops):
        import torch

        def run(batch):
            with torch.inference_mode(), torch.autocast("cuda", enabled=self.amp):
                return self.forward(self.preprocess(batch)).float().cpu().numpy()
        return adaptive_batches(crops, run, self.batch_size)

    def finetune_blocks(self, n: int) -> list:
        return [*self.model.blocks[-n:], self.model.norm]


class BioClipEncoder(VisualEncoder):
    """BioCLIP / BioCLIP 2 image tower (open_clip), trained on tree-of-life images. Also embeds species names,
    which allows zero-shot classification and helps species with few training images."""
    pretrained = True

    def __init__(self, variant: str, folder: str | Path, device: str = "cpu", batch_size: int = 32, amp: bool = True,
                 checksum: str | None = None, model=None, preprocess=None, tokenizer=None):
        import open_clip
        if model is None:
            model, _, preprocess = open_clip.create_model_and_transforms(f"local-dir:{Path(folder).resolve()}")
            tokenizer = open_clip.get_tokenizer(f"local-dir:{Path(folder).resolve()}")
        self.model, self.transform, self.tokenizer = model.eval().requires_grad_(False).to(device), preprocess, tokenizer
        self.device, self.batch_size, self.amp = device, batch_size, amp and device.startswith("cuda")
        self.name, self.checksum = variant, checksum
        self.dim = int(self.model.visual.output_dim)

    def preprocess(self, crops):
        import torch
        return torch.stack([self.transform(c) for c in crops]).to(self.device)

    def forward(self, x):
        return self.model.encode_image(x)

    def embed(self, crops):
        import torch

        def run(batch):
            with torch.inference_mode(), torch.autocast("cuda", enabled=self.amp):
                return self.forward(self.preprocess(batch)).float().cpu().numpy()
        return adaptive_batches(crops, run, self.batch_size)

    def text_embed(self, names: list[str]) -> np.ndarray:
        """Unit-length text embedding per name, averaged over prompt templates."""
        import torch
        out = []
        with torch.inference_mode():
            for n in names:
                tok = self.tokenizer([t.format(n) for t in ZERO_SHOT_TEMPLATES]).to(self.device)
                e = self.model.encode_text(tok).float()
                e = torch.nn.functional.normalize(e, dim=-1).mean(0)
                out.append(torch.nn.functional.normalize(e, dim=0).cpu().numpy())
        return np.stack(out)

    @property
    def logit_scale(self) -> float:
        return float(self.model.logit_scale.exp().clamp(max=100))

    def finetune_blocks(self, n: int) -> list:
        return list(self.model.visual.transformer.resblocks[-n:])


def build_visual_encoder(cfg) -> VisualEncoder:
    kind = cfg.image.encoder
    if kind == "handcrafted":
        return HandcraftedVisualEncoder()
    if kind in DINO:
        path, _, info = resolve(cfg.paths.weights, DINO[kind][1])
        return DinoV2Encoder(kind, path, resolve_device(cfg.runtime.device), cfg.runtime.initial_batch_size,
                             cfg.runtime.mixed_precision, cfg.image.input_size, info["sha256"])
    if kind in BIOCLIP:
        path, _, info = resolve(cfg.paths.weights, BIOCLIP[kind][1])
        return BioClipEncoder(kind, path, resolve_device(cfg.runtime.device), cfg.runtime.initial_batch_size,
                              cfg.runtime.mixed_precision, info["sha256"])
    raise ValueError(f"unknown visual encoder: {kind}")
