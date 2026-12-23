"""Acoustic encoders behind one interface: BEATs (primary), Perch v2 (optional), handcrafted (baseline)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common.hardware import adaptive_batches, resolve_device
from common.io import get_logger
from preprocessing.audio import Windows, acoustic_features

from .weights import resolve

log = get_logger(__name__)


class AudioEncoder:
    name: str
    dim: int
    sample_rate: int
    checksum: str | None = None
    pretrained = False

    def fingerprint(self) -> dict:
        """Identity used by caches and bundles. A classifier only works with the encoder it was trained on."""
        return {"name": self.name, "dim": self.dim, "sample_rate": self.sample_rate, "checksum": self.checksum}

    def embed(self, w: Windows) -> np.ndarray:
        raise NotImplementedError


class HandcraftedAudioEncoder(AudioEncoder):
    """MFCC and spectral statistics. Not a learned representation: baseline and no-weights mode."""
    name = "handcrafted-audio-v1"

    def __init__(self, cfg):
        self.mel, self.sample_rate = cfg.audio.mel, cfg.audio.handcrafted.sample_rate
        self.dim = len(acoustic_features(np.zeros(self.sample_rate, np.float32), self.sample_rate, self.mel))

    def fingerprint(self) -> dict:
        return {**super().fingerprint(), "mel": self.mel.to_dict()}

    def embed(self, w: Windows) -> np.ndarray:
        # Only valid samples are used, so padding never influences the descriptor.
        return np.stack([acoustic_features(x[:n], self.sample_rate, self.mel) for x, n in zip(w.samples, w.valid)])


class BeatsEncoder(AudioEncoder):
    """Microsoft BEATs with mask-aware mean pooling over time-frequency tokens."""
    sample_rate, pretrained = 16000, True

    def __init__(self, checkpoint: str | Path, device: str = "cpu", batch_size: int = 32, amp: bool = True,
                 checksum: str | None = None):
        import torch

        from .third_party.beats.BEATs import BEATs, BEATsConfig
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not {"cfg", "model"} <= set(state):
            raise ValueError("not a BEATs checkpoint: expected keys 'cfg' and 'model'")
        config = BEATsConfig(dict(state["cfg"]))       # checkpoint-specific architecture
        if config.finetuned_model:
            raise ValueError("this is an AudioSet fine-tuned BEATs checkpoint; use the pre-trained encoder")
        self.model = BEATs(config)
        self.model.load_state_dict(state["model"])
        self.model.eval().requires_grad_(False).to(device)
        self.device, self.batch_size, self.amp = device, batch_size, amp and device.startswith("cuda")
        self.dim, self.name, self.checksum = config.encoder_embed_dim, "beats-iter3plus", checksum

    def forward(self, x, pad):
        """Differentiable embedding of a batch: (B, samples), (B, samples) -> (B, dim)."""
        tokens, mask = self.model.extract_features(x, padding_mask=pad)
        keep = torch_ones_like(tokens, mask)
        return (tokens * keep).sum(1) / keep.sum(1).clamp(min=1)

    def embed(self, w: Windows) -> np.ndarray:
        import torch
        pad = w.padding_mask

        def run(idx):
            idx = np.asarray(idx)
            x = torch.from_numpy(w.samples[idx]).to(self.device)
            p = torch.from_numpy(pad[idx]).to(self.device)
            with torch.inference_mode(), torch.autocast("cuda", enabled=self.amp):
                out = self.forward(x, p).float().cpu().numpy()
            if self.amp and not np.isfinite(out).all():
                # Half precision can overflow inside BEATs; the batch is recomputed in full precision.
                with torch.inference_mode():
                    out = self.forward(x, p).float().cpu().numpy()
            return out
        return adaptive_batches(np.arange(len(w.samples)), run, self.batch_size)

    def finetune_blocks(self, n: int) -> list:
        return list(self.model.encoder.layers[-n:])


def torch_ones_like(tokens, mask):
    import torch
    if mask is None:
        return torch.ones(tokens.shape[:2] + (1,), device=tokens.device, dtype=tokens.dtype)
    return (~mask).unsqueeze(-1).to(tokens.dtype)


class PerchEncoder(AudioEncoder):
    """Google Perch v2 through the official perch-hoplite package (32 kHz, 5 s windows)."""
    sample_rate, dim, pretrained, name = 32000, 1536, True, "perch-v2"

    def __init__(self, model_dir: str | Path | None = None, checksum: str | None = None):
        try:
            from perch_hoplite.zoo import model_configs
        except ImportError as exc:
            raise RuntimeError("Perch needs its own environment: pip install -r requirements-perch.txt") from exc
        preset = model_configs.get_preset_model_config("perch_v2")
        if model_dir:
            preset.model_config.model_path = str(model_dir)
            preset.model_config.tfhub_version = None     # load the local SavedModel instead of downloading
        self.model = preset.load_model()
        self.checksum, self.dim = checksum, preset.embedding_dim

    def embed(self, w: Windows) -> np.ndarray:
        if abs(w.samples.shape[1] - 5 * self.sample_rate) > 1:
            raise ValueError("Perch v2 requires 5-second windows; set audio.window_seconds to 5.0")
        out = [np.asarray(self.model.embed(x).embeddings, np.float32).reshape(-1, self.dim).mean(0) for x in w.samples]
        return np.stack(out)


class PerchOnnxEncoder(AudioEncoder):
    """Perch v2 as ONNX (the `perch_v2_onnx` preset of Google's perch-hoplite), run with onnxruntime: no TensorFlow.
    Preprocessing follows perch-hoplite: 5 s windows at 32 kHz, mean removed, peak normalised to 0.25."""
    sample_rate, dim, pretrained, name = 32000, 1536, True, "perch-v2-onnx"
    TARGET_PEAK = 0.25

    def __init__(self, model_path: str | Path, device: str = "cpu", batch_size: int = 32, checksum: str | None = None):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("Perch ONNX needs onnxruntime: pip install onnxruntime (or onnxruntime-gpu)") from exc
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.startswith("cuda") else ["CPUExecutionProvider"]
        providers = [p for p in providers if p in ort.get_available_providers()] or ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.input = self.session.get_inputs()[0].name
        outputs = [o.name for o in self.session.get_outputs()]
        if "embedding" not in outputs:
            raise ValueError(f"not a Perch v2 ONNX model: outputs are {outputs}")
        self.batch_size, self.checksum = batch_size, checksum
        self.dim = int(self.session.get_outputs()[outputs.index("embedding")].shape[-1] or 1536)

    def embed(self, w: Windows) -> np.ndarray:
        if abs(w.samples.shape[1] - 5 * self.sample_rate) > 1:
            raise ValueError("Perch v2 requires 5-second windows; set audio.window_seconds to 5.0")
        x = w.samples - w.samples.mean(1, keepdims=True)
        x = np.where(w.padding_mask, 0.0, x)
        peak = np.abs(x).max(1, keepdims=True)
        x = np.divide(x, peak, out=np.zeros_like(x), where=peak > 0) * self.TARGET_PEAK
        out = [self.session.run(["embedding"], {self.input: x[i:i + self.batch_size].astype(np.float32)})[0]
               for i in range(0, len(x), self.batch_size)]
        return np.concatenate(out).reshape(len(x), -1).astype(np.float32)


class CombinedAudioEncoder(AudioEncoder):
    """Concatenates several encoders' embeddings (e.g. BEATs + Perch). Windows arrive at the highest sample rate and
    are resampled for each member, keeping the same windows and padding."""

    def __init__(self, members: list[AudioEncoder]):
        self.members = members
        self.sample_rate = max(m.sample_rate for m in members)
        self.dim = sum(m.dim for m in members)
        self.name = "+".join(m.name for m in members)
        self.pretrained = any(m.pretrained for m in members)
        self.checksum = "+".join(str(m.checksum) for m in members)

    def fingerprint(self) -> dict:
        return {"name": self.name, "dim": self.dim, "sample_rate": self.sample_rate, "members": [m.fingerprint() for m in self.members]}

    def embed(self, w: Windows) -> np.ndarray:
        from preprocessing.audio import resample
        parts = []
        for m in self.members:
            if m.sample_rate == w.sample_rate:
                parts.append(m.embed(w))
                continue
            size = int(round(w.samples.shape[1] * m.sample_rate / w.sample_rate))
            x = np.zeros((len(w.samples), size), np.float32)
            valid = np.minimum(np.round(w.valid * m.sample_rate / w.sample_rate).astype(np.int64), size)
            for i, (row, n) in enumerate(zip(w.samples, w.valid)):
                y = resample(row[:n], w.sample_rate, m.sample_rate)[:size]
                x[i, :len(y)] = y
            parts.append(m.embed(Windows(x, valid, w.starts, m.sample_rate, w.duration, w.time_scale)))
        return np.concatenate(parts, axis=1).astype(np.float32)


def build_audio_encoder(cfg) -> AudioEncoder:
    """Builds exactly the configured encoder; missing weights raise instead of switching encoder."""
    kind = cfg.audio.encoder
    if "+" in kind:
        import copy
        members = []
        for part in kind.split("+"):
            c = copy.deepcopy(cfg)
            c.audio["encoder"] = part
            members.append(build_audio_encoder(c))
        return CombinedAudioEncoder(members)
    if kind == "handcrafted":
        return HandcraftedAudioEncoder(cfg)
    if kind == "beats":
        path, _, info = resolve(cfg.paths.weights, cfg.audio.beats.checkpoint)
        return BeatsEncoder(path, resolve_device(cfg.runtime.device), cfg.runtime.initial_batch_size,
                            cfg.runtime.mixed_precision, info["sha256"])
    if kind == "perch_v2_onnx":
        path, _, info = resolve(cfg.paths.weights, "perch_v2.onnx")
        return PerchOnnxEncoder(path, resolve_device(cfg.runtime.device), cfg.runtime.initial_batch_size, info["sha256"])
    if kind == "perch_v2":
        local = Path(cfg.paths.weights) / "perch_v2"
        if local.exists():
            path, _, info = resolve(cfg.paths.weights, "perch_v2")
            return PerchEncoder(path, info["sha256"])
        return PerchEncoder()
    raise ValueError(f"unknown audio encoder: {kind}")
