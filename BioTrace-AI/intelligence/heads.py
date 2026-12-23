"""Trainable heads, pooling and calibration. Training and inference both call the functions in this file."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn


class Standardizer(nn.Module):
    """Feature scaling stored with the head so it can never be lost or mismatched."""

    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))

    def fit(self, E: np.ndarray) -> "Standardizer":
        self.mean.copy_(torch.as_tensor(E.mean(0), dtype=torch.float32))
        self.std.copy_(torch.as_tensor(np.maximum(E.std(0), 1e-4), dtype=torch.float32))
        return self

    def forward(self, x):
        return (x - self.mean) / self.std


class LinearHead(nn.Module):
    kind = "linear"

    def __init__(self, in_dim: int, out_dim: int, **_):
        super().__init__()
        self.arch = {"kind": self.kind, "in_dim": in_dim, "out_dim": out_dim}
        self.scale, self.fc = Standardizer(in_dim), nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.fc(self.scale(x))


class MLPHead(nn.Module):
    kind = "mlp"

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 256, dropout: float = 0.2, **_):
        super().__init__()
        self.arch = {"kind": self.kind, "in_dim": in_dim, "out_dim": out_dim, "hidden": hidden, "dropout": dropout}
        self.scale = Standardizer(in_dim)
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, out_dim))

    def forward(self, x):
        return self.net(self.scale(x))


class KNNHead(nn.Module):
    """Cosine k-nearest-neighbour votes, expressed as logits."""
    kind = "knn"

    def __init__(self, in_dim: int, out_dim: int, n_refs: int = 1, k: int = 5, mode: str = "sigmoid", **_):
        super().__init__()
        self.arch = {"kind": self.kind, "in_dim": in_dim, "out_dim": out_dim, "n_refs": n_refs, "k": k, "mode": mode}
        self.k, self.mode, self.scale = k, mode, Standardizer(in_dim)
        self.register_buffer("refs", torch.zeros(n_refs, in_dim))
        self.register_buffer("labels", torch.zeros(n_refs, out_dim))

    def forward(self, x):
        z = nn.functional.normalize(self.scale(x), dim=-1)
        sim, idx = (z @ self.refs.T).topk(min(self.k, len(self.refs)), dim=-1)
        w = torch.softmax(sim * 10, dim=-1).unsqueeze(-1)
        p = (self.labels[idx] * w).sum(1).clamp(0.01, 0.99)
        return torch.logit(p) if self.mode == "sigmoid" else torch.log(p)


class CosineHead(nn.Module):
    """Cosine similarity to fixed class vectors, e.g. text embeddings of species names (zero-shot)."""
    kind = "cosine"

    def __init__(self, in_dim: int, out_dim: int, scale: float = 100.0, **_):
        super().__init__()
        self.arch = {"kind": self.kind, "in_dim": in_dim, "out_dim": out_dim, "scale": scale}
        self.scale_factor = scale
        self.register_buffer("classes", torch.zeros(out_dim, in_dim))
        self.scale = Standardizer(in_dim)          # kept at identity; present so every head has the same interface

    def forward(self, x):
        return self.scale_factor * nn.functional.normalize(x, dim=-1) @ self.classes.T


HEADS = {h.kind: h for h in (LinearHead, MLPHead, KNNHead, CosineHead)}


def save_head(head: nn.Module, path: str | Path, **meta) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": head.arch, "state_dict": {k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()},
                "meta": meta}, path)


def load_head(path: str | Path) -> tuple[nn.Module, dict]:
    blob = torch.load(path, map_location="cpu", weights_only=True)      # tensors and plain containers only
    head = HEADS[blob["arch"]["kind"]](**{k: v for k, v in blob["arch"].items() if k != "kind"})
    head.load_state_dict(blob["state_dict"])
    return head.eval(), blob["meta"]


@torch.inference_mode()
def predict_logits(head: nn.Module, E: np.ndarray) -> np.ndarray:
    if len(E) == 0:
        return np.zeros((0, head.arch["out_dim"]), np.float32)
    head.eval()
    device = next(head.buffers()).device
    return head(torch.as_tensor(E, dtype=torch.float32, device=device)).cpu().numpy()


def segment_lse(logits: torch.Tensor, bag: torch.Tensor, n_bags: int) -> torch.Tensor:
    """Log-mean-exp over each bag: a smooth maximum, so one calling window can carry a whole recording."""
    idx = bag[:, None].expand_as(logits)
    top = torch.full((n_bags, logits.shape[1]), -torch.inf, device=logits.device, dtype=logits.dtype)
    top = top.scatter_reduce(0, idx, logits, "amax", include_self=True)
    total = torch.zeros_like(top).scatter_add(0, idx, torch.exp(logits - top[bag]))
    count = torch.bincount(bag, minlength=n_bags).to(logits.dtype)[:, None]
    return top + torch.log(total / count)


def pool_logits(logits: np.ndarray, bag: np.ndarray | None = None) -> np.ndarray:
    """(n, K) window/region logits -> (bags, K). One bag when `bag` is omitted."""
    bag = np.zeros(len(logits), int) if bag is None else np.asarray(bag)
    return segment_lse(torch.as_tensor(logits), torch.as_tensor(bag, dtype=torch.long), int(bag.max()) + 1).numpy()


class Calibrator:
    """Platt scaling for sigmoid outputs, temperature scaling for softmax outputs."""

    def __init__(self, mode: str, a: float = 1.0, b: float = 0.0, fitted: bool = False, n: int = 0):
        self.mode, self.a, self.b, self.fitted, self.n = mode, float(a), float(b), fitted, int(n)

    def __call__(self, logits: np.ndarray) -> np.ndarray:
        z = np.asarray(logits, float) * self.a + self.b
        if self.mode == "sigmoid":
            return 1 / (1 + np.exp(-np.clip(z, -50, 50)))
        z = z - z.max(-1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(-1, keepdims=True)

    def fit(self, logits: np.ndarray, Y: np.ndarray, M: np.ndarray | None = None, min_samples: int = 20) -> "Calibrator":
        from scipy.optimize import minimize
        self.n = len(logits)
        if len(logits) < min_samples or Y.sum() == 0:
            return self          # identity; `fitted` stays False and is reported
        if self.mode == "sigmoid":
            M = np.ones_like(Y) if M is None else M
            if not ((Y == 0) & (M > 0)).any():
                return self

            def loss(p):
                z = logits * np.exp(p[0]) + p[1]
                return float(((np.logaddexp(0, z) - Y * z) * M).sum() / M.sum()) + 1e-3 * (p[0] ** 2 + p[1] ** 2)
            r = minimize(loss, [0.0, 0.0], method="Nelder-Mead")
            self.a, self.b = float(np.exp(r.x[0])), float(r.x[1])
        else:
            def loss(p):
                z = logits * np.exp(p[0])
                z = z - z.max(1, keepdims=True)
                return -float((Y * (z - np.log(np.exp(z).sum(1, keepdims=True)))).sum() / len(Y)) + 1e-3 * p[0] ** 2
            r = minimize(loss, [0.0], method="Nelder-Mead")
            self.a = float(np.exp(r.x[0]))
        self.fitted = True
        return self

    def to_dict(self) -> dict:
        return {"mode": self.mode, "a": self.a, "b": self.b, "fitted": self.fitted, "n": self.n}

    @classmethod
    def from_dict(cls, d: dict) -> "Calibrator":
        return cls(**d)
