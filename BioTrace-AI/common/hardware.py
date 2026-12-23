"""Device detection and adaptive batching."""
from __future__ import annotations

import os
import platform
from typing import Callable, Sequence

import numpy as np

from .io import get_logger

log = get_logger(__name__)


def resolve_device(requested: str = "auto") -> str:
    import torch
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available; set runtime.device to 'auto' or 'cpu'.")
    return requested


def hardware_report() -> dict:
    import torch
    gpus = []
    for i in range(torch.cuda.device_count() if torch.cuda.is_available() else 0):
        props = torch.cuda.get_device_properties(i)
        gpus.append({"index": i, "name": props.name, "vram_gb": round(props.total_memory / 2**30, 1)})
    return {"python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "torch": torch.__version__, "cuda": torch.version.cuda, "gpus": gpus,
            "note": "VRAM is per GPU; it is never pooled across devices."}


def gpu_memory_mb() -> dict:
    import torch
    if not torch.cuda.is_available():
        return {}
    return {f"cuda:{i}": round(torch.cuda.max_memory_allocated(i) / 2**20, 1) for i in range(torch.cuda.device_count())}


def adaptive_batches(items: Sequence, fn: Callable[[Sequence], np.ndarray], batch_size: int) -> np.ndarray:
    """Run fn over items, halving the batch size whenever CUDA runs out of memory."""
    import torch
    out, i, size = [], 0, max(1, batch_size)
    while i < len(items):
        try:
            out.append(fn(items[i:i + size]))
            i += size
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if size == 1:
                raise
            size = max(1, size // 2)
            log.warning("CUDA out of memory; batch size reduced to %d", size)
    return np.concatenate(out) if out else np.empty((0,))
