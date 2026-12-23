"""Biological presence: is there an animal signal at all, whatever the species?"""
from __future__ import annotations

import numpy as np

from .heads import Calibrator, load_head, predict_logits


class BiologicalDetector:
    """Binary head trained on verified wildlife against verified non-biological material."""

    def __init__(self, head, calibrator: Calibrator):
        self.head, self.calibrator = head, calibrator

    @classmethod
    def load(cls, path, calibration: dict) -> "BiologicalDetector":
        return cls(load_head(path)[0], Calibrator.from_dict(calibration))

    def score(self, E: np.ndarray) -> np.ndarray:
        """Calibrated presence per window or region."""
        return self.calibrator(predict_logits(self.head, E))[:, 0]
