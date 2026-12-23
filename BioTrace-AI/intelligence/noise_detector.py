"""Environmental and anthropogenic noise classes. Noise and animals can be present together."""
from __future__ import annotations

import numpy as np

from .heads import Calibrator, load_head, predict_logits


class NoiseDetector:
    def __init__(self, head, calibrator: Calibrator, classes: list[str]):
        self.head, self.calibrator, self.classes = head, calibrator, classes

    @classmethod
    def load(cls, path, calibration: dict) -> "NoiseDetector":
        head, meta = load_head(path)
        return cls(head, Calibrator.from_dict(calibration), list(meta["classes"]))

    def scores(self, E: np.ndarray) -> np.ndarray:
        """(windows, classes) calibrated scores; the overall noise score is their maximum."""
        return self.calibrator(predict_logits(self.head, E))

    def summarise(self, S: np.ndarray, top: int = 3) -> list[dict]:
        if not len(S):
            return []
        best = S.max(0)
        return [{"label": self.classes[i], "score": round(float(best[i]), 4)} for i in np.argsort(-best)[:top]]
