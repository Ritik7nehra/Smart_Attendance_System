"""YuNet face detector: a small anchor-free CNN that also predicts five landmarks."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Face:
    """``landmarks`` order: right eye, left eye, nose tip, right and left mouth corners.

    "Right" is the person's right, which appears on the left side of the image.
    """

    box: tuple[float, float, float, float]  # x, y, width, height
    landmarks: np.ndarray  # (5, 2) float32
    score: float

    def to_row(self) -> np.ndarray:
        """The 15-value layout OpenCV's face recognizer expects."""
        return np.array(
            [*self.box, *self.landmarks.reshape(-1), self.score], dtype=np.float32
        )

    def scaled(self, factor: float) -> Face:
        return Face(
            tuple(v * factor for v in self.box), self.landmarks * factor, self.score
        )


class YuNetDetector:
    def __init__(self, model_path: Path, score_threshold: float = 0.8, max_side: int = 640):
        self.max_side = max_side
        self._net = cv2.FaceDetectorYN.create(
            str(model_path), "", (320, 320), score_threshold, 0.3, 5000
        )

    def detect(self, image_bgr: np.ndarray) -> list[Face]:
        height, width = image_bgr.shape[:2]
        scale = min(1.0, self.max_side / max(height, width))
        resized = image_bgr
        if scale < 1.0:
            resized = cv2.resize(image_bgr, (round(width * scale), round(height * scale)))
        self._net.setInputSize((resized.shape[1], resized.shape[0]))
        _, rows = self._net.detect(resized)
        if rows is None:
            return []
        faces = [
            Face(
                box=tuple(float(v) for v in row[0:4]),
                landmarks=np.asarray(row[4:14], dtype=np.float32).reshape(5, 2),
                score=float(row[14]),
            ).scaled(1.0 / scale)
            for row in rows
        ]
        return sorted(faces, key=lambda f: f.box[2] * f.box[3], reverse=True)
