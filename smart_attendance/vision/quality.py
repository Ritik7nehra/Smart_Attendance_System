"""Reject enrollment samples that would make weak templates."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .detector import Face


@dataclass
class QualityReport:
    score: float
    sharpness: float
    brightness: float
    yaw: float
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def yaw_proxy(landmarks: np.ndarray) -> float:
    """Signed sideways nose offset, in units of the eye distance.

    About 0 for a frontal face. Positive when the nose moves towards the right of the
    image, which means the person turned their head to their own left.
    """
    right_eye, left_eye, nose, right_mouth, left_mouth = np.asarray(landmarks, dtype=np.float64)
    axis = left_eye - right_eye
    span = float(axis @ axis)
    if span < 1e-9:
        return 0.0
    middle = (right_eye + left_eye + right_mouth + left_mouth) / 4.0
    return float((nose - middle) @ axis / span)


def assess(
    image_bgr: np.ndarray,
    face: Face,
    min_size: int = 80,
    min_sharpness: float = 40.0,
    max_yaw: float = 0.35,
) -> QualityReport:
    height, width = image_bgr.shape[:2]
    x, y, w, h = face.box
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(width, int(x + w)), min(height, int(y + h))
    yaw = yaw_proxy(face.landmarks)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return QualityReport(0.0, 0.0, 0.0, yaw, ["face is outside the frame"])

    gray = cv2.cvtColor(image_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())

    problems = []
    if min(w, h) < min_size:
        problems.append("face is too small; move closer")
    if sharpness < min_sharpness:
        problems.append("image is blurry; hold still")
    if not 40.0 <= brightness <= 215.0:
        problems.append("lighting is too dark or too bright")
    if abs(yaw) > max_yaw:
        problems.append("look straight at the camera")

    score = (
        min(1.0, min(w, h) / 160.0)
        * min(1.0, sharpness / 200.0)
        * max(0.0, 1.0 - abs(brightness - 127.0) / 127.0)
        * max(0.0, 1.0 - abs(yaw))
    )
    return QualityReport(float(score), sharpness, brightness, yaw, problems)
