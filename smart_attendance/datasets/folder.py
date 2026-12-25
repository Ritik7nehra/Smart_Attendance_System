"""Real, consented face data laid out as ``root/<person>/<photo>.jpg``."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..vision.alignment import align_face

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_face_folder(
    root: Path, detector, size: int = 112
) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    """Detect and align every photo. Returns RGB crops, labels, names and the number of
    photos skipped because no face (or more than one) was found."""
    images, labels, names, skipped = [], [], [], 0
    for directory in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        crops = []
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() not in EXTENSIONS:
                continue
            image = cv2.imread(str(path))
            faces = [] if image is None else detector.detect(image)
            if len(faces) != 1:
                skipped += 1
                continue
            crop = align_face(image, faces[0].landmarks, size)
            crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        if crops:
            labels += [len(names)] * len(crops)
            images += crops
            names.append(directory.name)
    if not images:
        raise ValueError(f"No usable face photos under {root}")
    return np.stack(images), np.array(labels, dtype=np.int64), names, skipped
