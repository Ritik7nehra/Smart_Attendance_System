"""Collect several good, consistent samples of one person before enrolling them."""
from __future__ import annotations

import numpy as np

from ..db import Database, GalleryEntry, normalize_name
from .embedders import Embedder
from .matcher import Gallery
from .pipeline import load_gallery
from .quality import assess


class EnrollmentSession:
    def __init__(
        self,
        db: Database,
        detector,
        embedder: Embedder,
        name: str,
        threshold: float | None = None,
        allow_duplicate: bool = False,
        gate=None,
    ):
        self.gate = gate  # an optional generative QualityModel
        self.db = db
        self.detector = detector
        self.embedder = embedder
        self.name = normalize_name(name)
        self.threshold = embedder.default_threshold if threshold is None else threshold
        self.allow_duplicate = allow_duplicate
        self.samples: list[tuple[np.ndarray, float]] = []
        existing = db.person_id(self.name)
        if existing is not None and any(
            e.person_id == existing for e in db.gallery(embedder.name)
        ):
            raise ValueError(f"{self.name!r} is already enrolled.")
        self._others = load_gallery(db, embedder, self.threshold, margin=0.0)

    def add(self, frame: np.ndarray) -> tuple[bool, str]:
        """Try to add one sample; returns (accepted, message for the operator)."""
        faces = self.detector.detect(frame)
        if len(faces) != 1:
            return False, f"Please show exactly one face (found {len(faces)})."
        report = assess(frame, faces[0])
        if not report.ok:
            return False, "Not used: " + "; ".join(report.problems) + "."
        if self.gate is not None and self.gate.unusual(frame, faces[0]):
            return False, ("Not used: the face-quality model finds this unlike a clear face; "
                           "uncover your face and try again.")
        vector = self.embedder.embed(frame, faces[0])

        if self.samples:
            own = Gallery(
                [GalleryEntry(0, self.name, v) for v, _ in self.samples],
                metric=self.embedder.metric,
                threshold=self.threshold,
            )
            if not own.match(vector).known:
                return False, "Not used: this does not look like the earlier samples."

        other = self._others.match(vector)
        if other.known and other.name != self.name and not self.allow_duplicate:
            return False, f"Not used: this face matches {other.name!r}, who is already enrolled."

        self.samples.append((vector, report.score))
        return True, f"Sample {len(self.samples)} captured."

    def commit(self, consent: bool = False, actor: str = "app") -> int:
        """Store the samples. Face data is never kept without the person's agreement."""
        if not consent:
            raise ValueError("Enrollment needs the person's consent; nothing was saved.")
        return self.db.enroll(self.name, self.embedder.name, self.samples, consent=True,
                              actor=actor)
