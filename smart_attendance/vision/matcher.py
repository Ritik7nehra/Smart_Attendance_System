"""Open-set identification against the enrolled gallery."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..db import GalleryEntry


@dataclass(frozen=True)
class Match:
    person_id: int | None
    name: str | None
    score: float  # higher is better; negative distance for euclidean models
    runner_up: float

    @property
    def known(self) -> bool:
        return self.person_id is not None


class Gallery:
    """Scores a probe against every template; a person's score is their best template."""

    def __init__(
        self,
        entries: Sequence[GalleryEntry],
        metric: str = "cosine",
        threshold: float = 0.363,
        margin: float = 0.0,
    ):
        if metric not in ("cosine", "euclidean"):
            raise ValueError(f"Unknown metric {metric!r}")
        self.metric = metric
        self.margin = margin
        self.revision: int | None = None  # of the database it was loaded from
        # For euclidean models the threshold is a maximum distance.
        self.min_score = threshold if metric == "cosine" else -threshold
        self.ids: list[int] = []
        self.names: list[str] = []
        owners, vectors = [], []
        index_of: dict[int, int] = {}
        for entry in entries:
            if entry.person_id not in index_of:
                index_of[entry.person_id] = len(self.ids)
                self.ids.append(entry.person_id)
                self.names.append(entry.name)
            owners.append(index_of[entry.person_id])
            vectors.append(np.asarray(entry.embedding, dtype=np.float32))
        self._owners = np.array(owners, dtype=np.int64)
        matrix = np.stack(vectors) if vectors else np.zeros((0, 0), dtype=np.float32)
        if metric == "cosine" and len(matrix):
            matrix = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        self._matrix = matrix

    def __len__(self) -> int:
        return len(self.ids)

    def similar(self, first: np.ndarray, second: np.ndarray) -> bool:
        """Are two embeddings close enough to be one face, by this model's threshold?"""
        a = np.asarray(first, dtype=np.float32).reshape(-1)
        b = np.asarray(second, dtype=np.float32).reshape(-1)
        if self.metric == "cosine":
            a = a / max(float(np.linalg.norm(a)), 1e-12)
            b = b / max(float(np.linalg.norm(b)), 1e-12)
            return float(a @ b) >= self.min_score
        return -float(np.linalg.norm(a - b)) >= self.min_score

    def scores(self, probe: np.ndarray) -> np.ndarray:
        probe = np.asarray(probe, dtype=np.float32).reshape(-1)
        if not self.ids:
            return np.zeros(0, dtype=np.float32)
        if self.metric == "cosine":
            probe = probe / max(float(np.linalg.norm(probe)), 1e-12)
            per_template = self._matrix @ probe
        else:
            per_template = -np.linalg.norm(self._matrix - probe, axis=1)
        best = np.full(len(self.ids), -np.inf, dtype=np.float32)
        np.maximum.at(best, self._owners, per_template)
        return best

    def match(self, probe: np.ndarray) -> Match:
        scores = self.scores(probe)
        if not len(scores):
            return Match(None, None, float("-inf"), float("-inf"))
        order = np.argsort(scores)[::-1]
        best = int(order[0])
        score = float(scores[best])
        runner_up = float(scores[order[1]]) if len(order) > 1 else float("-inf")
        if score < self.min_score or score - runner_up < self.margin:
            return Match(None, None, score, runner_up)
        return Match(self.ids[best], self.names[best], score, runner_up)
