"""Shared fixtures. Fake face models keep the tests offline and deterministic."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from smart_attendance.config import Settings
from smart_attendance.db import Database
from smart_attendance.vision.detector import Face

torch.set_num_threads(2)

PEOPLE = {"asha": (200, 60, 60), "bilal": (60, 200, 60), "chen": (60, 60, 200)}
FRONTAL = np.array([[40, 50], [80, 50], [60, 70], [45, 90], [75, 90]], dtype=np.float32)


def photo(person: str | None, seed: int = 0) -> np.ndarray:
    """A noisy tinted image; the tint is the 'identity'. None gives an empty scene."""
    if person is None:
        return np.zeros((160, 160, 3), np.uint8)
    noise = np.random.default_rng(seed).integers(-35, 36, (160, 160, 3))
    return np.clip(np.array(PEOPLE[person]) + noise, 0, 255).astype(np.uint8)


class FakeDetector:
    def __init__(self):
        self.landmarks = FRONTAL.copy()

    def detect(self, image):
        if image.max() == 0:
            return []
        return [Face((20.0, 20.0, 120.0, 120.0), self.landmarks.copy(), 0.99)]


class FakeEmbedder:
    name = "sface"
    metric = "cosine"
    default_threshold = 0.8

    def embed(self, image, face):
        vector = image.reshape(-1, 3).mean(0).astype(np.float32) - 100.0
        return vector / np.linalg.norm(vector)


@pytest.fixture
def settings(tmp_path, monkeypatch) -> Settings:
    for name in ("SA_API_KEY", "SA_AGENT", "SA_ALLOWED_HOSTS", "SA_MLFLOW_URI", "SA_MODEL_DIR",
                 "SA_ALLOW_CHECKIN", "SA_ASSISTANT_INSIGHTS", "SA_MATCH_THRESHOLD",
                 "SA_MATCH_MARGIN", "SA_DETECTOR_SCORE", "SA_BACKEND", "SA_QUALITY_GATE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SA_DATA_DIR", str(tmp_path / "data"))
    return Settings(data_dir=tmp_path / "data", match_threshold=0.8, match_margin=0.05)


@pytest.fixture
def db(settings) -> Database:
    return Database(settings.db_path)


def enroll(db: Database, person: str, name: str | None = None) -> int:
    embedder = FakeEmbedder()
    samples = [(embedder.embed(photo(person, seed), None), 1.0) for seed in range(3)]
    return db.enroll(name or person.title(), embedder.name, samples, consent=True)
