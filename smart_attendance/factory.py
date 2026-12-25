"""Build the detector and embedder the settings ask for."""
from __future__ import annotations

import sys
from pathlib import Path

from . import zoo
from .config import Settings

BACKENDS = ("sface", "dlib")


def make_detector(settings: Settings):
    from .vision.detector import YuNetDetector

    return YuNetDetector(zoo.require(zoo.YUNET, settings), settings.detector_score)


def make_embedder(settings: Settings, backend: str = "sface"):
    from .vision import embedders

    if backend == "sface":
        return embedders.SFaceEmbedder(zoo.require(zoo.SFACE, settings))
    if backend == "dlib":
        return embedders.DlibEmbedder()
    if backend.startswith("torch:"):
        return embedders.TorchEmbedder(Path(backend[len("torch:"):]))
    raise ValueError(f"Unknown backend {backend!r}; use sface, dlib or torch:<checkpoint>.")


def liveness_model_path(settings: Settings) -> Path:
    return settings.model_dir / "liveness_lstm.pt"


def load_liveness_model(settings: Settings):
    """The optional learned liveness model; None means use geometry alone."""
    path = liveness_model_path(settings)
    if not path.exists():
        return None
    try:
        import torch

        from .models.sequence import LSTMClassifier
    except ModuleNotFoundError:
        print("PyTorch is not installed: liveness uses the geometric check alone.",
              file=sys.stderr)
        return None
    from .vision.liveness import FEATURE_DIM

    model = LSTMClassifier(FEATURE_DIM)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def settings_threshold(settings: Settings, backend: str) -> float | None:
    """The configured threshold applies to SFace; other models keep their own default."""
    return settings.match_threshold if backend == "sface" else None
