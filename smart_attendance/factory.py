"""Build the detector and embedder the settings ask for."""
from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path

from . import zoo
from .config import Settings

BACKEND_HELP = "sface (default), dlib, registry, torch:<checkpoint.pt> or onnx:<model.onnx>"


def make_detector(settings: Settings):
    from .vision.detector import YuNetDetector

    return YuNetDetector(zoo.require(zoo.YUNET, settings), settings.detector_score)


def make_embedder(settings: Settings, backend: str | None = None):
    from .vision import embedders

    backend = backend or settings.backend
    if backend == "registry":
        from .mlops.registry import ModelRegistry
        from .training.recognizer import REGISTRY_NAME

        path = ModelRegistry(settings.registry_dir).path(REGISTRY_NAME)
        backend = f"{'onnx' if path.suffix == '.onnx' else 'torch'}:{path}"
    if backend == "sface":
        return embedders.SFaceEmbedder(zoo.require(zoo.SFACE, settings))
    if backend == "dlib":
        return embedders.DlibEmbedder()
    if backend.startswith("torch:"):
        return embedders.TorchEmbedder(Path(backend[len("torch:"):]))
    if backend.startswith("onnx:"):
        return embedders.OnnxEmbedder(Path(backend[len("onnx:"):]))
    raise ValueError(f"Unknown backend {backend!r}; use {BACKEND_HELP}.")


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


def load_quality_gate(settings: Settings, kind: str | None = None):
    """The optional generative face-quality gate; None when it is switched off."""
    kind = settings.quality_gate if kind is None else kind
    if not kind:
        return None
    return lab_module("generative.anomaly").load_gate(settings.model_dir, kind)


def lab_module(name: str):
    """Import a feature that needs the lab's packages, which a server-only install lacks."""
    try:
        return import_module(f"smart_attendance.{name}")
    except ModuleNotFoundError as exc:
        if (exc.name or "").startswith("smart_attendance"):
            raise  # a bug in this project, not a missing dependency
        raise RuntimeError(f"This needs the package '{exc.name}', which is not installed. "
                           "Run: pip install -r requirements-full.txt") from None


def settings_threshold(settings: Settings, backend: str | None = None) -> float | None:
    """The configured threshold applies to SFace; other models keep their own default."""
    return settings.match_threshold if (backend or settings.backend) == "sface" else None
