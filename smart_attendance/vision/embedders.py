"""Turn a detected face into an embedding vector.

Every embedder names its model, its comparison metric and a default threshold, so
templates from one model are never scored with another model's rules.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .alignment import align_face
from .detector import Face


class Embedder(Protocol):
    name: str
    metric: str  # "cosine" or "euclidean"
    default_threshold: float

    def embed(self, image_bgr: np.ndarray, face: Face) -> np.ndarray: ...


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12:
        raise RuntimeError("Model produced an all-zero embedding.")
    return vector / norm


class SFaceEmbedder:
    """SFace: a MobileFaceNet-style CNN trained with a sigmoid-constrained softmax loss."""

    name = "sface"
    metric = "cosine"
    default_threshold = 0.363

    def __init__(self, model_path: Path):
        self._net = cv2.FaceRecognizerSF.create(str(model_path), "")

    def embed(self, image_bgr: np.ndarray, face: Face) -> np.ndarray:
        crop = self._net.alignCrop(image_bgr, face.to_row())
        return l2_normalize(self._net.feature(crop))


def save_torch_checkpoint(path: Path, backbone, name: str, embedding_dim: int,
                          image_size: int) -> None:
    """Write a checkpoint that carries what ``TorchEmbedder`` needs to rebuild the model."""
    import torch

    config = {"backbone": name, "embedding_dim": embedding_dim, "image_size": image_size}
    torch.save({"config": config, "model": backbone.state_dict()}, path)


class TorchEmbedder:
    """A backbone trained by ``scripts/train_recognition.py`` (lab models)."""

    metric = "cosine"
    default_threshold = 0.5

    def __init__(self, checkpoint: Path, device: str = "cpu"):
        import torch

        from ..models.backbones import build_backbone

        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if "config" not in state or "model" not in state:
            raise ValueError(f"{checkpoint} is not a recognizer checkpoint; "
                             "train one with scripts/train_recognition.py.")
        config = state["config"]
        self._torch = torch
        self._size = int(config["image_size"])
        self.name = f"torch:{config['backbone']}"
        self._model = build_backbone(
            config["backbone"], embedding_dim=config["embedding_dim"]
        ).to(device)
        self._model.load_state_dict(state["model"])
        self._model.eval()
        self._device = device

    def embed(self, image_bgr: np.ndarray, face: Face) -> np.ndarray:
        torch = self._torch
        crop = align_face(image_bgr, face.landmarks, self._size)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self._device)
        with torch.inference_mode():
            output = self._model(tensor)
        return l2_normalize(output.cpu().numpy())


class DlibEmbedder:
    """The original app's recognizer, kept so existing enrollments still work."""

    name = "dlib"
    metric = "euclidean"
    default_threshold = 0.48

    def __init__(self):
        try:
            import face_recognition
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "The dlib backend needs `pip install face-recognition`."
            ) from exc
        self._fr = face_recognition

    def embed(self, image_bgr: np.ndarray, face: Face) -> np.ndarray:
        x, y, w, h = face.box
        location = (max(0, int(y)), int(x + w), int(y + h), max(0, int(x)))
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        vectors = self._fr.face_encodings(rgb, [location])
        if not vectors:
            raise RuntimeError("Could not encode the face.")
        return np.asarray(vectors[0], dtype=np.float32)
