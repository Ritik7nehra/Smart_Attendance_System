"""Pinned pretrained models, downloaded on request and verified by SHA-256."""
from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .config import Settings

_REPO = "https://media.githubusercontent.com/media/opencv/opencv_zoo"
_COMMIT = "48b10fa505aeb51fbd127fc60a5c660040e823b7"


@dataclass(frozen=True)
class ModelFile:
    name: str
    path: str
    sha256: str
    size: int
    license: str

    @property
    def url(self) -> str:
        return f"{_REPO}/{_COMMIT}/{self.path}"

    @property
    def filename(self) -> str:
        return Path(self.path).name


YUNET = ModelFile(
    name="yunet",
    path="models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    size=232_589,
    license="MIT",
)
SFACE = ModelFile(
    name="sface",
    path="models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    size=38_696_353,
    license="Apache-2.0",
)
ALL_MODELS = (YUNET, SFACE)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_path(model: ModelFile, settings: Settings | None = None) -> Path:
    return (settings or Settings()).model_dir / model.filename


def require(model: ModelFile, settings: Settings | None = None) -> Path:
    """Return the local path of a verified model, or explain how to get it."""
    path = model_path(model, settings)
    if not path.exists():
        raise RuntimeError(
            f"Model file {path.name!r} is missing. Run: python app.py download-models"
        )
    return path


def download(model: ModelFile, settings: Settings | None = None) -> Path:
    path = model_path(model, settings)
    if path.exists() and sha256_of(path) == model.sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".part")
    os.close(handle)
    tmp = Path(tmp_name)
    try:
        with urllib.request.urlopen(model.url, timeout=60) as response, tmp.open("wb") as out:
            received = 0
            while chunk := response.read(1 << 20):
                received += len(chunk)
                if received > model.size:
                    raise RuntimeError(f"{model.name}: download is larger than expected")
                out.write(chunk)
        actual = sha256_of(tmp)
        if actual != model.sha256:
            raise RuntimeError(f"{model.name}: checksum mismatch ({actual}); file discarded")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path
