"""Train a face embedder for the app, optionally data-parallel, and register it.

The data is a folder of consented photos (``root/<person>/<photo>``) or the drawn faces.
Some people are held out completely: the score that decides promotion is verification on
faces the model never trained on, which is how the app uses it.
"""
from __future__ import annotations

import os
import socket
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from ..mlops.evaluate import equal_error_rate, tar_at_far, threshold_at_far, verification_pairs
from ..models.backbones import build_backbone
from ..models.heads import MarginHead, RecognitionNet
from . import distributed
from .engine import TrainConfig, Trainer

REGISTRY_NAME = "embedder"
# Above this equal error rate a model is recorded but never offered to the app.
MAX_USABLE_EER = 0.15


@dataclass
class RecognizerConfig:
    backbone: str = "resnet_nano"
    image_size: int = 64
    embedding_dim: int = 128
    epochs: int = 15
    batch_size: int = 128
    lr: float = 1.5e-3
    processes: int = 1
    seed: int = 0


@dataclass
class FaceData:
    """RGB uint8 crops (N, size, size, 3) with identity labels, split by identity."""

    train_images: np.ndarray
    train_labels: np.ndarray
    test_images: np.ndarray
    test_labels: np.ndarray
    description: str
    synthetic: bool
    test_images_112: np.ndarray | None = None  # aligned, for comparing with SFace


class Augmented(nn.Module):
    """Random mirroring and a few pixels of shift, applied on the training device."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, images, labels):
        if self.training:
            flip = torch.rand(len(images), 1, 1, 1, device=images.device) < 0.5
            images = torch.where(flip, images.flip(-1), images)
            side = images.shape[-1]
            padded = F.pad(images, (4, 4, 4, 4), mode="replicate")
            dx, dy = torch.randint(0, 9, (2,)).tolist()
            images = padded[..., dy : dy + side, dx : dx + side]
        return self.net(images, labels)


def as_input(images: np.ndarray) -> torch.Tensor:
    """(N, H, W, 3) uint8 RGB -> (N, 3, H, W) in [-1, 1], as the embedders expect."""
    return torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).float() / 127.5 - 1


# ------------------------------------------------------------------------------ data
def synthetic_data(config: RecognizerConfig, identities: int = 400, per_identity: int = 24,
                   test_identities: int = 100) -> FaceData:
    from ..datasets.synthetic_faces import make_faces

    train_images, train_labels, _ = make_faces(identities, per_identity, config.image_size,
                                               config.seed)
    test_images, test_labels, _ = make_faces(test_identities, 10, config.image_size,
                                             config.seed + 1, first_identity=100_000)
    return FaceData(
        train_images, train_labels, test_images, test_labels,
        f"drawn faces: {test_identities} held-out identities, {len(test_labels)} images, "
        f"{config.image_size}px, seed {config.seed}",
        synthetic=True,
    )


def folder_data(root: Path, detector, config: RecognizerConfig,
                holdout: float = 0.25) -> FaceData:
    """Load consented photos and hold out every ``1/holdout``-th person."""
    from ..datasets.folder import load_face_folder

    images, labels, names, skipped = load_face_folder(root, detector, config.image_size)
    counts = np.bincount(labels, minlength=len(names))
    usable = [i for i in range(len(names)) if counts[i] >= 2]
    wanted = max(2, round(len(usable) * holdout))
    if len(usable) - wanted < 3:
        raise ValueError(
            f"Need at least 5 people with 2 or more usable photos each; found {len(usable)} "
            f"({skipped} photo(s) had no face or several)."
        )
    step = len(usable) / wanted
    held = {usable[int(i * step)] for i in range(wanted)}
    test = np.isin(labels, list(held))
    _, train_labels = np.unique(labels[~test], return_inverse=True)
    large, _, _, _ = load_face_folder(root, detector, 112)
    fingerprint = _digest(images[test])
    return FaceData(
        images[~test], train_labels.astype(np.int64), images[test], labels[test],
        f"photos: {len(held)} held-out people, {int(test.sum())} images, "
        f"{config.image_size}px, content {fingerprint}",
        synthetic=False, test_images_112=large[test],
    )


def _digest(array: np.ndarray) -> str:
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:8]


# ------------------------------------------------------------------------ evaluation
def evaluate(embed, images: np.ndarray, labels: np.ndarray, batch: int = 250) -> dict:
    """``embed`` maps a model input batch to embeddings."""
    with torch.inference_mode():
        vectors = np.concatenate(
            [np.asarray(embed(as_input(images[i : i + batch])))
             for i in range(0, len(images), batch)]
        )
    return score_embeddings(vectors, labels)


def score_embeddings(vectors: np.ndarray, labels: np.ndarray) -> dict:
    scores, same = verification_pairs(vectors, labels)
    return {
        "eer": round(equal_error_rate(scores, same), 4),
        "tar@far=1e-3": round(tar_at_far(scores, same, 1e-3), 4),
        "threshold": round(threshold_at_far(scores, same, 1e-3), 4),
    }


def sface_baseline(model_path: Path, data: FaceData) -> dict | None:
    """What the pretrained model the app already uses scores on the same held-out faces."""
    if data.test_images_112 is None:
        return None
    import cv2

    net = cv2.FaceRecognizerSF.create(str(model_path), "")
    vectors = np.concatenate(
        [net.feature(cv2.cvtColor(image, cv2.COLOR_RGB2BGR)) for image in data.test_images_112]
    )
    return score_embeddings(vectors, data.test_labels)


def production_eer(registry, data: FaceData) -> float | None:
    """Re-measure the production model on this run's held-out people, if it can read them.

    If some of them were in its training set the old model looks better than it is, which
    only makes promotion harder.
    """
    current = registry.production(REGISTRY_NAME)
    if current is None or current["data"] == data.description:
        return None
    try:
        path = registry.path(REGISTRY_NAME)
        if path.suffix == ".onnx":
            from ..optimize.export import onnx_session, run_onnx

            session = onnx_session(path)
            if session.get_inputs()[0].shape[2] != data.test_images.shape[1]:
                return None

            def embed(batch):
                return run_onnx(session, batch.numpy())
        else:
            from ..optimize.deploy import load_checkpoint

            embed, config = load_checkpoint(path)
            if config["image_size"] != data.test_images.shape[1]:
                return None
        return evaluate(embed, data.test_images, data.test_labels)["eer"]
    except (OSError, RuntimeError, ValueError):
        return None  # a missing or damaged file: fall back to the registry's strict rule


def offer(registry, version: int, eer: float, data: FaceData,
          min_gain: float = 0.0) -> tuple[bool, str]:
    """Promote a registered version if it is usable and beats production by more than
    ``min_gain`` (a negative value tolerates that much loss)."""
    if eer > MAX_USABLE_EER:
        return False, (f"Not promoted: an error rate of {eer:.1%} is too high to use "
                       f"(at most {MAX_USABLE_EER:.0%}). Train on more people.")
    return registry.promote(REGISTRY_NAME, version, "eer", higher_is_better=False,
                            min_gain=min_gain, current_score=production_eer(registry, data))


# -------------------------------------------------------------------------- training
def _train(context: distributed.Context, data_file: str, config: RecognizerConfig,
           init: str | None, out: str) -> None:
    saved = torch.load(data_file, weights_only=True)
    images, labels = saved["images"], saved["labels"]
    torch.manual_seed(config.seed)
    backbone = build_backbone(config.backbone, embedding_dim=config.embedding_dim)
    if init:
        backbone.load_state_dict(torch.load(init, map_location="cpu", weights_only=True)["model"])
    head = MarginHead(config.embedding_dim, int(labels.max()) + 1, "arcface")
    batch = max(2, min(config.batch_size, len(labels)) // context.world_size)
    trainer = Trainer(
        Augmented(RecognitionNet(backbone, head)), TensorDataset(images, labels),
        TrainConfig(epochs=config.epochs, batch_size=batch, lr=config.lr, seed=config.seed),
        "cpu" if context.distributed else distributed.pick_device(context), context,
    )
    history = trainer.fit()
    if context.is_main:
        torch.save({"model": {k: v.cpu() for k, v in backbone.state_dict().items()},
                    "loss": history[-1]}, out)


def _worker(rank: int, world: int, port: int, threads: int, *arguments) -> None:
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world),
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(threads)
    context = distributed.setup()
    try:
        _train(context, *arguments)
    finally:
        distributed.cleanup()


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def train_backbone(data: FaceData, config: RecognizerConfig, init: Path | None = None):
    """Returns (backbone on the CPU in eval mode, final loss).

    ``processes > 1`` trains data-parallel on the CPU with DistributedDataParallel.
    """
    with tempfile.TemporaryDirectory() as directory:
        data_file, out = f"{directory}/data.pt", f"{directory}/model.pt"
        torch.save({"images": as_input(data.train_images),
                    "labels": torch.from_numpy(data.train_labels)}, data_file)
        arguments = (data_file, config, str(init) if init else None, out)
        if config.processes > 1:
            torch.multiprocessing.spawn(
                _worker,
                args=(config.processes, _free_port(), max(1, 4 // config.processes), *arguments),
                nprocs=config.processes,
            )
        else:
            _train(distributed.Context(), *arguments)
        saved = torch.load(out, weights_only=True)
    backbone = build_backbone(config.backbone, embedding_dim=config.embedding_dim)
    backbone.load_state_dict(saved["model"])
    return backbone.eval(), float(saved["loss"])


def finetune(data: FaceData, config: RecognizerConfig, out: Path, registry,
             init: Path | None = None) -> dict:
    """Train, measure on unseen people, save, register, and promote only if better."""
    from ..vision.embedders import save_torch_checkpoint

    backbone, loss = train_backbone(data, config, init)
    result = evaluate(backbone, data.test_images, data.test_labels)
    save_torch_checkpoint(out, backbone, config.backbone, config.embedding_dim,
                          config.image_size, threshold=result["threshold"],
                          synthetic=data.synthetic)
    version = registry.register(
        REGISTRY_NAME, out, {"eer": result["eer"], "tar@far=1e-3": result["tar@far=1e-3"]},
        asdict(config), data=data.description,
    )
    promoted, message = offer(registry, version, result["eer"], data)
    return {**result, "loss": round(loss, 4), "version": version, "promoted": promoted,
            "message": message, "checkpoint": str(out)}
