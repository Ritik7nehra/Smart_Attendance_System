"""Plumbing shared by the experiment scripts: paths, devices, data and result files."""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from smart_attendance.datasets.synthetic_faces import (  # noqa: E402
    ATTRIBUTE_NAMES,
    attribute_vector,
    make_faces,
    to_tensor,
)
from smart_attendance.models.backbones import build_backbone  # noqa: E402
from smart_attendance.training import distributed  # noqa: E402
from smart_attendance.training.engine import TrainConfig, Trainer  # noqa: E402


def arguments(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    parser.add_argument("--quick", action="store_true",
                        help="a smoke run on tiny settings; output goes to artifacts/quick")
    parser.add_argument("--seed", type=int, default=0)
    return parser


class Experiment:
    """Where an experiment runs and where its results go."""

    def __init__(self, name: str, args):
        torch.set_num_threads(int(os.environ.get("SA_THREADS", "4")))
        torch.manual_seed(args.seed)
        self.name, self.args = name, args
        self.context = distributed.setup()
        self.device = distributed.pick_device(self.context, args.device)
        quick = REPO / "artifacts" / "quick"
        self.results_path = (quick if args.quick else REPO / "docs" / "results") / f"{name}.json"
        self.assets = quick if args.quick else REPO / "docs" / "assets"
        self.artifacts = (quick if args.quick else REPO / "artifacts") / name
        if self.context.is_main:
            self.assets.mkdir(parents=True, exist_ok=True)
            self.artifacts.mkdir(parents=True, exist_ok=True)
        self._started = time.perf_counter()

    def say(self, *parts) -> None:
        if self.context.is_main:
            print(f"[{time.perf_counter() - self._started:6.1f}s]", *parts, flush=True)

    def save(self, section: str, value) -> None:
        """Merge one section into the JSON result file, with how it was produced."""
        if not self.context.is_main:
            return
        results = {}
        if self.results_path.exists():
            results = json.loads(self.results_path.read_text())
        results[section] = {
            "produced": {
                "date": date.today().isoformat(),
                "command": " ".join(["python", f"scripts/{Path(sys.argv[0]).name}",
                                     *sys.argv[1:]]),
                "device": self.device.type,
                "torch": torch.__version__,
                "platform": f"{platform.system()} {platform.machine()}",
                "seed": self.args.seed,
            },
            "result": value,
        }
        self.results_path.parent.mkdir(parents=True, exist_ok=True)
        self.results_path.write_text(json.dumps(results, indent=2) + "\n")


def faces(identities: int, per_identity: int, seed: int, first_identity: int = 0,
          size: int = 64):
    """(images in [-1, 1], identity labels, attribute matrix, attribute dicts)."""
    images, labels, attributes = make_faces(
        identities, per_identity, size, seed, first_identity
    )
    matrix = torch.from_numpy(np.stack([attribute_vector(a) for a in attributes]))
    return to_tensor(images), torch.from_numpy(labels), matrix, attributes


@torch.inference_mode()
def in_batches(call, inputs: torch.Tensor, device, size: int = 256) -> torch.Tensor:
    return torch.cat([call(inputs[i : i + size].to(device)).cpu()
                      for i in range(0, len(inputs), size)])


# ------------------------------------------------------------------ attribute classifier
class AttributeNet(nn.Module):
    """A backbone's pooled features plus one linear layer, one logit per attribute."""

    def __init__(self, backbone: nn.Module | None = None, frozen: bool = False):
        super().__init__()
        self.backbone = backbone or build_backbone("resnet_nano")
        self.frozen = frozen
        self.head = nn.Linear(self.backbone.feature_dim, len(ATTRIBUTE_NAMES))
        if frozen:
            self.backbone.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.backbone.eval()  # hold BatchNorm statistics too
        return self

    def features(self, images):
        return self.backbone.features(images).mean(dim=(2, 3))

    def logits(self, images):
        return self.head(self.features(images))

    def forward(self, images, targets):
        return F.binary_cross_entropy_with_logits(self.logits(images), targets)


ATTRIBUTE_GROUPS = {
    "hair colour": [i for i, n in enumerate(ATTRIBUTE_NAMES) if n.startswith("hair_")],
    "background": [i for i, n in enumerate(ATTRIBUTE_NAMES) if n.startswith("background_")],
    **{name: [ATTRIBUTE_NAMES.index(name)]
       for name in ("glasses", "beard", "hat", "smiling")},
}


def attribute_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> dict:
    """Accuracy per attribute group (argmax for one-of-five, sign for yes/no)."""
    out = {}
    for name, columns in ATTRIBUTE_GROUPS.items():
        if len(columns) > 1:
            right = logits[:, columns].argmax(1) == targets[:, columns].argmax(1)
        else:
            right = (logits[:, columns[0]] > 0) == (targets[:, columns[0]] > 0.5)
        out[name] = round(float(right.float().mean()), 4)
    return out


def train_attribute_net(model: AttributeNet, images, targets, epochs: int, device,
                        lr: float = 2e-3, batch_size: int = 64, seed: int = 0) -> AttributeNet:
    from torch.utils.data import TensorDataset

    config = TrainConfig(epochs=epochs, batch_size=min(batch_size, len(images)), lr=lr,
                         seed=seed)
    Trainer(model, TensorDataset(images, targets), config, device).fit()
    return model.eval()
