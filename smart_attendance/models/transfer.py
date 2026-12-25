"""Transfer learning from ImageNet: swap the classifier, freeze, then fine-tune."""
from __future__ import annotations

import torch
from torch import nn

PRETRAINED = ("resnet18", "efficientnet_b0", "convnext_tiny")


class TransferBackbone(nn.Module):
    """A torchvision trunk with an embedding head. Inputs are in [-1, 1]."""

    def __init__(self, name: str, embedding_dim: int = 128, pretrained: bool = True):
        super().__init__()
        from torchvision import models

        if name not in PRETRAINED:
            raise ValueError(f"Choose one of {PRETRAINED}")
        weights = "IMAGENET1K_V1" if pretrained else None  # downloaded on first use
        network = getattr(models, name)(weights=weights)
        if name == "resnet18":
            features = network.fc.in_features
            network.fc = nn.Identity()
        else:
            features = network.classifier[-1].in_features
            network.classifier[-1] = nn.Identity()
        self.trunk = network
        self.project = nn.Linear(features, embedding_dim)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self._frozen = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = ((x + 1) / 2 - self.mean) / self.std
        return self.project(self.trunk(x))

    def freeze_trunk(self, frozen: bool = True) -> None:
        """Linear-probe mode. BatchNorm statistics are held too, not just the weights."""
        self._frozen = frozen
        self.trunk.requires_grad_(not frozen)
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        if getattr(self, "_frozen", False):
            self.trunk.eval()
        return self
