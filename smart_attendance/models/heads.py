"""Losses that shape an embedding space for open-set recognition.

A plain softmax only separates the training identities. ArcFace and CosFace also push
for a margin on the unit sphere, which is what lets cosine similarity work for people
never seen in training.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class MarginHead(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        classes: int,
        kind: str = "arcface",
        scale: float = 30.0,
        margin: float | None = None,
    ):
        super().__init__()
        if kind not in ("arcface", "cosface", "softmax"):
            raise ValueError(f"Unknown head {kind!r}")
        self.kind, self.scale = kind, scale
        self.margin = {"arcface": 0.5, "cosface": 0.35, "softmax": 0.0}[kind] \
            if margin is None else margin
        self.weight = nn.Parameter(torch.empty(classes, embedding_dim))
        nn.init.normal_(self.weight, std=0.01)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Margin-adjusted logits, ready for cross-entropy."""
        if self.kind == "softmax":
            return embeddings @ self.weight.T
        cosine = F.normalize(embeddings) @ F.normalize(self.weight).T
        target = cosine.gather(1, labels[:, None]).clamp(-1 + 1e-7, 1 - 1e-7)
        if self.kind == "cosface":
            adjusted = target - self.margin
        else:
            angle = torch.acos(target)
            adjusted = torch.where(
                angle + self.margin < math.pi,
                torch.cos(angle + self.margin),
                target - self.margin * math.sin(self.margin),  # keep it monotonic
            )
        return self.scale * cosine.scatter(1, labels[:, None], adjusted)


class RecognitionNet(nn.Module):
    """Backbone plus head; ``forward`` returns the loss, as the trainer expects."""

    def __init__(self, backbone: nn.Module, head: MarginHead):
        super().__init__()
        self.backbone, self.head = backbone, head

    def forward(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(self.head(self.backbone(images), labels), labels)
