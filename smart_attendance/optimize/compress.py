"""Magnitude pruning and knowledge distillation."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import prune


def _prunable(model: nn.Module):
    return [(m, "weight") for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def global_prune(model: nn.Module, amount: float) -> float:
    """Zero the smallest ``amount`` of weights across all layers; returns the sparsity.

    Unstructured zeros shrink compressed files but do not make dense hardware faster;
    that needs structured (channel) pruning and a re-built network.
    """
    targets = _prunable(model)
    prune.global_unstructured(targets, pruning_method=prune.L1Unstructured, amount=amount)
    for module, name in targets:
        prune.remove(module, name)
    return sparsity(model)


def sparsity(model: nn.Module) -> float:
    zeros = total = 0
    for module, name in _prunable(model):
        weight = getattr(module, name)
        zeros += int((weight == 0).sum())
        total += weight.numel()
    return zeros / max(1, total)


class Distiller(nn.Module):
    """Teach a small student to reproduce a teacher's embedding directions.

    Optionally adds the student's own classification loss through ``head``.
    """

    def __init__(self, student: nn.Module, teacher: nn.Module, head: nn.Module | None = None,
                 weight: float = 5.0):
        super().__init__()
        self.student, self.teacher, self.head = student, teacher, head
        self.weight = weight
        self.teacher.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()  # the teacher never updates its statistics
        return self

    def forward(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            target = self.teacher(images)
        embedding = self.student(images)
        loss = self.weight * (1 - F.cosine_similarity(embedding, target)).mean()
        if self.head is not None:
            loss = loss + F.cross_entropy(self.head(embedding, labels), labels)
        return loss
