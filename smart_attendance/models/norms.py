"""Normalization layers. They differ only in which values share a mean and variance.

===========  ==========================  ==========================================
kind         statistics computed over    consequence
===========  ==========================  ==========================================
batch        N, H, W  (per channel)      fast, but noisy with tiny batches
group        H, W and a channel group    batch-size independent
layer        C  (per pixel / token)      used by Transformers and ConvNeXt
instance     H, W  (per sample+channel)  removes contrast/style information
===========  ==========================  ==========================================
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

KINDS = ("batch", "group", "layer", "instance", "none")


class LayerNorm2d(nn.LayerNorm):
    """LayerNorm over the channel axis of an (N, C, H, W) tensor."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


def make_norm(kind: str, channels: int, groups: int = 8) -> nn.Module:
    if kind == "batch":
        return nn.BatchNorm2d(channels)
    if kind == "group":
        while channels % groups:
            groups -= 1
        return nn.GroupNorm(groups, channels)
    if kind == "layer":
        return LayerNorm2d(channels, eps=1e-6)
    if kind == "instance":
        return nn.InstanceNorm2d(channels, affine=True)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"Unknown norm {kind!r}; choose from {KINDS}")
