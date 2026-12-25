"""ResNet, EfficientNet, ConvNeXt and Vision Transformer, written from their papers.

Each maps (N, 3, H, W) to an embedding. ``features`` returns the last spatial map (or
token grid) so receptive fields can be measured. At full size the trunks have exactly
the parameter counts of torchvision's (checked in ``tests/test_backbones.py``); the
``*_nano`` variants are small enough to train on a laptop.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .attention import TransformerBlock
from .norms import LayerNorm2d, make_norm


class StochasticDepth(nn.Module):
    """Randomly skip a residual branch per sample during training (Huang et al., 2016)."""

    def __init__(self, probability: float):
        super().__init__()
        self.probability = probability

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.probability == 0.0:
            return x
        keep = 1.0 - self.probability
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


class Backbone(nn.Module):
    """Global-average-pooled features followed by a linear projection to an embedding."""

    feature_dim: int
    embedding_dim: int

    def features(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

    def make_head(self, feature_dim: int, embedding_dim: int, norm: nn.Module | None = None):
        self.feature_dim, self.embedding_dim = feature_dim, embedding_dim
        self.head_norm = norm or nn.Identity()
        self.project = nn.Linear(feature_dim, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.features(x).mean(dim=(2, 3), keepdim=True)
        return self.project(self.head_norm(pooled).flatten(1))


# --------------------------------------------------------------------------- ResNet
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inputs: int, width: int, stride: int, norm: str):
        super().__init__()
        outputs = width * self.expansion
        self.body = nn.Sequential(
            nn.Conv2d(inputs, width, 3, stride, 1, bias=False),
            make_norm(norm, width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, outputs, 3, 1, 1, bias=False),
            make_norm(norm, outputs),
        )
        self.shortcut = _shortcut(inputs, outputs, stride, norm)

    def forward(self, x):
        return F.relu(self.body(x) + self.shortcut(x))


class Bottleneck(nn.Module):
    """1x1 reduce, 3x3, 1x1 expand. The stride sits on the 3x3 ("v1.5")."""

    expansion = 4

    def __init__(self, inputs: int, width: int, stride: int, norm: str):
        super().__init__()
        outputs = width * self.expansion
        self.body = nn.Sequential(
            nn.Conv2d(inputs, width, 1, bias=False),
            make_norm(norm, width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, stride, 1, bias=False),
            make_norm(norm, width),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, outputs, 1, bias=False),
            make_norm(norm, outputs),
        )
        self.shortcut = _shortcut(inputs, outputs, stride, norm)

    def forward(self, x):
        return F.relu(self.body(x) + self.shortcut(x))


def _shortcut(inputs: int, outputs: int, stride: int, norm: str) -> nn.Module:
    if stride == 1 and inputs == outputs:
        return nn.Identity()
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 1, stride, bias=False), make_norm(norm, outputs)
    )


class ResNet(Backbone):
    def __init__(
        self,
        block: type,
        depths: tuple[int, ...],
        widths: tuple[int, ...] = (64, 128, 256, 512),
        embedding_dim: int = 128,
        norm: str = "batch",
        small_input: bool = False,
    ):
        super().__init__()
        first = widths[0]
        if small_input:  # keep resolution for face-crop sized images
            self.stem = nn.Sequential(
                nn.Conv2d(3, first, 3, 1, 1, bias=False), make_norm(norm, first), nn.ReLU()
            )
        else:
            self.stem = nn.Sequential(
                nn.Conv2d(3, first, 7, 2, 3, bias=False), make_norm(norm, first), nn.ReLU(),
                nn.MaxPool2d(3, 2, 1),
            )
        stages, channels = [], first
        for index, (depth, width) in enumerate(zip(depths, widths)):
            blocks = []
            for position in range(depth):
                stride = 2 if position == 0 and index > 0 else 1
                blocks.append(block(channels, width, stride, norm))
                channels = width * block.expansion
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.Sequential(*stages)
        self.make_head(channels, embedding_dim)

    def features(self, x):
        return self.stages(self.stem(x))


# --------------------------------------------------------------------- EfficientNet
def _conv_bn(inputs, outputs, kernel, stride=1, groups=1, activate=True):
    layers = [
        nn.Conv2d(inputs, outputs, kernel, stride, (kernel - 1) // 2, groups=groups, bias=False),
        nn.BatchNorm2d(outputs),
    ]
    if activate:
        layers.append(nn.SiLU(inplace=True))
    return nn.Sequential(*layers)


class SqueezeExcite(nn.Module):
    """Channel attention: pool spatially, then re-weight each channel."""

    def __init__(self, channels: int, hidden: int):
        super().__init__()
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        weights = F.silu(self.reduce(x.mean(dim=(2, 3), keepdim=True)))
        return x * torch.sigmoid(self.expand(weights))


class MBConv(nn.Module):
    """Inverted residual: expand, depthwise convolve, squeeze-excite, project."""

    def __init__(self, inputs, outputs, expand, kernel, stride, drop=0.0):
        super().__init__()
        hidden = inputs * expand
        layers = []
        if expand != 1:
            layers.append(_conv_bn(inputs, hidden, 1))
        layers += [
            _conv_bn(hidden, hidden, kernel, stride, groups=hidden),
            SqueezeExcite(hidden, max(1, inputs // 4)),
            _conv_bn(hidden, outputs, 1, activate=False),
        ]
        self.body = nn.Sequential(*layers)
        self.residual = stride == 1 and inputs == outputs
        self.drop = StochasticDepth(drop)

    def forward(self, x):
        out = self.body(x)
        return x + self.drop(out) if self.residual else out


# (expansion, kernel, stride, output channels, repeats) for EfficientNet-B0.
_B0 = (
    (1, 3, 1, 16, 1), (6, 3, 2, 24, 2), (6, 5, 2, 40, 2), (6, 3, 2, 80, 3),
    (6, 5, 1, 112, 3), (6, 5, 2, 192, 4), (6, 3, 1, 320, 1),
)


def _round_channels(channels: float, divisor: int = 8) -> int:
    rounded = max(divisor, int(channels + divisor / 2) // divisor * divisor)
    return rounded + divisor if rounded < 0.9 * channels else rounded


class EfficientNet(Backbone):
    """Compound scaling: B1-B7 are B0 with larger width, depth and input size."""

    def __init__(
        self,
        width_mult: float = 1.0,
        depth_mult: float = 1.0,
        embedding_dim: int = 128,
        drop: float = 0.2,
        small_input: bool = False,
    ):
        super().__init__()
        channels = _round_channels(32 * width_mult)
        layers = [_conv_bn(3, channels, 3, 1 if small_input else 2)]
        total = sum(math.ceil(r * depth_mult) for *_, r in _B0)
        index = 0
        for expand, kernel, stride, outputs, repeats in _B0:
            outputs = _round_channels(outputs * width_mult)
            for position in range(math.ceil(repeats * depth_mult)):
                layers.append(
                    MBConv(channels, outputs, expand, kernel, stride if position == 0 else 1,
                           drop * index / total)
                )
                channels, index = outputs, index + 1
        last = _round_channels(1280 * width_mult)
        layers.append(_conv_bn(channels, last, 1))
        self.body = nn.Sequential(*layers)
        self.make_head(last, embedding_dim)

    def features(self, x):
        return self.body(x)


# ------------------------------------------------------------------------- ConvNeXt
class ConvNeXtBlock(nn.Module):
    """A CNN block shaped like a Transformer block: 7x7 depthwise, LayerNorm, 4x MLP."""

    def __init__(self, dim: int, drop: float = 0.0, layer_scale: float = 1e-6):
        super().__init__()
        self.depthwise = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.expand = nn.Linear(dim, 4 * dim)
        self.reduce = nn.Linear(4 * dim, dim)
        self.scale = nn.Parameter(torch.full((dim, 1, 1), layer_scale))
        self.drop = StochasticDepth(drop)

    def forward(self, x):
        h = self.depthwise(x).permute(0, 2, 3, 1)
        h = self.reduce(F.gelu(self.expand(self.norm(h))))
        return x + self.drop(self.scale * h.permute(0, 3, 1, 2))


class ConvNeXt(Backbone):
    def __init__(
        self,
        depths=(3, 3, 9, 3),
        dims=(96, 192, 384, 768),
        embedding_dim: int = 128,
        drop: float = 0.1,
        patch: int = 4,
        layer_scale: float = 1e-6,
    ):
        super().__init__()
        layers = [nn.Conv2d(3, dims[0], patch, patch), LayerNorm2d(dims[0], eps=1e-6)]
        total, index = sum(depths), 0
        for stage, (depth, dim) in enumerate(zip(depths, dims)):
            if stage:
                layers += [
                    LayerNorm2d(dims[stage - 1], eps=1e-6),
                    nn.Conv2d(dims[stage - 1], dim, 2, 2),
                ]
            for _ in range(depth):
                layers.append(ConvNeXtBlock(dim, drop * index / max(1, total - 1), layer_scale))
                index += 1
        self.body = nn.Sequential(*layers)
        self.make_head(dims[-1], embedding_dim, LayerNorm2d(dims[-1], eps=1e-6))

    def features(self, x):
        return self.body(x)


# ------------------------------------------------------------------------------ ViT
class VisionTransformer(Backbone):
    """Image patches become tokens. Attention is global from the first layer, but there
    is no built-in locality, so ViTs usually need more data or pretraining than CNNs."""

    def __init__(
        self,
        image_size: int = 224,
        patch: int = 16,
        dim: int = 768,
        depth: int = 12,
        heads: int = 12,
        embedding_dim: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__()
        if image_size % patch:
            raise ValueError("image_size must be a multiple of patch")
        self.patch = patch
        self.grid = image_size // patch
        self.to_tokens = nn.Conv2d(3, dim, patch, patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.position = nn.Parameter(torch.zeros(1, 1 + self.grid**2, dim))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList(
            TransformerBlock(dim, heads, dropout=dropout) for _ in range(depth)
        )
        self.norm = nn.LayerNorm(dim)
        self.make_head(dim, embedding_dim)

    def positions_for(self, height: int, width: int) -> torch.Tensor:
        """Interpolate learned positions so other image sizes can reuse the weights."""
        if (height, width) == (self.grid, self.grid):
            return self.position
        cls, patches = self.position[:, :1], self.position[:, 1:]
        patches = patches.reshape(1, self.grid, self.grid, -1).permute(0, 3, 1, 2)
        patches = F.interpolate(patches, (height, width), mode="bicubic", align_corners=False)
        return torch.cat((cls, patches.flatten(2).transpose(1, 2)), dim=1)

    def tokens(self, x):
        patches = self.to_tokens(x)
        height, width = patches.shape[-2:]
        h = patches.flatten(2).transpose(1, 2)
        h = torch.cat((self.cls.expand(x.shape[0], -1, -1), h), dim=1)
        h = h + self.positions_for(height, width)
        for block in self.blocks:
            h = block(h)
        return self.norm(h), (height, width)

    def features(self, x):
        h, (height, width) = self.tokens(x)
        return h[:, 1:].transpose(1, 2).reshape(x.shape[0], -1, height, width)

    def forward(self, x):
        return self.project(self.tokens(x)[0][:, 0])  # classify from the CLS token


# ------------------------------------------------------------------------- registry
BACKBONES = (
    "resnet18", "resnet34", "resnet50", "efficientnet_b0", "convnext_tiny", "vit_base",
    "resnet_nano", "efficientnet_nano", "convnext_nano", "vit_nano",
)


def build_backbone(name: str, embedding_dim: int = 128, **kwargs) -> Backbone:
    common = {"embedding_dim": embedding_dim, **kwargs}
    if name == "resnet18":
        return ResNet(BasicBlock, (2, 2, 2, 2), **common)
    if name == "resnet34":
        return ResNet(BasicBlock, (3, 4, 6, 3), **common)
    if name == "resnet50":
        return ResNet(Bottleneck, (3, 4, 6, 3), **common)
    if name == "resnet_nano":
        common.setdefault("small_input", True)
        return ResNet(BasicBlock, (1, 1, 1, 1), widths=(32, 64, 128, 256), **common)
    if name == "efficientnet_b0":
        return EfficientNet(**common)
    if name == "efficientnet_nano":
        common.setdefault("small_input", True)
        return EfficientNet(width_mult=0.5, depth_mult=0.5, **common)
    if name == "convnext_tiny":
        return ConvNeXt(**common)
    if name == "convnext_nano":
        common.setdefault("patch", 2)
        common.setdefault("layer_scale", 0.1)  # short schedules need the branch awake early
        return ConvNeXt(depths=(1, 1, 3, 1), dims=(32, 64, 128, 256), **common)
    if name == "vit_base":
        return VisionTransformer(**common)
    if name == "vit_nano":
        common.setdefault("image_size", 64)
        common.setdefault("patch", 8)
        return VisionTransformer(dim=128, depth=4, heads=4, **common)
    raise ValueError(f"Unknown backbone {name!r}; choose from {BACKBONES}")


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def trunk_parameters(backbone: Backbone) -> int:
    """Parameters excluding the embedding head, for comparison with published models."""
    head = count_parameters(backbone.project) + count_parameters(backbone.head_norm)
    return count_parameters(backbone) - head
