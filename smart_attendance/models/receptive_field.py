"""How much of the input one output value actually depends on."""
from __future__ import annotations

from typing import Callable, Sequence

import torch


def theoretical_receptive_field(layers: Sequence[tuple]) -> tuple[int, int]:
    """For a chain of (kernel, stride[, dilation]) layers: (field size, output stride).

    Each layer adds (kernel - 1) * dilation * (product of earlier strides).
    """
    field, jump = 1, 1
    for layer in layers:
        kernel, stride = layer[0], layer[1]
        dilation = layer[2] if len(layer) > 2 else 1
        field += (kernel - 1) * dilation * jump
        jump *= stride
    return field, jump


def gradient_map(features: Callable[[torch.Tensor], torch.Tensor], size: int,
                 channels: int = 3, samples: int = 4, seed: int = 0) -> torch.Tensor:
    """|d(central output) / d(input)|, averaged over random inputs; shape (size, size)."""
    generator = torch.Generator().manual_seed(seed)
    total = torch.zeros(size, size)
    for _ in range(samples):
        x = torch.randn(1, channels, size, size, generator=generator, requires_grad=True)
        out = features(x)
        out[0, :, out.shape[2] // 2, out.shape[3] // 2].sum().backward()
        total += x.grad[0].abs().sum(0)
    return total / samples


def measure(features: Callable[[torch.Tensor], torch.Tensor], size: int, **kwargs) -> dict:
    """``support``: side of the box with any influence (the theoretical field, clipped to
    the image). ``effective_95``: side of the centred square holding 95% of the gradient,
    which is usually far smaller (Luo et al., 2016)."""
    grid = gradient_map(features, size, **kwargs)
    rows = torch.nonzero(grid.sum(1) > 0).flatten()
    columns = torch.nonzero(grid.sum(0) > 0).flatten()
    support = 0 if not len(rows) else int(
        max(rows[-1] - rows[0], columns[-1] - columns[0]) + 1
    )
    weights = grid / grid.sum().clamp_min(1e-12)
    axis = torch.arange(size, dtype=torch.float32)
    centre_y = float((weights.sum(1) * axis).sum())
    centre_x = float((weights.sum(0) * axis).sum())
    effective = size
    for side in range(1, size + 1):
        half = side / 2.0
        inside_y = (axis - centre_y).abs() <= half
        inside_x = (axis - centre_x).abs() <= half
        if weights[inside_y][:, inside_x].sum() >= 0.95:
            effective = side
            break
    return {"input": size, "support": support, "effective_95": effective}
