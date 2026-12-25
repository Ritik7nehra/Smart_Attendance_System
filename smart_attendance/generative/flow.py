"""RealNVP normalizing flow: an invertible network with an exact likelihood.

Used on VAE latents. Because every step can be run backwards, sampling is "draw a
Gaussian and invert", and training maximises the true log-likelihood.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class AffineCoupling(nn.Module):
    """Half the dimensions pass through and decide how to scale and shift the rest."""

    def __init__(self, mask: torch.Tensor, hidden: int):
        super().__init__()
        self.register_buffer("mask", mask)
        dim = len(mask)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2 * dim),
        )
        nn.init.zeros_(self.net[-1].weight)  # start as the identity map
        nn.init.zeros_(self.net[-1].bias)

    def _parameters_for(self, frozen):
        log_scale, shift = self.net(frozen).chunk(2, dim=1)
        log_scale = torch.tanh(log_scale) * (1 - self.mask)  # bounded for stability
        return log_scale, shift * (1 - self.mask)

    def forward(self, x):
        log_scale, shift = self._parameters_for(x * self.mask)
        return x * log_scale.exp() + shift, log_scale.sum(dim=1)

    def inverse(self, y):
        log_scale, shift = self._parameters_for(y * self.mask)
        return (y - shift) * (-log_scale).exp()


class RealNVP(nn.Module):
    def __init__(self, dim: int, layers: int = 6, hidden: int = 256, seed: int = 0):
        super().__init__()
        self.dim = dim
        generator = torch.Generator().manual_seed(seed)
        couplings = []
        for index in range(layers):
            if index % 2 == 0:
                mask = torch.zeros(dim)
                mask[torch.randperm(dim, generator=generator)[: dim // 2]] = 1
            else:
                mask = 1 - couplings[-1].mask
            couplings.append(AffineCoupling(mask, hidden))
        self.couplings = nn.ModuleList(couplings)
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))

    def fit_normalizer(self, data: torch.Tensor) -> None:
        self.mean.copy_(data.mean(0))
        self.std.copy_(data.std(0).clamp_min(1e-4))

    def to_latent(self, x):
        z = (x - self.mean) / self.std
        log_determinant = -self.std.log().sum().expand(len(x))
        for coupling in self.couplings:
            z, contribution = coupling(z)
            log_determinant = log_determinant + contribution
        return z, log_determinant

    def from_latent(self, z):
        for coupling in reversed(self.couplings):
            z = coupling.inverse(z)
        return z * self.std + self.mean

    def log_prob(self, x):
        z, log_determinant = self.to_latent(x)
        base = -0.5 * (z.pow(2).sum(1) + self.dim * math.log(2 * math.pi))
        return base + log_determinant

    def forward(self, x):
        return -self.log_prob(x).mean() / self.dim  # nats per dimension

    @torch.no_grad()
    def sample(self, count: int, temperature: float = 1.0, generator=None):
        z = torch.randn(count, self.dim, generator=generator) * temperature
        return self.from_latent(z.to(self.mean.device))
