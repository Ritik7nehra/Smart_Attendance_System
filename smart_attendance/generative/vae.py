"""Two variational autoencoders.

``ConvVAE`` keeps a small spatial latent (4 x 8 x 8 for 32 px images) with a weak pull
towards the prior. It reconstructs well and is the first stage of latent diffusion, which
then runs on 256 numbers per image instead of 3,072. Sampling it straight from the prior
does not work: positions drawn independently do not add up to one picture.

``VectorVAE`` has one latent vector per image, so its decoder can plan the whole picture.
It reconstructs more blurrily and is the one to sample from.
"""
from __future__ import annotations

import torch
from torch import nn


class ConvVAE(nn.Module):
    def __init__(self, width: int = 32, latent_channels: int = 4, beta: float = 0.1):
        super().__init__()
        self.beta = beta
        self.latent_channels = latent_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(width, width * 2, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(width * 2, width * 2, 3, 1, 1), nn.SiLU(),
            nn.Conv2d(width * 2, 2 * latent_channels, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, width * 2, 3, 1, 1), nn.SiLU(),
            nn.ConvTranspose2d(width * 2, width, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(width, width, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(width, 3, 3, 1, 1), nn.Tanh(),
        )

    def encode(self, x):
        mean, log_variance = self.encoder(x).chunk(2, dim=1)
        return mean, log_variance.clamp(-12, 8)

    def decode(self, z):
        return self.decoder(z)

    def terms(self, x):
        """(reconstruction error, KL divergence), both summed per image, batch-averaged."""
        mean, log_variance = self.encode(x)
        z = mean + torch.randn_like(mean) * torch.exp(0.5 * log_variance)  # reparameterise
        reconstruction = (self.decode(z) - x).pow(2).flatten(1).sum(1).mean()
        kl = -0.5 * (1 + log_variance - mean.pow(2) - log_variance.exp()).flatten(1).sum(1).mean()
        return reconstruction, kl

    def forward(self, x):
        reconstruction, kl = self.terms(x)
        return reconstruction + self.beta * kl

    @torch.no_grad()
    def sample(self, count: int, image_size: int = 32, generator=None):
        device = next(self.parameters()).device
        side = image_size // 4
        z = torch.randn(count, self.latent_channels, side, side, generator=generator)
        return self.decode(z.to(device))


class VectorVAE(ConvVAE):
    def __init__(self, latent_dim: int = 64, width: int = 32, beta: float = 1.0,
                 image_size: int = 32):
        nn.Module.__init__(self)
        self.beta, self.latent_dim = beta, latent_dim
        side, deep = image_size // 8, width * 4
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(width, width * 2, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(width * 2, deep, 4, 2, 1), nn.SiLU(),
            nn.Flatten(), nn.Linear(deep * side * side, 2 * latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, deep * side * side), nn.SiLU(),
            nn.Unflatten(1, (deep, side, side)),
            nn.ConvTranspose2d(deep, width * 2, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(width * 2, width, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(width, width, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(width, 3, 3, 1, 1), nn.Tanh(),
        )

    @torch.no_grad()
    def sample(self, count: int, image_size: int = 32, generator=None):
        device = next(self.parameters()).device
        z = torch.randn(count, self.latent_dim, generator=generator)
        return self.decode(z.to(device))
