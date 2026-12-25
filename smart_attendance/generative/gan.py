"""DCGAN-style generator with a spectrally normalised discriminator and hinge loss."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm


class Generator(nn.Module):
    def __init__(self, latent: int = 64, width: int = 32):
        super().__init__()
        self.latent = latent
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent, width * 4, 4, 1, 0, bias=False),
            nn.BatchNorm2d(width * 4), nn.ReLU(),
            nn.ConvTranspose2d(width * 4, width * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(width * 2), nn.ReLU(),
            nn.ConvTranspose2d(width * 2, width, 4, 2, 1, bias=False),
            nn.BatchNorm2d(width), nn.ReLU(),
            nn.ConvTranspose2d(width, 3, 4, 2, 1), nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z[:, :, None, None])

    @torch.no_grad()
    def sample(self, count: int, generator=None):
        device = next(self.parameters()).device
        return self(torch.randn(count, self.latent, generator=generator).to(device))


class Discriminator(nn.Module):
    def __init__(self, width: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(3, width, 4, 2, 1)), nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(width, width * 2, 4, 2, 1)), nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(width * 2, width * 4, 4, 2, 1)), nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(width * 4, 1, 4, 1, 0)),
        )

    def forward(self, x):
        return self.net(x).flatten()


def discriminator_loss(real_scores, fake_scores):
    return F.relu(1.0 - real_scores).mean() + F.relu(1.0 + fake_scores).mean()


def generator_loss(fake_scores):
    return -fake_scores.mean()


def train_gan(
    images: torch.Tensor,
    steps: int = 1500,
    batch_size: int = 64,
    device: torch.device | str = "cpu",
    seed: int = 0,
    return_discriminator: bool = False,
):
    """Alternating updates. Returns the EMA generator and (d_loss, g_loss) history, plus
    the discriminator when asked for."""
    import copy

    torch.manual_seed(seed)
    generator, discriminator = Generator().to(device), Discriminator().to(device)
    average = copy.deepcopy(generator).eval()
    g_optimizer = torch.optim.Adam(generator.parameters(), lr=2e-4, betas=(0.0, 0.99))
    d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=4e-4, betas=(0.0, 0.99))
    sampler = torch.Generator().manual_seed(seed)
    history = []
    for _ in range(steps):
        real = images[torch.randint(len(images), (batch_size,), generator=sampler)].to(device)
        fake = generator(torch.randn(batch_size, generator.latent, device=device))
        d_loss = discriminator_loss(discriminator(real), discriminator(fake.detach()))
        d_optimizer.zero_grad(set_to_none=True)
        d_loss.backward()
        d_optimizer.step()

        g_loss = generator_loss(discriminator(fake))
        g_optimizer.zero_grad(set_to_none=True)
        g_loss.backward()
        g_optimizer.step()
        with torch.no_grad():
            for a, b in zip(average.state_dict().values(), generator.state_dict().values()):
                if a.dtype.is_floating_point:
                    a.lerp_(b, 0.01)
                else:
                    a.copy_(b)
        history.append((d_loss.item(), g_loss.item()))
    if return_discriminator:
        return average, history, discriminator.eval()
    return average, history
