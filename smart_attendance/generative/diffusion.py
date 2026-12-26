"""Denoising diffusion (DDPM), fast DDIM sampling, classifier-free guidance, and the
closely related flow-matching objective, all sharing one small U-Net.

Give the U-Net 3 x 32 x 32 pixels for ordinary diffusion, or 4 x 8 x 8 VAE latents for
latent diffusion.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..models.attention import MultiHeadSelfAttention


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    frequencies = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device).float() / half
    )
    angles = t.float()[:, None] * frequencies[None]
    return torch.cat((angles.sin(), angles.cos()), dim=1)


class ResBlock(nn.Module):
    def __init__(self, inputs: int, outputs: int, embedding: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, inputs)
        self.conv1 = nn.Conv2d(inputs, outputs, 3, padding=1)
        self.condition = nn.Linear(embedding, 2 * outputs)
        self.norm2 = nn.GroupNorm(8, outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Identity() if inputs == outputs else nn.Conv2d(inputs, outputs, 1)

    def forward(self, x, embedding):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.condition(F.silu(embedding))[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        return self.skip(x) + self.conv2(F.silu(h))


class AttentionBlock(nn.Module):
    def __init__(self, channels: int, heads: int = 4):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.attention = MultiHeadSelfAttention(channels, heads)

    def forward(self, x):
        batch, channels, height, width = x.shape
        tokens = self.norm(x).flatten(2).transpose(1, 2)
        return x + self.attention(tokens).transpose(1, 2).reshape(batch, channels, height, width)


class UNet(nn.Module):
    def __init__(
        self,
        channels: int = 3,
        base: int = 32,
        multipliers: tuple[int, ...] = (1, 2, 4),
        condition_dim: int = 0,
    ):
        super().__init__()
        embedding = base * 4
        self.base = base
        self.condition_dim = condition_dim
        self.time = nn.Sequential(
            nn.Linear(base, embedding), nn.SiLU(), nn.Linear(embedding, embedding)
        )
        if condition_dim:
            # One extra input marks "no condition", so all-zero attributes stay meaningful.
            self.condition = nn.Linear(condition_dim + 1, embedding)
        self.entry = nn.Conv2d(channels, base, 3, padding=1)
        widths = [base * m for m in multipliers]
        self.down, self.shrink = nn.ModuleList(), nn.ModuleList()
        current = base
        for level, width in enumerate(widths):
            self.down.append(ResBlock(current, width, embedding))
            current = width
            last = level == len(widths) - 1
            self.shrink.append(nn.Identity() if last else nn.Conv2d(width, width, 3, 2, 1))
        self.middle1 = ResBlock(current, current, embedding)
        self.attention = AttentionBlock(current)
        self.middle2 = ResBlock(current, current, embedding)
        self.up, self.grow = nn.ModuleList(), nn.ModuleList()
        for level, width in reversed(list(enumerate(widths))):
            self.up.append(ResBlock(current + width, width, embedding))
            current = width
            self.grow.append(
                nn.Identity() if level == 0 else nn.ConvTranspose2d(width, width, 4, 2, 1)
            )
        self.exit = nn.Sequential(
            nn.GroupNorm(8, current), nn.SiLU(), nn.Conv2d(current, channels, 3, padding=1)
        )

    def forward(self, x, t, condition: torch.Tensor | None = None,
                keep: torch.Tensor | None = None):
        """``keep`` is (batch,) 1/0; 0 drops the condition for that sample."""
        embedding = self.time(timestep_embedding(t, self.base))
        if self.condition_dim:
            if condition is None:
                condition = x.new_zeros(len(x), self.condition_dim)
                keep = x.new_zeros(len(x))
            if keep is None:
                keep = x.new_ones(len(x))
            flagged = torch.cat((condition * keep[:, None], 1 - keep[:, None]), dim=1)
            embedding = embedding + self.condition(flagged)
        h = self.entry(x)
        skips = []
        for block, shrink in zip(self.down, self.shrink):
            h = block(h, embedding)
            skips.append(h)
            h = shrink(h)
        h = self.middle2(self.attention(self.middle1(h, embedding)), embedding)
        for block, grow in zip(self.up, self.grow):
            h = grow(block(torch.cat((h, skips.pop()), dim=1), embedding))
        return self.exit(h)


def cosine_alpha_bar(steps: int) -> torch.Tensor:
    """Cumulative signal fraction from Nichol & Dhariwal (2021), one value per step."""
    t = torch.linspace(0, 1, steps + 1, dtype=torch.float64)
    f = torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
    betas = (1 - f[1:] / f[:-1]).clamp(0, 0.999)
    return torch.cumprod(1 - betas, dim=0).float()


def _guided(model, x, t, condition, guidance: float):
    """Classifier-free guidance: push away from the unconditional prediction."""
    if condition is None:
        return model(x, t)
    if guidance == 1.0:
        return model(x, t, condition)
    conditional = model(x, t, condition)
    unconditional = model(x, t)
    return unconditional + guidance * (conditional - unconditional)


class GaussianDiffusion(nn.Module):
    """Trains the U-Net to predict the noise that was added."""

    def __init__(self, model: UNet, steps: int = 1000, condition_dropout: float = 0.1):
        super().__init__()
        self.model = model
        self.steps = steps
        self.condition_dropout = condition_dropout
        self.register_buffer("alpha_bar", cosine_alpha_bar(steps))

    def add_noise(self, x0, t, noise):
        a = self.alpha_bar[t][:, None, None, None]
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def forward(self, x0, condition: torch.Tensor | None = None):
        t = torch.randint(self.steps, (len(x0),), device=x0.device)
        noise = torch.randn_like(x0)
        noisy = self.add_noise(x0, t, noise)
        if condition is None:
            predicted = self.model(noisy, t)
        else:
            keep = (torch.rand(len(x0), device=x0.device) >= self.condition_dropout).float()
            predicted = self.model(noisy, t, condition, keep)
        return F.mse_loss(predicted, noise)

    def _predict_clean(self, x, t, noise, clip: float | None):
        a = self.alpha_bar[t]
        x0 = (x - (1 - a).sqrt() * noise) / a.sqrt()
        return x0.clamp(-clip, clip) if clip else x0

    @torch.no_grad()
    def sample_ddpm(self, shape, condition=None, guidance: float = 1.0, clip: float = 1.0,
                    generator=None):
        """Ancestral sampling: all ``steps`` network evaluations."""
        device = self.alpha_bar.device
        x = torch.randn(shape, generator=generator).to(device)
        for step in range(self.steps - 1, -1, -1):
            t = torch.full((shape[0],), step, device=device, dtype=torch.long)
            noise = _guided(self.model, x, t, condition, guidance)
            a = self.alpha_bar[step]
            previous = self.alpha_bar[step - 1] if step else torch.ones_like(a)
            beta = 1 - a / previous
            x0 = self._predict_clean(x, step, noise, clip)
            mean = (previous.sqrt() * beta * x0 + (a / previous).sqrt() * (1 - previous) * x) / (
                1 - a
            )
            if step:
                variance = beta * (1 - previous) / (1 - a)
                mean = mean + variance.sqrt() * torch.randn(shape, generator=generator).to(device)
            x = mean
        return x

    @torch.no_grad()
    def sample_ddim(self, shape, sample_steps: int = 50, condition=None, guidance: float = 1.0,
                    clip: float = 1.0, generator=None):
        """Deterministic sampling over a subset of steps (Song et al., 2021).

        ``clip`` bounds the predicted clean sample. Keep it on: the first prediction divides
        by a signal fraction close to zero, so without a bound small errors explode. Use 1
        for pixels and the largest magnitude seen in training for latents."""
        x = torch.randn(shape, generator=generator).to(self.alpha_bar.device)
        times = torch.linspace(self.steps - 1, 0, sample_steps).round().long().tolist()
        return self._ddim(x, times, condition, guidance, clip)

    @torch.no_grad()
    def reconstruct(self, x0, start: int = 250, sample_steps: int = 5, clip: float = 1.0,
                    generator=None):
        """Noise ``x0`` part of the way and denoise it again. What comes back is pulled
        towards what the model saw in training. One noise pattern is shared by the batch,
        so a picture's result does not depend on its neighbours."""
        start = min(start, self.steps - 1)
        noise = torch.randn((1, *x0.shape[1:]), generator=generator).to(x0.device)
        t = torch.full((len(x0),), start, device=x0.device, dtype=torch.long)
        x = self.add_noise(x0, t, noise.expand_as(x0))
        times = torch.linspace(start, 0, sample_steps).round().long().tolist()
        return self._ddim(x, times, None, 1.0, clip)

    def _ddim(self, x, times, condition, guidance: float, clip: float):
        device = x.device
        for index, step in enumerate(times):
            t = torch.full((len(x),), step, device=device, dtype=torch.long)
            noise = _guided(self.model, x, t, condition, guidance)
            x0 = self._predict_clean(x, step, noise, clip)
            a = self.alpha_bar[step]
            noise = (x - a.sqrt() * x0) / (1 - a).sqrt()
            following = times[index + 1] if index + 1 < len(times) else None
            a_next = self.alpha_bar[following] if following is not None else torch.ones_like(a)
            x = a_next.sqrt() * x0 + (1 - a_next).sqrt() * noise
        return x


class FlowMatching(nn.Module):
    """Rectified flow: learn the constant velocity that carries noise to data."""

    def __init__(self, model: UNet):
        super().__init__()
        self.model = model

    def forward(self, x1):
        t = torch.rand(len(x1), device=x1.device)
        noise = torch.randn_like(x1)
        xt = (1 - t[:, None, None, None]) * noise + t[:, None, None, None] * x1
        return F.mse_loss(self.model(xt, t * 1000), x1 - noise)

    @torch.no_grad()
    def sample(self, shape, sample_steps: int = 50, generator=None):
        device = next(self.parameters()).device
        x = torch.randn(shape, generator=generator).to(device)
        return self._integrate(x, 0.0, sample_steps)

    @torch.no_grad()
    def reconstruct(self, x1, start: float = 0.6, sample_steps: int = 5, generator=None):
        """Move ``x1`` part of the way back to noise, then follow the velocity forward."""
        noise = torch.randn((1, *x1.shape[1:]), generator=generator).to(x1.device)
        return self._integrate((1 - start) * noise + start * x1, start, sample_steps)

    def _integrate(self, x, start: float, sample_steps: int):
        step = (1 - start) / sample_steps
        for index in range(sample_steps):
            t = torch.full((len(x),), start + index * step, device=x.device)
            x = x + self.model(x, t * 1000) * step
        return x
