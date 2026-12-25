"""Autoregressive image generation: VQ-VAE turns a picture into tokens, then the same
TinyGPT used for text predicts them one at a time.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..models.sequence import TinyGPT


class VectorQuantizer(nn.Module):
    """Nearest-code lookup with an EMA-updated codebook and straight-through gradients."""

    def __init__(self, codes: int = 128, dim: int = 32, decay: float = 0.95):
        super().__init__()
        self.decay = decay
        codebook = torch.randn(codes, dim) * 0.5
        self.register_buffer("codebook", codebook)
        self.register_buffer("usage", torch.ones(codes))
        self.register_buffer("sums", codebook.clone())

    def indices(self, z):
        """(B, D, H, W) -> (B, H, W) code numbers."""
        flat = z.permute(0, 2, 3, 1).reshape(-1, z.shape[1])
        distance = torch.cdist(flat, self.codebook)
        return distance.argmin(1).view(z.shape[0], z.shape[2], z.shape[3])

    def lookup(self, ids):
        return F.embedding(ids, self.codebook).permute(0, 3, 1, 2)

    @torch.no_grad()
    def _update(self, flat, ids):
        counts = torch.bincount(ids, minlength=len(self.codebook)).float()
        sums = torch.zeros_like(self.codebook).index_add_(0, ids, flat)
        self.usage.mul_(self.decay).add_(counts, alpha=1 - self.decay)
        self.sums.mul_(self.decay).add_(sums, alpha=1 - self.decay)
        self.codebook.copy_(self.sums / self.usage.clamp_min(1e-4)[:, None])
        # Re-seed codes nobody uses with encoder outputs, so the codebook does not collapse.
        dead = torch.nonzero(self.usage < 0.05).flatten()
        if len(dead):
            picks = flat[torch.randint(len(flat), (len(dead),), device=flat.device)]
            self.codebook[dead] = picks
            self.sums[dead] = picks
            self.usage[dead] = 1.0

    def forward(self, z):
        ids = self.indices(z)
        quantized = self.lookup(ids)
        commitment = F.mse_loss(z, quantized.detach())
        if self.training:
            self._update(z.detach().permute(0, 2, 3, 1).reshape(-1, z.shape[1]), ids.flatten())
        return z + (quantized - z).detach(), commitment, ids


class VQVAE(nn.Module):
    def __init__(self, width: int = 32, codes: int = 128, dim: int = 32):
        super().__init__()
        self.codes = codes
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(width, width * 2, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(width * 2, dim, 3, 1, 1),
        )
        self.quantizer = VectorQuantizer(codes, dim)
        self.decoder = nn.Sequential(
            nn.Conv2d(dim, width * 2, 3, 1, 1), nn.SiLU(),
            nn.ConvTranspose2d(width * 2, width, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(width, 3, 4, 2, 1), nn.Tanh(),
        )

    def forward(self, x):
        quantized, commitment, _ = self.quantizer(self.encoder(x))
        return F.mse_loss(self.decoder(quantized), x) + 0.25 * commitment

    @torch.no_grad()
    def tokenize(self, x):
        """Images -> (B, H*W) token ids in raster order."""
        return self.quantizer.indices(self.encoder(x)).flatten(1)

    @torch.no_grad()
    def detokenize(self, tokens):
        side = int(round(tokens.shape[1] ** 0.5))
        return self.decoder(self.quantizer.lookup(tokens.view(-1, side, side)))


class TokenPrior(nn.Module):
    """A causal Transformer over image tokens; token id ``codes`` is begin-of-image."""

    def __init__(self, codes: int = 128, length: int = 64, dim: int = 96, layers: int = 3):
        super().__init__()
        self.bos, self.length = codes, length
        self.gpt = TinyGPT(codes + 1, dim=dim, heads=4, layers=layers, context=length + 1)

    def forward(self, tokens):
        start = tokens.new_full((len(tokens), 1), self.bos)
        return self.gpt.loss(torch.cat((start, tokens), dim=1))

    @torch.no_grad()
    def sample(self, count: int, temperature: float = 1.0, generator=None, use_cache=True):
        device = next(self.parameters()).device
        ids = torch.full((count, 1), self.bos, dtype=torch.long, device=device)
        caches = None
        for _ in range(self.length):
            if use_cache:
                step = ids if caches is None else ids[:, -1:]
                logits, caches = self.gpt(step, caches, use_cache=True)
            else:
                logits = self.gpt(ids)
            last = logits[:, -1, : self.bos]  # never emit the begin token
            if temperature > 0:
                probabilities = F.softmax(last / temperature, dim=-1).cpu()
                next_id = torch.multinomial(probabilities, 1, generator=generator).to(device)
            else:
                next_id = last.argmax(-1, keepdim=True)
            ids = torch.cat((ids, next_id), dim=1)
        return ids[:, 1:]
