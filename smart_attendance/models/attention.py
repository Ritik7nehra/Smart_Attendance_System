"""Scaled dot-product self-attention, rotary positions and a pre-norm Transformer block.

Written out rather than imported so each step is visible; ``tests/test_sequence.py``
checks it against PyTorch's reference kernel and checks that cached (incremental)
decoding gives the same numbers as a full forward pass.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

KVCache = tuple[torch.Tensor, torch.Tensor]


def rotary_embed(x: torch.Tensor, offset: int = 0, base: float = 10000.0) -> torch.Tensor:
    """RoPE (Su et al., 2021): rotate feature pairs by a position-dependent angle.

    ``x`` is (batch, heads, time, head_dim) with an even head_dim.
    """
    time, dim = x.shape[-2], x.shape[-1]
    frequencies = base ** (-torch.arange(0, dim, 2, device=x.device).float() / dim)
    positions = torch.arange(offset, offset + time, device=x.device).float()
    angles = torch.outer(positions, frequencies)
    cos, sin = angles.cos(), angles.sin()
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        causal: bool = False,
        rope: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.heads = heads
        self.head_dim = dim // heads
        if rope and self.head_dim % 2:
            raise ValueError("RoPE needs an even head dimension")
        self.causal = causal
        self.rope = rope
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        cache: KVCache | None = None,
        use_cache: bool = False,
        padding_mask: torch.Tensor | None = None,
    ):
        """``padding_mask`` is (batch, time), True where a position is padding."""
        batch, time, dim = x.shape
        q, k, v = (
            self.qkv(x)
            .view(batch, time, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        past = 0 if cache is None else cache[0].shape[-2]
        if self.rope:
            q, k = rotary_embed(q, past), rotary_embed(k, past)
        if cache is not None:
            k = torch.cat((cache[0], k), dim=-2)
            v = torch.cat((cache[1], v), dim=-2)

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        if self.causal:
            total = k.shape[-2]
            queries = torch.arange(past, past + time, device=x.device)[:, None]
            keys = torch.arange(total, device=x.device)[None, :]
            scores = scores.masked_fill(keys > queries, float("-inf"))
        if padding_mask is not None:
            scores = scores.masked_fill(padding_mask[:, None, None, :], float("-inf"))
        weights = self.dropout(F.softmax(scores, dim=-1))
        out = (weights @ v).transpose(1, 2).reshape(batch, time, dim)
        out = self.proj(out)
        return (out, (k, v)) if use_cache else out


class TransformerBlock(nn.Module):
    """Pre-norm: x + attn(norm(x)), then x + mlp(norm(x))."""

    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_ratio: float = 4.0,
        causal: bool = False,
        rope: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, heads, causal, rope, dropout)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim)
        )

    def forward(self, x, cache: KVCache | None = None, use_cache: bool = False,
                padding_mask: torch.Tensor | None = None):
        attended = self.attn(self.norm1(x), cache, use_cache, padding_mask)
        new_cache = None
        if use_cache:
            attended, new_cache = attended
        x = x + attended
        x = x + self.mlp(self.norm2(x))
        return (x, new_cache) if use_cache else x
