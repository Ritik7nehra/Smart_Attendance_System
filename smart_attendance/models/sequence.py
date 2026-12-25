"""Sequence models: LSTM (streaming), Transformer encoder, and a small causal LM.

LSTM vs Transformer in one line: the LSTM keeps a fixed-size state and costs O(1) per
new step, which suits live video; the Transformer sees every step in its window at once
and trains in parallel, but costs grow with the window.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .attention import TransformerBlock


def sliding_windows(sequence: torch.Tensor, window: int, stride: int) -> torch.Tensor:
    """Cut a long (time, ...) sequence into overlapping chunks that fit a context window.

    The last chunk is aligned to the end so no steps are dropped.
    """
    if window < 1 or stride < 1:
        raise ValueError("window and stride must be positive")
    length = sequence.shape[0]
    if length <= window:
        pad = (window - length, *sequence.shape[1:])
        return torch.cat((sequence.new_zeros(pad), sequence), dim=0).unsqueeze(0)
    starts = list(range(0, length - window + 1, stride))
    if starts[-1] != length - window:
        starts.append(length - window)
    return torch.stack([sequence[s : s + window] for s in starts])


class LSTMClassifier(nn.Module):
    """(batch, time, features) -> (batch,) logits, with an incremental ``step`` API."""

    def __init__(self, input_dim: int, hidden: int = 32, layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)

    def step(self, x_t: torch.Tensor, state=None):
        """Consume one time step (batch, features); returns (logit, new_state)."""
        out, state = self.lstm(x_t.unsqueeze(1), state)
        return self.head(out[:, -1]).squeeze(-1), state


class TransformerClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        dim: int = 32,
        heads: int = 4,
        layers: int = 2,
        context: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.context = context
        self.embed = nn.Linear(input_dim, dim)
        self.position = nn.Parameter(torch.zeros(1, context, dim))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList(
            TransformerBlock(dim, heads, dropout=dropout) for _ in range(layers)
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > self.context:
            x = x[:, -self.context :]  # keep the most recent steps
        h = self.embed(x) + self.position[:, -x.shape[1] :]
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm(h).mean(dim=1)).squeeze(-1)


class TinyGPT(nn.Module):
    """A decoder-only Transformer with rotary positions and a key/value cache."""

    def __init__(
        self,
        vocab_size: int,
        dim: int = 64,
        heads: int = 4,
        layers: int = 2,
        context: int = 64,
    ):
        super().__init__()
        self.context = context
        self.tokens = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList(
            TransformerBlock(dim, heads, causal=True, rope=True) for _ in range(layers)
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        self.head.weight = self.tokens.weight  # weight tying
        nn.init.normal_(self.tokens.weight, std=0.02)

    def forward(self, ids: torch.Tensor, caches: list | None = None, use_cache: bool = False):
        h = self.tokens(ids)
        new_caches = []
        for index, block in enumerate(self.blocks):
            cache = None if caches is None else caches[index]
            if use_cache:
                h, new_cache = block(h, cache=cache, use_cache=True)
                new_caches.append(new_cache)
            else:
                h = block(h)
        logits = self.head(self.norm(h))
        return (logits, new_caches) if use_cache else logits

    def loss(self, ids: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
        logits = self(ids[:, :-1])
        return F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            ids[:, 1:].reshape(-1),
            ignore_index=ignore_index,
        )

    @torch.inference_mode()
    def generate(
        self,
        prompt: torch.Tensor,
        new_tokens: int,
        temperature: float = 0.0,
        use_cache: bool = True,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Autoregressive decoding. Temperature 0 means greedy.

        The cache is used while the sequence still fits the context window; beyond that
        the window slides, which changes every position, so the prefix is recomputed.
        """
        ids = prompt
        caches = None
        for _ in range(new_tokens):
            if use_cache and ids.shape[1] <= self.context:
                step = ids if caches is None else ids[:, -1:]
                logits, caches = self(step, caches, use_cache=True)
            else:
                logits = self(ids[:, -self.context :])
                caches = None
            last = logits[:, -1]
            if temperature > 0:
                probabilities = F.softmax(last / temperature, dim=-1)
                next_id = torch.multinomial(probabilities, 1, generator=generator)
            else:
                next_id = last.argmax(dim=-1, keepdim=True)
            ids = torch.cat((ids, next_id), dim=1)
        return ids
