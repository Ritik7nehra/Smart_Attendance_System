"""A small CLIP-style model: images and captions in one embedding space.

The lab trains it on synthetic faces and their generated captions. In the app it only
ranks photos the operator hands to it (see ``insights/search.py``): it is never used to
search enrolled people by appearance, which would be a privacy problem.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .attention import TransformerBlock
from .backbones import build_backbone
from .tokenizer import BOS, EOS, PAD, BPETokenizer


def encode_captions(tokenizer: BPETokenizer, captions: list[str], context: int) -> torch.Tensor:
    """BOS + tokens + EOS, truncated to the context window and padded."""
    out = torch.full((len(captions), context), PAD, dtype=torch.long)
    for row, caption in enumerate(captions):
        ids = [BOS] + tokenizer.encode(caption)[: context - 2] + [EOS]
        out[row, : len(ids)] = torch.tensor(ids)
    return out


class TextEncoder(nn.Module):
    def __init__(self, vocab_size: int, dim: int, context: int, heads: int = 4, layers: int = 2):
        super().__init__()
        self.tokens = nn.Embedding(vocab_size, dim)
        self.position = nn.Parameter(torch.zeros(1, context, dim))
        nn.init.normal_(self.tokens.weight, std=0.02)
        nn.init.normal_(self.position, std=0.01)
        self.blocks = nn.ModuleList(TransformerBlock(dim, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        padding = ids == PAD
        h = self.tokens(ids) + self.position[:, : ids.shape[1]]
        for block in self.blocks:
            h = block(h, padding_mask=padding)
        keep = (~padding).unsqueeze(-1)
        return (self.norm(h) * keep).sum(1) / keep.sum(1).clamp_min(1)


class DualEncoder(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 64, context: int = 32,
                 backbone: str = "resnet_nano"):
        super().__init__()
        self.context = context
        self.image = build_backbone(backbone, embedding_dim=dim)
        self.text = TextEncoder(vocab_size, dim, context)
        self.text_project = nn.Linear(dim, dim)
        self.logit_scale = nn.Parameter(torch.tensor(2.66))  # ln(1/0.07), as in CLIP

    def encode_image(self, images):
        return F.normalize(self.image(images), dim=-1)

    def encode_text(self, ids):
        return F.normalize(self.text_project(self.text(ids)), dim=-1)

    def forward(self, images: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Symmetric InfoNCE. Identical captions in a batch all count as positives."""
        logits = self.logit_scale.exp().clamp(max=100) * (
            self.encode_image(images) @ self.encode_text(ids).T
        )
        same = (ids[:, None, :] == ids[None, :, :]).all(-1).float()
        targets = same / same.sum(1, keepdim=True)
        image_to_text = -(targets * F.log_softmax(logits, dim=1)).sum(1).mean()
        text_to_image = -(targets * F.log_softmax(logits.T, dim=1)).sum(1).mean()
        return (image_to_text + text_to_image) / 2


def clip_style_score(image_embeddings: torch.Tensor, text_embeddings: torch.Tensor) -> float:
    """CLIPScore's formula, 2.5 * max(cos, 0), using *this* model's embeddings."""
    cosine = (image_embeddings * text_embeddings).sum(-1)
    return float(2.5 * cosine.clamp_min(0).mean())
