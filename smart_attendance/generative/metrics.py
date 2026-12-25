"""Scores for generative models.

``frechet_distance`` is the formula behind FID. It is only called "FID" when the
features come from the specific Inception-v3 network; here the features come from this
project's own synthetic-face network, so the numbers compare models *in this repo* and
nothing else.
"""
from __future__ import annotations

import numpy as np


def _sqrt_psd(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.sqrt(np.clip(values, 0, None))) @ vectors.T


def frechet_distance(real: np.ndarray, generated: np.ndarray) -> float:
    """|mu_r - mu_g|^2 + tr(C_r + C_g - 2 (C_r C_g)^(1/2)) between Gaussian fits."""
    real, generated = np.asarray(real, np.float64), np.asarray(generated, np.float64)
    mean_r, mean_g = real.mean(0), generated.mean(0)
    cov_r = np.atleast_2d(np.cov(real, rowvar=False))
    cov_g = np.atleast_2d(np.cov(generated, rowvar=False))
    root = _sqrt_psd(cov_r)
    # tr((C_r C_g)^1/2) equals tr((C_r^1/2 C_g C_r^1/2)^1/2), which is symmetric.
    values = np.linalg.eigvalsh(root @ cov_g @ root)
    cross = np.sqrt(np.clip(values, 0, None)).sum()
    distance = ((mean_r - mean_g) ** 2).sum() + np.trace(cov_r) + np.trace(cov_g) - 2 * cross
    return float(max(distance, 0.0))


def _distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    squared = (a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2 * a @ b.T
    return np.sqrt(np.clip(squared, 0, None))


def precision_recall(real: np.ndarray, generated: np.ndarray, k: int = 3) -> tuple[float, float]:
    """Kynkaanniemi et al. (2019). Precision: share of generated samples that look real.
    Recall: share of real samples the generator can produce."""
    real, generated = np.asarray(real, np.float64), np.asarray(generated, np.float64)

    def radii(points):
        return np.sort(_distances(points, points), axis=1)[:, k]  # column 0 is itself

    cross = _distances(generated, real)
    precision = float((cross <= radii(real)[None, :]).any(axis=1).mean())
    recall = float((cross.T <= radii(generated)[None, :]).any(axis=1).mean())
    return precision, recall
