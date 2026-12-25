"""Verification and classification metrics, NumPy only.

Face recognition is judged at a false-accept rate, not by accuracy: "TAR@FAR=1e-3" is
the share of genuine pairs accepted when only 1 in 1000 impostor pairs gets through.
"""
from __future__ import annotations

import numpy as np


def roc_curve(scores, labels) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """False and true positive rates at every distinct threshold (accept if >=)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(bool)
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if not positives or not negatives:
        raise ValueError("Need both positive and negative examples.")
    order = np.argsort(-scores, kind="stable")
    scores, labels = scores[order], labels[order]
    last_of_value = np.r_[np.diff(scores) != 0, True]
    tpr = np.cumsum(labels)[last_of_value] / positives
    fpr = np.cumsum(~labels)[last_of_value] / negatives
    return np.r_[0.0, fpr], np.r_[0.0, tpr], np.r_[np.inf, scores[last_of_value]]


def auc(scores, labels) -> float:
    fpr, tpr, _ = roc_curve(scores, labels)
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))


def equal_error_rate(scores, labels) -> float:
    fpr, tpr, _ = roc_curve(scores, labels)
    fnr = 1.0 - tpr
    index = int(np.argmin(np.abs(fpr - fnr)))
    return float((fpr[index] + fnr[index]) / 2.0)


def tar_at_far(scores, labels, far: float) -> float:
    fpr, tpr, _ = roc_curve(scores, labels)
    return float(tpr[fpr <= far].max())


def accuracy(scores, labels, threshold: float) -> float:
    predictions = np.asarray(scores) >= threshold
    return float(np.mean(predictions == np.asarray(labels).astype(bool)))


def threshold_at_far(scores, labels, far: float) -> float:
    """The lowest accept threshold whose false-accept rate is still at most ``far``."""
    fpr, _, thresholds = roc_curve(scores, labels)
    allowed = thresholds[fpr <= far]
    finite = allowed[np.isfinite(allowed)]
    # With too few impostor pairs to allow even one, accept only above the best impostor.
    return float(finite.min()) if len(finite) else float(np.max(scores))


def verification_pairs(embeddings, identities, max_pairs: int = 200_000,
                       seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(cosine similarity, same person?) for all pairs, or a sample of them."""
    embeddings = np.asarray(embeddings, dtype=np.float32)
    embeddings = embeddings / np.maximum(
        np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12
    )
    identities = np.asarray(identities)
    first, second = np.triu_indices(len(embeddings), k=1)
    if len(first) > max_pairs:
        picks = np.random.default_rng(seed).choice(len(first), max_pairs, replace=False)
        first, second = first[picks], second[picks]
    scores = np.einsum("ij,ij->i", embeddings[first], embeddings[second])
    return scores, identities[first] == identities[second]


def verification_report(embeddings, identities, max_pairs: int = 200_000, seed: int = 0) -> dict:
    """All-pairs (or sampled) cosine verification over held-out identities."""
    scores, labels = verification_pairs(embeddings, identities, max_pairs, seed)
    return {
        "pairs": int(len(scores)),
        "genuine_pairs": int(labels.sum()),
        "auc": auc(scores, labels),
        "eer": equal_error_rate(scores, labels),
        "tar@far=1e-2": tar_at_far(scores, labels, 1e-2),
        "tar@far=1e-3": tar_at_far(scores, labels, 1e-3),
    }
