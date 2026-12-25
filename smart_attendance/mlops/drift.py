"""Notice when match scores stop looking like they used to (new camera, lighting, ...)."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np


def population_stability_index(reference, recent, bins: int = 10) -> float:
    """PSI over the reference's quantile bins. Rule of thumb: < 0.1 stable,
    0.1-0.25 worth a look, > 0.25 changed."""
    reference, recent = np.asarray(reference, float), np.asarray(recent, float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1))[1:-1])

    def shares(values):
        counts = np.bincount(np.searchsorted(edges, values, side="right"),
                             minlength=len(edges) + 1)
        return (counts + 0.5) / (len(values) + 0.5 * len(counts))  # smoothed

    expected, actual = shares(reference), shares(recent)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def ks_test(a, b) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov statistic and asymptotic p-value."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    values = np.concatenate([a, b])
    statistic = float(
        np.max(np.abs(np.searchsorted(a, values, "right") / len(a)
                      - np.searchsorted(b, values, "right") / len(b)))
    )
    effective = len(a) * len(b) / (len(a) + len(b))
    scaled = (np.sqrt(effective) + 0.12 + 0.11 / np.sqrt(effective)) * statistic
    if scaled < 1e-3:
        return statistic, 1.0
    terms = np.arange(1, 101)
    p = 2 * np.sum((-1.0) ** (terms - 1) * np.exp(-2 * terms**2 * scaled**2))
    return statistic, float(np.clip(p, 0.0, 1.0))


def score_drift(db, recent_days: int = 7, reference_days: int = 30, minimum: int = 30,
                today: date | None = None) -> dict:
    """Compare recent accepted-match scores with the period before them.

    Only accepted matches are stored, so this sees drift among successes; a rise in
    rejected faces will not show here.
    """
    today = today or date.today()
    split = today - timedelta(days=recent_days - 1)
    start = split - timedelta(days=reference_days)

    def scores(first, last):
        return [r["score"] for r in db.attendance(first, last) if r["score"] is not None]

    recent = scores(split, today)
    reference = scores(start, split - timedelta(days=1))
    result = {"reference_count": len(reference), "recent_count": len(recent)}
    if min(len(reference), len(recent)) < minimum:
        return {**result, "status": "not enough data"}
    psi = population_stability_index(reference, recent)
    statistic, p_value = ks_test(reference, recent)
    status = "drifted" if psi > 0.25 and p_value < 0.01 else (
        "watch" if psi > 0.1 else "stable")
    return {**result, "psi": round(psi, 4), "ks": round(statistic, 4),
            "p_value": round(p_value, 6), "status": status,
            "median_change": round(float(np.median(recent) - np.median(reference)), 4)}
