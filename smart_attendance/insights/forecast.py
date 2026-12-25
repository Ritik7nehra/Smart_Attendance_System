"""Who is likely to be absent on the next school day, from the attendance record.

People who often arrive together are linked into a graph, and graph networks can then
use a friend's recent absences. Five methods are fitted to the earlier days and compared
on the latest ones: the person's own recent absence rate, a network with no graph, GCN,
GraphSAGE and GAT. Whichever predicted best is used. A graph does not automatically win.

This is a prompt to check in with someone, never evidence about them.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import torch
from torch.nn import functional as F

from ..datasets.synthetic_attendance import FEATURES, WINDOWS, co_attendance_edges
from ..models.graph import LAYERS, NodeClassifier

METHODS = ("rate", "mlp", *LAYERS)
MIN_DAYS, MIN_PEOPLE = 45, 20  # below this, fitting a network is guesswork
MAX_PEOPLE, MAX_DAYS = 3000, 400
_WARMUP = 10  # days of history before the first training target


def next_school_day(after: date) -> date:
    day = after + timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return day


def _matrices(people: list[dict], rows: list[dict]):
    """(names, days, present (P, D), enrolled-by-then (P, D))."""
    days = sorted({r["attendance_date"] for r in rows})[-MAX_DAYS:]
    names = [p["name"] for p in people]
    row_of, column_of = {n: i for i, n in enumerate(names)}, {d: j for j, d in enumerate(days)}
    present = np.zeros((len(names), len(days)), np.float32)
    for r in rows:
        if r["attendance_date"] in column_of and r["name"] in row_of:
            present[row_of[r["name"]], column_of[r["attendance_date"]]] = 1
    enrolled = np.array([[d >= p["created_at"][:10] for d in days] for p in people], np.float32)
    # Being recorded proves they were enrolled, whatever the enrollment date says.
    return names, days, present, np.maximum(enrolled, present)


def _features(present, eligible, day: int, weekday: int) -> np.ndarray:
    """(P, FEATURES) from days before ``day`` only: absence rates and the weekday."""
    absent = (1 - present) * eligible
    overall = absent[:, :day].sum() / max(1.0, eligible[:, :day].sum())
    columns = []
    for window in WINDOWS:
        start = max(0, day - window)
        count = eligible[:, start:day].sum(1)
        columns.append((absent[:, start:day].sum(1) + overall) / (count + 1))
    onehot = np.zeros((len(present), 5), np.float32)
    onehot[:, min(weekday, 4)] = 1
    return np.column_stack(columns + [onehot]).astype(np.float32)


def _scores(probability: np.ndarray, absent: np.ndarray) -> dict:
    p = np.clip(probability, 1e-4, 1 - 1e-4)
    return {"log_loss": round(float(-(absent * np.log(p) + (1 - absent) * np.log(1 - p)).mean()),
                              4),
            "brier": round(float(((p - absent) ** 2).mean()), 4)}


def _fit(kind: str, x, y, mask, edges, seed: int, steps: int) -> NodeClassifier:
    torch.manual_seed(seed)
    model = NodeClassifier(kind, FEATURES)
    with torch.no_grad():  # start from the average absence rate, not from 50 %
        rate = float((y * mask).sum() / mask.sum())
        model.head.bias.fill_(float(np.log(max(rate, 1e-3) / max(1 - rate, 1e-3))))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.05)
    for _ in range(steps):
        losses = F.binary_cross_entropy_with_logits(model(x, edges), y, reduction="none")
        optimizer.zero_grad()
        ((losses * mask).sum() / mask.sum()).backward()
        optimizer.step()
    return model.eval()


def forecast(people: list[dict], rows: list[dict], target: date | None = None,
             seed: int = 0, steps: int = 150) -> dict:
    """``people`` from ``Database.people()``, ``rows`` from ``Database.attendance()``."""
    if len(people) > MAX_PEOPLE:
        raise ValueError(f"The forecast handles up to {MAX_PEOPLE} people.")
    target = target or next_school_day(date.today())
    rows = [r for r in rows if r["attendance_date"] < target.isoformat()]
    names, days, present, eligible = _matrices(people, rows)
    if not names or not days:
        return {"target_date": target.isoformat(), "method": None, "history_days": len(days),
                "people": [], "note": "There is no attendance history yet."}

    weekdays = [date.fromisoformat(d).weekday() for d in days]
    latest = _features(present, eligible, len(days), target.weekday())
    rate_next = latest[:, WINDOWS.index(30)]
    result = {"target_date": target.isoformat(), "history_days": len(days)}
    method, probability = "rate", rate_next

    if len(days) >= MIN_DAYS and len(names) >= MIN_PEOPLE:
        recorded = [r for r in rows if r["attendance_date"] >= days[0]]
        friends, pairs = co_attendance_edges(recorded, min_share=0.5)
        position = np.array([names.index(n) for n in friends], np.int64)
        edges = torch.from_numpy(position[pairs] if pairs.size else pairs)

        split = int(len(days) * 0.8)
        x = torch.from_numpy(np.stack(
            [_features(present, eligible, d, weekdays[d]) for d in range(_WARMUP, len(days))]))
        y = torch.from_numpy((1 - present[:, _WARMUP:]).T.copy())
        mask = torch.from_numpy(eligible[:, _WARMUP:].T.copy())
        cut = split - _WARMUP
        held = mask[cut:].numpy().astype(bool)
        truth = y[cut:].numpy()[held]

        comparison = {"rate": _scores(x[cut:, :, WINDOWS.index(30)].numpy()[held], truth)}
        fitted = {}
        for kind in METHODS[1:]:
            fitted[kind] = _fit(kind, x[:cut], y[:cut], mask[:cut], edges, seed, steps)
            with torch.inference_mode():
                predicted = torch.sigmoid(fitted[kind](x[cut:], edges)).numpy()
            comparison[kind] = _scores(predicted[held], truth)
        method = min(comparison, key=lambda name: comparison[name]["log_loss"])
        if method != "rate":
            with torch.inference_mode():
                probability = torch.sigmoid(
                    fitted[method](torch.from_numpy(latest), edges)).numpy()
        result.update(validation_days=len(days) - split, comparison=comparison,
                      friend_links=int(edges.shape[1] // 2))
    else:
        result["note"] = (f"Using each person's own recent absence rate: comparing networks "
                          f"needs at least {MIN_DAYS} school days and {MIN_PEOPLE} people.")

    ranked = sorted(zip(names, probability.tolist()), key=lambda item: (-item[1], item[0]))
    result.update(method=method,
                  people=[{"name": n, "risk": round(float(p), 3)} for n, p in ranked])
    return result
