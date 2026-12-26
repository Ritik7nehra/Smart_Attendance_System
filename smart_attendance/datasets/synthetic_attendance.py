"""Simulated school attendance with friend groups that skip together.

The data is built so that it has temporal structure (illness runs, weekday effects) and
social structure (a hidden group mood shared by friends). A graph model is therefore
*expected* to help here; whether it helps on your data is something to measure.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

WINDOWS = (3, 7, 14, 30)
FEATURES = len(WINDOWS) + 5  # absence rates, then the target weekday one-hot


@dataclass
class AttendanceHistory:
    present: np.ndarray  # (students, days) 1 = present
    group: np.ndarray  # (students,) friend group id
    edge_index: np.ndarray  # (2, edges), both directions

    @property
    def weekdays(self) -> np.ndarray:
        return np.arange(self.present.shape[1]) % 5  # school days only


def simulate_attendance(
    students: int = 240,
    days: int = 150,
    group_size: int = 8,
    noise_edges: float = 0.1,
    seed: int = 0,
) -> AttendanceHistory:
    rng = np.random.default_rng(seed)
    group = np.arange(students) // group_size
    groups = int(group.max()) + 1
    base = rng.beta(1.5, 18.0, students)
    slump = np.zeros(groups, dtype=bool)
    ill = np.zeros(students, dtype=bool)
    present = np.zeros((students, days), dtype=np.uint8)
    for day in range(days):
        slump = np.where(slump, rng.random(groups) > 0.18, rng.random(groups) < 0.06)
        ill = np.where(ill, rng.random(students) < 0.55, rng.random(students) < 0.015)
        weekday_effect = 0.04 if day % 5 in (0, 4) else 0.0
        probability = np.clip(base + weekday_effect + 0.35 * slump[group] + 0.7 * ill, 0, 0.97)
        present[:, day] = rng.random(students) >= probability

    edges = set()
    for g in range(groups):
        members = np.flatnonzero(group == g)
        edges.update((int(a), int(b)) for a in members for b in members if a != b)
    for _ in range(int(len(edges) * noise_edges / 2)):
        a, b = rng.choice(students, 2, replace=False)
        edges.update(((int(a), int(b)), (int(b), int(a))))
    edge_index = np.array(sorted(edges), dtype=np.int64).T.reshape(2, -1)
    return AttendanceHistory(present, group, edge_index)


def day_features(history: AttendanceHistory, day: int) -> np.ndarray:
    """(students, FEATURES) built only from days before ``day``."""
    if day < 1:
        raise ValueError("Need at least one day of history.")
    absent = 1.0 - history.present[:, :day]
    rates = [absent[:, -window:].mean(axis=1) for window in WINDOWS]
    weekday = np.zeros((len(absent), 5), dtype=np.float32)
    weekday[:, history.weekdays[day % len(history.weekdays)]] = 1.0
    return np.column_stack(rates + [weekday]).astype(np.float32)


def graph_batch(history: AttendanceHistory, days: range) -> tuple[torch.Tensor, torch.Tensor]:
    """Node features (days, students, FEATURES) and labels (days, students); 1 = absent."""
    x = np.stack([day_features(history, d) for d in days])
    y = np.stack([1.0 - history.present[:, d] for d in days]).astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(y)


def sequence_batch(
    history: AttendanceHistory, days: range, window: int = 30
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per (student, day): the previous ``window`` days as (absent, weekday one-hot),
    with the target weekday repeated on every step. Returns (N, window, 11) and (N,)."""
    if days.start < window:
        raise ValueError("The first target day must have a full window of history.")
    absent = (1.0 - history.present).astype(np.float32)
    onehot = np.eye(5, dtype=np.float32)[history.weekdays]
    students = len(absent)
    xs, ys = [], []
    for day in days:
        past = absent[:, day - window : day, None]
        step_days = np.broadcast_to(onehot[day - window : day], (students, window, 5))
        target = np.broadcast_to(onehot[day], (students, window, 5))
        xs.append(np.concatenate([past, step_days, target], axis=2))
        ys.append(absent[:, day])
    return torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys))


def co_attendance_edges(
    rows: list[dict], window_minutes: int = 3, min_days: int = 3, min_share: float = 0.0
) -> tuple[list[str], np.ndarray]:
    """Build a friendship graph from real attendance records: an edge joins two people who
    repeatedly arrived within ``window_minutes`` of each other. ``min_share`` also asks
    for that on this fraction of the days both came, so a busy doorway links nobody."""
    from collections import Counter
    from datetime import datetime

    names = sorted({r["name"] for r in rows})
    index = {name: i for i, name in enumerate(names)}
    by_day: dict[str, list[tuple[datetime, int]]] = {}
    for row in rows:
        by_day.setdefault(row["attendance_date"], []).append(
            (datetime.fromisoformat(row["attended_at"]), index[row["name"]])
        )
    together: Counter[tuple[int, int]] = Counter()
    for arrivals in by_day.values():
        arrivals.sort()
        for position, (when, person) in enumerate(arrivals):
            for later, other in arrivals[position + 1 :]:
                if (later - when).total_seconds() > window_minutes * 60:
                    break
                together[tuple(sorted((person, other)))] += 1
    came: dict[int, set[str]] = {}
    for row in rows:
        came.setdefault(index[row["name"]], set()).add(row["attendance_date"])
    pairs = [(a, b) for (a, b), count in together.items()
             if count >= min_days and count >= min_share * len(came[a] & came[b])]
    edges = np.array([p for a, b in pairs for p in ((a, b), (b, a))], dtype=np.int64)
    return names, edges.T.reshape(2, -1)
