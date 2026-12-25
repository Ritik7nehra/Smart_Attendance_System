"""Latency measurement that reports percentiles rather than a single flattering average."""
from __future__ import annotations

import time
from typing import Callable

import numpy as np


def measure(call: Callable[[], object], runs: int = 100, warmup: int = 10,
            batch: int = 1) -> dict:
    for _ in range(warmup):
        call()
    times = np.empty(runs)
    for index in range(runs):
        start = time.perf_counter()
        call()
        times[index] = time.perf_counter() - start
    return {
        "p50_ms": round(float(np.percentile(times, 50)) * 1000, 5),
        "p95_ms": round(float(np.percentile(times, 95)) * 1000, 5),
        "items_per_second": round(batch / float(np.median(times)), 1),
    }
