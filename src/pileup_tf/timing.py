"""Wall-time helpers."""

from __future__ import annotations

import time

import numpy as np


class Stopwatch:
    """Accumulates per-call wall times: `with sw: ...`."""

    def __init__(self):
        self.samples: list[float] = []

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.samples.append(time.perf_counter() - self._t0)


def bootstrap_mean(samples, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Mean and its bootstrap standard error."""
    s = np.asarray(samples, dtype=float)
    if s.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = s[rng.integers(0, s.size, (n_boot, s.size))].mean(axis=1)
    return float(s.mean()), float(means.std(ddof=1))
