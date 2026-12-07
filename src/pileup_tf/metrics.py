"""Truth matching and tracking figures of merit.

A track is matched to a particle if at least MATCH_FRACTION of its hits come
from that particle; unmatched tracks are ghosts. Efficiency is computed over
reconstructible particles; every match beyond the first is a clone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import beta

from .timing import bootstrap_mean

MATCH_FRACTION = 0.7
P_BINS = np.array([0.0, 2.0, 5.0, 10.0, 20.0, np.inf])  # GeV


def match_tracks(tracks: list[np.ndarray], hit_pid: np.ndarray, min_frac: float = MATCH_FRACTION) -> np.ndarray:
    """Matched particle id per track, -1 for ghosts."""
    out = np.full(len(tracks), -1, dtype=np.int64)
    for k, h in enumerate(tracks):
        vals, counts = np.unique(hit_pid[h], return_counts=True)
        best = np.argmax(counts)
        if vals[best] >= 0 and counts[best] >= min_frac * h.size:
            out[k] = vals[best]
    return out


def true_triplet_mask(triplets: np.ndarray, hit_pid: np.ndarray) -> np.ndarray:
    """True for triplets (n, 3) whose three hits come from the same particle."""
    pid = hit_pid[triplets]
    return (pid[:, 0] >= 0) & (pid[:, 0] == pid[:, 1]) & (pid[:, 1] == pid[:, 2])


def count_fake_triplets(triplets: np.ndarray, hit_pid: np.ndarray) -> int:
    return int((~true_triplet_mask(triplets, hit_pid)).sum())


@dataclass
class Counts:
    events: int = 0
    tracks: int = 0
    ghosts: int = 0
    clones: int = 0
    reconstructible: int = 0
    found: int = 0
    reco_p: np.ndarray = field(default_factory=lambda: np.zeros(P_BINS.size - 1, dtype=np.int64))
    found_p: np.ndarray = field(default_factory=lambda: np.zeros(P_BINS.size - 1, dtype=np.int64))
    reco_displaced: int = 0
    found_displaced: int = 0
    doublets: int = 0
    doublets_kept: int = 0
    triplets: int = 0
    triplets_fake: int = 0
    triplets_kept: int = 0
    candidates: int = 0
    seconds: list[float] = field(default_factory=list)

    def add_event(self, tracks, hit_pid, particle_id, reconstructible, p, displaced=None):
        matched = match_tracks(tracks, hit_pid)
        good = matched[matched >= 0]
        uniq, mult = np.unique(good, return_counts=True)
        found = np.isin(particle_id, uniq) & reconstructible

        self.events += 1
        self.tracks += len(tracks)
        self.ghosts += int((matched < 0).sum())
        self.clones += int((mult - 1).sum())
        self.reconstructible += int(reconstructible.sum())
        self.found += int(found.sum())
        self.reco_p += np.histogram(p[reconstructible], P_BINS)[0]
        self.found_p += np.histogram(p[found], P_BINS)[0]
        if displaced is not None:
            self.reco_displaced += int((reconstructible & displaced).sum())
            self.found_displaced += int((found & displaced).sum())


def clopper_pearson(k, n, cl: float = 0.6827) -> tuple[float, float]:
    """Central Clopper-Pearson interval for k successes in n trials."""
    if n == 0:
        return float("nan"), float("nan")
    a = (1.0 - cl) / 2.0
    lo = 0.0 if k == 0 else beta.ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1.0 - a, k + 1, n - k)
    return float(lo), float(hi)


def rate(k, n) -> dict:
    lo, hi = clopper_pearson(k, n)
    return {"value": k / n if n else float("nan"), "lo": lo, "hi": hi, "k": int(k), "n": int(n)}


def summarize(c: Counts) -> dict:
    ms, ms_err = bootstrap_mean(np.array(c.seconds) * 1e3)
    n_ev = max(c.events, 1)
    return {
        "events": c.events,
        "efficiency": rate(c.found, c.reconstructible),
        "ghost_rate": rate(c.ghosts, c.tracks),
        "clone_rate": rate(c.clones, c.tracks - c.ghosts),
        "efficiency_displaced": rate(c.found_displaced, c.reco_displaced),
        "efficiency_vs_p": {
            "p_bins": P_BINS.tolist(),
            "bins": [rate(f, r) for f, r in zip(c.found_p, c.reco_p)],
        },
        "tracks_per_event": c.tracks / n_ev,
        "doublets_per_event": c.doublets / n_ev,
        "doublets_kept_per_event": c.doublets_kept / n_ev,
        "triplets_per_event": c.triplets / n_ev,
        "fake_triplet_fraction": rate(c.triplets_fake, c.triplets),
        "triplets_kept_per_event": c.triplets_kept / n_ev,
        "candidates_per_event": c.candidates / n_ev,
        "ms_per_event": {"value": ms, "err": ms_err},
    }
