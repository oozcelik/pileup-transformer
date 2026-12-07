"""Run the classic seeder over a set of events and collect metrics."""

from __future__ import annotations

import pandas as pd

from .config import Config
from .metrics import Counts, summarize
from .seeding.classic import find_tracks
from .timing import Stopwatch


def run_classic(tables: dict[str, pd.DataFrame], cfg: Config, use_time: bool) -> dict:
    n_a = len(cfg.geometry.vertex.z)
    hits = tables["hits"]
    hits = hits[hits["plane"] < n_a]
    particles = dict(tuple(tables["particles"].groupby("event_id")))
    counts = Counts()
    sw = Stopwatch()
    for event_id, h in hits.groupby("event_id"):
        cols = {k: h[k].to_numpy() for k in ("x", "y", "z", "t", "plane", "particle_id")}
        with sw:
            res = find_tracks(cols["x"], cols["y"], cols["z"], cols["t"], cols["plane"],
                              cfg.geometry.vertex.z, cfg.seeding, cfg.response.sigma_t, use_time)
        p = particles.get(event_id)
        if p is None:  # event without any particle
            p = tables["particles"].iloc[:0]
        counts.add_event(res.tracks, cols["particle_id"], p["particle_id"].to_numpy(),
                         p["reconstructible"].to_numpy(dtype=bool), p["p"].to_numpy())
        counts.doublets += res.n_doublets
        counts.doublets_kept += res.n_doublets_kept
        counts.triplets += res.n_triplets
        counts.candidates += res.n_candidates
    counts.seconds = sw.samples
    return summarize(counts)
