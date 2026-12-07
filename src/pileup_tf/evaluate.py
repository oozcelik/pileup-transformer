"""Run the classic seeder over a set of events and collect metrics."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from .config import Config
from .generator import smear_time
from .metrics import Counts, count_fake_triplets, summarize, true_triplet_mask
from .seeding.classic import find_tracks
from .seeding.sbt import find_tracks_sbt
from .timing import Stopwatch


def series_label(sigma_t: float | None) -> str:
    return "no time cut" if sigma_t is None else f"time cut, σt = {sigma_t * 1e3:.0f} ps"


def timing_variants(tables: dict[str, pd.DataFrame], cfg: Config, sigma_ts, seed: int):
    """Yield (sigma_t, use_time, tables, cfg): first without time cut, then the
    same events re-smeared for each time resolution. sigma_t is None for the
    variant without time cut."""
    yield None, False, tables, cfg
    for sigma_t in sigma_ts:
        c = copy.deepcopy(cfg)
        c.response.sigma_t = sigma_t
        yield sigma_t, True, {**tables, "hits": smear_time(tables["hits"], sigma_t, seed)}, c


def oracle_filter(cols: dict):
    """Perfect triplet filter from truth: keeps only single-particle triplets.
    The upper bound for any learned filter."""
    pid = cols["particle_id"]
    return lambda triplets: true_triplet_mask(triplets, pid)


def truth_hit_vertex(cfg: Config, sigma_z: float = 0.0, sigma_t: float = 0.0, seed: int = 0):
    """Per-hit collision estimate (z0, t0) from truth, optionally smeared: a stand-in
    for a trained pileup-suppression model with that resolution.
    Unsmeared, noise hits get nan (never combined); smeared, they get a random
    collision drawn from the luminous region, since a real model can't know them."""
    ph = cfg.physics

    def make(event_id, cols, particles, vertices):
        pid = cols["particle_id"]
        vid = np.full(pid.size, -1)
        sig = pid >= 0
        vid[sig] = particles["vertex_id"].to_numpy()[pid[sig]]
        vz, vt = vertices["z"].to_numpy(), vertices["t"].to_numpy()
        z0 = np.where(sig, vz[np.maximum(vid, 0)] if vz.size else np.nan, np.nan)
        t0 = np.where(sig, vt[np.maximum(vid, 0)] if vt.size else np.nan, np.nan)
        if sigma_z > 0 or sigma_t > 0:
            rng = np.random.default_rng([seed, event_id])
            z0 = np.where(sig, z0, rng.normal(0.0, ph.sigma_z_lumi, pid.size)) + rng.normal(0.0, sigma_z, pid.size)
            t0 = np.where(sig, t0, rng.normal(0.0, ph.sigma_t_lumi, pid.size)) + rng.normal(0.0, sigma_t, pid.size)
        return z0, t0

    return make


def run_classic(tables: dict[str, pd.DataFrame], cfg: Config, use_time: bool, make_filter=None,
                make_hit_vertex=None) -> dict:
    """make_filter: optional callable(event columns) -> triplet filter for find_tracks.
    make_hit_vertex: optional callable(event_id, columns, particles, vertices) ->
    per-hit (z0, t0) estimate for pileup suppression before seeding."""
    n_a = len(cfg.geometry.vertex.z)
    hits = tables["hits"]
    hits = hits[hits["plane"] < n_a]
    particles = dict(tuple(tables["particles"].groupby("event_id")))
    vertices = dict(tuple(tables["vertices"].groupby("event_id")))
    counts = Counts()
    sw = Stopwatch()
    for event_id, h in hits.groupby("event_id"):
        cols = {k: h[k].to_numpy() for k in ("x", "y", "z", "t", "plane", "particle_id")}
        p = particles.get(event_id)
        if p is None:  # event without any particle
            p = tables["particles"].iloc[:0]
        v = vertices.get(event_id, tables["vertices"].iloc[:0])
        triplet_filter = make_filter(cols) if make_filter is not None else None
        hit_vertex = make_hit_vertex(event_id, cols, p, v) if make_hit_vertex is not None else None
        find = find_tracks_sbt if cfg.seeding.algorithm == "sbt" else find_tracks
        with sw:
            res = find(cols["x"], cols["y"], cols["z"], cols["t"], cols["plane"],
                              cfg.geometry.vertex.z, cfg.seeding, cfg.response.sigma_t, use_time,
                              triplet_filter, hit_vertex)
        counts.add_event(res.tracks, cols["particle_id"], p["particle_id"].to_numpy(),
                         p["reconstructible"].to_numpy(dtype=bool), p["p"].to_numpy(),
                         p["displaced"].to_numpy(dtype=bool) if "displaced" in p else None)
        counts.doublets += res.n_doublets
        counts.doublets_kept += res.n_doublets_kept
        counts.triplets += res.n_triplets
        counts.triplets_fake += count_fake_triplets(res.triplets, cols["particle_id"])
        counts.triplets_kept += res.n_triplets_kept
        counts.candidates += res.n_candidates
    counts.seconds = sw.samples
    return summarize(counts)
