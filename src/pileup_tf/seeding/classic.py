"""Classic seeding in the field-free vertex region.

1. Doublets on consecutive planes (i, i+1): azimuth window, outward-going,
   pointing back to the luminous region.
2. Triplets: extrapolate each doublet to plane i+2 and take every hit in a
   square window.
3. Forward following: extend every triplet plane by plane, taking the
   closest hit in the window and allowing max_miss missing planes in a row.
4. Clean-up: longest / best candidates first; reject candidates sharing too
   many hits with tracks already accepted.

With use_time, every step also requires the hits' time-of-flight-corrected
times to agree within time_cut_nsigma * sqrt(2) * sigma_t.
Everything is vectorised over hits/candidates; Python loops run only over
planes, following steps and the final clean-up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import Seeding
from ..geometry import C_LIGHT


@dataclass
class SeedingResult:
    tracks: list[np.ndarray]  # hit indices into the input arrays, ordered by plane
    n_doublets: int  # doublets tried (before cuts): the combinatorics proxy
    n_doublets_kept: int  # doublets passing pointing (and time) cuts
    n_triplets: int  # triplets passing the geometric (and time) windows
    n_candidates: int  # followed candidates before clean-up
    triplets: np.ndarray  # (n_triplets, 3) those triplets as hit indices, before any filter
    n_triplets_kept: int  # triplets passed on to following (after triplet_filter)


def window_pairs(sorted_vals: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All (query, position) pairs with lo[query] <= sorted_vals[position] <= hi[query]."""
    start = np.searchsorted(sorted_vals, lo, side="left")
    count = np.maximum(np.searchsorted(sorted_vals, hi, side="right") - start, 0)
    query = np.repeat(np.arange(lo.size), count)
    offset = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    return query, np.repeat(start, count) + offset


class _PlaneIndex:
    """Hits of one plane, sorted by azimuth (wrapped by +-2pi) and by x."""

    def __init__(self, hit_idx: np.ndarray, x: np.ndarray, phi: np.ndarray):
        self.hits = hit_idx
        order = np.argsort(phi[hit_idx])
        p = phi[hit_idx][order]
        self.phi = np.concatenate([p - 2 * np.pi, p, p + 2 * np.pi])
        self.phi_hits = np.tile(hit_idx[order], 3)
        order = np.argsort(x[hit_idx])
        self.x = x[hit_idx][order]
        self.x_hits = hit_idx[order]


def _closest_per_query(query, cand, d2):
    order = np.lexsort((d2, query))
    query, cand, d2 = query[order], cand[order], d2[order]
    first = np.r_[True, query[1:] != query[:-1]] if query.size else np.zeros(0, dtype=bool)
    return query[first], cand[first], d2[first]


def find_tracks(x, y, z, t, plane, plane_z, cfg: Seeding, sigma_t: float = 0.0,
                use_time: bool = False, triplet_filter=None, hit_vertex=None) -> SeedingResult:
    """x, y, z, t, plane: arrays over the hits of one event in the vertex region,
    with plane in [0, len(plane_z)).

    triplet_filter: optional callable (n, 3) hit-index array -> boolean keep mask,
    applied between triplet finding and following (e.g. a learned scorer).
    hit_vertex: optional (z0, t0) arrays, a per-hit estimate of the hit's collision
    (pileup suppression before seeding). Hits are only combined when their
    estimates agree within cfg.vertex_dz_max / cfg.vertex_dt_max; nan never agrees."""
    plane_z = np.asarray(plane_z, dtype=float)
    n_planes = plane_z.size
    use_time = use_time and sigma_t > 0 and bool(np.all(np.isfinite(t)))
    dt_max = cfg.time_cut_nsigma * np.sqrt(2.0) * sigma_t
    tc = t - np.sqrt(x**2 + y**2 + z**2) / C_LIGHT  # time at the origin, assuming beta = 1
    use_vtx = hit_vertex is not None
    if use_vtx:
        vz, vt = (np.asarray(v, dtype=float) for v in hit_vertex)

    def same_collision(za, ta, zb, tb):
        return (np.abs(za - zb) < cfg.vertex_dz_max) & (np.abs(ta - tb) < cfg.vertex_dt_max)
    r = np.hypot(x, y)
    phi = np.arctan2(y, x)
    tol = cfg.tol_xy

    planes = [_PlaneIndex(np.flatnonzero(plane == k), x, phi) for k in range(n_planes)]

    # --- doublets and triplets -------------------------------------------
    n_doublets = n_doublets_kept = 0
    seeds = []  # (h1, h2, h3, first plane, residual^2)
    for i in range(n_planes - 2):
        h1 = planes[i].hits
        q, j = window_pairs(planes[i + 1].phi, phi[h1] - cfg.dphi_max, phi[h1] + cfg.dphi_max)
        a, b = h1[q], planes[i + 1].phi_hits[j]
        n_doublets += a.size

        slope = (r[b] - r[a]) / (z[b] - z[a])
        ok = (slope > cfg.r_slope_min) & (slope < cfg.r_slope_max)
        z0 = z[a] - r[a] / np.where(ok, slope, 1.0)
        ok &= np.abs(z0) < cfg.z0_max
        if use_time:
            ok &= np.abs(tc[a] - tc[b]) < dt_max
        if use_vtx:
            ok &= same_collision(vz[a], vt[a], vz[b], vt[b])
        a, b = a[ok], b[ok]
        n_doublets_kept += a.size

        f = (plane_z[i + 2] - z[b]) / (z[b] - z[a])
        xp = x[b] + (x[b] - x[a]) * f
        yp = y[b] + (y[b] - y[a]) * f
        q, j = window_pairs(planes[i + 2].x, xp - tol, xp + tol)
        c = planes[i + 2].x_hits[j]
        dy = y[c] - yp[q]
        ok = np.abs(dy) < tol
        if use_time:
            ok &= np.abs(tc[c] - 0.5 * (tc[a[q]] + tc[b[q]])) < dt_max
        if use_vtx:
            ok &= same_collision(vz[c], vt[c], 0.5 * (vz[a[q]] + vz[b[q]]), 0.5 * (vt[a[q]] + vt[b[q]]))
        q, c = q[ok], c[ok]
        seeds.append((a[q], b[q], c, np.full(q.size, i), (x[c] - xp[q]) ** 2 + dy[ok] ** 2))

    h1, h2, h3, first, resid = (np.concatenate(s) for s in zip(*seeds))
    triplets = np.stack([h1, h2, h3], axis=1)
    if triplet_filter is not None:
        keep = np.asarray(triplet_filter(triplets), dtype=bool)
        h1, h2, h3, first, resid = h1[keep], h2[keep], h3[keep], first[keep], resid[keep]
    nc = h1.size
    if nc == 0:
        return SeedingResult([], n_doublets, n_doublets_kept, len(triplets), 0, triplets, 0)

    # --- forward following -----------------------------------------------
    cand = np.full((nc, n_planes), -1, dtype=np.int64)
    rows = np.arange(nc)
    cand[rows, first], cand[rows, first + 1], cand[rows, first + 2] = h1, h2, h3
    prev, last = h2.copy(), h3.copy()
    nxt = first + 3
    misses = np.zeros(nc, dtype=np.int64)
    nfound = np.full(nc, 3)
    tsum = tc[h1] + tc[h2] + tc[h3]
    if use_vtx:
        vzsum, vtsum = vz[h1] + vz[h2] + vz[h3], vt[h1] + vt[h2] + vt[h3]
    active = nxt < n_planes

    while active.any():
        for p in np.unique(nxt[active]):
            sel = np.flatnonzero(active & (nxt == p))
            hp, hl = prev[sel], last[sel]
            f = (plane_z[p] - z[hl]) / (z[hl] - z[hp])
            xp = x[hl] + (x[hl] - x[hp]) * f
            yp = y[hl] + (y[hl] - y[hp]) * f
            q, j = window_pairs(planes[p].x, xp - tol, xp + tol)
            h = planes[p].x_hits[j]
            ok = np.abs(y[h] - yp[q]) < tol
            if use_time:
                ok &= np.abs(tc[h] - tsum[sel[q]] / nfound[sel[q]]) < dt_max
            if use_vtx:
                n_q = nfound[sel[q]]
                ok &= same_collision(vz[h], vt[h], vzsum[sel[q]] / n_q, vtsum[sel[q]] / n_q)
            q, h = q[ok], h[ok]
            q, h, d2 = _closest_per_query(q, h, (x[h] - xp[q]) ** 2 + (y[h] - yp[q]) ** 2)

            s = sel[q]
            cand[s, p] = h
            prev[s], last[s] = last[s], h
            resid[s] += d2
            nfound[s] += 1
            tsum[s] += tc[h]
            if use_vtx:
                vzsum[s] += vz[h]
                vtsum[s] += vt[h]
            missed = np.ones(sel.size, dtype=bool)
            missed[q] = False
            misses[s] = 0
            misses[sel[missed]] += 1
        nxt[active] += 1
        active &= (nxt < n_planes) & (misses <= cfg.max_miss)

    # --- clean-up ----------------------------------------------------------
    cand, keep = np.unique(cand, axis=0, return_index=True)
    nfound, resid = nfound[keep], resid[keep]
    used = np.zeros(x.size, dtype=bool)
    tracks = []
    for k in np.lexsort((resid / nfound, -nfound)):
        row = cand[k]
        h = row[row >= 0]
        if h.size < cfg.min_hits or used[h].sum() > cfg.max_shared_frac * h.size:
            continue
        used[h] = True
        tracks.append(h)
    return SeedingResult(tracks, n_doublets, n_doublets_kept, len(triplets), nc, triplets, nc)
