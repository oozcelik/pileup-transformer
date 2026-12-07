"""Search-by-triplet style seeding (classic v2).

Follows the published algorithm of D. H. Cámpora Pérez et al., "Search by
triplet: an efficient local track reconstruction algorithm for parallel
architectures", IEEE Access 7 (2019), as used for the LHCb VELO. Written
independently for this toy; no experiment code is copied.

Differences from v1 (classic.py), which seeds everything and cleans up at the end:
- Planes are processed from the downstream end towards the beam. At each plane,
  existing tracks are extended first and their hits marked used; then new
  triplets are seeded from *unused* hits only, ending on that plane.
- One triplet per middle hit: the one with the smallest extrapolation scatter.
  Seeds that would share an outer or inner hit keep only the best one.
- Extension takes the closest unused hit; when two tracks want the same hit,
  the closer one gets it.
- Three-hit tracks are weak: kept only if their scatter is below
  max_scatter_3hits and none of their hits belongs to a longer track.
Same cuts and hooks as v1: azimuth/pointing windows, optional time cut,
triplet filter, and per-hit collision estimate (pileup suppression).
"""

from __future__ import annotations

import numpy as np

from ..config import Seeding
from ..geometry import C_LIGHT
from .classic import SeedingResult, _closest_per_query, _PlaneIndex, window_pairs


def _first_per_key(key, order_by):
    """Indices keeping, for each distinct key, the entry with the smallest order_by."""
    o = np.lexsort((order_by, key))
    k = key[o]
    first = np.r_[True, k[1:] != k[:-1]] if k.size else np.zeros(0, dtype=bool)
    return o[first]


def find_tracks_sbt(x, y, z, t, plane, plane_z, cfg: Seeding, sigma_t: float = 0.0,
                    use_time: bool = False, triplet_filter=None, hit_vertex=None) -> SeedingResult:
    """Same interface and result as classic.find_tracks."""
    plane_z = np.asarray(plane_z, dtype=float)
    n_planes = plane_z.size
    use_time = use_time and sigma_t > 0 and bool(np.all(np.isfinite(t)))
    dt_max = cfg.time_cut_nsigma * np.sqrt(2.0) * sigma_t
    tc = t - np.sqrt(x**2 + y**2 + z**2) / C_LIGHT
    use_vtx = hit_vertex is not None
    if use_vtx:
        vz, vt = (np.asarray(v, dtype=float) for v in hit_vertex)
    r = np.hypot(x, y)
    phi = np.arctan2(y, x)
    tol = cfg.tol_xy
    planes = [_PlaneIndex(np.flatnonzero(plane == k), x, phi) for k in range(n_planes)]
    used = np.zeros(x.size, dtype=bool)

    def compatible(h, ref_tc, ref_vz, ref_vt):
        ok = np.ones(h.size, dtype=bool)
        if use_time:
            ok &= np.abs(tc[h] - ref_tc) < dt_max
        if use_vtx:
            ok &= (np.abs(vz[h] - ref_vz) < cfg.vertex_dz_max) & (np.abs(vt[h] - ref_vt) < cfg.vertex_dt_max)
        return ok

    # track store (grows as seeds are made); hits indexed by plane
    hits = np.empty((0, n_planes), dtype=np.int64)
    prev = np.empty(0, dtype=np.int64)
    last = np.empty(0, dtype=np.int64)
    nhits = np.empty(0, dtype=np.int64)
    skipped = np.empty(0, dtype=np.int64)
    scatter = np.empty(0)
    seed_scatter = np.empty(0)
    sums = np.empty((0, 3))  # running sums of tc, vz, vt for the compatibility checks
    active = np.empty(0, dtype=bool)

    n_doublets = n_doublets_kept = 0
    all_triplets = []

    for p in range(n_planes - 1, -1, -1):
        # --- extend active tracks into plane p -----------------------------
        sel = np.flatnonzero(active)
        if sel.size:
            hp, hl = prev[sel], last[sel]
            f = (plane_z[p] - z[hl]) / (z[hl] - z[hp])
            xp = x[hl] + (x[hl] - x[hp]) * f
            yp = y[hl] + (y[hl] - y[hp]) * f
            q, j = window_pairs(planes[p].x, xp - tol, xp + tol)
            h = planes[p].x_hits[j]
            n = nhits[sel[q]]
            ok = (np.abs(y[h] - yp[q]) < tol) & ~used[h]
            ok &= compatible(h, sums[sel[q], 0] / n, sums[sel[q], 1] / n, sums[sel[q], 2] / n)
            q, h = q[ok], h[ok]
            q, h, d2 = _closest_per_query(q, h, (x[h] - xp[q]) ** 2 + (y[h] - yp[q]) ** 2)
            keep = _first_per_key(h, d2)  # one track per hit: the closest
            q, h, d2 = q[keep], h[keep], d2[keep]

            s = sel[q]
            hits[s, p] = h
            prev[s], last[s] = last[s], h
            nhits[s] += 1
            scatter[s] += d2
            sums[s] += np.stack([tc[h], vz[h] if use_vtx else 0 * h, vt[h] if use_vtx else 0 * h], axis=1)
            used[h] = True
            found = np.zeros(sel.size, dtype=bool)
            found[q] = True
            skipped[sel[found]] = 0
            skipped[sel[~found]] += 1
            active[sel[~found & (skipped[sel] > cfg.max_miss)]] = False
            active[sel[found]] = p > 0

        # --- seed triplets (p+2, p+1, p) from unused hits --------------------
        if p + 2 > n_planes - 1:
            continue
        o, m = p + 2, p + 1
        h1 = planes[m].hits[~used[planes[m].hits]]
        q, j = window_pairs(planes[o].phi, phi[h1] - cfg.dphi_max, phi[h1] + cfg.dphi_max)
        a, b = h1[q], planes[o].phi_hits[j]  # a: middle (upstream), b: outer (downstream)
        n_doublets += a.size
        ok = ~used[b]
        slope = (r[b] - r[a]) / (z[b] - z[a])
        ok &= (slope > cfg.r_slope_min) & (slope < cfg.r_slope_max)
        z0 = z[a] - r[a] / np.where(ok, slope, 1.0)
        ok &= np.abs(z0) < cfg.z0_max
        ok &= compatible(a, tc[b], vz[b] if use_vtx else 0, vt[b] if use_vtx else 0)
        a, b = a[ok], b[ok]
        n_doublets_kept += a.size

        f = (plane_z[p] - z[a]) / (z[a] - z[b])
        xp = x[a] + (x[a] - x[b]) * f
        yp = y[a] + (y[a] - y[b]) * f
        q, j = window_pairs(planes[p].x, xp - tol, xp + tol)
        c = planes[p].x_hits[j]
        a2, b2 = a[q], b[q]
        ok = (np.abs(y[c] - yp[q]) < tol) & ~used[c]
        ok &= compatible(c, 0.5 * (tc[a2] + tc[b2]),
                         0.5 * (vz[a2] + vz[b2]) if use_vtx else 0, 0.5 * (vt[a2] + vt[b2]) if use_vtx else 0)
        a2, b2, c, q = a2[ok], b2[ok], c[ok], q[ok]
        d2 = (x[c] - xp[q]) ** 2 + (y[c] - yp[q]) ** 2
        trip = np.stack([c, a2, b2], axis=1)  # ordered by plane: inner, middle, outer
        all_triplets.append(trip)
        if triplet_filter is not None and trip.shape[0]:
            keep = np.asarray(triplet_filter(trip), dtype=bool)
            trip, d2 = trip[keep], d2[keep]

        # best triplet per middle hit, then one seed per outer and per inner hit
        best = _first_per_key(trip[:, 1], d2)
        trip, d2 = trip[best], d2[best]
        for col in (2, 0):
            best = _first_per_key(trip[:, col], d2)
            trip, d2 = trip[best], d2[best]
        if trip.shape[0] == 0:
            continue

        new = np.full((trip.shape[0], n_planes), -1, dtype=np.int64)
        new[:, p], new[:, m], new[:, o] = trip[:, 0], trip[:, 1], trip[:, 2]
        used[trip.ravel()] = True
        hits = np.vstack([hits, new])
        prev = np.r_[prev, trip[:, 1]]
        last = np.r_[last, trip[:, 0]]
        nhits = np.r_[nhits, np.full(trip.shape[0], 3)]
        skipped = np.r_[skipped, np.zeros(trip.shape[0], dtype=np.int64)]
        scatter = np.r_[scatter, d2]
        seed_scatter = np.r_[seed_scatter, d2]
        tsum = tc[trip].sum(axis=1)
        vsum = (vz[trip].sum(axis=1), vt[trip].sum(axis=1)) if use_vtx else (0 * tsum, 0 * tsum)
        sums = np.vstack([sums, np.stack([tsum, *vsum], axis=1)])
        active = np.r_[active, np.full(trip.shape[0], p > 0)]

    triplets = np.concatenate(all_triplets) if all_triplets else np.empty((0, 3), dtype=np.int64)

    # --- finalise: long tracks always, three-hit tracks only if clean ------
    long_ = nhits >= 4
    used_long = np.zeros(x.size, dtype=bool)
    lh = hits[long_]
    used_long[lh[lh >= 0]] = True
    tracks = []
    for k in np.flatnonzero(nhits >= cfg.min_hits):
        row = hits[k]
        hk = row[row >= 0]
        if not long_[k] and (seed_scatter[k] >= cfg.max_scatter_3hits or used_long[hk].any()):
            continue
        tracks.append(hk)
    n_seeds = hits.shape[0]
    return SeedingResult(tracks, n_doublets, n_doublets_kept, len(triplets), n_seeds, triplets, n_seeds)
