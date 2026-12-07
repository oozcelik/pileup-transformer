"""TrackML events (doi:10.5281/zenodo.4730167, CC-BY-4.0) and a non-ML
hard-scatter hit selection for the trigger question.

Collision labels: bits 52-63 of particle_id identify the collision a particle
belongs to (decay and material-interaction particles carry their parent
collision's ID). Collision 1 is the hard scatter (ttbar). Noise hits have
particle_id 0 and get collision -1.

Baseline ("pointing"), barrel pixel layers only:
1. Pair hits on neighbouring layers that are close in azimuth (compatible with
   pT above pt_min in the 2 T field). Each pair is a straight line in (r, z);
   extending it to the beam gives the z where the particle started, z0.
2. The hard scatter is the z0 region with the most high-pT pairs, weighted by
   their (capped) pT estimate.
3. A hit is kept if any pair containing it points within +-w of that z.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .seeding.classic import window_pairs

HARD_SCATTER = 1
B_FIELD = 2.0  # T, TrackML solenoid
BARREL_PIXEL_VOLUME = 8
BARREL_PIXEL_LAYERS = (2, 4, 6, 8)


def collision_id(particle_id) -> np.ndarray:
    pid = np.asarray(particle_id).astype(np.uint64)
    return np.where(pid > 0, (pid >> np.uint64(52)).astype(np.int64), -1)


def list_events(data_dir) -> list[str]:
    ids = {re.search(r"event(\d+)-hits", f.name).group(1) for f in Path(data_dir).glob("event*-hits.csv*")}
    return sorted(ids)


def load_event(data_dir, event: str) -> pd.DataFrame:
    """Hits with truth: x, y, z, r, phi, volume_id, layer_id, particle_id,
    collision, hard (from the hard scatter), pt (of the particle; nan for noise)."""
    d = Path(data_dir)

    def read(kind):
        f = d / f"event{event}-{kind}.csv.gz"
        return pd.read_csv(f if f.exists() else d / f"event{event}-{kind}.csv")

    hits, truth, particles = read("hits"), read("truth"), read("particles")
    h = hits.merge(truth[["hit_id", "particle_id"]], on="hit_id")
    pt = pd.Series(np.hypot(particles.px, particles.py).to_numpy(), index=particles.particle_id)
    h["pt"] = pt.reindex(h.particle_id).to_numpy()
    h["collision"] = collision_id(h.particle_id)
    h["hard"] = h.collision == HARD_SCATTER
    h["r"] = np.hypot(h.x, h.y)
    h["phi"] = np.arctan2(h.y, h.x)
    return h


def collision_z(data_dir, event: str) -> pd.Series:
    """True z of every collision in an event (median z of its beam-line particles),
    indexed by collision ID."""
    d = Path(data_dir)
    f = d / f"event{event}-particles.csv.gz"
    p = pd.read_csv(f if f.exists() else d / f"event{event}-particles.csv")
    c = collision_id(p.particle_id)
    prim = (np.hypot(p.vx, p.vy) < 1.0).to_numpy()
    return pd.Series(p.vz.to_numpy()[prim]).groupby(c[prim]).median()


def hit_arrays(h: pd.DataFrame, collision_z: pd.Series, volume=BARREL_PIXEL_VOLUME,
               layers=BARREL_PIXEL_LAYERS) -> dict[str, np.ndarray]:
    """Per-hit model inputs and truth for one event (hits of the given volume and layers).
    collision_z: true z of each collision, indexed by collision ID.
    Inputs: x, y, z, r, phi (mm, rad) and layer (0..len(layers)-1).
    Truth: z_coll (true z of the hit's collision; nan for noise), collision (-1 for noise),
    noise, hard, pt (of the particle; nan for noise)."""
    sel = (h.volume_id == volume) & h.layer_id.isin(layers)
    s = h[sel]
    coll = s.collision.to_numpy()
    return {
        "x": s.x.to_numpy(np.float32), "y": s.y.to_numpy(np.float32), "z": s.z.to_numpy(np.float32),
        "r": s.r.to_numpy(np.float32), "phi": s.phi.to_numpy(np.float32),
        "layer": np.searchsorted(np.asarray(layers), s.layer_id.to_numpy()).astype(np.int8),
        "z_coll": collision_z.reindex(coll).to_numpy(np.float32),
        "collision": coll.astype(np.int32),
        "noise": coll < 0,
        "hard": s.hard.to_numpy(),
        "pt": s.pt.to_numpy(np.float32),
    }


def layer_pairs(h: pd.DataFrame, pt_min: float = 0.5, z0_max: float = 50.0,
                layers=BARREL_PIXEL_LAYERS, volume=BARREL_PIXEL_VOLUME, skip: bool = True):
    """Hit pairs on neighbouring barrel layers (and one-layer skips, for missing hits).
    Returns hit row indices (inner, outer), z0 at the beam and a rough pT estimate."""
    in_volume = (h.volume_id == volume).to_numpy()
    lid = h.layer_id.to_numpy()
    layer = np.where(in_volume & np.isin(lid, layers), np.searchsorted(np.asarray(layers), lid), -1)
    i, o, z0, dphi, pt_est = pair_edges(h.r.to_numpy(), h.z.to_numpy(), h.phi.to_numpy(), layer, len(layers),
                                        pt_min, z0_max, skip)
    return i, o, z0, pt_est


def pair_edges(r, z, phi, layer, n_layers: int, pt_min: float = 0.5, z0_max: float = 50.0, skip: bool = True):
    """Candidate hit pairs between layers k and k+1 (and k and k+2 if skip): close enough
    in azimuth for pT >= pt_min in the field, and pointing to |z0| < z0_max on the beam.
    layer: 0..n_layers-1 for hits to use, -1 to ignore.
    Returns inner and outer hit indices, z0, signed azimuth difference (outer - inner)
    and a rough pT estimate."""
    by_layer = [np.flatnonzero(layer == k) for k in range(n_layers)]
    combos = [(k, k + 1) for k in range(n_layers - 1)] + ([(k, k + 2) for k in range(n_layers - 2)] if skip else [])
    r_curv = pt_min / (0.3 * B_FIELD) * 1e3  # radius of curvature at pt_min [mm]
    inner, outer = [], []
    for a, b in combos:
        ia, ib = by_layer[a], by_layer[b]
        if ia.size == 0 or ib.size == 0:
            continue
        # azimuth bend between the two radii for pT >= pt_min, with a margin
        window = (np.median(r[ib]) - np.median(r[ia])) / (2 * r_curv) * 1.3
        order = np.argsort(phi[ib])
        ext = np.concatenate([phi[ib][order] - 2 * np.pi, phi[ib][order], phi[ib][order] + 2 * np.pi])
        ext_idx = np.tile(ib[order], 3)
        q, j = window_pairs(ext, phi[ia] - window, phi[ia] + window)
        inner.append(ia[q])
        outer.append(ext_idx[j])
    i, o = (np.concatenate(v) if v else np.empty(0, dtype=np.int64) for v in (inner, outer))
    z0 = z[i] - r[i] * (z[o] - z[i]) / (r[o] - r[i])
    keep = np.abs(z0) < z0_max
    i, o, z0 = i[keep], o[keep], z0[keep]
    dphi = np.angle(np.exp(1j * (phi[o] - phi[i])))
    pt_est = 0.3 * B_FIELD * (r[o] - r[i]) / (2 * np.maximum(np.abs(dphi), 1e-6)) * 1e-3  # GeV
    return i, o, z0, dphi, pt_est


def layer_triplets(h: pd.DataFrame, pt_min: float = 0.5, dz0_max: float = 1.0, dphi_max: float = 0.01,
                   layers=BARREL_PIXEL_LAYERS, volume=BARREL_PIXEL_VOLUME):
    """Hit triplets on three consecutive barrel layers: two pairs sharing the middle
    hit, pointing to the same z0 (within dz0_max) and lining up in azimuth (the third
    hit within dphi_max of the extrapolation from the first two).
    Returns (n, 3) hit row indices, the mean z0 and the pT estimate of the inner pair."""
    i, o, z0, pt = layer_pairs(h, pt_min, layers=layers, volume=volume, skip=False)
    phi, r = h.phi.to_numpy(), h.r.to_numpy()
    first = pd.DataFrame({"a": i, "b": o, "z0a": z0, "pt": pt})
    second = pd.DataFrame({"b": i, "c": o, "z0b": z0})
    t = first.merge(second, on="b")
    a, b, c = (t[k].to_numpy() for k in "abc")
    slope = np.angle(np.exp(1j * (phi[b] - phi[a]))) / (r[b] - r[a])
    phi_pred = phi[b] + slope * (r[c] - r[b])
    ok = (np.abs(t.z0a - t.z0b).to_numpy() < dz0_max) & (np.abs(np.angle(np.exp(1j * (phi[c] - phi_pred)))) < dphi_max)
    t = t[ok]
    return t[["a", "b", "c"]].to_numpy(), 0.5 * (t.z0a + t.z0b).to_numpy(), t.pt.to_numpy()


def hard_scatter_z(z0, pt_est, pt_min: float = 1.0, pt_cap: float = 10.0, bin_mm: float = 0.2,
                   width_mm: float = 0.6) -> float:
    """z of the region with the largest summed (capped) pT of pairs."""
    sel = pt_est > pt_min
    if not sel.any():
        return float("nan")
    edges = np.arange(-50.0, 50.0 + bin_mm, bin_mm)
    hist, _ = np.histogram(z0[sel], edges, weights=np.minimum(pt_est[sel], pt_cap))
    k = max(1, int(round(width_mm / bin_mm)))
    smooth = np.convolve(hist, np.ones(k), mode="same")
    best = int(np.argmax(smooth))
    centre = 0.5 * (edges[best] + edges[best + 1])
    near = sel & (np.abs(z0 - centre) < width_mm)  # refine: weighted mean of the pairs in the peak
    w = np.minimum(pt_est[near], pt_cap)
    return float(np.sum(w * z0[near]) / np.sum(w)) if near.any() else centre


def keep_mask(n_hits: int, inner, outer, z0, z_target: float, window: float) -> np.ndarray:
    """Hits that belong to at least one pair pointing within +-window of z_target."""
    ok = np.abs(z0 - z_target) < window
    keep = np.zeros(n_hits, dtype=bool)
    keep[inner[ok]] = True
    keep[outer[ok]] = True
    return keep
