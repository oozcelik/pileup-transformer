"""Toy event generator: pileup vertices -> particles -> hits.

Each event is returned as three pandas tables:
  hits      event_id, hit_id, plane, x, y, z, t, t_true, particle_id (-1 = noise)
  particles event_id, particle_id, vertex_id, q, p, pt, eta, phi,
            nhits_vertex, nhits_downstream, reconstructible
  vertices  event_id, vertex_id, x, y, z, t, n_particles
Planes are numbered globally: vertex region first, then downstream.
Hit times are smeared in a separate step (smear_time) with its own random
stream, so the same event can be studied at several time resolutions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config, RegionGeometry
from .geometry import C_LIGHT, in_acceptance, magnet_kick, ms_theta0, propagate

MIN_HITS_RECONSTRUCTIBLE = 3


def _traverse_region(region, first_plane, sigma_xy, eff, theta0, state, rng, out):
    """Propagate particles plane by plane, recording hits and scattering."""
    x, y, z, tx, ty, path, alive = (state[k] for k in ("x", "y", "z", "tx", "ty", "path", "alive"))
    n = x.size
    for k, zp in enumerate(region.z):
        fwd = alive & (zp > z)
        nx, ny, dl = propagate(x, y, tx, ty, zp - z)
        x, y = np.where(fwd, nx, x), np.where(fwd, ny, y)
        path = path + np.where(fwd, dl, 0.0)
        z = np.where(fwd, zp, z)

        crossed = fwd & in_acceptance(region, x, y)
        detected = crossed & (rng.random(n) < eff)
        idx = np.flatnonzero(detected)
        out.append({
            "plane": np.full(idx.size, first_plane + k),
            "x": x[idx] + rng.normal(0.0, sigma_xy, idx.size),
            "y": y[idx] + rng.normal(0.0, sigma_xy, idx.size),
            "z": np.full(idx.size, zp),
            "t_true": state["t0"][idx] + path[idx] / C_LIGHT,
            "particle_id": idx,
        })
        tx = tx + np.where(crossed, rng.normal(0.0, 1.0, n) * theta0, 0.0)
        ty = ty + np.where(crossed, rng.normal(0.0, 1.0, n) * theta0, 0.0)
    state.update(x=x, y=y, z=z, tx=tx, ty=ty, path=path)


def _noise(region: RegionGeometry, first_plane, rate, window, rng, out):
    for k, zp in enumerate(region.z):
        m = rng.poisson(rate)
        x = rng.uniform(-region.half_x, region.half_x, m)
        y = rng.uniform(-region.half_y, region.half_y, m)
        keep = in_acceptance(region, x, y)
        x, y = x[keep], y[keep]
        out.append({
            "plane": np.full(x.size, first_plane + k),
            "x": x,
            "y": y,
            "z": np.full(x.size, zp),
            "t_true": rng.uniform(-window / 2, window / 2, x.size) + np.sqrt(x**2 + y**2 + zp**2) / C_LIGHT,
            "particle_id": np.full(x.size, -1),
        })


def generate_event(cfg: Config, rng: np.random.Generator, event_id: int = 0) -> dict[str, pd.DataFrame]:
    ph, geo, resp = cfg.physics, cfg.geometry, cfg.response

    n_pv = rng.poisson(ph.mu)
    vx = rng.normal(0.0, ph.sigma_xy_lumi, n_pv)
    vy = rng.normal(0.0, ph.sigma_xy_lumi, n_pv)
    vz = rng.normal(0.0, ph.sigma_z_lumi, n_pv)
    vt = rng.normal(0.0, ph.sigma_t_lumi, n_pv)
    mult = rng.negative_binomial(ph.mult_k, ph.mult_k / (ph.mult_k + ph.mult_mean), n_pv)

    vid = np.repeat(np.arange(n_pv), mult)
    n = vid.size
    eta = rng.uniform(ph.eta_min, ph.eta_max, n)
    phi = rng.uniform(-np.pi, np.pi, n)
    pt = ph.pt_min + rng.exponential(ph.pt_mean - ph.pt_min, n)
    q = rng.choice(np.array([-1, 1]), n)
    theta = 2.0 * np.arctan(np.exp(-eta))
    p = pt / np.sin(theta)
    theta0 = ms_theta0(p, resp.x_over_x0)

    state = {
        "x": vx[vid], "y": vy[vid], "z": vz[vid], "t0": vt[vid],
        "tx": np.tan(theta) * np.cos(phi), "ty": np.tan(theta) * np.sin(phi),
        "path": np.zeros(n), "alive": np.ones(n, dtype=bool),
    }
    out: list[dict] = []
    n_a = len(geo.vertex.z)
    _traverse_region(geo.vertex, 0, resp.sigma_xy_vertex, resp.efficiency, theta0, state, rng, out)

    # to the magnet, kick, then the downstream stations
    x, y, dl = propagate(state["x"], state["y"], state["tx"], state["ty"], geo.z_magnet - state["z"])
    tx, survives = magnet_kick(state["tx"], q, p, geo.pt_kick)
    state.update(x=x, y=y, z=np.full(n, geo.z_magnet), tx=tx, path=state["path"] + dl, alive=survives)
    _traverse_region(geo.downstream, n_a, resp.sigma_xy_downstream, resp.efficiency, theta0, state, rng, out)

    _noise(geo.vertex, 0, resp.noise_per_plane_vertex, resp.noise_time_window, rng, out)
    _noise(geo.downstream, n_a, resp.noise_per_plane_downstream, resp.noise_time_window, rng, out)

    hits = pd.DataFrame({k: np.concatenate([o[k] for o in out]) for k in out[0]})
    hits = hits.sort_values("plane", kind="stable").reset_index(drop=True)
    hits.insert(0, "hit_id", np.arange(len(hits)))
    hits.insert(0, "event_id", event_id)
    hits["t"] = hits["t_true"]

    pid = hits["particle_id"].to_numpy()
    in_vertex = hits["plane"].to_numpy() < n_a
    nhits_vertex = np.bincount(pid[(pid >= 0) & in_vertex], minlength=n)
    nhits_downstream = np.bincount(pid[(pid >= 0) & ~in_vertex], minlength=n)
    particles = pd.DataFrame({
        "event_id": event_id, "particle_id": np.arange(n), "vertex_id": vid,
        "q": q, "p": p, "pt": pt, "eta": eta, "phi": phi,
        "nhits_vertex": nhits_vertex, "nhits_downstream": nhits_downstream,
        "reconstructible": nhits_vertex >= MIN_HITS_RECONSTRUCTIBLE,
    })
    vertices = pd.DataFrame({
        "event_id": event_id, "vertex_id": np.arange(n_pv),
        "x": vx, "y": vy, "z": vz, "t": vt, "n_particles": mult,
    })
    return {"hits": hits, "particles": particles, "vertices": vertices}


def smear_time(hits: pd.DataFrame, sigma_t: float, seed: int) -> pd.DataFrame:
    """Return a copy of hits with t = t_true smeared by sigma_t (nan if sigma_t <= 0)."""
    hits = hits.copy()
    if sigma_t <= 0:
        hits["t"] = np.nan
        return hits
    rng = np.random.default_rng([seed, 1])
    hits["t"] = hits["t_true"].to_numpy() + rng.normal(0.0, sigma_t, len(hits))
    return hits


def generate_events(cfg: Config, n_events: int, seed: int = 1) -> dict[str, pd.DataFrame]:
    """Generate n_events. Event i uses the random stream (seed, i), so results
    do not depend on how many events are generated."""
    events = [generate_event(cfg, np.random.default_rng([seed, i]), i) for i in range(n_events)]
    tables = {k: pd.concat([e[k] for e in events], ignore_index=True) for k in events[0]}
    tables["hits"] = smear_time(tables["hits"], cfg.response.sigma_t, seed)
    return tables
