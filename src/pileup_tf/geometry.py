"""Plane acceptance, straight-line propagation and the thin-kick magnet."""

from __future__ import annotations

import numpy as np

from .config import RegionGeometry

C_LIGHT = 299.792458  # mm/ns


def in_acceptance(region: RegionGeometry, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (np.abs(x) <= region.half_x) & (np.abs(y) <= region.half_y) & (x**2 + y**2 >= region.r_min**2)


def propagate(x, y, tx, ty, dz):
    """Straight line over dz. Returns new x, y and the path length."""
    return x + tx * dz, y + ty * dz, np.abs(dz) * np.sqrt(1.0 + tx**2 + ty**2)


def magnet_kick(tx, q, p, pt_kick):
    """Thin dipole: rotate the x-z angle by q*pt_kick/p.
    Returns the new tx and a mask of particles that stay forward-going."""
    ax = np.arctan(tx) + q * pt_kick / p
    survives = np.abs(ax) < 1.0
    return np.tan(np.where(survives, ax, 0.0)), survives


def ms_theta0(p, x_over_x0):
    """Highland formula, projected scattering angle (rad) for beta = 1."""
    return 0.0136 / p * np.sqrt(x_over_x0) * (1.0 + 0.038 * np.log(x_over_x0))
