"""Configuration dataclasses. The defaults here are the reference setup;
a YAML file only needs to list the values it changes."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class RegionGeometry:
    z: list[float]  # plane positions
    half_x: float  # outer half-size of each plane
    half_y: float
    r_min: float  # radius of the beam hole


def _vertex_region() -> RegionGeometry:
    # 12 pixel planes, 50 mm apart, VELO-like dimensions
    return RegionGeometry(z=[200.0 + 50.0 * k for k in range(12)], half_x=50.0, half_y=50.0, r_min=5.0)


def _downstream_region() -> RegionGeometry:
    # 6 planes after the dipole, SciFi-like dimensions
    return RegionGeometry(z=[7800.0, 8000.0, 8200.0, 8800.0, 9000.0, 9200.0],
                          half_x=3000.0, half_y=2500.0, r_min=80.0)


@dataclass
class Geometry:
    vertex: RegionGeometry = field(default_factory=_vertex_region)
    downstream: RegionGeometry = field(default_factory=_downstream_region)
    z_magnet: float = 5000.0  # single thin-kick dipole
    pt_kick: float = 1.2  # GeV, bends in x


@dataclass
class Physics:
    mu: float = 5.0  # mean number of pp collisions per crossing
    sigma_xy_lumi: float = 0.04
    sigma_z_lumi: float = 45.0
    sigma_t_lumi: float = 0.18
    mult_mean: float = 30.0  # charged particles per collision in [eta_min, eta_max]
    mult_k: float = 2.0  # negative-binomial shape
    eta_min: float = 2.0
    eta_max: float = 5.0
    pt_mean: float = 0.6
    pt_min: float = 0.05
    # K_S-like displaced decays to two charged pions (0 = off)
    v0_per_collision: float = 0.0
    v0_ctau: float = 26.84  # mm
    v0_mass: float = 0.4976  # GeV; decays to two charged pions


@dataclass
class Response:
    sigma_xy_vertex: float = 0.012
    sigma_xy_downstream: float = 0.08
    sigma_t: float = 0.040  # per-hit time resolution; <= 0 means no timing (t = nan)
    efficiency: float = 0.98
    noise_per_plane_vertex: float = 5.0
    noise_per_plane_downstream: float = 20.0
    x_over_x0: float = 0.01  # material per plane, for multiple scattering
    noise_time_window: float = 1.2  # noise hits uniform in +-window/2 around the crossing


@dataclass
class Seeding:
    algorithm: str = "v1"  # "v1": seed everything, clean up at the end; "sbt": search-by-triplet style
    dphi_max: float = 0.03  # doublet window in azimuth
    r_slope_min: float = 0.005  # dr/dz window for doublets
    r_slope_max: float = 0.40
    z0_max: float = 200.0  # doublet must point to |z| < z0_max on the beamline
    tol_xy: float = 0.4  # extrapolation window for third hit and following
    time_cut_nsigma: float = 3.0  # used only when time cuts are switched on
    max_miss: int = 1  # consecutive planes without a hit before following stops
    min_hits: int = 3
    max_shared_frac: float = 0.3  # v1 clean-up: reject candidates sharing more hits than this
    max_scatter_3hits: float = 0.02  # sbt: three-hit tracks kept only below this seed scatter [mm^2]
    # used only when a per-hit collision estimate (z0, t0) is given (pileup suppression)
    vertex_dz_max: float = 3.0
    vertex_dt_max: float = 0.06


def _numeric(cls, values: dict):
    """Build cls, converting values to float where the default is a float.
    (PyYAML reads e.g. 1.0e9, without an exponent sign, as a string.)"""
    defaults = cls()
    out = {}
    for k, v in values.items():
        if isinstance(getattr(defaults, k, None), float) and not isinstance(v, bool):
            v = float(v)
        out[k] = v
    return cls(**out)


@dataclass
class Config:
    geometry: Geometry = field(default_factory=Geometry)
    physics: Physics = field(default_factory=Physics)
    response: Response = field(default_factory=Response)
    seeding: Seeding = field(default_factory=Seeding)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        g = dict(d.get("geometry", {}))
        geometry = Geometry(
            vertex=RegionGeometry(**g.pop("vertex")) if "vertex" in g else _vertex_region(),
            downstream=RegionGeometry(**g.pop("downstream")) if "downstream" in g else _downstream_region(),
            **g,
        )
        return cls(
            geometry=geometry,
            physics=_numeric(Physics, d.get("physics", {})),
            response=_numeric(Response, d.get("response", {})),
            seeding=_numeric(Seeding, d.get("seeding", {})),
        )


def load_config(path: str | Path | None = None) -> Config:
    if path is None:
        return Config()
    with open(path) as f:
        return Config.from_dict(yaml.safe_load(f) or {})
