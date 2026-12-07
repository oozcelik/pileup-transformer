import numpy as np
import pandas as pd
import pytest

from pileup_tf.config import Config
from pileup_tf.generator import generate_events, smear_time
from pileup_tf.geometry import in_acceptance
from pileup_tf.io import load_events, save_events


def _cfg(mu, **response):
    cfg = Config()
    cfg.physics.mu = mu
    for k, v in response.items():
        setattr(cfg.response, k, v)
    return cfg


def test_reproducible_and_independent_of_event_count():
    a = generate_events(_cfg(5), 4, seed=7)
    b = generate_events(_cfg(5), 2, seed=7)
    pd.testing.assert_frame_equal(a["particles"][a["particles"].event_id < 2], b["particles"])


def test_hits_lie_on_planes_inside_acceptance():
    cfg = _cfg(5, sigma_xy_vertex=0.0, sigma_xy_downstream=0.0)
    hits = generate_events(cfg, 5)["hits"]
    geo = cfg.geometry
    n_a = len(geo.vertex.z)
    plane_z = np.array(geo.vertex.z + geo.downstream.z)
    np.testing.assert_allclose(hits.z, plane_z[hits.plane])
    a = hits[hits.plane < n_a]
    b = hits[hits.plane >= n_a]
    assert in_acceptance(geo.vertex, a.x.to_numpy(), a.y.to_numpy()).all()
    assert in_acceptance(geo.downstream, b.x.to_numpy(), b.y.to_numpy()).all()


def test_one_hit_per_plane_and_time_increases_along_track():
    hits = generate_events(_cfg(5), 3)["hits"]
    sig = hits[hits.particle_id >= 0]
    assert not sig.duplicated(["event_id", "particle_id", "plane"]).any()
    dt = sig.sort_values(["event_id", "particle_id", "plane"]).groupby(["event_id", "particle_id"]).t_true.diff()
    assert (dt.dropna() > 0).all()


def test_particle_count_scales_with_mu():
    lo = len(generate_events(_cfg(2), 60)["particles"])
    hi = len(generate_events(_cfg(8), 60)["particles"])
    assert 3.0 < hi / lo < 5.3


def test_reconstructible_flag_matches_hit_count():
    t = generate_events(_cfg(5), 3)
    p = t["particles"]
    n_a = len(Config().geometry.vertex.z)
    h = t["hits"]
    counts = h[(h.particle_id >= 0) & (h.plane < n_a)].groupby(["event_id", "particle_id"]).size()
    merged = p.set_index(["event_id", "particle_id"]).nhits_vertex
    np.testing.assert_array_equal(counts.reindex(merged.index, fill_value=0).to_numpy(), merged.to_numpy())
    np.testing.assert_array_equal(p.reconstructible, p.nhits_vertex >= 3)


@pytest.mark.parametrize("sigma_t", [0.0, 0.03])
def test_smear_time_only_changes_t(sigma_t):
    hits = generate_events(_cfg(3), 2)["hits"]
    s = smear_time(hits, sigma_t, seed=1)
    pd.testing.assert_frame_equal(s.drop(columns="t"), hits.drop(columns="t"))
    if sigma_t == 0:
        assert s.t.isna().all()
    else:
        assert abs((s.t - s.t_true).std() - sigma_t) < 0.1 * sigma_t


def test_io_round_trip(tmp_path):
    cfg = _cfg(3)
    t = generate_events(cfg, 2)
    save_events(tmp_path / "ev.npz", t, cfg)
    t2, cfg2 = load_events(tmp_path / "ev.npz")
    assert cfg2 == cfg
    for k in t:
        pd.testing.assert_frame_equal(t[k], t2[k], check_dtype=False)


def test_v0_daughters_reconstruct_parent_mass_and_are_displaced():
    from pileup_tf.generator import M_PION, _v0_daughters

    ph = Config().physics
    ph.v0_per_collision = 1.0
    zeros = np.zeros(500)
    d = _v0_daughters(ph, np.random.default_rng(0), zeros, zeros, zeros, zeros)
    n = d["p"].shape[0] // 2
    p1, p2 = d["p"][:n], d["p"][n:]
    e = np.sqrt((p1**2).sum(1) + M_PION**2) + np.sqrt((p2**2).sum(1) + M_PION**2)
    mass = np.sqrt(e**2 - ((p1 + p2) ** 2).sum(1))
    np.testing.assert_allclose(mass, ph.v0_mass, rtol=1e-6)
    assert (d["z"] > 0).all() and np.median(d["z"]) > 50  # decays happen downstream of the collision


def test_displaced_efficiency_reported():
    cfg = _cfg(5)
    cfg.physics.v0_per_collision = 1.0
    t = generate_events(cfg, 10)
    assert t["particles"].displaced.any()
    from pileup_tf.evaluate import run_classic

    s = run_classic(t, cfg, use_time=False)
    assert s["efficiency_displaced"]["n"] > 0
