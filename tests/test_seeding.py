import numpy as np

from pileup_tf.config import Config, Seeding
from pileup_tf.evaluate import run_classic
from pileup_tf.generator import generate_events
from pileup_tf.seeding.classic import find_tracks, window_pairs


def test_window_pairs():
    vals = np.array([0.0, 1.0, 2.0, 3.0])
    q, j = window_pairs(vals, np.array([0.5, 2.0, 5.0]), np.array([2.5, 3.0, 6.0]))
    np.testing.assert_array_equal(q, [0, 0, 1, 1])
    np.testing.assert_array_equal(vals[j], [1.0, 2.0, 2.0, 3.0])


def test_single_straight_track_found_with_all_hits():
    plane_z = np.array(Config().geometry.vertex.z)
    tx, ty = 0.05, -0.03
    x, y = tx * plane_z, ty * plane_z
    res = find_tracks(x, y, plane_z, np.zeros_like(x), np.arange(plane_z.size), plane_z, Seeding())
    assert len(res.tracks) == 1
    np.testing.assert_array_equal(res.tracks[0], np.arange(plane_z.size))


def test_low_pileup_baseline_sanity():
    cfg = Config()
    cfg.physics.mu = 1
    cfg.response.noise_per_plane_vertex = 0.0
    s = run_classic(generate_events(cfg, 30), cfg, use_time=False)
    assert s["efficiency"]["value"] > 0.95
    assert s["ghost_rate"]["value"] < 0.02


def _high_pileup_sample(mu=20, sigma_t=0.020):
    cfg = Config()
    cfg.physics.mu = mu
    cfg.response.sigma_t = sigma_t
    return cfg, generate_events(cfg, 5)


def test_time_cut_at_doublet_stage_is_modest():
    """The azimuth + beamline-pointing cuts already leave mostly genuine doublets
    (at mu = 20: ~5000 kept for ~520 reconstructible particles x ~10 plane pairs).
    The time cut can only remove the small cross-collision remainder, so the
    kept-doublet count drops by roughly 20 %, not more, and efficiency is untouched."""
    cfg, t = _high_pileup_sample()
    off = run_classic(t, cfg, use_time=False)
    on = run_classic(t, cfg, use_time=True)
    assert 0.6 * off["doublets_kept_per_event"] < on["doublets_kept_per_event"] < 0.9 * off["doublets_kept_per_event"]
    assert on["efficiency"]["value"] > off["efficiency"]["value"] - 0.01


def _true_and_fake_triplets(cfg, tables, use_time):
    n_a = len(cfg.geometry.vertex.z)
    hits = tables["hits"]
    n_true = n_fake = 0
    for _, e in hits[hits.plane < n_a].groupby("event_id"):
        res = find_tracks(e.x.to_numpy(), e.y.to_numpy(), e.z.to_numpy(), e.t.to_numpy(), e.plane.to_numpy(),
                          cfg.geometry.vertex.z, cfg.seeding, cfg.response.sigma_t, use_time)
        pid = e.particle_id.to_numpy()[res.triplets]
        true = (pid[:, 0] >= 0) & (pid[:, 0] == pid[:, 1]) & (pid[:, 1] == pid[:, 2])
        n_true += int(true.sum())
        n_fake += int((~true).sum())
    return n_true, n_fake


def test_time_cut_rejects_fake_triplets():
    """Fake triplets mostly combine hits from different collisions, whose times
    differ by ~sqrt(2) x 180 ps, far outside the 3 sqrt(2) x 20 ps window; genuine
    triplets share one production time. So at 20 ps the cut should remove most
    fakes (measured: ~78 %) while keeping essentially all true triplets."""
    cfg, t = _high_pileup_sample()
    true_off, fake_off = _true_and_fake_triplets(cfg, t, use_time=False)
    true_on, fake_on = _true_and_fake_triplets(cfg, t, use_time=True)
    assert fake_on < 0.4 * fake_off
    assert true_on > 0.99 * true_off


def test_oracle_filter_passes_only_true_triplets():
    """The truth filter is the upper bound for a learned filter: it must keep
    exactly the single-particle triplets and never lose efficiency."""
    from pileup_tf.evaluate import oracle_filter

    cfg, t = _high_pileup_sample()
    cfg.seeding.tol_xy, cfg.seeding.dphi_max = 0.4, 0.02  # loose: many fakes
    plain = run_classic(t, cfg, use_time=False)
    oracle = run_classic(t, cfg, use_time=False, make_filter=oracle_filter)
    n_true = plain["triplets_per_event"] * (1 - plain["fake_triplet_fraction"]["value"])
    assert abs(oracle["triplets_kept_per_event"] - n_true) < 1e-6
    assert oracle["efficiency"]["value"] >= plain["efficiency"]["value"] - 0.002
    assert oracle["ghost_rate"]["value"] < plain["ghost_rate"]["value"]


def test_perfect_hit_vertex_suppresses_pileup_before_seeding():
    """With the true collision of every hit, the seeder only combines hits from one
    collision: fewer kept doublets, almost no fake triplets, and no efficiency loss
    at loose windows (it should rather gain, since wrong-hit pickup stops)."""
    from pileup_tf.evaluate import truth_hit_vertex

    cfg, t = _high_pileup_sample()
    cfg.seeding.tol_xy, cfg.seeding.dphi_max = 0.4, 0.02
    cfg.seeding.vertex_dz_max = cfg.seeding.vertex_dt_max = 1e-3
    plain = run_classic(t, cfg, use_time=False)
    vtx = run_classic(t, cfg, use_time=False, make_hit_vertex=truth_hit_vertex(cfg))
    assert vtx["doublets_kept_per_event"] < 0.8 * plain["doublets_kept_per_event"]
    assert vtx["fake_triplet_fraction"]["value"] < 0.05
    assert vtx["efficiency"]["value"] >= plain["efficiency"]["value"]
    assert vtx["ghost_rate"]["value"] < plain["ghost_rate"]["value"]


def test_sbt_single_straight_track():
    from pileup_tf.seeding.sbt import find_tracks_sbt

    plane_z = np.array(Config().geometry.vertex.z)
    x, y = 0.05 * plane_z, -0.03 * plane_z
    res = find_tracks_sbt(x, y, plane_z, np.zeros_like(x), np.arange(plane_z.size), plane_z, Seeding())
    assert len(res.tracks) == 1
    np.testing.assert_array_equal(res.tracks[0], np.arange(plane_z.size))


def test_sbt_matches_v1_efficiency_with_far_fewer_seeds():
    """Search-by-triplet extends tracks before seeding and seeds only from unused
    hits, so it makes about one seed per track instead of v1's ~7, at the same
    efficiency."""
    cfg, t = _high_pileup_sample()
    v1 = run_classic(t, cfg, use_time=False)
    cfg.seeding.algorithm = "sbt"
    sbt = run_classic(t, cfg, use_time=False)
    assert sbt["efficiency"]["value"] > v1["efficiency"]["value"] - 0.005
    assert sbt["triplets_kept_per_event"] < 1.3 * sbt["tracks_per_event"]
    assert v1["triplets_kept_per_event"] > 4 * sbt["triplets_kept_per_event"]
