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


def test_time_cut_reduces_combinatorics_at_high_pileup():
    cfg = Config()
    cfg.physics.mu = 20
    cfg.response.sigma_t = 0.020
    t = generate_events(cfg, 5)
    off = run_classic(t, cfg, use_time=False)
    on = run_classic(t, cfg, use_time=True)
    # after the pointing cut most doublets are already genuine, so the gain here is modest
    assert on["doublets_kept_per_event"] < 0.9 * off["doublets_kept_per_event"]
    assert on["triplets_per_event"] < off["triplets_per_event"]
    assert on["efficiency"]["value"] > off["efficiency"]["value"] - 0.01
