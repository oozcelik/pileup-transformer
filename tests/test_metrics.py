import numpy as np

from pileup_tf.metrics import Counts, clopper_pearson, match_tracks, summarize


def test_match_tracks():
    hit_pid = np.array([0, 0, 0, 1, 1, 2, 0, -1, -1, -1])
    tracks = [np.array([0, 1, 2]), np.array([3, 4, 5]), np.array([0, 1, 6]), np.array([7, 8, 9])]
    # 2/3 from particle 1 is below the 70 % threshold -> ghost; noise-only -> ghost
    np.testing.assert_array_equal(match_tracks(tracks, hit_pid), [0, -1, 0, -1])


def test_counts_known_values():
    hit_pid = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, -1, -1, -1])
    tracks = [np.array([0, 1, 2]), np.array([3, 4, 5]), np.array([6, 7, 8]), np.array([9, 10, 11])]
    c = Counts()
    c.add_event(tracks, hit_pid, particle_id=np.array([0, 1, 2]),
                reconstructible=np.array([True, True, True]), p=np.array([1.0, 3.0, 30.0]))
    assert (c.tracks, c.ghosts, c.clones, c.reconstructible, c.found) == (4, 1, 1, 3, 2)
    s = summarize(c)
    assert s["efficiency"]["value"] == 2 / 3
    assert s["ghost_rate"]["value"] == 1 / 4
    assert s["clone_rate"]["value"] == 1 / 3
    assert [b["n"] for b in s["efficiency_vs_p"]["bins"]] == [1, 1, 0, 0, 1]


def test_clopper_pearson():
    lo, hi = clopper_pearson(0, 10)
    assert lo == 0.0 and 0 < hi < 0.2
    lo, hi = clopper_pearson(10, 10)
    assert hi == 1.0 and 0.8 < lo < 1.0
    lo, hi = clopper_pearson(50, 100)
    assert lo < 0.5 < hi
    np.testing.assert_allclose(0.5 - lo, hi - 0.5, rtol=1e-6)
