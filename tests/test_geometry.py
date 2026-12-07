import numpy as np

from pileup_tf.config import Geometry
from pileup_tf.geometry import in_acceptance, magnet_kick, ms_theta0, propagate


def test_propagate_round_trip():
    x, y, tx, ty = np.array([1.0, -2.0]), np.array([0.5, 3.0]), np.array([0.1, -0.05]), np.array([0.02, 0.2])
    x1, y1, l1 = propagate(x, y, tx, ty, 300.0)
    x2, y2, l2 = propagate(x1, y1, tx, ty, -300.0)
    np.testing.assert_allclose(x2, x)
    np.testing.assert_allclose(y2, y)
    np.testing.assert_allclose(l1, l2)
    np.testing.assert_allclose(l1, 300.0 * np.sqrt(1 + tx**2 + ty**2))


def test_acceptance_hole_and_edges():
    v = Geometry().vertex
    x = np.array([0.0, 10.0, v.half_x + 1.0, 0.0])
    y = np.array([0.0, 0.0, 0.0, v.half_y - 1.0])
    np.testing.assert_array_equal(in_acceptance(v, x, y), [False, True, False, True])


def test_magnet_kick_is_reversible_and_kills_soft_particles():
    tx = np.array([0.05, -0.1])
    p = np.array([10.0, 20.0])
    kicked, ok = magnet_kick(tx, np.array([1, -1]), p, 1.2)
    back, _ = magnet_kick(kicked, np.array([-1, 1]), p, 1.2)
    assert ok.all()
    np.testing.assert_allclose(back, tx)
    _, ok = magnet_kick(np.array([0.0]), np.array([1]), np.array([0.5]), 1.2)
    assert not ok[0]


def test_scattering_falls_with_momentum():
    th = ms_theta0(np.array([1.0, 10.0]), 0.01)
    assert th[0] > th[1] > 0
    np.testing.assert_allclose(th[0] / th[1], 10.0)
