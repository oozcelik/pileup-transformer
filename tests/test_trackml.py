import numpy as np
import pandas as pd

from pileup_tf.trackml import collision_id, hard_scatter_z, keep_mask, layer_pairs, layer_triplets


def test_collision_id_from_particle_id_bits():
    pid = np.array([0, (1 << 52) | 12345, (37 << 52) | 7], dtype=np.uint64)
    np.testing.assert_array_equal(collision_id(pid), [-1, 1, 37])


def _straight_track(z0, phi, cot_theta, radii=(32.0, 72.0, 116.0, 172.0)):
    r = np.array(radii)
    return pd.DataFrame({
        "x": r * np.cos(phi), "y": r * np.sin(phi), "z": z0 + r * cot_theta, "r": r,
        "phi": np.full(r.size, phi), "volume_id": 8, "layer_id": [2, 4, 6, 8],
    })


def test_pairs_and_triplets_point_back_to_the_origin_z():
    h = pd.concat([_straight_track(3.0, 0.4, 0.5), _straight_track(-7.0, -2.0, -1.2)], ignore_index=True)
    i, o, z0, pt = layer_pairs(h)
    assert len(z0) == 2 * 5  # 3 neighbouring + 2 skip-one pairs per track
    np.testing.assert_allclose(np.sort(np.unique(np.round(z0, 6))), [-7.0, 3.0])
    trip, tz0, _ = layer_triplets(h)
    assert len(trip) == 4  # layers 2-4-6 and 4-6-8 for each track
    np.testing.assert_allclose(np.sort(tz0), [-7.0, -7.0, 3.0, 3.0])


def test_hard_scatter_z_and_keep_mask():
    z0 = np.array([0.0, 0.05, -0.05, 5.0, 9.0])
    pt = np.array([20.0, 15.0, 10.0, 2.0, 1.5])
    assert abs(hard_scatter_z(z0, pt)) < 0.1
    keep = keep_mask(6, np.array([0, 1, 2]), np.array([3, 4, 5]), np.array([0.0, 5.0, 0.3]), 0.0, 0.5)
    np.testing.assert_array_equal(keep, [True, False, True, True, False, True])


def test_hit_arrays_targets_and_selection():
    from pileup_tf.trackml import hit_arrays

    h = pd.DataFrame({
        "x": [30.0, 70.0, 100.0, 31.0], "y": [1.0, 2.0, 3.0, 4.0], "z": [5.0, 6.0, 7.0, 8.0],
        "r": [30.0, 70.0, 100.0, 31.3], "phi": [0.0, 0.1, 0.2, 0.3],
        "volume_id": [8, 8, 9, 8], "layer_id": [2, 4, 2, 2],
        "collision": [1, 5, 1, -1], "hard": [True, False, True, False], "pt": [3.0, 0.7, 3.0, np.nan],
    })
    a = hit_arrays(h, pd.Series({1: -0.5, 5: 4.0}))
    assert len(a["x"]) == 3  # the endcap hit (volume 9) is not a barrel hit
    np.testing.assert_array_equal(a["layer"], [0, 1, 0])
    np.testing.assert_allclose(a["z_coll"][:2], [-0.5, 4.0])
    assert np.isnan(a["z_coll"][2]) and a["noise"][2] and not a["noise"][0]
