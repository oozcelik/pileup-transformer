import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pileup_tf.model.hit_graph import HitCollisionModel, build_graph, loss_fn, scatter_softmax, to_torch  # noqa: E402


def _two_tracks():
    r = np.array([32.0, 72.0, 116.0, 172.0] * 2, dtype=np.float32)
    phi = np.array([0.4] * 4 + [-2.0] * 4, dtype=np.float32)
    z0 = np.array([3.0] * 4 + [-7.0] * 4, dtype=np.float32)
    cot = np.array([0.5] * 4 + [-1.2] * 4, dtype=np.float32)
    return {"r": r, "phi": phi, "z": z0 + r * cot, "x": r * np.cos(phi), "y": r * np.sin(phi),
            "layer": np.array([0, 1, 2, 3] * 2, dtype=np.int8)}


def test_graph_has_both_directions_and_true_z0():
    g = build_graph(_two_tracks())
    n_pairs = g["src"].size // 2
    assert n_pairs == 2 * 5  # per track: 3 neighbouring + 2 skip-one layer pairs
    pairs = set(zip(g["src"][:n_pairs], g["dst"][:n_pairs]))
    assert pairs == set(zip(g["dst"][n_pairs:], g["src"][n_pairs:]))
    np.testing.assert_allclose(np.sort(np.unique(np.round(g["z0"], 4))), [-7.0, 3.0], atol=1e-4)


def test_scatter_softmax_normalises_per_destination():
    score = torch.randn(7, 2)
    index = torch.tensor([0, 0, 1, 1, 1, 3, 3])
    a = scatter_softmax(score, index, 4)
    sums = torch.zeros(4, 2).index_add_(0, index, a)
    torch.testing.assert_close(sums[[0, 1, 3]], torch.ones(3, 2))


def test_uniform_trust_gives_mean_partner_z0():
    g = to_torch(build_graph(_two_tracks()), "cpu")
    model = HitCollisionModel(d=8, blocks=1, heads=2).eval()
    for p in list(model.readout.parameters()) + list(model.node_out.parameters()):
        torch.nn.init.zeros_(p)  # constant trust, no correction
    with torch.inference_mode():
        mu, log_sigma, noise = model(g["nodes"], g["edges"], g["src"], g["dst"], g["z0"])
    torch.testing.assert_close(mu, torch.tensor([3.0] * 4 + [-7.0] * 4), atol=1e-4, rtol=0)
    loss, parts = loss_fn(mu, log_sigma, noise, torch.tensor([3.0] * 4 + [-7.0] * 4), torch.zeros(8, dtype=torch.bool))
    assert parts["nll"] < 1e-6 and torch.isfinite(loss)
