import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pileup_tf.model.hit_graph import (HitCollisionModel, build_graph, build_graph_torch,  # noqa: E402
                                      half_blocks, loss_fn, phi_sector, scatter_softmax, to_torch)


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


def test_phi_sector_keeps_one_track_and_its_edges():
    arr = _two_tracks()
    g = to_torch(build_graph(arr), "cpu")
    sub, keep, core = phi_sector(g, torch.from_numpy(arr["phi"]), centre=0.5, half_width=0.2, margin=0.1)
    assert keep.tolist() == [True] * 4 + [False] * 4  # the track at phi 0.4, not the one at -2.0
    assert core.tolist() == [True] * 4
    assert sub["src"].numel() == 10 and int(sub["src"].max()) < 4 and int(sub["dst"].min()) >= 0
    np.testing.assert_allclose(sub["z0"].numpy(), 3.0, atol=1e-4)
    # wrap-around: a sector centred at pi reaches -pi + 0.1
    three = {"nodes": torch.zeros(3, 8), "edges": torch.zeros(0, 6), "src": torch.zeros(0, dtype=torch.int64),
             "dst": torch.zeros(0, dtype=torch.int64), "z0": torch.zeros(0)}
    _, keep, core = phi_sector(three, torch.tensor([3.1, -3.1, 0.0]), centre=math.pi, half_width=0.2, margin=0.0)
    assert keep.tolist() == [True, True, False]


def test_loss_mask_ignores_margin_hits():
    mu, ls, nz = torch.zeros(4), torch.zeros(4), torch.zeros(4)
    z = torch.tensor([0.0, 0.0, 50.0, 50.0])
    noise = torch.zeros(4, dtype=torch.bool)
    _, masked = loss_fn(mu, ls, nz, z, noise, mask=torch.tensor([True, True, False, False]))
    assert masked["pos"] == 0.0


def test_torch_graph_matches_numpy_graph():
    arr = _two_tracks()
    g, t = build_graph(arr), build_graph_torch(arr)
    a = sorted(zip(g["src"].tolist(), g["dst"].tolist(), np.round(g["z0"], 4).tolist()))
    b = sorted(zip(t["src"].tolist(), t["dst"].tolist(), np.round(t["z0"].numpy(), 4).tolist()))
    assert a == b
    np.testing.assert_allclose(t["nodes"].numpy(), g["nodes"], atol=1e-6)


def test_half_blocks_keep_float32_output():
    g = to_torch(build_graph(_two_tracks()), "cpu")
    model = half_blocks(HitCollisionModel(d=8, blocks=1, heads=2).eval(), torch.bfloat16)
    with torch.inference_mode():
        mu, log_sigma, noise = model(g["nodes"], g["edges"], g["src"], g["dst"], g["z0"])
    assert mu.dtype == torch.float32 and torch.isfinite(mu).all()


def test_grad_checkpoint_gives_identical_gradients():
    g = to_torch(build_graph(_two_tracks()), "cpu")
    torch.manual_seed(0)
    plain = HitCollisionModel(d=8, blocks=2, heads=2).train()
    ckpt = HitCollisionModel(d=8, blocks=2, heads=2).train()
    ckpt.load_state_dict(plain.state_dict())
    ckpt.grad_checkpoint = True
    for m in (plain, ckpt):
        mu, log_sigma, noise = m(g["nodes"], g["edges"], g["src"], g["dst"], g["z0"])
        (mu.square().sum() + log_sigma.sum() + noise.sum()).backward()
    for (name, a), (_, b) in zip(plain.named_parameters(), ckpt.named_parameters()):
        assert a.grad is not None, name
        assert torch.equal(a.grad, b.grad), name  # recomputation, not approximation
