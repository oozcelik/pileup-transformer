import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pileup_tf.model.triplet_filter import TripletFilter, make_batch, phi_neighbours  # noqa: E402


def _random_event(rng, n_hits, n_triplets):
    return rng.normal(size=(n_hits, 9)).astype(np.float32), rng.integers(0, n_hits, (n_triplets, 3))


def test_neighbours_stay_in_event_and_are_close_in_phi():
    phi = torch.tensor([0.0, 0.1, 0.2, 3.0, -0.1, 0.05, 0.15])
    event = torch.tensor([0, 0, 0, 0, 1, 1, 1])
    offsets = torch.tensor([0, 4, 7])
    nbr = phi_neighbours(phi, event, offsets, k=2)
    assert (event[nbr] == event[:, None]).all()
    # hit 1 (phi 0.1) in event 0: azimuth-ordered window {0.0, 0.1}
    assert set(nbr[1].tolist()) == {0, 1}


def test_forward_shapes_and_batch_consistency():
    rng = np.random.default_rng(0)
    events = [_random_event(rng, 50, 20), _random_event(rng, 30, 10)]
    model = TripletFilter(d=16, heads=2, layers=1, k=8, chunk=7).eval()  # small chunk exercises chunking
    feats, event, offsets, trip = (torch.from_numpy(a) for a in make_batch(events))
    with torch.inference_mode():
        both = model(feats, event, offsets, trip)
        first = model(*(torch.from_numpy(a) for a in make_batch(events[:1])))
    assert both.shape == (30,)
    torch.testing.assert_close(both[:20], first, rtol=1e-4, atol=1e-5)
