"""Per-hit collision-position model on a graph of candidate hit pairs (TrackML).

Each hit is a node. Edges connect it to hits on other layers that could belong to
the same track (pileup_tf.trackml.pair_edges: compatible bend for pT >= pt_min and
pointing back to the beam region). Every edge carries the pair's geometry,
including z0, the beam position the pair points to.

A few rounds of attention over the edges let each hit work out which partners are
genuine track-mates. The collision position is then read out as an attention-
weighted average of the z0 of the hit's edges (plus a small learned correction):
the model learns whom to trust rather than inventing a position. It also outputs
an uncertainty and a noise score.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..trackml import B_FIELD, hard_scatter_z, pair_edges

N_LAYERS = 4
HIT_FEATURES = 4 + N_LAYERS  # r, z, cos phi, sin phi, one-hot layer
EDGE_FEATURES = 6  # z0, dphi, dr, dz, log pT estimate, skip-layer flag
Z_SCALE = 10.0  # mm


def build_graph(arrays: dict, pt_min: float = 0.5, z0_max: float = 25.0) -> dict[str, np.ndarray]:
    """Node features, directed edges (both directions of every pair) and edge features
    for one event, from the per-hit arrays of trackml.hit_arrays (numpy, float32)."""
    r, z, phi = (arrays[k].astype(np.float64) for k in ("r", "z", "phi"))
    layer = arrays["layer"].astype(np.int64)
    i, o, z0, dphi, pt = pair_edges(r, z, phi, layer, N_LAYERS, pt_min, z0_max)
    onehot = np.eye(N_LAYERS, dtype=np.float32)[layer]
    nodes = np.column_stack([r / 100, z / 300, np.cos(phi), np.sin(phi)]).astype(np.float32)
    nodes = np.hstack([nodes, onehot])
    dr, dz = r[o] - r[i], z[o] - z[i]
    skip = (layer[o] - layer[i] > 1).astype(np.float64)
    logpt = np.log(np.clip(pt, 0.3, 50.0))
    fwd = np.column_stack([z0 / Z_SCALE, dphi * 20, dr / 100, dz / 100, logpt / 2, skip])
    bwd = fwd * np.array([1, -1, -1, -1, 1, 1])  # the same pair seen from the outer hit
    return {
        "nodes": nodes,
        "src": np.concatenate([i, o]).astype(np.int64),
        "dst": np.concatenate([o, i]).astype(np.int64),
        "edges": np.vstack([fwd, bwd]).astype(np.float32),
        "z0": np.concatenate([z0, z0]).astype(np.float32),
    }


def pair_edges_torch(r, z, phi, layer, n_layers: int, pt_min: float = 0.5, z0_max: float = 50.0,
                     skip: bool = True):
    """trackml.pair_edges in torch, so the graph can be built on the GPU. Same pairs
    (up to the order of hits with equal azimuth); r, z, phi in float64."""
    two_pi = 2 * math.pi
    by_layer = [torch.nonzero(layer == k).flatten() for k in range(n_layers)]
    combos = [(k, k + 1) for k in range(n_layers - 1)] + ([(k, k + 2) for k in range(n_layers - 2)] if skip else [])
    r_curv = pt_min / (0.3 * B_FIELD) * 1e3
    inner, outer = [], []
    for a, b in combos:
        ia, ib = by_layer[a], by_layer[b]
        if ia.numel() == 0 or ib.numel() == 0:
            continue
        window = (torch.quantile(r[ib], 0.5) - torch.quantile(r[ia], 0.5)) / (2 * r_curv) * 1.3
        p, order = torch.sort(phi[ib])
        ext = torch.cat([p - two_pi, p, p + two_pi])
        ext_idx = ib[order].repeat(3)
        start = torch.searchsorted(ext, phi[ia] - window, side="left")
        count = (torch.searchsorted(ext, phi[ia] + window, side="right") - start).clamp(min=0)
        q = torch.repeat_interleave(torch.arange(ia.numel(), device=r.device), count)
        offset = torch.arange(q.numel(), device=r.device) - torch.repeat_interleave(torch.cumsum(count, 0) - count, count)
        inner.append(ia[q])
        outer.append(ext_idx[torch.repeat_interleave(start, count) + offset])
    i = torch.cat(inner) if inner else torch.zeros(0, dtype=torch.int64, device=r.device)
    o = torch.cat(outer) if outer else torch.zeros(0, dtype=torch.int64, device=r.device)
    z0 = z[i] - r[i] * (z[o] - z[i]) / (r[o] - r[i])
    keep = z0.abs() < z0_max
    i, o, z0 = i[keep], o[keep], z0[keep]
    d = phi[o] - phi[i]
    dphi = torch.atan2(torch.sin(d), torch.cos(d))
    pt_est = 0.3 * B_FIELD * (r[o] - r[i]) / (2 * dphi.abs().clamp(min=1e-6)) * 1e-3
    return i, o, z0, dphi, pt_est


def triplets_torch(r, z, phi, layer, n_layers: int, pt_min: float = 0.2, dz0_max: float = 3.0,
                   dphi_max: float = 0.03):
    """trackml.layer_triplets in torch: three hits on consecutive layers whose two pairs
    point to the same z0 (within dz0_max) and line up in azimuth (within dphi_max).
    Returns a dict with a, b, c (hit indices), za, zb (z0 of the inner and outer pair),
    dphi1, dphi2 (signed azimuth steps), resid (azimuth miss of the third hit) and pt."""
    i, o, z0, dphi, pt = pair_edges_torch(r, z, phi, layer, n_layers, pt_min, skip=False)
    order = torch.argsort(i)
    inner = i[order]  # pairs sorted by inner hit: the continuations of a pair ending on hit b
    start = torch.searchsorted(inner, o, side="left")
    count = torch.searchsorted(inner, o, side="right") - start
    first = torch.repeat_interleave(torch.arange(i.numel(), device=r.device), count)
    offset = torch.arange(first.numel(), device=r.device) - torch.repeat_interleave(torch.cumsum(count, 0) - count, count)
    second = order[torch.repeat_interleave(start, count) + offset]
    ok = (z0[first] - z0[second]).abs() < dz0_max
    first, second = first[ok], second[ok]
    a, b, c = i[first], o[first], o[second]
    resid = (dphi[second] - dphi[first] / (r[b] - r[a]) * (r[c] - r[b])).abs()
    ok = resid < dphi_max
    a, b, c, first, second, resid = a[ok], b[ok], c[ok], first[ok], second[ok], resid[ok]
    return {"a": a, "b": b, "c": c, "za": z0[first], "zb": z0[second], "dphi1": dphi[first],
            "dphi2": dphi[second], "resid": resid, "pt": pt[first]}


def build_triplet_graph_torch(arrays: dict, pt_min: float = 0.2, dz0_max: float = 3.0, dphi_max: float = 0.03,
                              z_window: float = 5.0, device="cpu"):
    """Triplet-first graph: only the hit pairs that are part of a loosely cut triplet
    pointing within z_window (mm) of the interesting collision. A few percent of the
    edges of build_graph_torch, same features, so a model trained on the full graph runs on
    it unchanged. Hits without an edge are not near the interesting collision: drop them.

    The interesting collision is located from the same triplets, with the tighter default
    cuts of trackml.layer_triplets (pT > 0.5 GeV, 1 mm, 0.01), no truth involved.
    Returns the graph and that z (nan, and an empty graph, if no triplet gives one)."""
    def t(k, dtype):
        return torch.as_tensor(np.asarray(arrays[k]), device=device).to(dtype)

    r, z, phi = t("r", torch.float64), t("z", torch.float64), t("phi", torch.float64)
    layer = t("layer", torch.int64)
    tr = triplets_torch(r, z, phi, layer, N_LAYERS, pt_min, dz0_max, dphi_max)
    a, b, c, z_mean = tr["a"], tr["b"], tr["c"], 0.5 * (tr["za"] + tr["zb"])

    # azimuth windows of pair_edges at 0.5 GeV, per inner layer
    med = torch.stack([torch.quantile(r[layer == k], 0.5) if (layer == k).any() else r.new_tensor(0.0)
                       for k in range(N_LAYERS)])
    win = (med[1:] - med[:-1]) / (2 * 0.5 / (0.3 * B_FIELD) * 1e3) * 1.3
    tight = ((tr["dphi1"].abs() <= win[layer[a]]) & (tr["dphi2"].abs() <= win[layer[b]])
             & ((tr["za"] - tr["zb"]).abs() < 1.0) & (tr["resid"] < 0.01))
    z_ref = hard_scatter_z(z_mean[tight].cpu().numpy(), tr["pt"][tight].cpu().numpy())

    near = (z_mean - z_ref).abs() < z_window
    n = r.numel()
    pairs = torch.unique(torch.cat([a[near] * n + b[near], b[near] * n + c[near]]))  # each pair once
    i, o = torch.div(pairs, n, rounding_mode="floor"), pairs % n
    z0 = z[i] - r[i] * (z[o] - z[i]) / (r[o] - r[i])
    return _graph_from_pairs(r, z, phi, layer, i, o, z0), z_ref


def build_graph_torch(arrays: dict, pt_min: float = 0.5, z0_max: float = 25.0, device="cpu") -> dict:
    """build_graph on a torch device (e.g. the GPU): same nodes, edges and features, as
    torch tensors ready for the model. arrays: per-hit numpy arrays (r, z, phi, layer)."""
    def t(k, dtype):
        return torch.as_tensor(np.asarray(arrays[k]), device=device).to(dtype)

    r, z, phi = t("r", torch.float64), t("z", torch.float64), t("phi", torch.float64)
    layer = t("layer", torch.int64)
    i, o, z0, _, _ = pair_edges_torch(r, z, phi, layer, N_LAYERS, pt_min, z0_max)
    return _graph_from_pairs(r, z, phi, layer, i, o, z0)


def _graph_from_pairs(r, z, phi, layer, i, o, z0) -> dict:
    """Node features, directed edges and edge features for the hit pairs (i inner, o outer)."""
    d = phi[o] - phi[i]
    dphi = torch.atan2(torch.sin(d), torch.cos(d))
    pt = 0.3 * B_FIELD * (r[o] - r[i]) / (2 * dphi.abs().clamp(min=1e-6)) * 1e-3
    onehot = nn.functional.one_hot(layer, N_LAYERS).float()
    nodes = torch.cat([torch.stack([r / 100, z / 300, torch.cos(phi), torch.sin(phi)], 1).float(), onehot], 1)
    skip = (layer[o] - layer[i] > 1).double()
    logpt = torch.log(pt.clamp(0.3, 50.0))
    fwd = torch.stack([z0 / Z_SCALE, dphi * 20, (r[o] - r[i]) / 100, (z[o] - z[i]) / 100, logpt / 2, skip], 1)
    bwd = fwd * torch.tensor([1.0, -1, -1, -1, 1, 1], dtype=fwd.dtype, device=fwd.device)
    return {"nodes": nodes, "src": torch.cat([i, o]), "dst": torch.cat([o, i]),
            "edges": torch.cat([fwd, bwd]).float(), "z0": torch.cat([z0, z0]).float()}


def scatter_softmax(score: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    """Softmax of score (E, H) over the edges sharing the same index (destination node)."""
    idx = index[:, None].expand_as(score)
    mx = torch.full((n, score.shape[1]), -torch.inf, device=score.device, dtype=score.dtype)
    mx = mx.scatter_reduce(0, idx, score, reduce="amax", include_self=True)
    ex = torch.exp(score - mx[index])
    den = torch.zeros((n, score.shape[1]), device=score.device, dtype=score.dtype).index_add_(0, index, ex)
    return ex / (den[index] + 1e-12)


def mlp(d_in, d_out, d_hidden=None):
    d_hidden = d_hidden or 2 * d_out
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


class EdgeAttention(nn.Module):
    """Each hit attends over its incoming edges; edges are updated from their two hits."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln_n, self.ln_e = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.k, self.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.ek, self.ev = nn.Linear(d, d), nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.node_mlp = mlp(d, d)
        self.edge_mlp = mlp(3 * d, d)

    def forward(self, h, e, src, dst):
        n, n_e = h.shape[0], e.shape[0]
        x, y = self.ln_n(h), self.ln_e(e)
        q = self.q(x)[dst].view(n_e, self.h, self.dh)
        k = (self.k(x)[src] + self.ek(y)).view(n_e, self.h, self.dh)
        v = (self.v(x)[src] + self.ev(y)).view(n_e, self.h, self.dh)
        # softmax in float32 also when the block runs in half precision
        a = scatter_softmax(((q * k).sum(-1) / math.sqrt(self.dh)).float(), dst, n).to(v.dtype)
        msg = (a[..., None] * v).reshape(n_e, -1)
        h = h + self.out(torch.zeros_like(h).index_add_(0, dst, msg))
        h = h + self.node_mlp(h)
        e = e + self.edge_mlp(torch.cat([self.ln_n(h)[src], self.ln_n(h)[dst], y], dim=-1))
        return h, e


class HitCollisionModel(nn.Module):
    def __init__(self, d: int = 32, blocks: int = 3, heads: int = 2):
        super().__init__()
        self.node_in = mlp(HIT_FEATURES, d)
        self.edge_in = mlp(EDGE_FEATURES, d)
        self.blocks = nn.ModuleList(EdgeAttention(d, heads) for _ in range(blocks))
        self.readout = mlp(3 * d, 1)  # trust score of each edge for the z0 average
        self.node_out = mlp(d, 3)  # z correction, log sigma, noise logit
        # Training only: recompute each block in the backward pass instead of storing its
        # activations. Halves the memory of a training step (~1 M edges at graph pT >= 0.2 GeV
        # needs ~6 GB without), for ~30% more compute. No effect on the results.
        self.grad_checkpoint = False
        # Inference only: dtype of the attention blocks (e.g. torch.float16, with
        # self.blocks converted by half_blocks). The z0 average stays in float32.
        self.block_dtype = None

    def forward(self, nodes, edges, src, dst, z0):
        """Returns mu (estimated collision z, mm), log_sigma and noise logit per hit."""
        h, e = self.node_in(nodes), self.edge_in(edges)
        if self.block_dtype is not None:
            h, e = h.to(self.block_dtype), e.to(self.block_dtype)
        for block in self.blocks:
            if self.grad_checkpoint and self.training:
                h, e = checkpoint(block, h, e, src, dst, use_reentrant=False)
            else:
                h, e = block(h, e, src, dst)
        h, e = h.float(), e.float()
        n = h.shape[0]
        trust = self.readout(torch.cat([h[src], h[dst], e], dim=-1))
        w = scatter_softmax(trust, dst, n)[:, 0]
        z_edges = torch.zeros(n, device=h.device, dtype=h.dtype).index_add_(0, dst, w * z0)
        has_edge = torch.zeros(n, device=h.device, dtype=torch.bool)
        has_edge[dst] = True
        corr, log_sigma, noise = self.node_out(h).unbind(-1)
        mu = torch.where(has_edge, z_edges, torch.zeros_like(z_edges)) + Z_SCALE * 0.1 * corr
        return mu, log_sigma.clamp(-4.0, 4.0), noise


def half_blocks(model: HitCollisionModel, dtype=torch.float16) -> HitCollisionModel:
    """For inference: run the attention blocks in half precision (half the memory traffic
    of the edge tensors); input/output layers and the z0 average stay in float32."""
    model.blocks.to(dtype)
    model.block_dtype = dtype
    return model


def loss_fn(mu, log_sigma, noise_logit, z_true, is_noise, huber_mm: float = 0.5, mask=None):
    """Position: Huber loss on the collision z (in units of huber_mm), so the push on
    the estimate does not fade when the predicted uncertainty grows. Uncertainty:
    Gaussian negative log-likelihood with the estimate held fixed. Noise: binary
    cross-entropy. Hits without a target only enter the noise term. With mask, only
    those hits enter the loss (e.g. the core of a sector, not its margin)."""
    target = torch.isfinite(z_true) & ~is_noise
    if mask is not None:
        target = target & mask
        noise_logit, is_noise = noise_logit[mask], is_noise[mask]
    err = z_true[target] - mu[target]
    pos = nn.functional.huber_loss(err / huber_mm, torch.zeros_like(err), delta=1.0)
    ls = log_sigma[target]
    nll = (0.5 * (err.detach() / torch.exp(ls)) ** 2 + ls).mean()
    bce = nn.functional.binary_cross_entropy_with_logits(noise_logit, is_noise.float())
    parts = {"pos": float(pos.detach()), "nll": float(nll.detach()), "bce": float(bce.detach())}
    return pos + nll + bce, parts


def to_torch(graph: dict, device) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v).to(device) for k, v in graph.items()}


def phi_sector(graph: dict, phi: torch.Tensor, centre: float, half_width: float, margin: float):
    """Subgraph of the hits within half_width + margin of centre in azimuth (torch graph
    from to_torch). Returns the subgraph, the kept hits (bool, all hits) and the core
    (bool, kept hits: within half_width), so a loss can skip the margin hits, whose
    neighbourhood is cut off. Training on sectors bounds the memory of a step."""
    dphi = torch.remainder(phi - centre + math.pi, 2 * math.pi) - math.pi
    keep = dphi.abs() < half_width + margin
    new_id = torch.full(keep.shape, -1, dtype=graph["src"].dtype, device=keep.device)
    new_id[keep] = torch.arange(int(keep.sum()), device=keep.device)
    ek = keep[graph["src"]] & keep[graph["dst"]]
    sub = {"nodes": graph["nodes"][keep], "edges": graph["edges"][ek], "src": new_id[graph["src"][ek]],
           "dst": new_id[graph["dst"][ek]], "z0": graph["z0"][ek]}
    return sub, keep, (dphi.abs() < half_width)[keep]
