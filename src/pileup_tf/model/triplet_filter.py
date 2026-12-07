"""Local-attention triplet filter.

Hits of all events in a batch are concatenated. Each hit attends to its k
neighbours in azimuth within its own event: in the field-free vertex region a
track keeps its azimuth, so that window holds the rest of the track. Every hit
is embedded once, and triplets are scored by an MLP on their three hit
embeddings plus the hit-feature differences. The cost therefore grows with
the number of hits, plus a small per-triplet head.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from ..geometry import C_LIGHT

HIT_FEATURES = ("x", "y", "z", "r", "cos_phi", "sin_phi", "plane", "t_corr", "has_time")
N_HIT_FEATURES = len(HIT_FEATURES)
_COS, _SIN = HIT_FEATURES.index("cos_phi"), HIT_FEATURES.index("sin_phi")


def hit_features(x, y, z, t, plane, n_planes: int) -> np.ndarray:
    """(N, N_HIT_FEATURES) float32 features, roughly unit scale.
    Missing times (no timing) become 0 with has_time = 0."""
    r = np.hypot(x, y)
    tc = t - np.sqrt(x**2 + y**2 + z**2) / C_LIGHT
    has_t = np.isfinite(tc)
    return np.stack([
        x / 50.0, y / 50.0, z / 1000.0, r / 50.0, x / np.maximum(r, 1e-9), y / np.maximum(r, 1e-9),
        plane / max(n_planes - 1, 1), np.where(has_t, tc, 0.0) / 0.2, has_t.astype(float),
    ], axis=1).astype(np.float32)


def phi_neighbours(phi: torch.Tensor, event: torch.Tensor, offsets: torch.Tensor, k: int) -> torch.Tensor:
    """(N, k) indices of the hits nearest in azimuth order, same event only.

    Hits must be grouped by event with event e at [offsets[e], offsets[e+1]).
    Windows are clamped at the event edges (no wrap at phi = +-pi)."""
    order = torch.argsort(phi, stable=True)
    order = order[torch.argsort(event[order], stable=True)]  # by event, then phi
    ev = event[order]
    lo, hi = offsets[ev], offsets[ev + 1] - 1
    pos = torch.arange(phi.numel(), device=phi.device)
    window = torch.arange(-(k // 2), k - k // 2, device=phi.device)
    nb_pos = torch.clamp(pos[:, None] + window[None, :], min=lo[:, None], max=hi[:, None])
    nbr = torch.empty((phi.numel(), k), dtype=torch.long, device=phi.device)
    nbr[order] = order[nb_pos]
    return nbr


class LocalAttention(nn.Module):
    """Pre-norm transformer block where each hit attends to its k neighbours.
    Relative neighbour features are added to keys and values. Rows are
    processed in chunks to bound the (chunk, k, d) memory."""

    def __init__(self, d: int, heads: int, n_features: int, chunk: int = 32768):
        super().__init__()
        self.heads, self.dh, self.chunk = heads, d // heads, chunk
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.rel = nn.Linear(n_features, d)
        self.out = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, h, feats, nbr):
        q, k, v = self.qkv(self.norm1(h)).chunk(3, dim=-1)
        out = torch.empty_like(h)
        n_k = nbr.shape[1]
        for s in range(0, h.shape[0], self.chunk):
            nb = nbr[s:s + self.chunk]
            n = nb.shape[0]
            r = self.rel(feats[nb] - feats[s:s + n, None, :])
            kk = (k[nb] + r).view(n, n_k, self.heads, self.dh)
            vv = (v[nb] + r).view(n, n_k, self.heads, self.dh)
            qq = q[s:s + n].view(n, self.heads, self.dh)
            att = torch.softmax(torch.einsum("nhd,nkhd->nhk", qq, kk) / math.sqrt(self.dh), dim=-1)
            out[s:s + n] = torch.einsum("nhk,nkhd->nhd", att, vv).reshape(n, -1)
        h = h + self.out(out)
        return h + self.mlp(self.norm2(h))


class TripletFilter(nn.Module):
    def __init__(self, d: int = 64, heads: int = 4, layers: int = 2, k: int = 32, head_hidden: int = 128,
                 chunk: int = 32768):
        super().__init__()
        f = N_HIT_FEATURES
        self.k = k
        self.embed = nn.Sequential(nn.Linear(f, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(LocalAttention(d, heads, f, chunk) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(3 * d + 2 * f, head_hidden), nn.GELU(),
                                  nn.Linear(head_hidden, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, feats, event, offsets, triplets):
        """feats (N, F), event (N,), offsets (B+1,), triplets (M, 3) -> logits (M,)."""
        nbr = phi_neighbours(torch.atan2(feats[:, _SIN], feats[:, _COS]), event, offsets, self.k)
        h = self.embed(feats)
        for block in self.blocks:
            h = block(h, feats, nbr)
        a, b, c = triplets.unbind(1)
        z = torch.cat([h[a], h[b], h[c], feats[b] - feats[a], feats[c] - feats[b]], dim=-1)
        return self.head(z).squeeze(-1)

    def flops_per_event(self, n_hits: float, n_triplets: float) -> float:
        """Approximate forward FLOPs (2 x multiply-adds; elementwise ops ignored)."""
        d = self.embed[0].out_features
        f, k = N_HIT_FEATURES, self.k
        hh = self.head[0].out_features
        per_hit = f * d + d * d + len(self.blocks) * (3 * d * d + k * f * d + 2 * k * d + d * d + 8 * d * d)
        per_triplet = (3 * d + 2 * f) * hh + hh * 64 + 64
        return 2.0 * (n_hits * per_hit + n_triplets * per_triplet)


def make_batch(events: list[tuple[np.ndarray, np.ndarray]]):
    """Concatenate (features, triplets) of several events; triplet indices are
    shifted to the concatenated hit numbering. Returns numpy arrays."""
    sizes = np.array([f.shape[0] for f, _ in events])
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    feats = np.concatenate([f for f, _ in events])
    event = np.repeat(np.arange(len(events)), sizes)
    triplets = np.concatenate([t + o for (_, t), o in zip(events, offsets[:-1])])
    return feats, event, offsets, triplets
