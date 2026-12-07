"""Models for pipe-level leak localization (addendum v3.1 section 5).

All models output logits over 13 classes: pipe 0..11 plus a no-leak class (12).
Leaks are scored at the EDGE (pipe) level, not the junction level.

* FingerprintClassifier -- training-free sensitivity baseline: correlate the
  measured sensor residual with each pipe's fingerprint K[:, p].
* MLP -- flat sensor vector -> hidden -> 13 logits.
* GNN -- message passing over the junction+reservoir graph, then an edge head
  score = MLP([h_i + h_j, |h_i - h_j|, e_ij]) per pipe (symmetric in i, j),
  plus a no-leak logit from a global readout.
* PIGNN -- GNN with the fingerprint similarity appended to each pipe's edge
  features (use_K) and a fingerprint-consistency auxiliary loss. Toggle use_K
  for the ablation.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class FingerprintClassifier:
    """Training-free: nearest-fingerprint over pipes, with a no-leak gate."""

    def __init__(self, K: np.ndarray, noleak_norm_thresh: float = 1.0):
        self.K = K                                   # [C, n_pipes], unit columns
        self.n_pipes = K.shape[1]
        self.thresh = noleak_norm_thresh

    def fit_threshold(self, sensor_vec: np.ndarray, y: np.ndarray):
        # Pick a residual-norm threshold separating no-leak from leak on train.
        norms = np.linalg.norm(sensor_vec, axis=1)
        leak = y < self.n_pipes
        if leak.any() and (~leak).any():
            self.thresh = 0.5 * (norms[leak].mean() + norms[~leak].mean())
        return self

    def predict_logits(self, sensor_vec: np.ndarray) -> np.ndarray:
        corr = sensor_vec @ self.K                   # [N, n_pipes]
        norms = np.linalg.norm(sensor_vec, axis=1, keepdims=True)
        noleak = (self.thresh - norms)               # high when quiet
        return np.concatenate([corr, noleak], axis=1)


class MLP(nn.Module):
    def __init__(self, n_channels: int, num_classes: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_channels, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, node_feat, sensor_vec, **_):
        return self.net(sensor_vec)


class GraphConv(nn.Module):
    """h'_i = Dropout(ReLU(BN(W_self h_i + W_neigh * mean_j h_j)))."""

    def __init__(self, in_dim, out_dim, dropout=0.0, batch_norm=False):
        super().__init__()
        self.self_lin = nn.Linear(in_dim, out_dim)
        self.neigh_lin = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim) if batch_norm else None
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else None

    def forward(self, h, edge_index, deg):
        src, dst = edge_index
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, h[src])
        agg = agg / deg.clamp(min=1).unsqueeze(-1)
        out = self.self_lin(h) + self.neigh_lin(agg)
        if self.bn is not None:
            out = self.bn(out)
        out = F.relu(out)
        if self.drop is not None:
            out = self.drop(out)
        return out


class _ClassHead(nn.Module):
    """Edge head -> per-pipe logit (symmetric in i,j) + a no-leak logit."""

    def __init__(self, hidden, edge_extra):
        super().__init__()
        self.edge = nn.Sequential(
            nn.Linear(2 * hidden + edge_extra, hidden), nn.ReLU(),
            nn.Linear(hidden, 1))
        self.noleak = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, hi, hj, h_mean, sim=None):
        edge_in = torch.cat([hi + hj, (hi - hj).abs()], dim=-1)
        if sim is not None:
            edge_in = torch.cat([edge_in, sim.unsqueeze(-1)], dim=-1)
        pipe = self.edge(edge_in).squeeze(-1)                # [B, P]
        return torch.cat([pipe, self.noleak(h_mean)], dim=-1)


class GNN(nn.Module):
    def __init__(self, n_node_feats, graph, use_K=False, K=None,
                 hidden=64, layers=3, deep_supervision=False,
                 dropout=0.0, batch_norm=False):
        super().__init__()
        self.use_K = use_K
        self.deep_supervision = deep_supervision
        self.register_buffer("edge_index",
                             torch.tensor(graph.edge_index, dtype=torch.long))
        self.register_buffer("pipe_endpoints",
                             torch.tensor(graph.pipe_endpoints, dtype=torch.long))
        deg = np.zeros(len(graph.elevation), np.float32)
        np.add.at(deg, graph.edge_index[1], 1.0)
        self.register_buffer("deg", torch.tensor(deg))
        if K is not None:
            self.register_buffer("K", torch.tensor(K, dtype=torch.float32))

        self.input = nn.Linear(n_node_feats, hidden)
        self.convs = nn.ModuleList(
            [GraphConv(hidden, hidden, dropout=dropout, batch_norm=batch_norm)
             for _ in range(layers)])

        edge_extra = 1 if use_K else 0   # fingerprint similarity per pipe
        self.head = _ClassHead(hidden, edge_extra)
        # one lightweight read-out head per layer for deep supervision / the
        # "evolving belief" visualisation; these are real trained predictions.
        if deep_supervision:
            self.layer_heads = nn.ModuleList(
                [_ClassHead(hidden, edge_extra) for _ in range(layers)])

    def _edge_views(self, h, sensor_vec):
        i = self.pipe_endpoints[:, 0]
        j = self.pipe_endpoints[:, 1]
        sim = self._fingerprint_sim(sensor_vec) if self.use_K else None
        return h[:, i, :], h[:, j, :], h.mean(dim=1), sim

    def forward(self, node_feat, sensor_vec=None, **_):
        logits, _ = self.forward_layers(node_feat, sensor_vec)
        return logits

    def forward_layers(self, node_feat, sensor_vec=None):
        """Return (final_logits, per_layer_logits[list]). Per-layer logits come
        from the deep-supervision heads if present, else an empty list."""
        B, Nn, Fdim = node_feat.shape
        h = F.relu(self.input(node_feat.reshape(B * Nn, Fdim)))
        per_layer = []
        for li, conv in enumerate(self.convs):
            h = self._conv_batched(conv, h, B, Nn)
            if self.deep_supervision:
                hb = h.reshape(B, Nn, -1)
                hi, hj, hm, sim = self._edge_views(hb, sensor_vec)
                per_layer.append(self.layer_heads[li](hi, hj, hm, sim))
        h = h.reshape(B, Nn, -1)
        hi, hj, hm, sim = self._edge_views(h, sensor_vec)
        return self.head(hi, hj, hm, sim), per_layer

    def _batched_edges(self, B, Nn, device):
        # Full-batch training repeats the same B every epoch, so cache the
        # offset edge list + degree instead of rebuilding them each forward.
        cache = getattr(self, "_edge_cache", None)
        if cache is not None and cache[0] == B:
            return cache[1], cache[2]
        ei = self.edge_index
        offs = (torch.arange(B, device=device) * Nn).repeat_interleave(ei.shape[1])
        edges = torch.stack([ei[0].repeat(B) + offs, ei[1].repeat(B) + offs])
        deg = self.deg.repeat(B)
        self._edge_cache = (B, edges, deg)
        return edges, deg

    def _conv_batched(self, conv, h_flat, B, Nn):
        edges, deg = self._batched_edges(B, Nn, h_flat.device)
        return conv(h_flat, edges, deg)

    def _fingerprint_sim(self, sensor_vec):
        x = sensor_vec / (sensor_vec.norm(dim=1, keepdim=True) + 1e-9)
        return x @ self.K                                    # [B,12]

    def fingerprint_logits(self, sensor_vec):
        """Physics prior: correlation of residual with each pipe fingerprint."""
        return self._fingerprint_sim(sensor_vec)
