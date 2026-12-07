"""Turn generated scenarios into model-ready tensors for a sensor config.

Residuals are formed the SAME way everywhere (training and the Stage D replay):
``residual = measured - baseline[weekend, tod]``, using the baseline table
stored with the scenarios. Only sensed channels are kept; unsensed nodes get a
zero residual and a zero mask.

Node feature vector (per graph node, per scenario):
    0 pressure residual (standardised, masked)
    1 flow residual     (standardised, masked)
    2 pressure sensor mask
    3 flow sensor mask
    4 elevation          (standardised, static)
    5 base demand        (standardised, static)
    6 degree             (standardised, static)
    7 distance to nearest pressure sensor (standardised, static)

Also returns the flat sensor vector (standardised residuals at sensed channels
only) for the MLP baseline, and the fingerprint matrix K[C, 12] = mean sensor
response to a leak in each pipe (from the training split).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pignn.graph import (
    Graph,
    build_graph,
    distance_to_nearest_pressure_sensor,
    sensor_masks,
)

N_NODE_FEATS = 8


@dataclass
class Dataset:
    node_feat: np.ndarray       # [N, 11, 8]
    sensor_vec: np.ndarray      # [N, C] standardised residuals at sensed channels
    y: np.ndarray               # [N] class 0..12 (12 = no-leak)
    K: np.ndarray               # [C, 12] fingerprint (unit columns)
    split: np.ndarray           # [N] 0/1/2
    unseen_test: np.ndarray     # [N] bool
    hole_dia: np.ndarray
    severity: np.ndarray
    leak_type: np.ndarray
    pressure_mask: np.ndarray   # [11]
    flow_mask: np.ndarray       # [11]
    graph: Graph
    sensor_channels: list[str]  # names like "P:N1", "F:N1"
    sigma_p: float              # residual standardisation (train), pressure
    sigma_f: float              # residual standardisation (train), flow

    @property
    def n_channels(self) -> int:
        return self.sensor_vec.shape[1]


def _standardise(x, mu, sd):
    return (x - mu) / (sd + 1e-6)


def assemble_features(rp10, rf10, graph: Graph, pmask, fmask,
                      sigma_p: float, sigma_f: float):
    """Build (node_feat[T,n_graph,8], sensor_vec[T,C], channels) from the
    per-timestamp residuals over the junctions. Shared by training and the
    replay so the standardisation and layout match exactly. The reservoir (last
    graph node) has no residual.
    """
    T = rp10.shape[0]
    ng = graph.n_graph_nodes
    nj = rp10.shape[1]                       # number of junctions (= ng - 1)
    rp = np.zeros((T, ng), np.float32)
    rf = np.zeros((T, ng), np.float32)
    rp[:, :nj] = rp10
    rf[:, :nj] = rf10

    rp_s = (rp / (sigma_p + 1e-6)) * pmask
    rf_s = (rf / (sigma_f + 1e-6)) * fmask

    def stat(v):
        return _standardise(v, v.mean(), v.std())
    elev, bd, deg = stat(graph.elevation), stat(graph.base_demand), stat(graph.degree)
    dist = distance_to_nearest_pressure_sensor(graph, pmask)
    dist = stat(dist) if dist.std() > 0 else dist

    node_feat = np.zeros((T, ng, N_NODE_FEATS), np.float32)
    node_feat[:, :, 0] = rp_s
    node_feat[:, :, 1] = rf_s
    node_feat[:, :, 2] = pmask[None, :]
    node_feat[:, :, 3] = fmask[None, :]
    node_feat[:, :, 4] = elev[None, :]
    node_feat[:, :, 5] = bd[None, :]
    node_feat[:, :, 6] = deg[None, :]
    node_feat[:, :, 7] = dist[None, :]

    gn = graph.graph_nodes
    p_idx = [k for k in range(ng) if pmask[k] > 0]
    f_idx = [k for k in range(ng) if fmask[k] > 0]
    channels = [f"P:{gn[k]}" for k in p_idx] + [f"F:{gn[k]}" for k in f_idx]
    sensor_vec = np.concatenate([rp_s[:, p_idx], rf_s[:, f_idx]], axis=1)
    return node_feat, sensor_vec.astype(np.float32), channels


def build_dataset(scenarios_npz: Path, network_json: Path,
                  sensor_cfg: dict, holdout_pipes=None) -> Dataset:
    """Build tensors for one sensor config.

    ``holdout_pipes``: if given, those pipe indices are the "unseen pipe"
    diagnostic -- their rows are pulled out of train/val (split set to 3) and
    excluded from the standardisation stats and fingerprint K, so a model never
    sees them in training. Evaluate on ``split == 3``.
    """
    d = np.load(scenarios_npz, allow_pickle=True)
    graph = build_graph(network_json)
    pmask, fmask = sensor_masks(graph, sensor_cfg)

    N = d["y_pipe"].shape[0]
    is_weekend = d["is_weekend"].astype(int)
    tod = d["tod"].astype(int)

    # Residuals over the junctions (graph nodes 0..nj-1); reservoir has none.
    base_p = d["base_pressure"][is_weekend, tod]       # [N, nj]
    base_f = d["base_flow"][is_weekend, tod]           # [N, nj]
    rp10 = (d["pressure"] - base_p).astype(np.float32)
    rf10 = (d["flow_in"] - base_f).astype(np.float32)
    nj = rp10.shape[1]

    y = np.where(d["y_pipe"] >= 0, d["y_pipe"], graph.no_leak_class).astype(np.int64)
    split = d["split"].copy()
    if holdout_pipes is not None and len(holdout_pipes) > 0:
        held = np.isin(d["y_pipe"], np.asarray(holdout_pipes))
        split[held] = 3          # unseen diagnostic; out of train/val/test
    train = split == 0

    # Standardisation stats from TRAIN only, over sensed junction channels.
    pm = pmask[:nj] > 0
    fm = fmask[:nj] > 0
    sigma_p = float(rp10[train][:, pm].std()) if pm.any() else 1.0
    sigma_f = float(rf10[train][:, fm].std()) if fm.any() else 1.0

    node_feat, sensor_vec, channels = assemble_features(
        rp10, rf10, graph, pmask, fmask, sigma_p, sigma_f)

    # Fingerprint K[C, n_pipes]: mean train sensor response per pipe, unit cols.
    C = sensor_vec.shape[1]
    K = np.zeros((C, graph.n_pipes), np.float32)
    for p in range(graph.n_pipes):
        sel = train & (d["y_pipe"] == p)
        if sel.any():
            col = sensor_vec[sel].mean(axis=0)
            K[:, p] = col / (np.linalg.norm(col) + 1e-9)

    return Dataset(
        node_feat=node_feat, sensor_vec=sensor_vec.astype(np.float32), y=y, K=K,
        split=split, unseen_test=d["unseen_test"],
        hole_dia=d["hole_dia"], severity=d["severity"], leak_type=d["leak_type"],
        pressure_mask=pmask, flow_mask=fmask, graph=graph,
        sensor_channels=channels, sigma_p=sigma_p, sigma_f=sigma_f,
    )
