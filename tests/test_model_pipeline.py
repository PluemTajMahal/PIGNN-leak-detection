"""Checks on the graph, feature builder, and metrics (Stage C)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pignn.data.load_xlsx import N_PIPES
from pignn.graph import NO_LEAK_CLASS, NUM_CLASSES, build_graph
from pignn.metrics import localization_error_m, topk_accuracy

NET = Path("data/processed/network.json")
SCN = Path("data/processed/scenarios_tenode.npz")

pytestmark = pytest.mark.skipif(
    not (NET.exists() and SCN.exists()),
    reason="run Stage A/B first",
)


@pytest.fixture(scope="module")
def graph():
    return build_graph(NET)


def test_graph_shape(graph):
    assert graph.pipe_endpoints.shape == (N_PIPES, 2)
    assert graph.edge_index.shape == (2, 2 * N_PIPES)
    # P1 connects the reservoir.
    assert "R1" in graph.node_index
    assert graph.pipe_ids[0] == "P1"


def test_pipe_distance_matrix(graph):
    D = graph.pipe_distance_matrix()
    assert D.shape == (N_PIPES, N_PIPES)
    assert np.allclose(D.diagonal(), 0)
    assert np.allclose(D, D.T)            # symmetric
    assert (D >= 0).all()


def test_classes_constants():
    assert NO_LEAK_CLASS == N_PIPES
    assert NUM_CLASSES == N_PIPES + 1


def test_holdout_excludes_pipes():
    from pignn.features import build_dataset
    sc = {"pressure": ["N1", "N2", "N3"], "flow": ["N1"]}
    ds = build_dataset(SCN, NET, sc, holdout_pipes=[3, 10])
    # Held-out pipes never appear in train/val, only in the unseen split (3).
    for p in (3, 10):
        in_train = ((ds.split == 0) & (ds.y == p)).sum()
        in_unseen = ((ds.split == 3) & (ds.y == p)).sum()
        assert in_train == 0
        assert in_unseen > 0
    # Their fingerprint columns are therefore zero.
    assert np.allclose(ds.K[:, 3], 0)
    assert np.allclose(ds.K[:, 10], 0)


def test_metrics_perfect_and_random():
    n = 200
    rng = np.random.default_rng(0)
    y = rng.integers(0, N_PIPES, n)
    perfect = np.eye(NUM_CLASSES)[y] * 10
    assert topk_accuracy(perfect, y, 1) == 1.0
    D = np.ones((N_PIPES, N_PIPES)) * 400
    np.fill_diagonal(D, 0)
    loc = localization_error_m(perfect, y, D)
    assert loc["mean"] == 0.0 and loc["exact_pct"] == 100.0
