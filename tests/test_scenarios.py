"""Checks on the generated scenario dataset (Stage B, addendum section 4).

Loads the produced npz rather than regenerating, so the suite stays fast.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pignn.data.load_xlsx import N_NODES, N_PIPES

NPZ = Path("data/processed/scenarios_tenode.npz")

pytestmark = pytest.mark.skipif(
    not NPZ.exists(),
    reason="run `python -m pignn.data.generate_scenarios` first",
)


@pytest.fixture(scope="module")
def ds():
    return np.load(NPZ, allow_pickle=True)


def test_shapes_aligned(ds):
    n = ds["y_pipe"].shape[0]
    for key in ["pressure", "flow_in", "pressure_clean", "flow_clean"]:
        assert ds[key].shape == (n, N_NODES)
    for key in ["leak_flow", "hole_dia", "severity", "leak_type",
                "tod", "is_weekend", "split", "unseen_test"]:
        assert ds[key].shape == (n,)
    assert ds["base_pressure"].shape == (2, 96, N_NODES)
    assert ds["base_flow"].shape == (2, 96, N_NODES)


def test_labels_in_range(ds):
    y = ds["y_pipe"]
    assert y.min() >= -1 and y.max() < N_PIPES


def test_label_leakflow_consistency(ds):
    y = ds["y_pipe"]
    # leaking iff a pipe is labelled; leak flow positive exactly then.
    assert (ds["leak_flow"][y >= 0] > 0).all()
    assert (ds["leak_flow"][y < 0] == 0).all()
    # leak_type: 0 for no-leak, 1/2 for leak.
    assert (ds["leak_type"][y < 0] == 0).all()
    assert np.isin(ds["leak_type"][y >= 0], [1, 2]).all()


def test_no_leak_share(ds):
    y = ds["y_pipe"]
    share = (y < 0).mean()
    assert 0.10 <= share <= 0.20  # target 0.15


def test_splits_partition(ds):
    split = ds["split"]
    assert set(np.unique(split).tolist()) <= {0, 1, 2}
    assert split.shape[0] == ds["y_pipe"].shape[0]


def test_unseen_pipes_held_out(ds):
    # Every unseen_test scenario must be a leak on a held-out pipe, and those
    # pipes must appear ONLY in unseen_test (never in training rows).
    y = ds["y_pipe"]
    unseen_pipes = set(np.unique(y[ds["unseen_test"]]).tolist())
    assert unseen_pipes  # non-empty
    assert (y[ds["unseen_test"]] >= 0).all()
    # No non-unseen row carries an unseen pipe label.
    non_unseen = ~ds["unseen_test"]
    assert not np.isin(y[non_unseen], list(unseen_pipes)).any()


def test_hole_size_covers_file_range(ds):
    y = ds["y_pipe"]
    dia = ds["hole_dia"][y >= 0]
    # The file's leaks are 5.4-9.7 mm; generated range must contain them.
    assert dia.min() <= 5.4 and dia.max() >= 9.7


def test_leak_shifts_signal(ds):
    # Sanity: a leak must move the flow signal away from the baseline by more
    # than noise, otherwise the dataset is not learnable.
    y = ds["y_pipe"]
    base_f = ds["base_flow"][ds["is_weekend"], ds["tod"]]   # [N, 10]
    resid = np.abs(ds["flow_in"] - base_f).max(axis=1)
    leaking = resid[y >= 0]
    quiet = resid[y < 0]
    assert np.median(leaking) > np.median(quiet)
