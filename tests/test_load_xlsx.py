"""Stage A checks for the 10-node loader (addendum v3.1 section 3).

These assert the facts stated in the addendum against the real file, so if a
future file silently changes, the tests fail loudly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pignn.data.load_xlsx import (
    N_NODES,
    N_PIPES,
    NODE_ORDER,
    load_network,
    load_s00,
    load_summary,
    physics_check,
    pipe_name_to_index,
)

XLSX = Path("data/raw/leak_10nodes_15min_1month.xlsx")

pytestmark = pytest.mark.skipif(
    not XLSX.exists(), reason=f"dataset not present at {XLSX}"
)

T_EXPECTED = 2976
LEAK_TIMESTAMPS_EXPECTED = 1307


@pytest.fixture(scope="module")
def data():
    return load_s00(XLSX)


@pytest.fixture(scope="module")
def net():
    return load_network(XLSX)


@pytest.fixture(scope="module")
def summary():
    return load_summary(XLSX)


# --- shapes & grid ---------------------------------------------------------- #
def test_shapes(data):
    assert data.pressure.shape == (T_EXPECTED, N_NODES)
    assert data.flow_in.shape == (T_EXPECTED, N_NODES)
    assert data.time.shape == (T_EXPECTED,)
    assert data.leak_label.shape == (T_EXPECTED,)
    assert data.leak_pipe.shape == (T_EXPECTED,)
    assert data.leak_flow.shape == (T_EXPECTED,)


def test_fifteen_minute_step(data):
    steps = np.diff(data.time).astype("timedelta64[m]").astype(int)
    assert set(steps.tolist()) == {15}


def test_time_span(data):
    assert str(data.time[0]) == "2026-10-01T00:00:00"
    assert str(data.time[-1]) == "2026-10-31T23:45:00"


# --- no missing values ------------------------------------------------------ #
def test_no_nan(data):
    assert not np.isnan(data.pressure).any()
    assert not np.isnan(data.flow_in).any()
    assert not np.isnan(data.leak_flow).any()


# --- leak accounting -------------------------------------------------------- #
def test_leak_timestamp_count(data):
    assert int((data.leak_label == 1).sum()) == LEAK_TIMESTAMPS_EXPECTED


def test_label_and_pipe_consistent(data):
    # label==1 iff a pipe is named.
    assert np.array_equal(data.leak_label == 1, data.leak_pipe >= 0)
    # leak flow is positive exactly while leaking.
    assert (data.leak_flow[data.leak_label == 1] > 0).all()
    assert (data.leak_flow[data.leak_label == 0] == 0).all()


def test_three_leaking_pipes(data, net):
    pipes_seen = sorted(set(int(p) for p in data.leak_pipe if p >= 0))
    ids = [net.pipes[i]["id"] for i in pipes_seen]
    assert ids == ["P7", "P9", "P10"]  # indices 6, 8, 9


def test_leak_pipes_exist_in_network(data, net):
    valid = {p["index"] for p in net.pipes}
    seen = {int(p) for p in data.leak_pipe if p >= 0}
    assert seen <= valid


# --- event start/repair match the Summary answer key ------------------------ #
def test_event_times_match_summary(data, summary, net):
    id_to_idx = {p["id"]: p["index"] for p in net.pipes}
    time = pd.DatetimeIndex(data.time)

    for _, row in summary.iterrows():
        idx = id_to_idx[str(row["Leak pipe"])]
        active = time[data.leak_pipe == idx]
        assert len(active) > 0, f"{row['Leak pipe']} never active"

        start = pd.Timestamp(row["Leak start"])
        assert active.min() == start, (
            f"{row['Leak pipe']} starts {active.min()}, Summary says {start}"
        )

        repaired_raw = row["Repaired"]
        # Open-ended leak (P9) has a Thai 'not repaired' string, not a date.
        repaired = pd.to_datetime(repaired_raw, errors="coerce")
        if pd.notna(repaired):
            # Last active step is one 15-min interval before the repair time.
            assert active.max() == repaired - pd.Timedelta(minutes=15), (
                f"{row['Leak pipe']} last active {active.max()}, "
                f"repaired {repaired}"
            )
        else:
            # Not repaired -> leak runs to the end of the month.
            assert active.max() == time.max()


# --- network sheet ---------------------------------------------------------- #
def test_network_nodes(net):
    assert [n["id"] for n in net.nodes] == NODE_ORDER
    assert net.reservoir["id"] == "R1"
    assert net.reservoir["head"] == pytest.approx(60.0)


def test_network_pipes(net):
    assert len(net.pipes) == N_PIPES
    assert [p["index"] for p in net.pipes] == list(range(N_PIPES))
    # All pipes DN100, 400 m, C=130 (addendum).
    for p in net.pipes:
        assert p["diameter"] == pytest.approx(100.0)
        assert p["length"] == pytest.approx(400.0)
        assert p["C"] == pytest.approx(130.0)
    # Spot-check topology stated in the addendum.
    by_id = {p["id"]: p for p in net.pipes}
    assert (by_id["P1"]["from"], by_id["P1"]["to"]) == ("R1", "N1")
    assert (by_id["P10"]["from"], by_id["P10"]["to"]) == ("N1", "N6")
    assert (by_id["P11"]["from"], by_id["P11"]["to"]) == ("N3", "N8")
    assert (by_id["P12"]["from"], by_id["P12"]["to"]) == ("N5", "N10")


# --- pipe name parsing ------------------------------------------------------ #
@pytest.mark.parametrize(
    "name,expected",
    [
        ("P1 (R1-N1)", 0),
        ("P10 (N1-N6)", 9),
        ("P7 (N7-N8)", 6),
        ("P12", 11),
        ("none", -1),
        ("", -1),
        (None, -1),
    ],
)
def test_pipe_name_to_index(name, expected):
    assert pipe_name_to_index(name) == expected


# --- physics check runs and returns finite stats ---------------------------- #
def test_physics_check_runs(data, net):
    pc = physics_check(data, net)
    wb = pc["water_budget"]
    # Single-source water budget matches the addendum's stated figures.
    assert wb["supplied_m3"] == pytest.approx(21055, abs=50)
    assert wb["leaked_m3"] == pytest.approx(667, abs=10)
    assert wb["leaked_pct_of_supplied"] == pytest.approx(3.2, abs=0.2)
    # The naive per-node identity is known not to close.
    assert pc["naive_per_node_identity"]["closes"].startswith("NO")
