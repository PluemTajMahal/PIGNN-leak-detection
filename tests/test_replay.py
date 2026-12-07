"""Stage D detector/replay checks (addendum section 6)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pignn.replay import _episode_count, _events, detector

REPLAY_JSON = Path("outputs/replay.json")


def test_events_contiguous_runs():
    lp = np.array([-1, -1, 5, 5, 5, -1, 2, 2, -1])
    assert _events(lp) == [(2, 4, 5), (6, 7, 2)]


def test_events_leak_at_end():
    lp = np.array([-1, 3, 3])
    assert _events(lp) == [(1, 2, 3)]


def test_episode_count():
    assert _episode_count(np.array([0, 1, 1, 0, 1], bool)) == 2
    assert _episode_count(np.array([1, 1, 0], bool)) == 1
    assert _episode_count(np.zeros(5, bool)) == 0


def test_detector_threshold_and_far():
    rng = np.random.default_rng(0)
    T = 2000
    rf = rng.normal(0, 0.3, (T, 3)).astype(np.float32)
    rf[1000:1100] += 5.0  # an obvious leak block
    label = np.zeros(T, int)
    label[1000:1100] = 1
    mask = np.ones(3)
    stat, alarms, thr, far = detector(rf, mask, label, far_per_week=1.0)
    assert thr > 0
    assert alarms[1000:1100].mean() > 0.9     # catches the leak
    assert far < 5.0                          # few false alarms on normal


@pytest.mark.skipif(not REPLAY_JSON.exists(),
                    reason="run `python -m pignn.replay` first")
def test_replay_report_sane():
    r = json.loads(REPLAY_JSON.read_text())
    assert len(r["events"]) == 3
    assert {e["pipe"] for e in r["events"]} == {"P7", "P9", "P10"}
    # All three known events are detected in this replay.
    assert all(e["detected"] for e in r["events"])
    # Water budget matches Stage A.
    assert abs(r["water_budget"]["leaked_m3"] - 667) < 10
    assert "Simulated replay" in r["disclaimer"]
