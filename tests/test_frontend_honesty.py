"""Honesty guard for the demo frontend (addendum v3.2 section 1).

No hard-coded metric values may live in the frontend source: every number on
screen must come from the API (model/simulator) or results.json at runtime.
This greps web/src for suspicious numeric literals with metric units.
"""

from __future__ import annotations

import re
from pathlib import Path

SRC = Path("web/src")

# Numbers immediately followed by a metric unit, e.g. "47%", "388 m", "11.6 km".
METRIC_LITERAL = re.compile(r"\b\d+(?:\.\d+)?\s?(?:%|m³|km|m/s)\b")
# A metric value shown as literal JSX text, e.g. <div>47%</div> or >388 m<.
# Dynamic values use {expr} and are not matched.
JSX_METRIC = re.compile(r">[^<>{}]*?\b\d+(?:\.\d+)?\s?(?:%|m³|km| m)\b[^<>{}]*?<")

# Allowed: CSS/animation constants and known non-metric decimals.
ALLOW_SUBSTR = ("rgba", "opacity", "transform", "cubic", "ease", "translate",
                "scale(", "px", "deg")


def _code_lines(path: Path):
    for i, line in enumerate(path.read_text().splitlines(), 1):
        s = line.strip()
        if s.startswith("//") or s.startswith("*"):
            continue
        yield i, line


def test_no_hardcoded_metric_units():
    hits = []
    for f in SRC.rglob("*.ts*"):
        for i, line in _code_lines(f):
            if any(a in line for a in ALLOW_SUBSTR):
                continue
            if METRIC_LITERAL.search(line):
                hits.append(f"{f}:{i}: {line.strip()}")
    assert not hits, "hard-coded metric values in frontend:\n" + "\n".join(hits)


def test_no_metric_values_in_jsx_text():
    # A percentage / metre / km value shown as literal JSX text would be a
    # hard-coded metric. Real metrics are rendered via {expr} from the API.
    hits = []
    for f in SRC.rglob("*.tsx"):
        for i, line in _code_lines(f):
            for m in JSX_METRIC.finditer(line):
                hits.append(f"{f}:{i}: {m.group().strip()}")
    assert not hits, "hard-coded metric in JSX text:\n" + "\n".join(hits)
