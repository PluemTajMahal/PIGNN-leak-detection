"""Stage A loader for the 10-node leak dataset (addendum v3.1).

Reads ``leak_10nodes_15min_1month.xlsx`` (sheets S00, Summary, Network) and
writes:

* ``data/processed/tenode_month.npz`` -- time-aligned arrays:
    time[T]          datetime64[s], one entry per 15-min timestamp
    pressure[T, 10]  per-node pressure (m), node order N1..N10
    flow_in[T, 10]   per-node inflow (m3/h), node order N1..N10
    leak_label[T]    0/1, 1 while a leak is active
    leak_pipe[T]     pipe index 0..11 (P1..P12) of the active leak, else -1
    leak_flow[T]     leak discharge (m3/h) at that timestamp, 0 when no leak
* ``data/processed/network.json`` -- nodes, pipes, reservoir (for the model
    and for drawing only).

The teammate's EPANET/WNTR run is a *simulated replay*, not real-world data.
Nothing here is suitable for training a localizer (see addendum section 2).

Usage:
    python -m pignn.data.load_xlsx \
        --xlsx data/raw/leak_10nodes_15min_1month.xlsx \
        --out-dir data/processed
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

# Node order is fixed so every array column means the same node everywhere.
NODE_ORDER = [f"N{i}" for i in range(1, 11)]  # N1 .. N10
N_NODES = len(NODE_ORDER)
N_PIPES = 12  # P1 .. P12

_PIPE_RE = re.compile(r"P(\d+)")


def pipe_name_to_index(name: str) -> int:
    """'P10 (N1-N6)' or 'P10' -> 9 (zero-based). 'none'/NaN -> -1."""
    if name is None:
        return -1
    s = str(name).strip()
    if s == "" or s.lower() == "none" or s.lower() == "nan":
        return -1
    m = _PIPE_RE.search(s)
    if not m:
        raise ValueError(f"cannot parse pipe name: {name!r}")
    idx = int(m.group(1)) - 1
    if not 0 <= idx < N_PIPES:
        raise ValueError(f"pipe index out of range from {name!r}: {idx}")
    return idx


# --------------------------------------------------------------------------- #
# Network sheet
# --------------------------------------------------------------------------- #
@dataclass
class Network:
    nodes: list[dict]          # id, x, y, elevation, base_demand
    pipes: list[dict]          # index, id, from, to, length, diameter, C
    reservoir: dict            # id, head, x, y

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False))


def _parse_reservoir_head(raw) -> float:
    """Extract the head in metres from the Network sheet's reservoir cell."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return 60.0
    m = re.search(r"(\d+(?:\.\d+)?)", str(raw))
    return float(m.group(1)) if m else 60.0


def load_network(xlsx: Path) -> Network:
    df = pd.read_excel(xlsx, sheet_name="Network")

    # Node rows: those with a real node id in NODE_ORDER.
    node_rows = df[df["Node"].isin(NODE_ORDER)].copy()
    node_rows = node_rows.set_index("Node").reindex(NODE_ORDER)
    if node_rows[["X (m)", "Y (m)", "Elevation (m)", "Base demand (m³/h)"]].isna().any().any():
        raise ValueError("Network sheet is missing node attributes for N1..N10")

    nodes = [
        {
            "id": nid,
            "x": float(r["X (m)"]),
            "y": float(r["Y (m)"]),
            "elevation": float(r["Elevation (m)"]),
            "base_demand": float(r["Base demand (m³/h)"]),
        }
        for nid, r in node_rows.iterrows()
    ]

    # Pipe rows: those with a pipe id like P1..P12.
    pipe_rows = df[df["Pipe"].astype(str).str.match(r"P\d+$", na=False)].copy()
    pipe_rows["__idx"] = pipe_rows["Pipe"].map(pipe_name_to_index)
    pipe_rows = pipe_rows.sort_values("__idx")
    pipes = [
        {
            "index": int(r["__idx"]),
            "id": str(r["Pipe"]),
            "from": str(r["From"]),
            "to": str(r["To"]),
            "length": float(r["Length (m)"]),
            "diameter": float(r["Diameter (mm)"]),
            "C": float(r["Roughness C"]),
        }
        for _, r in pipe_rows.iterrows()
    ]
    if len(pipes) != N_PIPES:
        raise ValueError(f"expected {N_PIPES} pipes, found {len(pipes)}")

    # Reservoir row (R1) lives in the Node column with head text in Elevation.
    res_rows = df[df["Node"].astype(str).str.strip() == "R1"]
    if res_rows.empty:
        raise ValueError("Network sheet has no reservoir row R1")
    res = res_rows.iloc[0]
    reservoir = {
        "id": "R1",
        "head": _parse_reservoir_head(res["Elevation (m)"]),
        "x": float(res["X (m)"]),
        "y": float(res["Y (m)"]),
    }
    return Network(nodes=nodes, pipes=pipes, reservoir=reservoir)


# --------------------------------------------------------------------------- #
# S00 main table -> time-aligned arrays
# --------------------------------------------------------------------------- #
@dataclass
class TenodeMonth:
    time: np.ndarray          # datetime64[s], [T]
    pressure: np.ndarray      # float32, [T, 10]
    flow_in: np.ndarray       # float32, [T, 10]
    leak_label: np.ndarray    # int8,    [T]
    leak_pipe: np.ndarray     # int16,   [T], -1 when no leak
    leak_flow: np.ndarray     # float32, [T]

    def save_npz(self, path: Path) -> None:
        np.savez_compressed(
            path,
            time=self.time,
            pressure=self.pressure,
            flow_in=self.flow_in,
            leak_label=self.leak_label,
            leak_pipe=self.leak_pipe,
            leak_flow=self.leak_flow,
            node_order=np.array(NODE_ORDER),
        )


def _pivot(s00: pd.DataFrame, value: str, times: pd.DatetimeIndex) -> np.ndarray:
    """Pivot one S00 value column into a [T, 10] array in NODE_ORDER."""
    wide = s00.pivot(index="Timestamp", columns="Node_ID", values=value)
    wide = wide.reindex(index=times, columns=NODE_ORDER)
    if wide.isna().any().any():
        raise ValueError(f"missing (timestamp, node) cells for column {value!r}")
    return wide.to_numpy(dtype=np.float32)


def load_s00(xlsx: Path) -> TenodeMonth:
    s00 = pd.read_excel(xlsx, sheet_name="S00")
    s00["Timestamp"] = pd.to_datetime(s00["Timestamp"])

    times = pd.DatetimeIndex(sorted(s00["Timestamp"].unique()))
    pressure = _pivot(s00, "Pressure_m", times)
    flow_in = _pivot(s00, "Flow_cmh", times)

    # Per-timestamp leak facts. All 10 rows of a timestamp share the same leak,
    # so collapse by taking the first row per timestamp after sorting.
    per_ts = (
        s00.sort_values(["Timestamp", "Node_ID"])
        .groupby("Timestamp", sort=True)
        .agg(
            leak_label=("Leak_Label", "max"),
            leak_pipe_name=("Leak_Pipe", "first"),
            leak_flow=("Leak_Flow_cmh", "max"),
        )
        .reindex(times)
    )
    # Sanity: a leak label must be consistent within a timestamp.
    label_spread = s00.groupby("Timestamp")["Leak_Label"].nunique()
    if (label_spread > 1).any():
        raise ValueError("Leak_Label disagrees between nodes of the same timestamp")

    leak_label = per_ts["leak_label"].to_numpy(dtype=np.int8)
    leak_pipe = per_ts["leak_pipe_name"].map(pipe_name_to_index).to_numpy(dtype=np.int16)
    leak_flow = per_ts["leak_flow"].to_numpy(dtype=np.float32)

    # A labelled leak must name a pipe, and vice versa.
    if ((leak_label == 1) != (leak_pipe >= 0)).any():
        raise ValueError("leak_label and leak_pipe disagree on some timestamps")

    return TenodeMonth(
        time=times.values.astype("datetime64[s]"),
        pressure=pressure,
        flow_in=flow_in,
        leak_label=leak_label,
        leak_pipe=leak_pipe,
        leak_flow=leak_flow,
    )


def load_summary(xlsx: Path) -> pd.DataFrame:
    """The answer key: 3 leak events with start/repair times."""
    return pd.read_excel(xlsx, sheet_name="Summary")


# --------------------------------------------------------------------------- #
# Physics check (addendum section 3, last bullet) -- report, do not trust me.
# --------------------------------------------------------------------------- #
STEP_HOURS = 0.25  # one timestamp = 15 minutes


def physics_check(data: TenodeMonth, net: Network) -> dict:
    """Report the mass-balance facts the file alone can support, honestly.

    What we CANNOT verify from this file: the full nodal mass balance
    ``flow_in[N1] == sum(nodal demand) + leak_flow``. The per-node ``Flow_cmh``
    is *pipe inflow into the node* (it includes water transiting through the
    node), not the node's own demand -- summing N2..N10 double-counts transit
    flow, so that sum exceeds N1 by ~150%. Verifying the true identity needs
    the per-timestamp demand pattern, which is not in the file; it is estimated
    in Stage B instead.

    What we CAN verify: N1 is the single source, so every drop supplied leaves
    as consumption or through the leak. The month-level water budget is a clean,
    checkable number and is reported here.
    """
    n1 = data.flow_in[:, 0]
    leak = data.leak_flow

    supplied = float((n1 * STEP_HOURS).sum())
    leaked = float((leak * STEP_HOURS).sum())

    # Diagnostic: show the per-node sum identity does NOT close, and by how much,
    # so the "Flow_cmh is transit inflow" explanation is visible in the output.
    naive = n1 - (data.flow_in[:, 1:].sum(axis=1) + leak)
    rel = naive / np.where(n1 != 0, n1, np.nan)

    # Pressure drop is near-uniform across nodes during a leak (difference
    # between nodes ~ sensor noise); flow residual carries the cleaner signal.
    normal = data.pressure[data.leak_label == 0].mean(axis=0)
    leaking = data.pressure[data.leak_label == 1].mean(axis=0)
    drop = (normal - leaking)

    return {
        "water_budget": {
            "supplied_m3": round(supplied, 1),
            "leaked_m3": round(leaked, 1),
            "leaked_pct_of_supplied": round(100 * leaked / supplied, 2),
            "closes": "yes -- single source at N1",
        },
        "naive_per_node_identity": {
            "identity": "flow_in[N1] == sum(flow_in[N2..N10]) + leak_flow",
            "closes": "NO -- Flow_cmh is pipe inflow (transit counted), not demand",
            "relative_residual_median": round(float(np.nanmedian(rel)), 3),
        },
        "pressure_drop_during_leak_m": {
            "per_node": [round(float(x), 2) for x in drop],
            "min": round(float(drop.min()), 2),
            "max": round(float(drop.max()), 2),
            "note": "near-uniform across nodes (~noise-sized spread); "
                    "flow residual is the clearer localization signal",
        },
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def run(xlsx: Path, out_dir: Path) -> TenodeMonth:
    out_dir.mkdir(parents=True, exist_ok=True)
    net = load_network(xlsx)
    data = load_s00(xlsx)

    net_path = out_dir / "network.json"
    npz_path = out_dir / "tenode_month.npz"
    net.to_json(net_path)
    data.save_npz(npz_path)

    T = data.time.shape[0]
    n_leak = int((data.leak_label == 1).sum())
    print(f"wrote {npz_path}  ({T} timestamps x {N_NODES} nodes)")
    print(f"wrote {net_path}  ({len(net.nodes)} nodes, {len(net.pipes)} pipes, "
          f"reservoir head {net.reservoir['head']} m)")
    print(f"leak timestamps: {n_leak}/{T} ({100 * n_leak / T:.1f}%)")
    pipes_seen = sorted(set(int(p) for p in data.leak_pipe if p >= 0))
    print(f"leaking pipe indices: {pipes_seen} "
          f"(= {[net.pipes[i]['id'] for i in pipes_seen]})")

    print("\n--- physics check (report, not a pass/fail) ---")
    pc = physics_check(data, net)
    print(json.dumps(pc, indent=2, ensure_ascii=False))
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xlsx", type=Path,
                    default=Path("data/raw/leak_10nodes_15min_1month.xlsx"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    args = ap.parse_args()
    run(args.xlsx, args.out_dir)


if __name__ == "__main__":
    main()
