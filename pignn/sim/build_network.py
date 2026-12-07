"""Stage B: rebuild the 10-node network in WNTR from ``network.json``.

Everything the file states is reproduced: reservoir R1 (head 60 m), junctions
N1..N10 with elevation and base demand, pipes P1..P12 (DN100, 400 m, Hazen-
Williams C=130). Demand follows the ESTIMATED multiplier pattern (weekday /
weekend) from ``demand_pattern.json`` -- an approximation of the friend's
unknown generator (addendum section 4).

Units: WNTR is SI internally -- demand m3/s, length/diameter m, head m. The
file is m3/h and mm, so we convert on the way in.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import wntr

from pignn.data.demand_pattern import BINS_PER_DAY

M3H_TO_M3S = 1.0 / 3600.0
START = pd.Timestamp("2026-10-01 00:00")


def _step_multipliers(pattern: dict, n_steps: int,
                      start: pd.Timestamp = START) -> list[float]:
    """Expand the weekday/weekend daily curves into a per-step series aligned
    to the real calendar, so the month's weekday/weekend mix matches the file.
    """
    times = pd.date_range(start, periods=n_steps, freq="15min")
    wd = pattern["weekday"]
    we = pattern["weekend"]
    out = []
    for ts in times:
        tod = ts.hour * 4 + ts.minute // 15
        out.append(we[tod] if ts.day_of_week >= 5 else wd[tod])
    return out


def _set_demand_model(wn, demand_model: str) -> None:
    if demand_model.upper() == "PDD":
        wn.options.hydraulic.demand_model = "PDD"
        wn.options.hydraulic.required_pressure = 20.0
        wn.options.hydraulic.minimum_pressure = 0.0


def build_base(network_json: Path, demand_model: str = "PDD"):
    """Topology only: reservoir, junctions (base demand, no pattern yet), pipes.

    Returns (wn, net_dict). Callers attach a demand series via ``configure_month``
    or ``configure_snapshot`` before running.
    """
    net = json.loads(Path(network_json).read_text())
    wn = wntr.network.WaterNetworkModel()

    res = net["reservoir"]
    wn.add_reservoir(res["id"], base_head=float(res["head"]),
                     coordinates=(res["x"], res["y"]))
    for n in net["nodes"]:
        wn.add_junction(
            n["id"],
            base_demand=float(n["base_demand"]) * M3H_TO_M3S,
            elevation=float(n["elevation"]),
            coordinates=(n["x"], n["y"]),
        )
    for p in net["pipes"]:
        wn.add_pipe(
            p["id"], p["from"], p["to"],
            length=float(p["length"]),
            diameter=float(p["diameter"]) / 1000.0,  # mm -> m
            roughness=float(p["C"]),
            minor_loss=0.0,
            initial_status="OPEN",
        )
    _set_demand_model(wn, demand_model)
    return wn, net


def configure_month(wn, pattern: dict, n_steps: int) -> None:
    """Attach the calendar-aligned 15-min demand pattern over the month."""
    wn.add_pattern("demand", _step_multipliers(pattern, n_steps))
    for name in wn.junction_name_list:
        j = wn.get_node(name)
        j.demand_timeseries_list[0].pattern_name = "demand"
    step = 15 * 60
    wn.options.time.duration = (n_steps - 1) * step
    wn.options.time.hydraulic_timestep = step
    wn.options.time.pattern_timestep = step
    wn.options.time.report_timestep = step
    wn.options.time.pattern_start = 0


def configure_snapshot(wn, multiplier: float) -> None:
    """Single steady period with a constant demand multiplier (duration 0)."""
    wn.add_pattern("demand", [float(multiplier)])
    for name in wn.junction_name_list:
        j = wn.get_node(name)
        j.demand_timeseries_list[0].pattern_name = "demand"
    step = 15 * 60
    wn.options.time.duration = 0
    wn.options.time.hydraulic_timestep = step
    wn.options.time.pattern_timestep = step
    wn.options.time.report_timestep = step


def build(network_json: Path, pattern_json: Path, n_steps: int = 2976,
          demand_model: str = "PDD") -> wntr.network.WaterNetworkModel:
    """Month-long model with the estimated demand pattern (back-compat)."""
    pattern = json.loads(Path(pattern_json).read_text())
    wn, _ = build_base(network_json, demand_model)
    configure_month(wn, pattern, n_steps)
    return wn


def simulate_pressure_flow(wn: wntr.network.WaterNetworkModel):
    """Run the hydraulic sim and return (pressure[T,10] m, inflow_N1[T] m3/h)
    as arrays in NODE_ORDER, indexed 0..T-1 matching the file's timestamps.

    Uses the bundled EPANET 2.2 toolkit (the same engine the teammate used).
    Requires Python 3.11 -- the cp314 wheel's EPANET toolkit segfaults; if you
    must run on 3.14, swap in wntr.sim.WNTRSimulator (pure Python, same PDD).
    """
    from pignn.data.load_xlsx import NODE_ORDER

    sim = wntr.sim.EpanetSimulator(wn)
    results = sim.run_sim()
    pressure = results.node["pressure"][NODE_ORDER].to_numpy(dtype=np.float32)
    # System inflow = |flowrate on P1| (R1 -> N1), m3/s -> m3/h.
    flow_p1 = results.link["flowrate"]["P1"].to_numpy(dtype=np.float32)
    inflow_n1 = np.abs(flow_p1) * 3600.0
    return pressure, inflow_n1


def node_inflow_cmh(results, wn, node_order=None) -> np.ndarray:
    """Per-node inflow [T, 10] in m3/h, matching the file's Flow_cmh definition:
    the sum of pipe flows directed *into* each node (transit included). At N1
    this reduces to the whole-system inflow from the reservoir.

    Link start/end come from ``wn`` so split-pipe leak scenarios are handled:
    the downstream real node still receives inflow from the new segment, and the
    intermediate leak node (not in ``node_order``) is simply ignored.
    """
    from pignn.data.load_xlsx import NODE_ORDER
    if node_order is None:
        node_order = NODE_ORDER

    flows = results.link["flowrate"]  # m3/s, signed start->end
    T = flows.shape[0]
    idx = {nid: i for i, nid in enumerate(node_order)}
    inflow = np.zeros((T, len(node_order)), dtype=np.float64)

    for name in flows.columns:
        link = wn.get_link(name)
        frm, to = link.start_node_name, link.end_node_name
        if frm not in idx and to not in idx:
            continue
        q = flows[name].to_numpy()
        # q>0 flows start->end: inflow to `to`; q<0: inflow to `from`.
        if to in idx:
            inflow[:, idx[to]] += np.clip(q, 0, None)
        if frm in idx:
            inflow[:, idx[frm]] += np.clip(-q, 0, None)
    return (inflow * 3600.0).astype(np.float32)
