"""Stage B: leak = a hole in the MIDDLE of a pipe.

We split the target pipe at its midpoint (WNTR ``split_pipe``) and attach an
EPANET emitter to the new junction. EPANET's emitter law is
``q = C * p**gamma``; with the global exponent gamma = 0.5 this is exactly the
orifice relation the README states,

    Q = Cd * A * sqrt(2 g h),   so   C = Cd * A * sqrt(2 g)

with A the hole area (m^2), g = 9.81 m/s^2, h the pressure head at the leak
node (m). WNTR is SI, so C has units of m^3/s per sqrt(m) and q comes out in
m^3/s. ``verify_discharge_relation`` checks the simulator reproduces this.
"""

from __future__ import annotations

import math

import wntr

G = 9.81
DEFAULT_CD = 0.75  # standard orifice discharge coefficient (WNTR leak default)


def hole_area_m2(hole_dia_mm: float) -> float:
    r = (hole_dia_mm / 1000.0) / 2.0
    return math.pi * r * r


def emitter_coefficient(hole_dia_mm: float, cd: float = DEFAULT_CD) -> float:
    """C = Cd * A * sqrt(2 g), SI (m^3/s per sqrt(m))."""
    return cd * hole_area_m2(hole_dia_mm) * math.sqrt(2.0 * G)


def add_pipe_leak(wn: wntr.network.WaterNetworkModel, pipe_id: str,
                  hole_dia_mm: float, cd: float = DEFAULT_CD,
                  leak_node_suffix: str = "_leak") -> str:
    """Split ``pipe_id`` at the midpoint and emit through the new junction.

    Returns the new leak-junction name. Must be called before running the sim.
    The global emitter exponent is set to 0.5 (orifice law).
    """
    leak_node = f"{pipe_id}{leak_node_suffix}"
    new_pipe = f"{pipe_id}b"
    wntr.morph.split_pipe(wn, pipe_id, new_pipe, leak_node,
                          split_at_point=0.5, return_copy=False)

    wn.options.hydraulic.emitter_exponent = 0.5
    junction = wn.get_node(leak_node)
    junction.emitter_coefficient = emitter_coefficient(hole_dia_mm, cd)
    return leak_node


def verify_discharge_relation(network_json, pattern_json, pipe_id: str,
                              hole_dia_mm: float, cd: float = DEFAULT_CD,
                              n_steps: int = 96) -> dict:
    """Run a leak scenario and confirm q_sim == Cd*A*sqrt(2*g*h_sim) at the
    leak node, i.e. the emitter really implements the README's orifice law.
    """
    import numpy as np
    from pignn.sim.build_network import build

    wn = build(network_json, pattern_json, n_steps=n_steps)
    leak_node = add_pipe_leak(wn, pipe_id, hole_dia_mm, cd)

    sim = wntr.sim.EpanetSimulator(wn)
    res = sim.run_sim()

    head = res.node["pressure"][leak_node].to_numpy()          # m
    demand = res.node["demand"][leak_node].to_numpy()          # m^3/s (emitter)
    q_sim_cmh = np.abs(demand) * 3600.0

    C = emitter_coefficient(hole_dia_mm, cd)
    q_formula_cmh = C * np.sqrt(np.clip(head, 0, None)) * 3600.0

    err = np.abs(q_sim_cmh - q_formula_cmh)
    return {
        "pipe": pipe_id,
        "hole_dia_mm": hole_dia_mm,
        "cd": cd,
        "emitter_coeff_SI": round(C, 8),
        "leak_flow_cmh": {
            "mean": round(float(q_sim_cmh.mean()), 3),
            "max": round(float(q_sim_cmh.max()), 3),
            "min": round(float(q_sim_cmh.min()), 3),
        },
        "orifice_law_abs_err_cmh": {
            "mean": round(float(err.mean()), 5),
            "max": round(float(err.max()), 5),
        },
        "leak_node_pressure_m": {
            "mean": round(float(head.mean()), 2),
            "max": round(float(head.max()), 2),
        },
    }
