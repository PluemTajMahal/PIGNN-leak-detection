"""Stage B validation: does the WNTR rebuild reproduce the file?

Simulates the month with the estimated demand pattern and compares to the file
on the NO-LEAK timestamps only (the rebuild has no leak, so leaking steps are
not comparable). Reports MAE on per-node pressure and on N1 inflow. If the
error is large, say so -- the estimated pattern may be wrong (addendum section 4).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pignn.data.load_xlsx import NODE_ORDER
from pignn.sim.build_network import build, simulate_pressure_flow


def validate(npz_path: Path, network_json: Path, pattern_json: Path,
             demand_model: str = "PDD") -> dict:
    d = np.load(npz_path, allow_pickle=True)
    file_pressure = d["pressure"]          # [T, 10]
    file_inflow_n1 = d["flow_in"][:, 0]    # [T]
    no_leak = d["leak_label"] == 0
    T = file_pressure.shape[0]

    wn = build(network_json, pattern_json, n_steps=T, demand_model=demand_model)
    sim_pressure, sim_inflow_n1 = simulate_pressure_flow(wn)

    # Compare on no-leak steps only.
    dp = sim_pressure[no_leak] - file_pressure[no_leak]
    di = sim_inflow_n1[no_leak] - file_inflow_n1[no_leak]

    per_node_mae = np.abs(dp).mean(axis=0)
    return {
        "demand_model": demand_model,
        "compared_on": "no-leak timestamps only",
        "n_steps_total": int(T),
        "n_steps_compared": int(no_leak.sum()),
        "pressure_mae_m": {
            "overall": round(float(np.abs(dp).mean()), 3),
            "per_node": {NODE_ORDER[i]: round(float(per_node_mae[i]), 3)
                         for i in range(len(NODE_ORDER))},
            "worst_node": NODE_ORDER[int(per_node_mae.argmax())],
            "worst_mae": round(float(per_node_mae.max()), 3),
        },
        "n1_inflow_mae_cmh": round(float(np.abs(di).mean()), 3),
        "n1_inflow_bias_cmh": round(float(di.mean()), 3),
        "note": "pressure noise in file is ~0.2 m (random + per-sensor bias); "
                "flow noise ~1%. Interpret MAE against that floor.",
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", type=Path, default=Path("data/processed/tenode_month.npz"))
    ap.add_argument("--network", type=Path, default=Path("data/processed/network.json"))
    ap.add_argument("--pattern", type=Path, default=Path("data/processed/demand_pattern.json"))
    ap.add_argument("--demand-model", default="PDD", choices=["PDD", "DD"])
    args = ap.parse_args()

    report = validate(args.npz, args.network, args.pattern, args.demand_model)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
