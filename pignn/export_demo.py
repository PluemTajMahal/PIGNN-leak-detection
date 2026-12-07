"""Bake all demo data into dashboard/demo_data.js for the standalone UI.

Produces a single `window.DEMO = {...}` object so dashboard/demo.html works by
double-click (file://) with no server and no network. Arrays are rounded to
keep the file small.

    python -m pignn.export_demo
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

PROC = Path("data/processed")
OUT = Path("outputs")
DEST = Path("dashboard/demo_data.js")           # standalone HTML (window.DEMO)
DEST_JSON = Path("ui/public/demo_data.json")    # React app (fetched at runtime)


def _results_summary():
    p = OUT / "results.json"
    if not p.exists():
        return []
    rows = json.loads(p.read_text())
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        k = (r["sensor_config"], r["model"])
        agg[k]["top1"].append(r["test"]["top1"])
        agg[k]["top3"].append(r["test"]["top3"])
        agg[k]["unseen"].append(r["unseen_pipe"]["top1"])
        agg[k]["C"] = r["n_channels"]
    out = []
    for (sc, m), a in agg.items():
        out.append({
            "sensor_config": sc, "model": m, "channels": a["C"],
            "top1": round(float(np.mean(a["top1"])), 3),
            "top3": round(float(np.mean(a["top3"])), 3),
            "unseen_top1": round(float(np.mean(a["unseen"])), 3),
        })
    return out


def main():
    d = np.load(PROC / "tenode_month.npz", allow_pickle=True)
    net = json.loads((PROC / "network.json").read_text())
    ts = np.load(OUT / "replay_timeseries.npz", allow_pickle=True)
    replay = json.loads((OUT / "replay.json").read_text())

    time = pd.DatetimeIndex(d["time"])
    T = len(time)

    def r(a, n):
        return np.round(a, n).tolist()

    demo = {
        "meta": {
            "n_steps": T,
            "step_minutes": 15,
            "start": str(time[0]),
            "end": str(time[-1]),
            "disclaimer": replay["disclaimer"],
        },
        "network": {
            "nodes": [{"id": n["id"], "x": n["x"], "y": n["y"],
                       "base_demand": n["base_demand"]} for n in net["nodes"]],
            "reservoir": {"id": net["reservoir"]["id"],
                          "x": net["reservoir"]["x"],
                          "y": net["reservoir"]["y"],
                          "head": net["reservoir"]["head"]},
            "pipes": [{"index": p["index"], "id": p["id"],
                       "from": p["from"], "to": p["to"]}
                      for p in sorted(net["pipes"], key=lambda p: p["index"])],
        },
        "pipe_ids": [str(x) for x in ts["pipe_ids"]],
        "time": [t.strftime("%m-%d %H:%M") for t in time],
        "series": {
            "n1_inflow": r(d["flow_in"][:, 0], 2),
            "mean_pressure": r(d["pressure"].mean(axis=1), 2),
            "leak_flow": r(d["leak_flow"], 2),
            "stat": r(ts["stat"], 3),
            "threshold": round(float(ts["threshold"]), 3),
            "alarm": ts["alarms"].astype(int).tolist(),
            "leak_label": d["leak_label"].astype(int).tolist(),
            "leak_pipe": d["leak_pipe"].astype(int).tolist(),
            "pipe_probs": [r(row, 3) for row in ts["pipe_probs"]],
        },
        "events": [{
            "pipe": e["pipe"], "start": e["start"], "end": e["end"],
            "duration_h": e["duration_h"], "detected": e["detected"],
            "delay_h": e["detection_delay_h"],
            "water_lost_m3": e["water_lost_m3"],
            "max_leak_cmh": e["max_leak_cmh"],
            "extra": e["extra_water_if_detected_later"],
            "loc_top1": (e["localization_probes"][0]["correct_top1"]
                         if e["localization_probes"] else None),
        } for e in replay["events"]],
        "water_budget": replay["water_budget"],
        "results": _results_summary(),
    }

    payload = json.dumps(demo, ensure_ascii=False)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text("window.DEMO = " + payload + ";")
    DEST_JSON.parent.mkdir(parents=True, exist_ok=True)
    DEST_JSON.write_text(payload)
    kb = DEST.stat().st_size / 1024
    print(f"wrote {DEST} and {DEST_JSON} ({kb:.0f} KB, {T} steps)")


if __name__ == "__main__":
    main()
