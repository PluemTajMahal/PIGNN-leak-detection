"""Aggregate outputs/results.json into a readable table (mean +/- std over seeds).

    python -m pignn.summarize
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS = Path("outputs/results.json")
SENSOR_ORDER = ["full", "half", "minimal", "flow_only", "pressure_only"]
MODEL_ORDER = ["fingerprint", "mlp", "gnn", "pignn"]


def main():
    rows = json.loads(RESULTS.read_text())
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["sensor_config"], r["model"])
        agg[key]["top1"].append(r["test"]["top1"])
        agg[key]["top3"].append(r["test"]["top3"])
        loc = r["test"]["localization_m"]["median"]
        agg[key]["loc"].append(loc if loc is not None else np.nan)
        agg[key]["unseen"].append(r["unseen_pipe"]["top1"])
        agg[key]["C"].append(r["n_channels"])

    def ms(v):
        v = np.array(v, float)
        return f"{np.nanmean(v):.3f}+-{np.nanstd(v):.3f}"

    print(f"{'sensors':14s} {'model':11s} {'C':>3s}  "
          f"{'top1':>13s} {'top3':>13s} {'loc_med(m)':>11s} {'unseen_top1':>13s}")
    print("-" * 86)
    sensors = [s for s in SENSOR_ORDER if any(k[0] == s for k in agg)]
    for s in sensors:
        for m in MODEL_ORDER:
            if (s, m) not in agg:
                continue
            a = agg[(s, m)]
            loc = np.nanmean(a["loc"])
            print(f"{s:14s} {m:11s} {int(a['C'][0]):>3d}  "
                  f"{ms(a['top1']):>13s} {ms(a['top3']):>13s} "
                  f"{loc:>11.0f} {ms(a['unseen']):>13s}")
        print()

    # Headline: flow vs pressure value, best model per config.
    print("flow-sensor value (best top1 per config):")
    for s in sensors:
        best = max((np.nanmean(agg[(s, m)]["top1"]), m)
                   for m in MODEL_ORDER if (s, m) in agg)
        print(f"  {s:14s} {best[1]:11s} top1={best[0]:.3f}")


if __name__ == "__main__":
    main()
