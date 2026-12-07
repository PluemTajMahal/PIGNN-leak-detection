"""Stage B helper: estimate the demand multiplier pattern from the file.

The teammate did not share a generator script or ``.inp``, so per addendum v3.1
section 4 we ESTIMATE the demand pattern from the normal-time (no-leak) system
inflow at N1 and mark it as an approximation. N1 inflow is the whole-system
inflow, so during normal periods it equals total nodal consumption; dividing by
the summed base demand gives a dimensionless multiplier.

We build a 96-bin daily curve (15-min resolution) separately for weekdays and
weekends. The curve is the SYSTEM-level demand shape; a per-node demand is
``base_demand[node] * multiplier[weekend, tod]`` under the usual EPANET
assumption that all junctions share one pattern.

This is an approximation of the friend's unknown generator. Validate it in
Stage B by simulating normal days in WNTR and comparing to the file's pressures
and flows (report MAE); if the error is large, say so and stop that branch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

BINS_PER_DAY = 96  # 24 h * 4 (15-min steps)


@dataclass
class DemandPattern:
    resolution_min: int            # 15
    weekday: list[float]           # 96 multipliers
    weekend: list[float]           # 96 multipliers
    base_demand_total: float       # sum of nodal base demands (m3/h)
    source: str                    # provenance / caveat
    fit_rows_weekday: int
    fit_rows_weekend: int

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False))

    def multiplier(self, ts: pd.Timestamp) -> float:
        tod = ts.hour * 4 + ts.minute // 15
        curve = self.weekend if ts.day_of_week >= 5 else self.weekday
        return curve[tod]


def estimate_from_npz(npz_path: Path, network_json: Path) -> DemandPattern:
    d = np.load(npz_path, allow_pickle=True)
    net = json.loads(Path(network_json).read_text())
    base_total = float(sum(n["base_demand"] for n in net["nodes"]))

    t = pd.DatetimeIndex(d["time"])
    df = pd.DataFrame({
        "n1": d["flow_in"][:, 0],
        "leak": d["leak_label"],
        "is_weekend": t.day_of_week >= 5,
        "tod": t.hour * 4 + t.minute // 15,
    })
    normal = df[df["leak"] == 0]

    def curve(is_weekend: bool) -> list[float]:
        sub = normal[normal["is_weekend"] == is_weekend]
        mult = sub.groupby("tod")["n1"].mean() / base_total
        # Fill any empty bin (few, if the month under-samples a slot) by
        # interpolating around the clock so the curve stays continuous.
        s = mult.reindex(range(BINS_PER_DAY))
        s = s.interpolate(limit_direction="both")
        wrapped = pd.concat([s, s, s]).interpolate()[BINS_PER_DAY:2 * BINS_PER_DAY]
        return [round(float(x), 4) for x in wrapped.to_numpy()]

    return DemandPattern(
        resolution_min=15,
        weekday=curve(False),
        weekend=curve(True),
        base_demand_total=round(base_total, 4),
        source="ESTIMATED from normal-time N1 inflow in "
               "leak_10nodes_15min_1month.xlsx (approximation; "
               "friend's generator/.inp not provided)",
        fit_rows_weekday=int((~normal["is_weekend"]).sum()),
        fit_rows_weekend=int(normal["is_weekend"].sum()),
    )


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", type=Path, default=Path("data/processed/tenode_month.npz"))
    ap.add_argument("--network", type=Path, default=Path("data/processed/network.json"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/demand_pattern.json"))
    args = ap.parse_args()

    pat = estimate_from_npz(args.npz, args.network)
    pat.to_json(args.out)
    wd, we = np.array(pat.weekday), np.array(pat.weekend)
    print(f"wrote {args.out}")
    print(f"base demand total: {pat.base_demand_total} m3/h")
    print(f"weekday mult: min {wd.min():.2f}  max {wd.max():.2f}  mean {wd.mean():.2f}")
    print(f"weekend mult: min {we.min():.2f}  max {we.max():.2f}  mean {we.mean():.2f}")
    print(f"fit rows: weekday {pat.fit_rows_weekday}, weekend {pat.fit_rows_weekend}")
    print("NOTE: approximation of the friend's unknown generator; "
          "validate against the file in Stage B (WNTR).")


if __name__ == "__main__":
    main()
