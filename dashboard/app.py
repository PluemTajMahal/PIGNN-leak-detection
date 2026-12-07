"""PIGNN leak dashboard (addendum v3.1 section 7).

Two modes:
  * Replay   -- play the real month: pressure & N1 inflow with leak periods
                shaded, alarm timeline, and at the selected time the ranked
                pipes, a pipe-map heatmap, and the answer key.
  * Scenario -- the generated test scenarios and the results table.

Everything here is a SIMULATION (EPANET/WNTR), not validated on a real network.
Run:  streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"

st.set_page_config(page_title="PIGNN leak dashboard", layout="wide")
st.warning("Simulation only (EPANET/WNTR). Not validated on a real network.")


@st.cache_data
def load():
    # Materialise npz into plain dicts so the cache can pickle them.
    d = {k: v for k, v in np.load(PROC / "tenode_month.npz",
                                  allow_pickle=True).items()}
    ts = {k: v for k, v in np.load(OUT / "replay_timeseries.npz",
                                   allow_pickle=True).items()}
    net = json.loads((PROC / "network.json").read_text())
    replay = json.loads((OUT / "replay.json").read_text())
    results = json.loads((OUT / "results.json").read_text()) \
        if (OUT / "results.json").exists() else []
    return d, net, ts, replay, results


d, net, ts, replay, results = load()
time = pd.DatetimeIndex(d["time"])
pipe_ids = [str(x) for x in ts["pipe_ids"]]
node_xy = {n["id"]: (n["x"], n["y"]) for n in net["nodes"]}
node_xy[net["reservoir"]["id"]] = (net["reservoir"]["x"], net["reservoir"]["y"])
NODE_ORDER = [f"N{i}" for i in range(1, 11)]

mode = st.sidebar.radio("Mode", ["Replay", "Scenario / results"])


def pipe_map(probs, true_pipe=None):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    vmax = max(float(probs.max()), 1e-6)
    for p in net["pipes"]:
        (x0, y0), (x1, y1) = node_xy[p["from"]], node_xy[p["to"]]
        idx = p["index"]
        c = plt.cm.Reds(probs[idx] / vmax)
        lw = 2 + 6 * probs[idx] / vmax
        ax.plot([x0, x1], [y0, y1], color=c, lw=lw, zorder=1)
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        if true_pipe is not None and idx == true_pipe:
            ax.scatter([mx], [my], marker="*", s=180, color="lime",
                       edgecolor="black", zorder=3, label="true leak")
    for nid, (x, y) in node_xy.items():
        ax.scatter([x], [y], s=60, color="steelblue", zorder=2)
        ax.annotate(nid, (x, y), fontsize=7, ha="center", va="center",
                    color="white")
    ax.set_title("Pipe leak probability (redder = higher)")
    ax.axis("equal")
    ax.axis("off")
    if true_pipe is not None:
        ax.legend(loc="upper right", fontsize=7)
    return fig


if mode == "Replay":
    st.header("Replay mode — simulated month")
    st.caption(replay["disclaimer"])

    i = st.slider("Time", 0, len(time) - 1, 0,
                  format="%d")
    st.write(f"**Selected time:** {time[i]}  ·  "
             f"detector stat {ts['stat'][i]:.2f} "
             f"(threshold {float(ts['threshold']):.2f}) "
             f"→ {'🔴 ALARM' if ts['alarms'][i] else '🟢 ok'}")

    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True,
                               height_ratios=[3, 1])
        ax[0].plot(time, d["flow_in"][:, 0], lw=0.6, color="steelblue")
        ax[0].set_ylabel("N1 inflow m3/h")
        # shade leak periods
        lk = d["leak_label"] == 1
        ax[0].fill_between(time, ax[0].get_ylim()[0], ax[0].get_ylim()[1],
                           where=lk, color="red", alpha=0.12)
        ax[0].axvline(time[i], color="black", lw=1)
        ax[1].fill_between(time, 0, ts["alarms"].astype(int), step="pre",
                           color="crimson", alpha=0.7)
        ax[1].axvline(time[i], color="black", lw=1)
        ax[1].set_yticks([0, 1], ["ok", "ALARM"])
        fig.tight_layout()
        st.pyplot(fig)

        figp, axp = plt.subplots(figsize=(9, 2.6))
        axp.plot(time, d["pressure"].mean(axis=1), lw=0.6, color="seagreen")
        axp.fill_between(time, axp.get_ylim()[0], axp.get_ylim()[1],
                         where=lk, color="red", alpha=0.12)
        axp.axvline(time[i], color="black", lw=1)
        axp.set_ylabel("mean pressure m")
        figp.tight_layout()
        st.pyplot(figp)

    with c2:
        true_pipe = int(d["leak_pipe"][i]) if d["leak_pipe"][i] >= 0 else None
        st.pyplot(pipe_map(ts["pipe_probs"][i], true_pipe))
        ranked = ts["ranked"][i][:5]
        probs = ts["pipe_probs"][i]
        st.write("**Ranked pipes (localizer):**")
        st.table(pd.DataFrame({
            "rank": range(1, 6),
            "pipe": [pipe_ids[j] for j in ranked],
            "prob": [f"{probs[j]:.2f}" for j in ranked],
        }))
        if true_pipe is not None:
            st.success(f"Answer key: leaking **{pipe_ids[true_pipe]}** "
                       f"(leak {d['leak_flow'][i]:.2f} m3/h)")
        else:
            st.info("Answer key: no leak at this time")

    st.subheader("Event summary (answer key vs detection)")
    st.dataframe(pd.DataFrame([{
        "pipe": e["pipe"], "start": e["start"], "duration_h": e["duration_h"],
        "detected": e["detected"], "delay_h": e["detection_delay_h"],
        "water_lost_m3": e["water_lost_m3"],
        "loc_top1@firstalarm": (e["localization_probes"][0]["correct_top1"]
                                if e["localization_probes"] else None),
    } for e in replay["events"]]))

else:
    st.header("Scenario / results")
    st.caption("Generated test scenarios (training data made by us) and the "
               "experiment results table.")
    if results:
        df = pd.json_normalize(results)
        cols = ["network", "sensor_config", "leak_level", "model", "seed",
                "n_channels", "test.top1", "test.top3",
                "test.localization_m.median", "unseen_pipe.top1"]
        cols = [c for c in cols if c in df.columns]
        tbl = (df[cols].groupby(
            ["network", "sensor_config", "leak_level", "model"], as_index=False)
            .mean(numeric_only=True))
        st.dataframe(tbl, width="stretch")
    for name in ["confusion_pignn_full.png", "confusion_gnn_flow_only.png"]:
        p = OUT / name
        if p.exists():
            st.image(str(p), caption=name, width=520)
