"""Stage D: replay the real month, detect + localize, report impact (section 6).

This runs the pipeline end to end on the teammate's file -- a SIMULATED REPLAY
of 3 known events, not a performance estimate. Everything is stated that way.

Steps:
  1. Residuals vs the baseline table (measured - baseline[weekend, tod]).
  2. Detector: flow-residual statistic with a threshold set for a fixed
     false-alarm target on the normal periods. Report detection delay for each
     of the 3 events, misses, and false alarms.
  3. Localization: a pipe localizer (trained on generated scenarios) run at the
     first alarm and every 6 h, ranked against the answer key.
  4. People impact from the file: leak hours, water lost, share of supply, and
     extra water if detection were 6/12/24 h later. No conversion to people/baht.

Writes outputs/replay.json and outputs/replay_timeline.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from pignn.data.load_xlsx import NODE_ORDER, N_PIPES
from pignn.features import assemble_features, build_dataset
from pignn.graph import NO_LEAK_CLASS
from pignn.train import NET, SCN, SENSORS_YAML, _fit, set_seed

TENODE = Path("data/processed/tenode_month.npz")
OUT_JSON = Path("outputs/replay.json")
OUT_FIG = Path("outputs/replay_timeline.png")
OUT_TS = Path("outputs/replay_timeseries.npz")
STEP_H = 0.25
STEPS_PER_WEEK = 7 * 96


def _events(leak_pipe: np.ndarray):
    """Contiguous runs of a single leaking pipe -> list of (start, end, pipe)."""
    events = []
    t = 0
    T = len(leak_pipe)
    while t < T:
        p = leak_pipe[t]
        if p >= 0:
            s = t
            while t < T and leak_pipe[t] == p:
                t += 1
            events.append((s, t - 1, int(p)))
        else:
            t += 1
    return events


def detector(rf10: np.ndarray, flow_mask10: np.ndarray, leak_label: np.ndarray,
             far_per_week: float = 1.0):
    """Flow-residual L2 statistic + threshold for the false-alarm target.

    Returns (stat[T], alarms[T] bool, threshold, far_achieved_per_week).
    """
    sensed = flow_mask10 > 0
    stat = np.sqrt((rf10[:, sensed] ** 2).sum(axis=1))
    normal = stat[leak_label == 0]
    far_per_step = far_per_week / STEPS_PER_WEEK
    thr = float(np.quantile(normal, 1 - far_per_step))
    alarms = stat > thr
    far_week = (alarms[leak_label == 0]).mean() * STEPS_PER_WEEK
    return stat, alarms, thr, float(far_week)


def _episode_count(alarm_flags: np.ndarray) -> int:
    """Count rising edges (an episode = a contiguous alarm run)."""
    return int(((alarm_flags[1:] & ~alarm_flags[:-1]).sum())
               + (1 if alarm_flags[:1].any() else 0))


def run_replay(sensor_name: str = "full", seed: int = 0) -> dict:
    set_seed(seed)
    d = np.load(TENODE, allow_pickle=True)
    s = np.load(SCN, allow_pickle=True)
    time = pd.DatetimeIndex(d["time"])
    is_weekend = np.asarray(time.day_of_week >= 5, dtype=int)
    tod = np.asarray(time.hour * 4 + time.minute // 15, dtype=int)

    base_p = s["base_pressure"][is_weekend, tod]
    base_f = s["base_flow"][is_weekend, tod]
    rp10 = (d["pressure"] - base_p).astype(np.float32)
    rf10 = (d["flow_in"] - base_f).astype(np.float32)

    sensors = yaml.safe_load(SENSORS_YAML.read_text())
    sc = sensors[sensor_name]
    flow_mask10 = np.array([1.0 if n in sc["flow"] else 0.0 for n in NODE_ORDER])

    # --- detector ---
    stat, alarms, thr, far = detector(rf10, flow_mask10, d["leak_label"])

    # --- localizer trained on generated scenarios (same sensor config) ---
    ds = build_dataset(SCN, NET, sc)
    model = _fit("pignn", ds, "cpu")
    node_feat, sensor_vec, _ = assemble_features(
        rp10, rf10, ds.graph, ds.pressure_mask, ds.flow_mask,
        ds.sigma_p, ds.sigma_f)
    with torch.no_grad():
        logits = model(torch.tensor(node_feat), torch.tensor(sensor_vec)).numpy()
    ranked = np.argsort(-logits[:, :N_PIPES], axis=1)      # pipe ranking per t
    pipe_probs = _softmax(logits[:, :N_PIPES])             # [T, 12]

    # --- per-event detection + localization ---
    events = _events(d["leak_pipe"])
    pipe_ids = ds.graph.pipe_ids
    ev_reports = []
    for (si, ei, pipe) in events:
        win = alarms[si:ei + 1]
        first = int(np.argmax(win)) if win.any() else None
        delay_h = None if first is None else first * STEP_H
        detected_idx = None if first is None else si + first

        locs = []
        if detected_idx is not None:
            probe = list(range(detected_idx, ei + 1, 24))  # first alarm + every 6h
            for ti in probe[:6]:
                top3 = ranked[ti, :3].tolist()
                locs.append({
                    "time": str(time[ti]),
                    "top3_pipes": [pipe_ids[j] for j in top3],
                    "correct_top1": bool(top3[0] == pipe),
                    "correct_top3": bool(pipe in top3),
                })

        leak_flow_ev = d["leak_flow"][si:ei + 1]
        water = float(leak_flow_ev.sum() * STEP_H)
        extra = {}
        if detected_idx is not None:
            for dh in (6, 12, 24):
                j = min(detected_idx + dh * 4, ei + 1)
                extra[f"{dh}h_later_m3"] = round(
                    float(d["leak_flow"][detected_idx:j].sum() * STEP_H), 1)

        ev_reports.append({
            "pipe": pipe_ids[pipe],
            "start": str(time[si]),
            "end": str(time[ei]),
            "duration_h": round((ei - si + 1) * STEP_H, 2),
            "detected": detected_idx is not None,
            "detection_delay_h": None if delay_h is None else round(delay_h, 2),
            "water_lost_m3": round(water, 1),
            "max_leak_cmh": round(float(leak_flow_ev.max()), 2),
            "extra_water_if_detected_later": extra,
            "localization_probes": locs,
        })

    # --- false alarms on normal periods ---
    normal_alarms = alarms & (d["leak_label"] == 0)
    false_alarm_episodes = _episode_count(normal_alarms)

    supplied = float((d["flow_in"][:, 0] * STEP_H).sum())
    total_leaked = float((d["leak_flow"] * STEP_H).sum())

    # --- pressure drop per node during leaks ---
    pr = d["pressure"]
    drop = (pr[d["leak_label"] == 0].mean(0) - pr[d["leak_label"] == 1].mean(0))

    report = {
        "disclaimer": "Simulated replay of 3 known events (EPANET/WNTR). "
                      "Not a performance estimate, not real-world validation.",
        "sensor_config": sensor_name,
        "detector": {
            "statistic": "L2 norm of flow residual over flow sensors",
            "threshold": round(thr, 3),
            "false_alarm_target_per_week": 1.0,
            "false_alarm_achieved_per_week": round(far, 3),
            "false_alarm_episodes_on_normal": false_alarm_episodes,
        },
        "water_budget": {
            "supplied_m3": round(supplied, 1),
            "leaked_m3": round(total_leaked, 1),
            "leaked_pct": round(100 * total_leaked / supplied, 2),
        },
        "pressure_drop_during_leak_m": {
            NODE_ORDER[i]: round(float(drop[i]), 2) for i in range(len(NODE_ORDER))
        },
        "events": ev_reports,
    }
    _figure(time, d, alarms, events, ds.graph.pipe_ids)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    # Per-timestamp artifact for the dashboard (no torch needed at runtime).
    np.savez_compressed(
        OUT_TS, time=d["time"], stat=stat, threshold=thr, alarms=alarms,
        pipe_probs=pipe_probs.astype(np.float32), ranked=ranked.astype(np.int16),
        pipe_ids=np.array(ds.graph.pipe_ids),
    )
    return report


def _softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def _figure(time, d, alarms, events, pipe_ids):
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True,
                           height_ratios=[3, 1])
    ax[0].plot(time, d["flow_in"][:, 0], lw=0.7, color="steelblue",
               label="N1 inflow (m3/h)")
    for (si, ei, p) in events:
        ax[0].axvspan(time[si], time[ei], color="red", alpha=0.15)
        ax[0].text(time[si], ax[0].get_ylim()[1] * 0.95, pipe_ids[p],
                   fontsize=8, color="darkred")
    ax[0].set_ylabel("N1 inflow (m3/h)")
    ax[0].legend(loc="upper right")
    ax[0].set_title("Simulated replay -- N1 inflow, leak periods shaded, alarms below")

    al = alarms.astype(int)
    ax[1].fill_between(time, 0, al, step="pre", color="crimson", alpha=0.7)
    ax[1].set_yticks([0, 1], ["ok", "ALARM"])
    ax[1].set_ylabel("detector")
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=130)


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sensors", default="full")
    args = ap.parse_args()
    r = run_replay(args.sensors)

    print(r["disclaimer"], "\n")
    det = r["detector"]
    print(f"detector FAR target 1/week -> achieved {det['false_alarm_achieved_per_week']}/week "
          f"({det['false_alarm_episodes_on_normal']} false-alarm episodes), thr={det['threshold']}")
    print(f"water: leaked {r['water_budget']['leaked_m3']} of "
          f"{r['water_budget']['supplied_m3']} m3 ({r['water_budget']['leaked_pct']}%)\n")
    for e in r["events"]:
        print(f"{e['pipe']} {e['start']} -> {e['end']}  dur {e['duration_h']}h")
        print(f"   detected={e['detected']}  delay={e['detection_delay_h']}h  "
              f"water_lost={e['water_lost_m3']} m3  (max {e['max_leak_cmh']} m3/h)")
        if e["localization_probes"]:
            p0 = e["localization_probes"][0]
            print(f"   first-alarm localize top3={p0['top3_pipes']} "
                  f"correct_top1={p0['correct_top1']}")
        print(f"   extra water if detected later: {e['extra_water_if_detected_later']}")
    print(f"\nwrote {OUT_JSON} and {OUT_FIG}")


if __name__ == "__main__":
    main()
