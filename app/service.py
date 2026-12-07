"""Backend service for the Flunex demo (addendum v3.2).

Loads the city network, the trained GNN checkpoint and the scenario bank, and
answers the four demo questions: what the network looks like, simulate a leak,
localize a leak, and stress-test. Everything runs locally and offline; the only
numbers produced come from the simulator or the model at call time.

Illustrative pipe network on real OSM streets — NOT a water utility's pipes.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import networkx as nx
import numpy as np
import torch

from pignn.data.generate_scenarios import run_snapshot
from pignn.features import assemble_features
from pignn.graph import build_graph
from pignn.models.nets import GNN

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
MAP = ROOT / "data" / "map"
OUT = ROOT / "outputs"


def _softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


class LeakService:
    def __init__(self):
        self.network_json = PROC / "city_network.json"
        self.net = json.loads(self.network_json.read_text())
        self.graph = build_graph(self.network_json)
        self.pattern = json.loads((PROC / "demand_pattern.json").read_text())
        self.node_order = [n["id"] for n in self.net["nodes"]]
        self.nj = len(self.node_order)

        ckpt = torch.load(OUT / "city_model.pt", map_location="cpu", weights_only=True)
        self.sensor_cfg = ckpt["sensor_cfg"]
        self.sigma_p = ckpt["sigma_p"]
        self.sigma_f = ckpt["sigma_f"]
        self.deep = bool(ckpt.get("deep_supervision", False))
        self.n_layers = int(ckpt.get("layers", 3))
        self.model = GNN(ckpt["n_node_feats"], self.graph, use_K=False,
                         hidden=int(ckpt.get("hidden", 64)),
                         layers=self.n_layers,
                         deep_supervision=self.deep,
                         dropout=float(ckpt.get("dropout", 0.0)),
                         batch_norm=bool(ckpt.get("batch_norm", False)))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.test_report = ckpt["test_report"]

        from pignn.graph import sensor_masks
        self.pmask, self.fmask = sensor_masks(self.graph, self.sensor_cfg)

        bank = np.load(PROC / "scenarios_city.npz", allow_pickle=True)
        self.bank = {k: bank[k] for k in bank.files}
        self.dist = self.graph.pipe_distance_matrix()
        self.pipe_ids = self.graph.pipe_ids
        self.n_pipes = self.graph.n_pipes
        self.model_config = {
            "hidden": int(ckpt.get("hidden", 64)),
            "layers": self.n_layers,
            "dropout": float(ckpt.get("dropout", 0.0)),
            "batch_norm": bool(ckpt.get("batch_norm", False)),
            "deep_supervision": self.deep,
        }
        self.split_counts = {
            name: int((self.bank["split"] == split).sum())
            for name, split in (("train", 0), ("validation", 1), ("test", 2))
        }
        self.test_leak_count = int(((self.bank["split"] == 2) &
                                    (self.bank["y_pipe"] >= 0)).sum())
        self.street_lines = self._street_lines()

    # ---- static network ---------------------------------------------------- #
    def network_payload(self) -> dict:
        xy = {n["id"]: (n["x"], n["y"]) for n in self.net["nodes"]}
        xy[self.net["reservoir"]["id"]] = (self.net["reservoir"]["x"],
                                           self.net["reservoir"]["y"])
        pipes = [{
            "id": p["id"], "index": p["index"], "from": p["from"], "to": p["to"],
            "length_m": p["length"], "diameter_mm": p["diameter"],
            "path": [list(xy[p["from"]]), list(xy[p["to"]])],
        } for p in sorted(self.net["pipes"], key=lambda p: p["index"])]
        nodes = [{"id": n["id"], "lng": n["x"], "lat": n["y"],
                  "base_demand": n["base_demand"]} for n in self.net["nodes"]]
        return {
            "meta": {
                "area": self.net.get("meta", {}).get("area", ""),
                "label": "Illustrative pipe network laid on real streets. "
                         "Not the water utility's pipes. Simulated data "
                         "(EPANET/WNTR).",
                "attribution": "© OpenStreetMap contributors",
                "model": "PIGNN demo · GNN (edge-level pipe localizer)",
                "test_report": self.test_report,
                "model_config": self.model_config,
                "scenario_count": int(len(self.bank["split"])),
                "scenario_source": "EPANET/WNTR",
                "scenario_splits": self.split_counts,
                "random_baseline": 1.0 / self.n_pipes,
                "stress_sample_count": min(100, self.test_leak_count),
            },
            "reservoir": {"id": self.net["reservoir"]["id"],
                          "lng": self.net["reservoir"]["x"],
                          "lat": self.net["reservoir"]["y"]},
            "nodes": nodes, "pipes": pipes,
            "sensors": {"pressure": self.sensor_cfg.get("pressure", []),
                        "flow": self.sensor_cfg.get("flow", [])},
            "streets": self.street_lines,
        }

    def _street_lines(self) -> list:
        """Bundled OSM street geometry used as the geographic map context."""
        path = MAP / "streets.geojson"
        if not path.exists():
            return []
        collection = json.loads(path.read_text())
        return [feature["geometry"]["coordinates"]
                for feature in collection.get("features", [])
                if feature.get("geometry", {}).get("type") == "LineString"]

    # ---- simulate a leak --------------------------------------------------- #
    def simulate_leak(self, pipe_id: str, hole_mm: float, mode: str,
                      time_of_day: int) -> dict:
        t0 = time.perf_counter()
        tod = int(time_of_day) % 96
        mult = np.full(self.nj, self.pattern["weekday"][tod], dtype=float)
        severity = 1.0 if mode == "burst" else 0.6
        leak = {"pipe_id": pipe_id, "hole_dia_mm": float(hole_mm),
                "severity": severity}
        p, f, leak_cmh = run_snapshot(self.network_json, mult, leak=leak)
        rng = np.random.default_rng()
        p = p + rng.uniform(-0.1, 0.1, self.nj) + rng.normal(0, 0.1, self.nj)
        f = f * (1.0 + rng.normal(0, 0.01, self.nj))
        return {
            "pressure": [round(float(x), 3) for x in p],
            "flow": [round(float(x), 3) for x in f],
            "node_order": self.node_order,
            "true_pipe": pipe_id,
            "leak_flow_cmh": round(float(leak_cmh), 3),
            "time_of_day": tod,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def baseline(self, tod: int, weekend: int = 0):
        return (self.bank["base_pressure"][weekend, tod],
                self.bank["base_flow"][weekend, tod])

    # ---- localize ---------------------------------------------------------- #
    def predict(self, pressure, flow, time_of_day: int,
                sensor_mask=None, true_pipe: str | None = None) -> dict:
        t0 = time.perf_counter()
        tod = int(time_of_day) % 96
        base_p, base_f = self.baseline(tod, 0)
        rp = (np.asarray(pressure, float) - base_p)[None, :]
        rf = (np.asarray(flow, float) - base_f)[None, :]

        pmask, fmask = self.pmask.copy(), self.fmask.copy()
        if sensor_mask is not None:
            keep = np.array([1.0 if self.node_order[i] in sensor_mask else 0.0
                             for i in range(self.nj)], float)
            pmask[:self.nj] *= keep
            fmask[:self.nj] *= keep

        node_feat, sensor_vec, _ = assemble_features(
            rp, rf, self.graph, pmask, fmask, self.sigma_p, self.sigma_f)
        with torch.no_grad():
            tf = torch.tensor(node_feat)
            tv = torch.tensor(sensor_vec)
            if self.deep:
                final, per_layer = self.model.forward_layers(tf, tv)
                logits = final.numpy()[0]
                layer_logits = [lz.numpy()[0] for lz in per_layer]
            else:
                logits = self.model(tf, tv).numpy()[0]
                layer_logits = []
        probs = _softmax(logits[:self.n_pipes])
        order = np.argsort(-probs)
        topk = [{"pipe": self.pipe_ids[int(i)], "index": int(i),
                 "prob": round(float(probs[i]), 4)} for i in order[:5]]

        thinking = self._thinking(layer_logits, pmask, fmask)
        fired = self._sensors_fired(rp[0], rf[0], pmask, fmask)

        # Search corridor area: pipe length times a stated inspection width.
        # This is an estimate, not a geographic union of potentially overlapping
        # inspection corridors.
        lengths = {p["id"]: p["length"] for p in self.net["pipes"]}
        total_len = float(sum(lengths.values()))
        top3_len = float(sum(lengths[self.pipe_ids[int(i)]] for i in order[:3]))
        inspection_width_m = 10.0

        out = {
            "pipe_probs": [round(float(x), 4) for x in probs],
            "pipe_ids": self.pipe_ids,
            "topk": topk,
            "noleak_prob": round(float(_softmax(logits)[self.n_pipes]), 4),
            "reach": self._reach(pmask, fmask),
            "thinking": thinking,
            "sensors_fired": fired,
            "flow_imbalance": self._flow_imbalance(rf[0], fmask),
            "search_area": {"inspection_width_m": inspection_width_m,
                            "total_m2": round(total_len * inspection_width_m, 1),
                            "top3_m2": round(top3_len * inspection_width_m, 1),
                            "total_pipe_m": round(total_len, 1),
                            "top3_pipe_m": round(top3_len, 1),
                            "reduction_x": round(total_len / max(top3_len, 1), 1)},
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
        if true_pipe is not None and true_pipe in self.pipe_ids:
            ti = self.pipe_ids.index(true_pipe)
            pred_i = int(order[0])
            out["error_m"] = round(float(self.dist[pred_i, ti]), 1)
            out["correct_top1"] = bool(pred_i == ti)
            out["correct_top3"] = bool(ti in order[:3])
        return out

    _CAPTIONS = [
        ("Sense", "Read the sensors that moved away from normal, and look only "
                  "at the pipes right next to them."),
        ("Spread", "Pass the signal one step further along the pipes and compare "
                   "the pattern across the neighbourhood."),
        ("Decide", "Combine all the evidence gathered across the grid and commit "
                   "to the most likely pipe."),
        ("Refine", "Recheck the leading candidates and produce the final pipe ranking."),
    ]

    def _sensors_fired(self, rp, rf, pmask, fmask) -> list:
        """Which sensors moved beyond their noise band, and how strongly.

        A real, intuitive first step for 'watch the AI think': the sensors that
        actually reacted to the leak light up. z = |residual| / noise floor
        (pressure ~0.14 m incl. bias; flow ~1% of the reading).
        """
        out = []
        for i in range(self.nj):
            nid = self.node_order[i]
            z = 0.0
            if pmask[i] > 0:
                z = max(z, abs(float(rp[i])) / 0.15)   # pressure noise ~0.15 m
            if fmask[i] > 0:
                z = max(z, abs(float(rf[i])) / 0.15)   # flow noise floor ~0.15 m3/h
            if z >= 1.0:
                out.append({"id": nid, "z": round(min(z / 6.0, 1.0), 3)})
        out.sort(key=lambda d: -d["z"])
        return out

    def _thinking(self, layer_logits, pmask, fmask) -> list:
        """Per-layer reasoning for the 'watch the AI think' scene: how far the
        signal has reached and how the belief sharpens, layer by layer. The
        beliefs are real deep-supervision outputs; reach is the true k-hop
        receptive field. Empty if the model has no per-layer heads.
        """
        if not layer_logits:
            return []
        sensed = [self.node_order[i] for i in range(self.nj)
                  if pmask[i] > 0 or fmask[i] > 0]
        hops = dict(nx.all_pairs_shortest_path_length(self.graph._nx))
        out = []
        for d, lz in enumerate(layer_logits):
            k = d + 1
            reached = [n for n in self.node_order
                       if any(hops[n].get(s, 99) <= k for s in sensed)]
            probs = _softmax(lz[:self.n_pipes])
            order = np.argsort(-probs)
            ent = float(-(probs * np.log(probs + 1e-9)).sum() / np.log(self.n_pipes))
            title, caption = self._CAPTIONS[min(d, len(self._CAPTIONS) - 1)]
            out.append({
                "layer": k,
                "title": title,
                "caption": caption,
                "reach_nodes": reached,
                "reach_count": len(reached),
                "pipe_probs": [round(float(x), 4) for x in probs],
                "top": [{"pipe": self.pipe_ids[int(i)],
                         "prob": round(float(probs[i]), 4)} for i in order[:3]],
                "confidence": round(float(probs[order[0]]), 4),
                "uncertainty": round(ent, 3),
            })
        return out

    def _reach(self, pmask, fmask) -> list:
        """Receptive field: nodes within k hops of a sensor with signal.

        This is a true quantity (the GNN's k-hop reach after layer k), used for
        the 'watch the AI think' animation.
        """
        sensed = [self.node_order[i] for i in range(self.nj)
                  if pmask[i] > 0 or fmask[i] > 0]
        hops = dict(nx.all_pairs_shortest_path_length(self.graph._nx))
        layers = []
        for k in range(1, self.n_layers + 1):
            reached = [n for n in self.node_order
                       if any(hops[n].get(s, 99) <= k for s in sensed)]
            layers.append({"layer": k, "nodes": reached})
        return layers

    def _flow_imbalance(self, rf, fmask) -> float:
        """Normalised net flow-residual at sensed nodes (a real consistency
        number shown as the 'physics check' meter)."""
        sensed = fmask[:self.nj] > 0
        if not sensed.any():
            return 0.0
        v = rf[sensed]
        return round(float(np.abs(v).mean() / (np.abs(rf).max() + 1e-6)), 3)

    # ---- stress test ------------------------------------------------------- #
    def stress_progress(self, n: int, seed: int | None = None):
        """Yield live cumulative results from random held-out leak scenarios."""
        rng = np.random.default_rng(seed)
        test_idx = np.where((self.bank["split"] == 2) &
                            (self.bank["y_pipe"] >= 0))[0]
        pick = rng.choice(test_idx, size=min(n, len(test_idx)), replace=False)

        trials, hit1, hit3, errs = [], 0, 0, []
        total = len(pick)
        for completed, k in enumerate(pick, start=1):
            tod = int(self.bank["tod"][k])
            base_p, base_f = self.baseline(tod, int(self.bank["is_weekend"][k]))
            rp = (self.bank["pressure"][k] - base_p)[None, :]
            rf = (self.bank["flow_in"][k] - base_f)[None, :]
            node_feat, sv, _ = assemble_features(
                rp, rf, self.graph, self.pmask, self.fmask,
                self.sigma_p, self.sigma_f)
            with torch.no_grad():
                logits = self.model(torch.tensor(node_feat),
                                    torch.tensor(sv)).numpy()[0]
            probs = _softmax(logits[:self.n_pipes])
            order = np.argsort(-probs)
            true = int(self.bank["y_pipe"][k])
            top1_ok = int(order[0] == true)
            top3_ok = int(true in order[:3])
            err = float(self.dist[order[0], true])
            hit1 += top1_ok
            hit3 += top3_ok
            errs.append(err)
            # pin location = midpoint of predicted pipe
            mp = self.graph.pipe_midpoint[order[0]]
            trials.append({"lng": float(mp[0]), "lat": float(mp[1]),
                           "hit1": bool(top1_ok), "hit3": bool(top3_ok),
                           "err_m": round(err, 1)})

            err_arr = np.asarray(errs)
            yield {
                "type": "progress",
                "completed": completed,
                "total": total,
                "top1": round(hit1 / completed, 3),
                "top3": round(hit3 / completed, 3),
                "median_err_m": round(float(np.median(err_arr)), 1),
                "mean_err_m": round(float(err_arr.mean()), 1),
                "within_100m": round(float((err_arr <= 100).mean()), 3),
                "within_250m": round(float((err_arr <= 250).mean()), 3),
                "trial": trials[-1],
            }

        err_arr = np.asarray(errs)
        m = len(pick)
        yield {
            "type": "complete",
            "n": int(m),
            "top1": round(hit1 / m, 3) if m else 0.0,
            "top3": round(hit3 / m, 3) if m else 0.0,
            "median_err_m": round(float(np.median(err_arr)), 1) if m else 0.0,
            "mean_err_m": round(float(err_arr.mean()), 1) if m else 0.0,
            "within_100m": round(float((err_arr <= 100).mean()), 3) if m else 0.0,
            "within_250m": round(float((err_arr <= 250).mean()), 3) if m else 0.0,
            "trials": trials,
        }

    def stress(self, n: int, seed: int | None = None) -> dict:
        result = {}
        for update in self.stress_progress(n, seed):
            if update["type"] == "complete":
                result = {key: value for key, value in update.items() if key != "type"}
        return result

