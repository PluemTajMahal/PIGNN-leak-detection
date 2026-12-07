"""Stage D1: build the illustrative "Flunex City" pipe network from OSM streets.

Coarsens the downloaded street graph to ~30-60 junctions, lays a pipe along
each remaining street (length = real street length), assigns diameters by road
class, puts one reservoir at the edge, sets base demand per junction in
proportion to the nearby building count (a proxy), places sensors by k-center,
writes an EPANET model, checks it solves, and saves:

  * data/processed/city_network.json   (same schema as the 10-node network)
  * configs/data_city.yaml             (scenario-generator config)
  * configs/sensors_city.yaml          (deployed / full / flow_only / pressure_only)

Illustrative only -- NOT a water utility's pipes. Elevation is flat (no DEM
download approved); stated in the output.

    python -m pignn.city.build_city
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
import wntr
import yaml

CFG = Path("configs/city.yaml")
MAP = Path("data/map")
OUT_NET = Path("data/processed/city_network.json")
DATA_CFG = Path("configs/data_city.yaml")
SENSORS_CFG = Path("configs/sensors_city.yaml")

MAIN_ROADS = {"motorway", "trunk", "primary", "secondary"}


def _haversine_m(a, b):
    R = 6371000.0
    lat1, lng1, lat2, lng2 = map(math.radians, [a[1], a[0], b[1], b[0]])
    dlat, dlng = lat2 - lat1, lng2 - lng1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


def _load_street_graph():
    import geopandas as gpd
    nodes = gpd.read_file(MAP / "street_nodes.geojson")
    edges = gpd.read_file(MAP / "streets.geojson")

    G = nx.Graph()
    for _, r in nodes.iterrows():
        osmid = int(r["osmid"]) if "osmid" in r else int(r.name)
        G.add_node(osmid, x=float(r.geometry.x), y=float(r.geometry.y))
    for _, r in edges.iterrows():
        u, v = int(r["u"]), int(r["v"])
        if u == v or u not in G or v not in G:
            continue
        length = float(r.get("length") or 0.0)
        if length <= 0:
            length = _haversine_m((G.nodes[u]["x"], G.nodes[u]["y"]),
                                  (G.nodes[v]["x"], G.nodes[v]["y"]))
        hw = r.get("highway") or ""
        hw = hw.split(";")[0] if isinstance(hw, str) else ""
        if G.has_edge(u, v):
            if length < G[u][v]["length"]:
                G[u][v].update(length=length, highway=hw)
        else:
            G.add_edge(u, v, length=length, highway=hw)
    # largest connected component
    cc = max(nx.connected_components(G), key=len)
    return G.subgraph(cc).copy()


def _coarsen(G: nx.Graph, target_max: int) -> nx.Graph:
    """Greedily contract the shortest edge until <= target_max nodes."""
    G = G.copy()
    while G.number_of_nodes() > target_max:
        u, v, _ = min(G.edges(data=True), key=lambda e: e[2]["length"])
        # merge v into u; u keeps the midpoint coordinate
        ux, uy = G.nodes[u]["x"], G.nodes[u]["y"]
        vx, vy = G.nodes[v]["x"], G.nodes[v]["y"]
        G.nodes[u]["x"], G.nodes[u]["y"] = (ux + vx) / 2, (uy + vy) / 2
        for w, data in list(G[v].items()):
            if w == u:
                continue
            if G.has_edge(u, w):
                if data["length"] < G[u][w]["length"]:
                    G[u][w].update(data)
            else:
                G.add_edge(u, w, **data)
        G.remove_node(v)
    return G


def _kcenter(dist: dict, nodes: list, k: int, start) -> list:
    chosen = [start]
    while len(chosen) < k:
        best, bestd = None, -1
        for n in nodes:
            d = min(dist[n][c] for c in chosen)
            if d > bestd:
                best, bestd = n, d
        chosen.append(best)
    return chosen


def build():
    cfg = yaml.safe_load(CFG.read_text())
    tgt_min, tgt_max = cfg["network"]["target_junctions"]
    C = cfg["network"]["roughness_C"]
    d_def = cfg["network"]["default_diameter_mm"]
    d_main = cfg["network"]["main_road_diameter_mm"]

    G = _load_street_graph()
    print(f"street graph (largest CC): {G.number_of_nodes()} nodes, "
          f"{G.number_of_edges()} edges")
    G = _coarsen(G, tgt_max)
    print(f"coarsened to {G.number_of_nodes()} junctions, "
          f"{G.number_of_edges()} pipes")
    if not (tgt_min <= G.number_of_nodes() <= tgt_max):
        print(f"  note: junction count outside target {tgt_min}-{tgt_max}")

    # relabel J1..Jn
    order = list(G.nodes())
    jname = {osmid: f"J{i+1}" for i, osmid in enumerate(order)}

    # reservoir at the network edge: westernmost junction
    west = min(order, key=lambda n: G.nodes[n]["x"])

    # building demand proxy: nearest junction gets the building's weight
    import geopandas as gpd
    bld_path = MAP / "buildings.geojson"
    counts = {n: 0 for n in order}
    if bld_path.exists():
        bld = gpd.read_file(bld_path)
        cent = bld.geometry.representative_point()
        jx = np.array([G.nodes[n]["x"] for n in order])
        jy = np.array([G.nodes[n]["y"] for n in order])
        for pt in cent:
            d2 = (jx - pt.x) ** 2 + (jy - pt.y) ** 2
            counts[order[int(d2.argmin())]] += 1
    total_bld = sum(counts.values()) or len(order)
    # scale so mean junction demand ~ 2.5 m3/h (comparable to the 10-node net)
    total_demand = 2.5 * len(order)

    nodes_json = []
    for n in order:
        if n == west:
            continue  # reservoir attaches here; still a junction too
        bd = total_demand * counts[n] / total_bld
        nodes_json.append({
            "id": jname[n], "x": G.nodes[n]["x"], "y": G.nodes[n]["y"],
            "elevation": 0.0, "base_demand": round(bd, 4),
        })
    # the west junction is kept as a junction as well (demand from its buildings)
    bd_west = total_demand * counts[west] / total_bld
    nodes_json.append({
        "id": jname[west], "x": G.nodes[west]["x"], "y": G.nodes[west]["y"],
        "elevation": 0.0, "base_demand": round(bd_west, 4),
    })

    pipes_json = []
    for idx, (u, v, data) in enumerate(G.edges(data=True)):
        dia = d_main if (data.get("highway") in MAIN_ROADS) else d_def
        pipes_json.append({
            "index": idx, "id": f"CP{idx+1}",
            "from": jname[u], "to": jname[v],
            "length": round(float(data["length"]), 2),
            "diameter": float(dia), "C": float(C),
        })
    # reservoir + feeder pipe into the west junction
    res_id = "R0"
    feeder_idx = len(pipes_json)
    pipes_json.append({
        "index": feeder_idx, "id": f"CP{feeder_idx+1}",
        "from": res_id, "to": jname[west],
        "length": 50.0, "diameter": float(d_main), "C": float(C),
    })
    reservoir = {"id": res_id, "head": 55.0,
                 "x": G.nodes[west]["x"] - 0.0008, "y": G.nodes[west]["y"]}

    network = {"nodes": nodes_json, "pipes": pipes_json, "reservoir": reservoir,
               "meta": {"illustrative": True,
                        "note": "Pipe network laid on real OSM streets; NOT a "
                                "utility's pipes. Flat elevation (no DEM).",
                        "area": cfg["area"]["name"]}}
    OUT_NET.parent.mkdir(parents=True, exist_ok=True)
    OUT_NET.write_text(json.dumps(network, ensure_ascii=False))
    print(f"wrote {OUT_NET}: {len(nodes_json)} junctions, {len(pipes_json)} pipes")

    # --- verify it solves ---
    from pignn.sim.build_network import build_base, configure_snapshot
    wn, _ = build_base(OUT_NET)
    configure_snapshot(wn, 1.0)
    res = wntr.sim.EpanetSimulator(wn).run_sim()
    p = res.node["pressure"][[n["id"] for n in nodes_json]].to_numpy()
    print(f"normal-demand pressure range: {p.min():.1f} .. {p.max():.1f} m "
          f"(mean {p.mean():.1f})")

    # --- sensors by k-center on the pipe graph ---
    PG = nx.Graph()
    for p_ in pipes_json:
        PG.add_edge(p_["from"], p_["to"], length=p_["length"])
    dist = dict(nx.all_pairs_dijkstra_path_length(PG, weight="length"))
    junction_ids = [n["id"] for n in nodes_json]
    start = max(junction_ids, key=lambda n: dist[res_id][n])
    n_press = cfg["network"]["sensors"]["pressure"]
    press = _kcenter(dist, junction_ids, n_press, start)
    sensors = {
        "deployed": {"pressure": press, "flow": [jname[west]]},
        "full": {"pressure": junction_ids, "flow": junction_ids},
        "flow_only": {"pressure": [], "flow": junction_ids},
        "pressure_only": {"pressure": junction_ids, "flow": []},
    }
    SENSORS_CFG.write_text(yaml.safe_dump(sensors, sort_keys=False))
    print(f"wrote {SENSORS_CFG}: deployed = {n_press} pressure + 1 flow @ {jname[west]}")

    # --- generator config for the city ---
    data_cfg = {
        "seed": 1337, "n_scenarios": 4000, "no_leak_share": 0.15,
        "network_json": str(OUT_NET),
        "pattern_json": "data/processed/demand_pattern.json",
        "out": "data/processed/scenarios_city.npz",
        "leak": {"cd": 0.75, "hole_dia_mm": [3.0, 12.0],
                 "gradual_severity": [0.2, 1.0], "gradual_share": 0.5},
        "demand": {"node_jitter_std": 0.05, "weekend_prob": 0.2857},
        "noise": {"pressure_random_std_m": 0.1, "pressure_sensor_bias_m": 0.1,
                  "flow_rel_std": 0.01},
        "split": {"fractions": [0.70, 0.15, 0.15],
                  "unseen_pipes": [int(len(pipes_json) * 0.3),
                                   int(len(pipes_json) * 0.6)]},
    }
    DATA_CFG.write_text(yaml.safe_dump(data_cfg, sort_keys=False))
    print(f"wrote {DATA_CFG}: {data_cfg['n_scenarios']} scenarios planned")


if __name__ == "__main__":
    build()
