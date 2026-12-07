"""Static graph for the 10-node network, shared by every model (addendum v3.1).

The graph node set is the 10 junctions N1..N10 plus the reservoir R1 (so that
pipe P1 = R1-N1 has both endpoints in the graph and can be scored like any
other pipe). Pipes P1..P12 are the edges; leaks are classified at the EDGE
level (12 pipe classes + a no-leak class).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np

from pignn.data.load_xlsx import NODE_ORDER, N_PIPES

# Default (10-node) constants, kept for back-compat. Sizes for an arbitrary
# network come from the Graph object returned by build_graph() instead.
GRAPH_NODES = NODE_ORDER + ["R1"]
N_GRAPH_NODES = len(GRAPH_NODES)
RESERVOIR_IDX = N_GRAPH_NODES - 1

NO_LEAK_CLASS = N_PIPES  # label 12 for the 10-node network
NUM_CLASSES = N_PIPES + 1


@dataclass
class Graph:
    node_index: dict[str, int]          # node id -> 0..n_graph_nodes-1
    edge_index: np.ndarray              # [2, 2*n_pipes] directed (both ways)
    pipe_endpoints: np.ndarray          # [n_pipes, 2] graph-node indices
    pipe_ids: list[str]                 # pipe ids in index order
    elevation: np.ndarray               # [n_graph_nodes]
    base_demand: np.ndarray             # [n_graph_nodes]
    degree: np.ndarray                  # [n_graph_nodes]
    coords: np.ndarray                  # [n_graph_nodes, 2]
    pipe_length: np.ndarray             # [n_pipes]
    pipe_midpoint: np.ndarray           # [n_pipes, 2]
    graph_nodes: list[str]              # node ids incl. reservoir, in order
    _nx: nx.Graph                       # junction+reservoir graph, len-weighted

    @property
    def n_pipes(self) -> int:
        return len(self.pipe_ids)

    @property
    def n_graph_nodes(self) -> int:
        return len(self.graph_nodes)

    @property
    def no_leak_class(self) -> int:
        return self.n_pipes

    @property
    def num_classes(self) -> int:
        return self.n_pipes + 1

    def pipe_distance_matrix(self) -> np.ndarray:
        """[12,12] metres between pipe midpoints along the pipe graph.

        distance(A,B) = min over endpoints of (halfA + shortest-path + halfB),
        0 on the diagonal. Used for localization error in metres.
        """
        sp = dict(nx.all_pairs_dijkstra_path_length(self._nx, weight="length"))
        n = self.n_pipes
        D = np.zeros((n, n))
        for a in range(n):
            ua, va = self.pipe_ids_endpoints_names(a)
            ha = self.pipe_length[a] / 2
            for b in range(n):
                if a == b:
                    continue
                ub, vb = self.pipe_ids_endpoints_names(b)
                hb = self.pipe_length[b] / 2
                best = min(
                    sp[x][y] for x in (ua, va) for y in (ub, vb)
                )
                D[a, b] = ha + best + hb
        return D

    def pipe_ids_endpoints_names(self, pipe_idx: int) -> tuple[str, str]:
        i, j = self.pipe_endpoints[pipe_idx]
        return self.graph_nodes[i], self.graph_nodes[j]


def build_graph(network_json: Path) -> Graph:
    net = json.loads(Path(network_json).read_text())
    # Graph nodes = junctions (file order) then the reservoir.
    graph_nodes = [n["id"] for n in net["nodes"]] + [net["reservoir"]["id"]]
    n_graph = len(graph_nodes)
    node_index = {nid: k for k, nid in enumerate(graph_nodes)}

    elevation = np.zeros(n_graph, np.float32)
    base_demand = np.zeros(n_graph, np.float32)
    coords = np.zeros((n_graph, 2), np.float32)
    for n in net["nodes"]:
        k = node_index[n["id"]]
        elevation[k] = n["elevation"]
        base_demand[k] = n["base_demand"]
        coords[k] = (n["x"], n["y"])
    res = net["reservoir"]
    k = node_index[res["id"]]
    elevation[k] = res["head"]
    coords[k] = (res["x"], res["y"])

    pipes = sorted(net["pipes"], key=lambda p: p["index"])
    pipe_ids = [p["id"] for p in pipes]
    pipe_endpoints = np.array(
        [[node_index[p["from"]], node_index[p["to"]]] for p in pipes]
    )
    pipe_length = np.array([p["length"] for p in pipes], np.float32)
    pipe_midpoint = np.stack([
        (coords[i] + coords[j]) / 2 for i, j in pipe_endpoints
    ]).astype(np.float32)

    # Directed edges both ways for message passing.
    src = np.concatenate([pipe_endpoints[:, 0], pipe_endpoints[:, 1]])
    dst = np.concatenate([pipe_endpoints[:, 1], pipe_endpoints[:, 0]])
    edge_index = np.stack([src, dst])

    degree = np.zeros(n_graph, np.float32)
    for i, j in pipe_endpoints:
        degree[i] += 1
        degree[j] += 1

    g = nx.Graph()
    g.add_nodes_from(graph_nodes)
    for p in pipes:
        g.add_edge(p["from"], p["to"], length=float(p["length"]))

    return Graph(
        node_index=node_index, edge_index=edge_index,
        pipe_endpoints=pipe_endpoints, pipe_ids=pipe_ids,
        elevation=elevation, base_demand=base_demand, degree=degree,
        coords=coords, pipe_length=pipe_length, pipe_midpoint=pipe_midpoint,
        graph_nodes=graph_nodes, _nx=g,
    )


def sensor_masks(graph: Graph, sensor_cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """(pressure_mask, flow_mask) of 0/1 over graph nodes for one config."""
    p = np.zeros(graph.n_graph_nodes, np.float32)
    f = np.zeros(graph.n_graph_nodes, np.float32)
    for nid in sensor_cfg.get("pressure", []):
        p[graph.node_index[nid]] = 1.0
    for nid in sensor_cfg.get("flow", []):
        f[graph.node_index[nid]] = 1.0
    return p, f


def distance_to_nearest_pressure_sensor(graph: Graph,
                                        pressure_mask: np.ndarray) -> np.ndarray:
    """Hop distance from each node to the nearest pressure sensor.

    If no pressure sensors exist, returns zeros (feature carries no info then).
    """
    gn = graph.graph_nodes
    sensors = [gn[k] for k in range(graph.n_graph_nodes) if pressure_mask[k] > 0]
    if not sensors:
        return np.zeros(graph.n_graph_nodes, np.float32)
    hops = np.zeros(graph.n_graph_nodes, np.float32)
    lengths = dict(nx.all_pairs_shortest_path_length(graph._nx))
    for k, nid in enumerate(gn):
        hops[k] = min(lengths[nid][s] for s in sensors)
    return hops
