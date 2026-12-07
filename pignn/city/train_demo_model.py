"""Train the demo localizer on the city network and save a checkpoint.

The demo uses a GNN on the ``full`` sensor config with **deep supervision**:
each message-passing layer has its own read-out head, so the per-layer beliefs
shown in the "watch the AI think" scene are real trained predictions, not
decoration (addendum v3.2 section 5). We also train a plain GNN and report
whether deep supervision hurt the final accuracy; if it does, the demo can fall
back to showing reach only.

Saves outputs/city_model.pt with weights + the standardisation the server needs.

    python -m pignn.city.train_demo_model
"""

from __future__ import annotations

from pathlib import Path

import torch
import yaml

from pignn.features import build_dataset
from pignn.metrics import evaluate
from pignn.models.nets import GNN
from pignn.train import _logits_for, set_seed, train_torch

SCN = Path("data/processed/scenarios_city.npz")
NET = Path("data/processed/city_network.json")
SENSORS = Path("configs/sensors_city.yaml")
OUT = Path("outputs/city_model.pt")


def _eval(model, ds):
    m = ds.split == 2
    return evaluate(_logits_for(model, ds, m, "cpu"),
                    ds.y[m], ds.hole_dia[m], ds.graph.pipe_distance_matrix())


def main(sensor_name: str = "full", seed: int = 0, epochs: int = 120):
    sensor_cfg = yaml.safe_load(SENSORS.read_text())[sensor_name]
    ds = build_dataset(SCN, NET, sensor_cfg)
    nf = ds.node_feat.shape[-1]

    # deep-supervision model (used by the demo)
    set_seed(seed)
    model = train_torch(GNN(nf, ds.graph, deep_supervision=True), ds,
                        epochs=epochs)
    rep = _eval(model, ds)

    # plain baseline for the honesty comparison
    set_seed(seed)
    plain = train_torch(GNN(nf, ds.graph, deep_supervision=False), ds,
                        epochs=epochs)
    rep_plain = _eval(plain, ds)

    torch.save({
        "state_dict": model.state_dict(),
        "deep_supervision": True,
        "layers": 3,
        "sensor_name": sensor_name,
        "sensor_cfg": sensor_cfg,
        "n_node_feats": nf,
        "sigma_p": ds.sigma_p,
        "sigma_f": ds.sigma_f,
        "sensor_channels": ds.sensor_channels,
        "test_report": rep,
        "plain_gnn_report": {"top1": rep_plain["top1"], "top3": rep_plain["top3"]},
    }, OUT)
    print(f"wrote {OUT}")
    print(f"deep-supervision GNN  test: top1={rep['top1']} top3={rep['top3']} "
          f"loc_median={rep['localization_m']['median']}m")
    print(f"plain GNN             test: top1={rep_plain['top1']} top3={rep_plain['top3']}")
    delta = rep["top1"] - rep_plain["top1"]
    print(f"deep-supervision effect on top-1: {delta:+.3f} "
          f"({'ok, keep aux heads' if delta >= -0.02 else 'hurts — fall back to reach only'})")


if __name__ == "__main__":
    main()
