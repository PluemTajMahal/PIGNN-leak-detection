"""Train and evaluate one model x sensor-config x seed, append to results.json.

Results keys follow addendum v3.1 section 7: network, sensor_config, leak_level,
plus model and seed. Localization is at the pipe level ("leak_level": "pipe").

Examples:
    python -m pignn.train --model pignn --sensors full --seeds 3
    python -m pignn.train --all          # every model x config x 3 seeds
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from pignn.features import build_dataset
from pignn.metrics import evaluate, confusion
from pignn.models.nets import FingerprintClassifier, GNN, MLP

RESULTS = Path("outputs/results.json")
SCN = Path("data/processed/scenarios_tenode.npz")
NET = Path("data/processed/network.json")
SENSORS_YAML = Path("configs/sensors.yaml")
DATA_YAML = Path("configs/data_tenode.yaml")


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)


def _split_tensors(ds, which):
    m = ds.split == which
    return (torch.tensor(ds.node_feat[m]),
            torch.tensor(ds.sensor_vec[m]),
            torch.tensor(ds.y[m]))


def train_torch(model, ds, epochs=120, lr=1e-3, pignn_lambda=0.0, device="cpu"):
    model.to(device)
    Xtr, Str, ytr = _split_tensors(ds, 0)
    Xva, Sva, yva = _split_tensors(ds, 1)
    Xtr, Str, ytr = Xtr.to(device), Str.to(device), ytr.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    best_state, best_va = None, -1
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        if getattr(model, "deep_supervision", False):
            logits, per_layer = model.forward_layers(Xtr, Str)
            loss = F.cross_entropy(logits, ytr)
            # deep supervision: each layer's head also learns to predict, so the
            # per-layer beliefs we visualise are real and get sharper by depth.
            for d, lz in enumerate(per_layer):
                loss = loss + 0.3 * (d + 1) / len(per_layer) * F.cross_entropy(lz, ytr)
        else:
            logits = model(Xtr, Str)
            loss = F.cross_entropy(logits, ytr)
        if pignn_lambda > 0 and hasattr(model, "fingerprint_logits"):
            # Physics-consistency: pull the pipe distribution toward the
            # fingerprint correlation prior (leak rows only).
            leak = ytr < logits.shape[1] - 1
            if leak.any():
                prior = F.softmax(model.fingerprint_logits(Str[leak]), dim=1)
                logp = F.log_softmax(logits[leak][:, :prior.shape[1]], dim=1)
                loss = loss + pignn_lambda * F.kl_div(logp, prior,
                                                      reduction="batchmean")
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            va = (model(Xva.to(device), Sva.to(device)).argmax(1).cpu()
                  == yva).float().mean().item()
        if va > best_va:
            best_va, best_state = va, {k: v.detach().clone()
                                       for k, v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)
    return model


def _logits_for(model, ds, mask, device="cpu"):
    if isinstance(model, FingerprintClassifier):
        return model.predict_logits(ds.sensor_vec[mask])
    model.eval()
    with torch.no_grad():
        X = torch.tensor(ds.node_feat[mask]).to(device)
        S = torch.tensor(ds.sensor_vec[mask]).to(device)
        return model(X, S).cpu().numpy()


def _fit(model_name, ds, device, epochs=120):
    if model_name == "fingerprint":
        return FingerprintClassifier(ds.K).fit_threshold(
            ds.sensor_vec[ds.split == 0], ds.y[ds.split == 0])
    if model_name == "mlp":
        return train_torch(MLP(ds.n_channels, ds.graph.num_classes), ds,
                           epochs=epochs, device=device)
    if model_name == "gnn":
        return train_torch(GNN(ds.node_feat.shape[-1], ds.graph, use_K=False),
                           ds, epochs=epochs, device=device)
    if model_name == "pignn":
        return train_torch(GNN(ds.node_feat.shape[-1], ds.graph,
                               use_K=True, K=ds.K), ds,
                           epochs=epochs, pignn_lambda=0.5, device=device)
    raise ValueError(model_name)


def run_one(model_name, sensor_name, sensor_cfg, seed, unseen_pipes,
            scn=SCN, net=NET, network_name="tenode", device="cpu",
            epochs=120) -> dict:
    set_seed(seed)
    ds = build_dataset(scn, net, sensor_cfg)
    dist = ds.graph.pipe_distance_matrix()

    model = _fit(model_name, ds, device, epochs)
    test_mask = ds.split == 2
    res_test = evaluate(_logits_for(model, ds, test_mask, device),
                        ds.y[test_mask], ds.hole_dia[test_mask], dist)

    # Unseen-pipe diagnostic: retrain with those pipes held out of training,
    # then test only on them (a true generalization-to-new-pipe test).
    set_seed(seed)
    ds_u = build_dataset(scn, net, sensor_cfg, holdout_pipes=unseen_pipes)
    model_u = _fit(model_name, ds_u, device, epochs)
    um = ds_u.split == 3
    res_unseen = evaluate(_logits_for(model_u, ds_u, um, device),
                          ds_u.y[um], ds_u.hole_dia[um], dist)

    return {
        "network": network_name,
        "sensor_config": sensor_name,
        "leak_level": "pipe",
        "model": model_name,
        "seed": seed,
        "n_channels": ds.n_channels,
        "test": res_test,
        "unseen_pipe": {"top1": res_unseen["top1"],
                        "top3": res_unseen["top3"],
                        "localization_m": res_unseen["localization_m"]},
    }


def append_results(rows: list[dict]):
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(RESULTS.read_text()) if RESULTS.exists() else []
    existing.extend(rows)
    RESULTS.write_text(json.dumps(existing, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="pignn",
                    choices=["fingerprint", "mlp", "gnn", "pignn"])
    ap.add_argument("--sensors", default=None)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--all", action="store_true",
                    help="every model x sensor config x --seeds seeds")
    ap.add_argument("--network", default="tenode", choices=["tenode", "city"])
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--configs", default=None,
                    help="comma-separated sensor configs (default: all)")
    args = ap.parse_args()

    if args.network == "city":
        scn = Path("data/processed/scenarios_city.npz")
        net = Path("data/processed/city_network.json")
        sensors_yaml, data_yaml = Path("configs/sensors_city.yaml"), Path("configs/data_city.yaml")
        default_sensors = "deployed"
    else:
        scn, net = SCN, NET
        sensors_yaml, data_yaml = SENSORS_YAML, DATA_YAML
        default_sensors = "full"

    sensors = yaml.safe_load(sensors_yaml.read_text())
    unseen_pipes = yaml.safe_load(data_yaml.read_text())["split"]["unseen_pipes"]
    rows = []
    if args.all:
        models = ["fingerprint", "mlp", "gnn", "pignn"]
        names = list(sensors)
    else:
        models = [args.model]
        names = [args.sensors or default_sensors]
    if args.configs:
        names = [c.strip() for c in args.configs.split(",")]

    for sname in names:
        for mname in models:
            for seed in range(args.seeds):
                r = run_one(mname, sname, sensors[sname], seed, unseen_pipes,
                            scn=scn, net=net, network_name=args.network,
                            epochs=args.epochs)
                rows.append(r)
                lz = r["test"]["localization_m"]
                print(f"[{sname:13s} {mname:11s} s{seed}] "
                      f"top1={r['test']['top1']:.3f} top3={r['test']['top3']:.3f} "
                      f"loc_med={lz['median']}m unseen_top1={r['unseen_pipe']['top1']:.3f}")
    append_results(rows)
    print(f"\nappended {len(rows)} rows to {RESULTS}")


if __name__ == "__main__":
    main()
