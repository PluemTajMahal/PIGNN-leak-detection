"""Best-effort city GNN: larger model, more data, improved training.

Improvements over the baseline (train_demo_model.py):
  • hidden 64→128, layers 3→4, BatchNorm + Dropout 0.15
  • 10 000 scenarios (up from 4 000) → ~7 700 training samples
  • 300 epochs, mini-batch 256, cosine LR with 20-epoch warmup
  • Label smoothing 0.10, gradient clipping 1.0
  • 3 seeds → save the seed with best validation accuracy

Saves outputs/city_model.pt in the same format as train_demo_model.py
so the demo backend loads it without any changes.

    python -m pignn.city.train_best_model
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from pignn.features import build_dataset
from pignn.metrics import evaluate
from pignn.models.nets import GNN
from pignn.train import _logits_for, set_seed

SCN     = Path("data/processed/scenarios_city.npz")
NET     = Path("data/processed/city_network.json")
SENSORS = Path("configs/sensors_city.yaml")
OUT     = Path("outputs/city_model.pt")

HIDDEN       = 128
LAYERS       = 4
DROPOUT      = 0.15
EPOCHS       = 300
LR           = 1e-3
WARMUP       = 20
BATCH_SIZE   = 256
GRAD_CLIP    = 1.0
LABEL_SMOOTH = 0.10
SEEDS        = [0, 1, 2]


def _split_tensors(ds, which):
    m = ds.split == which
    return (torch.tensor(ds.node_feat[m]),
            torch.tensor(ds.sensor_vec[m]),
            torch.tensor(ds.y[m]))


def train_one(model: GNN, ds, seed: int) -> tuple[GNN, float]:
    set_seed(seed)
    Xtr, Str, ytr = _split_tensors(ds, 0)
    Xva, Sva, yva = _split_tensors(ds, 1)

    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    def _lr_lambda(ep: int) -> float:
        if ep < WARMUP:
            return (ep + 1) / WARMUP
        progress = (ep - WARMUP) / max(1, EPOCHS - WARMUP)
        return max(0.01, 0.5 * (1 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    best_state, best_va = None, -1.0
    n_tr = len(ytr)
    t0 = time.time()

    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(n_tr)

        for start in range(0, n_tr, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            xb, sb, yb = Xtr[idx], Str[idx], ytr[idx]

            opt.zero_grad()
            logits, per_layer = model.forward_layers(xb, sb)
            loss = F.cross_entropy(logits, yb, label_smoothing=LABEL_SMOOTH)
            for d, lz in enumerate(per_layer):
                w = 0.3 * (d + 1) / len(per_layer)
                loss = loss + w * F.cross_entropy(lz, yb, label_smoothing=LABEL_SMOOTH)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()

        scheduler.step()

        model.eval()
        with torch.no_grad():
            va = (model(Xva, Sva).argmax(1) == yva).float().mean().item()
        if va > best_va:
            best_va = va
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if ep % 50 == 0 or ep == EPOCHS - 1:
            elapsed = time.time() - t0
            cur_lr = opt.param_groups[0]["lr"]
            print(f"  s{seed} ep {ep:3d}/{EPOCHS}: val_acc={va:.4f} "
                  f"lr={cur_lr:.2e} [{elapsed:.0f}s]")

    if best_state:
        model.load_state_dict(best_state)
    return model, best_va


def _eval(model: GNN, ds) -> dict:
    m = ds.split == 2
    return evaluate(_logits_for(model, ds, m, "cpu"),
                    ds.y[m], ds.hole_dia[m], ds.graph.pipe_distance_matrix())


def main(sensor_name: str = "full") -> None:
    sensor_cfg = yaml.safe_load(SENSORS.read_text())[sensor_name]
    ds = build_dataset(SCN, NET, sensor_cfg)
    nf = ds.node_feat.shape[-1]

    n_tr = int((ds.split == 0).sum())
    n_va = int((ds.split == 1).sum())
    n_te = int((ds.split == 2).sum())
    print(f"dataset : train={n_tr}  val={n_va}  test={n_te}  node_feats={nf}")
    print(f"model   : hidden={HIDDEN}  layers={LAYERS}  dropout={DROPOUT}  bn=True")
    print(f"training: epochs={EPOCHS}  batch={BATCH_SIZE}  warmup={WARMUP}  "
          f"smooth={LABEL_SMOOTH}  clip={GRAD_CLIP}")
    print()

    best_va, best_seed, best_model = -1.0, 0, None
    for seed in SEEDS:
        print(f"── seed {seed} ──────────────────────────────────")
        set_seed(seed)
        model = GNN(nf, ds.graph, deep_supervision=True,
                    hidden=HIDDEN, layers=LAYERS,
                    dropout=DROPOUT, batch_norm=True)
        model, va = train_one(model, ds, seed)
        print(f"  → best val_acc = {va:.4f}")
        if va > best_va:
            best_va, best_seed, best_model = va, seed, model

    print(f"\nbest seed = {best_seed}  val_acc = {best_va:.4f}")
    print("evaluating on test set …")
    rep = _eval(best_model, ds)

    torch.save({
        "state_dict":      best_model.state_dict(),
        "deep_supervision": True,
        "layers":          LAYERS,
        "hidden":          HIDDEN,
        "dropout":         DROPOUT,
        "batch_norm":      True,
        "sensor_name":     sensor_name,
        "sensor_cfg":      sensor_cfg,
        "n_node_feats":    nf,
        "sigma_p":         ds.sigma_p,
        "sigma_f":         ds.sigma_f,
        "sensor_channels": ds.sensor_channels,
        "test_report":     rep,
    }, OUT)

    print(f"\nwrote {OUT}")
    print(f"test: top1={rep['top1']:.3f}  top3={rep['top3']:.3f}  "
          f"loc_median={rep['localization_m']['median']}m")


if __name__ == "__main__":
    main()
