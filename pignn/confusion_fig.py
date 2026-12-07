"""Train one model/config and save its pipe confusion matrix figure.

    python -m pignn.confusion_fig --model pignn --sensors full

Saves outputs/confusion_<model>_<sensors>.png (addendum v3.1 section 5).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from pignn.graph import NO_LEAK_CLASS
from pignn.metrics import confusion
from pignn.train import NET, SCN, SENSORS_YAML, _fit, _logits_for, set_seed
from pignn.features import build_dataset


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="pignn")
    ap.add_argument("--sensors", default="full")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sensors = yaml.safe_load(SENSORS_YAML.read_text())
    set_seed(args.seed)
    ds = build_dataset(SCN, NET, sensors[args.sensors])
    model = _fit(args.model, ds, "cpu")
    mask = ds.split == 2
    logits = _logits_for(model, ds, mask, "cpu")
    m = confusion(logits, ds.y[mask])

    labels = ds.graph.pipe_ids + ["no-leak"]
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(m, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{args.model} / {args.sensors} (pipe confusion, test)")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if m[i, j]:
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=7,
                        color="white" if m[i, j] > m.max() / 2 else "black")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    out = Path(f"outputs/confusion_{args.model}_{args.sensors}.png")
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
