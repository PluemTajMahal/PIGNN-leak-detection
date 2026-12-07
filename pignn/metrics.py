"""Localization metrics (addendum v3.1 section 5)."""

from __future__ import annotations

import numpy as np

# The last class is always "no-leak"; the first n_pipes = logits.shape[1]-1
# columns are the pipes. Sizes are inferred so any network works.


def topk_accuracy(logits: np.ndarray, y: np.ndarray, k: int) -> float:
    topk = np.argsort(-logits, axis=1)[:, :k]
    return float(np.any(topk == y[:, None], axis=1).mean())


def pipe_argmax(logits: np.ndarray) -> np.ndarray:
    """Best PIPE (ignoring the no-leak logit) for each row."""
    return np.argmax(logits[:, :-1], axis=1)


def localization_error_m(logits: np.ndarray, y: np.ndarray,
                         dist: np.ndarray) -> dict:
    """Metres from predicted pipe midpoint to true pipe midpoint, over leak
    samples (true class is a pipe). Uses the best pipe even if the model says
    no-leak, so detection and localization are measured separately.
    """
    no_leak = logits.shape[1] - 1
    leak = y < no_leak
    if not leak.any():
        return {"mean": None, "median": None, "exact_pct": None}
    pred = pipe_argmax(logits[leak])
    true = y[leak]
    err = dist[pred, true]
    return {
        "mean": round(float(err.mean()), 1),
        "median": round(float(np.median(err)), 1),
        "exact_pct": round(float((err == 0).mean()) * 100, 1),
    }


def confusion(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    pred = np.argmax(logits, axis=1)
    C = logits.shape[1]
    m = np.zeros((C, C), int)
    for t, p in zip(y, pred):
        m[t, p] += 1
    return m


def by_leak_size(logits, y, hole_dia, bands=((0, 5), (5, 8), (8, 12))) -> dict:
    """Top-1 accuracy split by hole-diameter band (leak samples only)."""
    leak = y < logits.shape[1] - 1
    out = {}
    pred = np.argmax(logits, axis=1)
    for lo, hi in bands:
        sel = leak & (hole_dia >= lo) & (hole_dia < hi)
        label = f"{lo}-{hi}mm"
        out[label] = {
            "n": int(sel.sum()),
            "top1": round(float((pred[sel] == y[sel]).mean()), 3)
            if sel.any() else None,
        }
    return out


def evaluate(logits: np.ndarray, y: np.ndarray, hole_dia: np.ndarray,
             dist: np.ndarray) -> dict:
    return {
        "top1": round(topk_accuracy(logits, y, 1), 3),
        "top3": round(topk_accuracy(logits, y, 3), 3),
        "localization_m": localization_error_m(logits, y, dist),
        "by_leak_size": by_leak_size(logits, y, hole_dia),
    }
