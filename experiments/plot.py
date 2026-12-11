"""Best-feasible-so-far curves, one panel per workload, mean over seeds."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"random": "#8a8a8a", "bayesopt": "#2b6cb0", "genetic": "#2f855a",
          "llm": "#c05621", "hybrid": "#6b46c1"}


def plot(curves, oracle, path):
    ws = list(curves)
    fig, axes = plt.subplots(1, len(ws), figsize=(4.2 * len(ws), 3.4), squeeze=False)
    for ax, w in zip(axes[0], ws):
        opt = oracle.get(w)
        for m, seeds in curves[w].items():
            arr = np.array([c for c in seeds.values()], dtype=float)
            L = min(len(c) for c in arr) if arr.ndim == 1 else arr.shape[1]
            arr = np.array([c[:L] for c in seeds.values()], dtype=float)
            if opt:
                arr = arr / opt
            mu = arr.mean(0)
            x = np.arange(1, L + 1)
            base = m.split(" ")[0]          # "llm (Qwen2.5-7B-Instruct)" -> "llm"
            color = COLORS.get(base)
            ls = "-" if base == m or "7B" in m else "--"
            ax.plot(x, mu, label=m, color=color, lw=2, ls=ls)
            if len(arr) > 1:
                ax.fill_between(x, arr.min(0), arr.max(0), color=color, alpha=0.12)
        ax.set_title(w, fontsize=10)
        ax.set_xlabel("simulator evaluations")
        ax.set_ylabel("best feasible / optimum" if opt else "best tokens/s")
        if opt:
            ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
