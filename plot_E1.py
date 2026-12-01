#!/usr/bin/env python3
"""Reproduce paper Figure E1 from the local E1 JSON simulation results.

Put this file in the root of ``CA-RAOCS-public/`` and run::

    python plot_E1.py

Reads ``CA-RAOCS/results`` and ``RAOCS/results``.
Creates ``CA-RAOCS/figures/E1_Accuracy_vs_RB.pdf`` (plus PNG preview).

EMA alpha=0.1 is updated only when a global aggregation occurs.
Each dataset's two methods are truncated to the same paper RB budget.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # work on a desktop or a headless machine
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
CA_RESULTS = ROOT / "CA-RAOCS" / "results"
RAOCS_RESULTS = ROOT / "RAOCS" / "results"
FIGURES = ROOT / "CA-RAOCS" / "figures"
EMA_ALPHA = 0.1

# E1 budgets used in the updated paper's Table E1.
EXPERIMENTS = [
    ("Fashion-MNIST", "FashionMNIST", 2400),
    ("CIFAR-10", "CIFAR10", 3900),
    ("CIFAR-100", "CIFAR100", 5500),
]


def read_curve(path):
    """Return (cumulative RB, EMA-smoothed evaluation accuracy in %).

    Non-upload/non-aggregation rounds still contribute to the running RB sum,
    but do not update the EMA or add a new point to the model-accuracy curve.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Missing results JSON: {path}")
    with path.open("r", encoding="utf-8") as f:
        rows = json.load(f)["metrics"]

    cumulative_rb = 0.0
    ema = None
    xs, ys = [], []
    for row in rows:
        cumulative_rb += float(row.get("used_resource_blocks") or 0.0)
        if row.get("round_aggregated", False):
            evaluation_acc_pct = 100.0 * float(row["fed_eval_acc"])
            ema = (evaluation_acc_pct if ema is None else
                   EMA_ALPHA * evaluation_acc_pct + (1.0 - EMA_ALPHA) * ema)
            xs.append(cumulative_rb)
            ys.append(ema)
    if not xs:
        raise ValueError(f"No successful aggregations found: {path}")
    return xs, ys


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5,
        "axes.titlesize": 9, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 3, figsize=(8.25, 2.1))
    colors = {"RAOCS": "#1f77b4", "CA-RAOCS": "#ff7f0e"}

    for ax, (dataset_title, suffix, budget) in zip(axes, EXPERIMENTS):
        for label, path in [
            ("RAOCS", RAOCS_RESULTS / f"REAOCS_E1_{suffix}.json"),
            ("CA-RAOCS", CA_RESULTS / f"CA_REAOCS_E1_{suffix}.json"),
        ]:
            xs, ys = read_curve(path)
            pairs = [(x, y) for x, y in zip(xs, ys) if x <= budget]
            if not pairs:
                raise ValueError(f"No plotted aggregation below {budget} RBs: {path}")
            x_plot, y_plot = zip(*pairs)
            ax.plot(x_plot, y_plot, color=colors[label], lw=1.25, label=label)

        ax.set_title(dataset_title, pad=4)
        ax.set_xlabel("Cumulative RBs")
        ax.set_xlim(0, budget)
        ax.grid(True, color="#e6e6e6", linewidth=0.5)
        ax.legend(loc="lower right", frameon=True, borderpad=0.2,
                  handlelength=1.6, handletextpad=0.4)

    axes[0].set_ylabel("Evaluation accuracy (%)")
    # Retain the individual y ranges that make each dataset readable in E1.
    axes[0].set_ylim(10, 83)
    axes[1].set_ylim(20, 83)
    axes[2].set_ylim(0, 36)

    fig.tight_layout(pad=0.55, w_pad=1.4)
    base = FIGURES / "E1_Accuracy_vs_RB"
    fig.savefig(base.with_suffix(".pdf"))   # vector graphic
    fig.savefig(base.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"E1: {base.with_suffix('.pdf')}")
    print(f"E1: {base.with_suffix('.png')}")


if __name__ == "__main__":
    main()
