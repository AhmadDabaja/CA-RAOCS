#!/usr/bin/env python3
"""Reproduce paper Figure E2: threshold sensitivity (h=2,...,6).

Put this file in the root of ``CA-RAOCS-public/`` and run::

    python plot_E2.py

Reads five CA-RAOCS JSON files from ``CA-RAOCS/results``. The h=4
configuration reuses the E1 CIFAR-10 JSON. Outputs PDF/PNG to
``CA-RAOCS/figures/``.

Uses the original E2 plot settings: 1.8:1 figure, EMA alpha=0.1 on
successful aggregations, common measured RB range, Matplotlib-default
y-limits and ticks, grid, and an internal legend.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "CA-RAOCS" / "results"
FIGURES = ROOT / "CA-RAOCS" / "figures"
EMA_ALPHA = 0.1

RUNS = [
    (2, "CA_REAOCS_E2_CIFAR10_m_minus_std.json"),
    (3, "CA_REAOCS_E2_CIFAR10_m_minus_half_std.json"),
    (4, "CA_REAOCS_E1_CIFAR10.json"),  # h=4 uses E1 baseline
    (5, "CA_REAOCS_E2_CIFAR10_m_plus_half_std.json"),
    (6, "CA_REAOCS_E2_CIFAR10_m_plus_std.json"),
]


def read_curve(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing results JSON: {path}")
    with path.open("r", encoding="utf-8") as f:
        rows = json.load(f)["metrics"]
    total_rb = 0.0
    ema = None
    xs, ys = [], []
    for row in rows:
        total_rb += float(row.get("used_resource_blocks") or 0)
        if row.get("round_aggregated", False):
            acc_pct = 100.0 * float(row["fed_eval_acc"])
            ema = acc_pct if ema is None else EMA_ALPHA * acc_pct + (1 - EMA_ALPHA) * ema
            xs.append(total_rb)
            ys.append(ema)
    if not xs:
        raise ValueError(f"No aggregation rounds in: {path}")
    return xs, ys


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    curves = [(h, *read_curve(RESULTS / name)) for h, name in RUNS]

    # Compare all five methods over a common RB range, as in the paper.
    common_endpoint = min(xs[-1] for _, xs, _ in curves)

    fig, ax = plt.subplots(figsize=(4.5, 2.5))  # ratio 1.8:1
    max_rb_plotted = 0.0
    for h, xs, ys in curves:
        xy = [(x, y) for x, y in zip(xs, ys) if x <= common_endpoint]
        if not xy:
            raise ValueError(f"No data below the common RB limit for h={h}")
        x_plot, y_plot = zip(*xy)
        max_rb_plotted = max(max_rb_plotted, max(x_plot))
        ax.plot(x_plot, y_plot, label=f"h = {h}")

    ax.set_xlabel("Cumulative RBs")
    ax.set_ylabel("Evaluation accuracy (%)")
    ax.legend()
    ax.set_xlim(0, max_rb_plotted)  # no x padding, no tick beyond plotted data
    ax.grid(True)
    # Do not set ylim, xticks, or yticks: Matplotlib chooses them automatically.
    fig.tight_layout()

    base = FIGURES / "E2_Accuracy_vs_RB"
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"E2: {base.with_suffix('.pdf')}")
    print(f"E2: {base.with_suffix('.png')}")
    print(f"E2 common RB endpoint: {common_endpoint:.2f}")


if __name__ == "__main__":
    main()