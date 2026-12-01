#!/usr/bin/env python3
"""Reproduce paper Figure E3 from raw experiment JSON logs.

Put this file in the root of ``CA-RAOCS-public/`` and run::

    python plot_E3.py

Reads five E3 profiles per method, plus the shared E1 CIFAR-10 baseline
for (mu/tau, sigma/tau) = (0.5, 0.2). Exports the one-column two-panel
PDF/PNG to ``CA-RAOCS/figures``.

Colors identify mu/tau, dashed/solid identify RAOCS/CA-RAOCS.
The two centered legend rows are kept separate from the panel titles.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
CA_RESULTS = ROOT / "CA-RAOCS" / "results"
RAOCS_RESULTS = ROOT / "RAOCS" / "results"
FIGURES = ROOT / "CA-RAOCS" / "figures"
EMA_ALPHA = 0.1

MU_VALUES = (0.2, 0.5, 0.8)
SIGMA_VALUES = (0.2, 0.5)
COLORS = {0.2: "#1f77b4", 0.5: "#ff7f0e", 0.8: "#2ca02c"}


def read_curve(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing results JSON: {path}")
    with path.open("r", encoding="utf-8") as f:
        rows = json.load(f)["metrics"]
    cumulative_rb = 0.0
    ema = None
    xs, ys = [], []
    for row in rows:
        cumulative_rb += float(row.get("used_resource_blocks") or 0)
        if row.get("round_aggregated", False):
            acc_pct = 100.0 * float(row["fed_eval_acc"])
            ema = acc_pct if ema is None else EMA_ALPHA * acc_pct + (1 - EMA_ALPHA) * ema
            xs.append(cumulative_rb)
            ys.append(ema)
    if not xs:
        raise ValueError(f"No global aggregation in {path}")
    return xs, ys


def result_path(method, mu, sigma):
    """Map each (method, mu, sigma) to the file from the user's tree."""
    folder = CA_RESULTS if method == "CA-RAOCS" else RAOCS_RESULTS
    prefix = "CA_REAOCS" if method == "CA-RAOCS" else "REAOCS"
    if mu == 0.5 and sigma == 0.2:
        name = f"{prefix}_E1_CIFAR10.json"  # shared E1 baseline
    else:
        m = round(100 * mu)
        s = round(100 * sigma)
        name = f"{prefix}_E3_CIFAR10_mu{m}_sigma{s}.json"
    return folder / name


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)

    curves = {}
    for sigma in SIGMA_VALUES:
        for mu in MU_VALUES:
            for method in ("RAOCS", "CA-RAOCS"):
                curves[(sigma, mu, method)] = read_curve(result_path(method, mu, sigma))

    # Six experimental profiles, two methods each: use a common RB window.
    common_max_rb = min(xs[-1] for xs, _ in curves.values())

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.3,
        "axes.titlesize": 8.4,
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.25,
        "axes.linewidth": 0.65,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "lines.antialiased": True,
    })

    # IEEE single-column, same shape as the approved revised E3 figure.
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.6), sharex=True, sharey=True)
    for i, (ax, sigma) in enumerate(zip(axes, SIGMA_VALUES)):
        for mu in MU_VALUES:
            for method, line_style in (("RAOCS", "--"), ("CA-RAOCS", "-")):
                xs, ys = curves[(sigma, mu, method)]
                xy = [(x, y) for x, y in zip(xs, ys) if x <= common_max_rb]
                x_plot, y_plot = zip(*xy)
                ax.plot(x_plot, y_plot, color=COLORS[mu], lw=0.84,
                        ls=line_style, dash_capstyle="butt",
                        solid_capstyle="round", zorder=3)
        ax.set_title(rf'({"a" if i == 0 else "b"}) $\sigma/\tau = {sigma:.1f}$', pad=2.2)
        ax.set_xlim(0, common_max_rb)
        ax.set_ylim(17, 83)
        ax.set_xticks([0, 1000, 2000, 3000])
        ax.set_yticks([20, 40, 60, 80])
        ax.grid(True, color="#e8e8e8", lw=0.45, zorder=0)
        ax.tick_params(length=2.3, width=0.5, pad=1.2)

    fig.text(.032, .515, "Evaluation accuracy (%)", rotation=90,
             va="center", ha="center", fontsize=8.2)
    fig.text(.56, .062, "Cumulative RBs", va="center", ha="center", fontsize=8.2)

    # Row 1: full computation-time mean labels.
    mu_handles = [Line2D([0], [0], color=COLORS[mu], lw=1.15,
                         label=rf"$\mu/\tau = {mu:.1f}$") for mu in MU_VALUES]
    fig.legend(handles=mu_handles, ncol=3, loc="upper center",
               bbox_to_anchor=(.52, 1.0), borderaxespad=0,
               frameon=False, handlelength=1.35,
               handletextpad=.3, columnspacing=.76, fontsize=7.25)

    # Row 2: the line styles, deliberately separated from the subplot titles.
    method_handles = [
        Line2D([0], [0], color="0.35", lw=1.0, ls="--", label="RAOCS"),
        Line2D([0], [0], color="0.35", lw=1.0, ls="-", label="CA-RAOCS"),
    ]
    fig.legend(handles=method_handles, ncol=2, loc="upper center",
               bbox_to_anchor=(.52, .922), borderaxespad=0,
               frameon=False, handlelength=1.55,
               handletextpad=.35, columnspacing=1.0, fontsize=7.15)

    fig.subplots_adjust(left=.16, right=.99, top=.73, bottom=.22, wspace=.12)

    base = FIGURES / "E3_Accuracy_vs_RB"
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".png"), dpi=450)
    plt.close(fig)
    print(f"E3: {base.with_suffix('.pdf')}")
    print(f"E3: {base.with_suffix('.png')}")
    print(f"E3 common RB endpoint: {common_max_rb:.2f}")


if __name__ == "__main__":
    main()