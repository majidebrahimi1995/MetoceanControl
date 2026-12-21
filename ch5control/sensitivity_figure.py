"""Visualize the paired checkpoint and DE restart sensitivity diagnostics."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

INK = "#162f48"
SUB = "#47627b"
COLORS = ("#81a8cf", "#006e75", "#ba5014")
ENDPOINTS = (200, 300, 400, 500)
TITLES = (
    "S1    Power, cap 1.010",
    "S2    Power, cap 1.025",
    "S3    Worst overall DEL",
    "S4    Worst FTmax",
)


def make_figure(out: Path):
    """Write sensitivity.png using only the CSVs produced by sensitivity72.run."""
    out = Path(out)
    detail = pd.read_csv(out / "sensitivity.csv")
    stability = pd.read_csv(out / "stability.csv")
    budget = pd.read_csv(out / "recommendations.csv")
    group = ["model", "strategy", "generation"]
    banks = detail.groupby(group + ["restarts"]).late_gain_flag.sum().unstack()
    sensitive = stability.groupby(group).seed_sensitive.sum()

    fig = Figure(figsize=(15, 9.2), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(
        0.043,
        0.928,
        "Sensitivity to the search budget",
        size=22,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.043,
        0.879,
        "Eight metocean conditions per panel. Each bar counts cases improving by more than 0.01 percentage points (pp) over the interval.",
        size=12,
        color=SUB,
    )
    summary = (
        f"Recommended budget    {budget.generations.max()} generations",
        f"Plateau unconfirmed    {(~budget.plateau_confirmed).sum()} of {len(budget)}",
        f"Seed sensitive at 500    {budget.seed_sensitive.sum()} of {len(budget)}",
    )
    for left, text in zip((0.043, 0.394, 0.69), summary):
        fig.text(left, 0.821, text, size=12, weight="bold", color=INK)
    handles = [
        Patch(color=COLORS[0], label="First 8 restarts"),
        Patch(color=COLORS[1], label="All 16 restarts"),
        Line2D(
            [],
            [],
            color=COLORS[2],
            marker="D",
            lw=1.6,
            ms=5,
            label="Seed-sensitive cases at the end of the interval",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.035, 0.766),
        frameon=False,
        labelcolor=INK,
        fontsize=11,
        ncol=3,
        columnspacing=2,
    )
    fig.subplots_adjust(
        left=0.07, right=0.976, bottom=0.208, top=0.681, hspace=0.62, wspace=0.2
    )
    x = np.arange(len(ENDPOINTS))
    for row, model in enumerate(("A", "D")):
        for col, title in enumerate(TITLES):
            key = model, f"S{col + 1}"
            counts = banks.loc[key].loc[list(ENDPOINTS)]
            flags = sensitive.loc[key].loc[list(ENDPOINTS)]
            ax = fig.add_subplot(2, 4, row * 4 + col + 1)
            for i, size in enumerate((8, 16)):
                ax.bar(x + (i - 0.5) * 0.33, counts[size], width=0.31, color=COLORS[i])
            ax.plot(
                x,
                flags,
                color=COLORS[2],
                marker="D",
                lw=1.6,
                ms=5.5,
                markeredgecolor="white",
                markeredgewidth=0.7,
            )
            ax.set_title(
                f"{model}    /    {title}",
                loc="left",
                size=11.3,
                weight="bold",
                color=INK,
                pad=10,
            )
            ax.set_ylim(-0.45, 8.5)
            ax.set_yticks(range(0, 9, 2))
            ax.set_xticks(x, [f"{g - 100}–{g}" for g in ENDPOINTS])
            ax.tick_params(length=0, pad=5, colors=SUB, labelsize=9.4)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dce4ec", lw=0.8)
            if col == 0:
                ax.set_ylabel(f"Model {model}    /    Cases", color=SUB, size=10.5)
    fig.text(
        0.52,
        0.145,
        "DE generation interval",
        ha="center",
        size=11,
        weight="bold",
        color=INK,
    )
    notes = [
        "Scores use pp of archived Pmax for S1 and S2, and pp of Greedy DEL for S3 and S4. An improvement can occur in raw DE or the best refined score so far.",
        "The first eight seeds are included in the sixteen. Seed sensitivity means a score differs by more than 0.01 pp between the two search budgets.",
        "The plateau check at G compares G − 100 with generation 500 for both scores and seed counts. It measures observed stability and cannot certify a global optimum.",
    ]
    for j, text in enumerate(notes):
        fig.text(0.043, 0.092 - 0.032 * j, text, size=10.3, color=SUB)
    fig.savefig(out / "sensitivity.png", dpi=180)
    fig.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Sensitivity output directory")
    make_figure(parser.parse_args().out)
