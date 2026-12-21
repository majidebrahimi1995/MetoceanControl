"""Generate figures from a benchmark report and a polished set of decisions."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

INK = "#162f48"
SUB = "#47627b"
COLORS = ["#046c73", "#c76827", "#3455a4", "#943b67"]
plt.rcParams.update(
    {
        "text.color": INK,
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "xtick.color": SUB,
        "ytick.color": SUB,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#c5d0da",
    }
)


def finish(ax):
    ax.grid(which="major", axis="y", color="#d8e1e9", lw=0.8)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)


def convergence(analysis, out):
    d = pd.read_csv(analysis / "histories.csv.gz")
    config = json.loads((analysis / "decision.json").read_text())
    d = d[d.case.isin(config["tuning_cases"])]
    # Before local refinement, use a common within-problem reference across both algorithms.
    d["gap"] = d.loss_pp - d.groupby(["case", "model", "strategy"]).loss_pp.transform(
        "min"
    )
    curves = d.groupby(
        ["case", "model", "strategy", "method", "population", "generation"],
        as_index=False,
    ).agg(proposals=("proposals", "sum"), gap=("gap", "min"))
    means = curves.groupby(
        ["strategy", "method", "population", "generation"], as_index=False
    ).agg(proposals=("proposals", "mean"), gap=("gap", "mean"))
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.7))
    fig.subplots_adjust(
        left=0.085, right=0.97, bottom=0.15, top=0.785, wspace=0.22, hspace=0.47
    )
    fig.text(
        0.052, 0.93, "Convergence of the four main strategies", size=20, weight="bold"
    )
    fig.text(
        0.052,
        0.885,
        "Best of eight restarts before local refinement   /   Average over 1T, 4T and 5S, both load models",
        color=SUB,
        size=11,
    )
    labels = []
    titles = [
        "S1    Power with a 1% DEL cap",
        "S2    Power with a 2.5% DEL cap",
        "S3    Lowest worst DEL at 99% power",
        "S4    Lowest worst FTmax at 99% power",
    ]
    for i, ax in enumerate(axes.flat):
        q = means[means.strategy == f"S{i + 1}"]
        for n, ((method, k), g) in enumerate(q.groupby(["method", "population"])):
            (line,) = ax.plot(
                g.proposals / 1e6,
                g.gap,
                color=COLORS[n],
                lw=2,
                ls="--" if method == "PSO" else "-",
                label=f"{method}  {k}",
            )
            if i == 0:
                labels.append(line)
            marks = g[g.generation.isin([50, 100, 150, 200])]
            ax.scatter(
                marks.proposals / 1e6,
                marks.gap,
                color=COLORS[n],
                s=22,
                zorder=4,
                edgecolors="white",
                linewidths=0.5,
            )
        ax.set_title(titles[i], loc="left", pad=9, fontsize=11.5)
        ax.set_ylabel("Mean gap (pp)")
        ax.set_xlim(0, 1.48)
        ax.set_ylim(bottom=-0.025 * ax.get_ylim()[1])
        if i >= 2:
            ax.set_xlabel("Proposals per case (millions)")
        finish(ax)
    fig.legend(
        handles=labels,
        loc="center left",
        bbox_to_anchor=(0.045, 0.847),
        frameon=False,
        ncol=4,
        fontsize=10,
    )
    fig.text(
        0.05,
        0.057,
        "Each gap compares with the best value found for that problem. Lower is better. Dots mark generations 50, 100, 150 and 200.",
        color=SUB,
    )
    fig.text(
        0.05,
        0.028,
        "Power gaps use percentage points of archived Pmax. Fatigue gaps use percentage points of Greedy DEL. Repeated proposals count.",
        color=SUB,
    )
    fig.savefig(out / "search_convergence.png", dpi=180)
    plt.close(fig)


def spectrum(results, out):
    d = pd.read_csv(results / "strategies.csv")
    d = d[(d.model == "D") & (d.status == "verified")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8))
    fig.subplots_adjust(
        left=0.088, right=0.97, bottom=0.165, top=0.806, wspace=0.24, hspace=0.48
    )
    fig.text(
        0.052,
        0.935,
        "How the power and fatigue limits change the best command",
        size=18,
        weight="bold",
    )
    fig.text(
        0.052,
        0.891,
        "Model D predictions after pooling and refinement   /   Each point represents a separate constrained selection",
        size=11,
        color=SUB,
    )
    handles = [
        Line2D([], [], color=COLORS[i], marker="o", ms=4, lw=2, label=s)
        for i, s in enumerate(
            ["Power retained", "S3 family, worst overall DEL", "S4 family, worst FTmax"]
        )
    ]
    fig.legend(
        handles=handles,
        bbox_to_anchor=(0.046, 0.85),
        loc="center left",
        frameon=False,
        ncol=3,
        fontsize=10,
    )
    for i, key in enumerate(["1T", "5S"]):
        case = d[d.case == key]
        power = case[case.objective == "power"].sort_values("tau")
        ax = axes[i, 0]
        ax.plot(
            100 * (power.tau - 1), power.retained_pct, "o-", lw=2, ms=4, color=COLORS[0]
        )
        for name, offset in [("S1", (0, 9)), ("S2", (0, -17))]:
            r = power[power.strategy == name].iloc[0]
            xy = (100 * (r.tau - 1), r.retained_pct)
            ax.scatter(*xy, s=50, color=INK, zorder=4)
            ax.annotate(
                name,
                xy,
                xytext=offset,
                textcoords="offset points",
                ha="center",
                weight="bold",
                size=9,
            )
        ax.set_xlim(-0.15, 7.15)
        ax.set_ylabel("Retained power (% of Pmax)")
        ax.set_xlabel("Allowed DEL increase over Greedy (%)")
        ax.set_title(
            f"{key}   |   Maximize farm power", loc="left", fontsize=11.5, pad=9
        )
        finish(ax)
        ax = axes[i, 1]
        for j, (goal, col) in enumerate(
            [("all", "overall_peak_pct"), ("fairlead", "FTmax_peak_pct")]
        ):
            g = case[(case.objective == goal) & (case.power_floor > 0)].sort_values(
                "power_floor"
            )
            ax.plot(g.power_floor * 100, g[col], "o-", color=COLORS[1 + j], ms=4, lw=2)
            v = g[g.power_floor == 0.99].iloc[0]
            ax.scatter(99, v[col], s=45, color=COLORS[1 + j], edgecolors=INK, zorder=5)
        ax.axhline(0, color=SUB, lw=0.8, ls="--")
        ax.set_ylabel("Targeted worst DEL change (%)")
        ax.set_xlabel("Minimum power (% of Pmax)")
        ax.set_xticks(
            [98, 98.5, 99, 99.5, 99.75], ["98", "98.5", "99", "99.5", "99.75"]
        )
        ax.set_title(
            f"{key}   |   Minimize a peak DEL ratio", loc="left", fontsize=11.5, pad=9
        )
        finish(ax)
    fig.text(
        0.05,
        0.062,
        "Left panels show feasible caps. The first-rotor bound excluded the six tested negative caps for each case on the 0.01° grid.",
        size=10,
        color=SUB,
    )
    fig.text(
        0.05,
        0.032,
        "Right panels show different load metrics. S4 also caps structure at +2.5%. FTmax can fall while a particular line rises.",
        size=10,
        color=SUB,
    )
    fig.savefig(out / "power_fatigue_spectrum.png", dpi=180)
    plt.close(fig)


def overview(results, out):
    """Show every Model D sensitivity point with an explicit missing-value marker."""
    from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
    from matplotlib.patches import Rectangle

    d = pd.read_csv(results / "strategies.csv")
    d = d[(d.model == "D") & (d.status == "verified")]
    order = ["1T", "3T", "4T", "5T", "1S", "3S", "4S", "5S"]
    fig = plt.figure(figsize=(14, 9.0))
    fig.text(
        0.055,
        0.944,
        "Power and fatigue across all eight conditions",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.055,
        0.907,
        "Model D predictions    /    The outlined columns are the four main designs. Each cell gives the best feasible value found.",
        color=SUB,
        fontsize=11,
    )
    power = LinearSegmentedColormap.from_list(
        "power", ["#fff4d8", "#f7fbfa", "#8ccfc6"]
    )
    fatigue = LinearSegmentedColormap.from_list(
        "fatigue", ["#74c5bc", "#f6f9fb", "#f6ab78"]
    )

    def draw(box, goal, column, title, caption, highlights):
        is_power = goal == "power"
        key = "tau" if is_power else "power_floor"
        subset = d[(d.objective == goal) & (d[key] >= (1 if is_power else 0.98))]
        grid = subset.pivot(index="case", columns=key, values=column).reindex(order)
        ax = fig.add_axes(box)
        cmap = power if is_power else fatigue
        cmap.set_bad("#dbe1e6")
        norm = Normalize(92, 100) if is_power else TwoSlopeNorm(0, -6.2, 4)
        ax.imshow(grid.values, cmap=cmap, norm=norm, aspect="auto")
        ax.set_yticks(range(8), order)
        ax.set_xticks(
            range(grid.shape[1]),
            [
                f"{value:.3f}" if is_power else f"{100 * value:g}"
                for value in grid.columns
            ],
        )
        ax.tick_params(
            length=0, pad=7, labelsize=10, top=True, labeltop=True, labelbottom=False
        )
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i in range(8):
            for j in range(grid.shape[1]):
                value = grid.iloc[i, j]
                label = (
                    "n/a"
                    if pd.isna(value)
                    else f"{value:.2f}"
                    if is_power
                    else f"{value:+.2f}"
                    if abs(value) >= 0.005
                    else "0.00"
                )
                ax.text(j, i, label, fontsize=9.6, ha="center", va="center", color=INK)
        for j in range(1, grid.shape[1]):
            ax.axvline(j - 0.5, color="white", lw=1.6)
        for i in range(1, 8):
            ax.axhline(i - 0.5, color="white", lw=3.5 if i == 4 else 1.6)
        for value in highlights:
            j = grid.columns.get_loc(value)
            ax.add_patch(
                Rectangle(
                    (j - 0.5, -0.5),
                    1,
                    8,
                    fill=False,
                    lw=2.1,
                    edgecolor=INK,
                    clip_on=False,
                )
            )
        left, bottom, _, height = box
        fig.text(left, bottom + height + 0.072, title, fontsize=13, weight="bold")
        fig.text(left, bottom + height + 0.045, caption, fontsize=10, color=SUB)

    draw(
        [0.073, 0.535, 0.885, 0.25],
        "power",
        "retained_pct",
        "S1 and S2    |    Maximum farm power, shown as a percentage of archived Pmax",
        "Common DEL ratio cap relative to Greedy. S1 uses 1.010 and S2 uses 1.025. Higher power is better.",
        [1.01, 1.025],
    )
    draw(
        [0.073, 0.137, 0.411, 0.258],
        "all",
        "overall_peak_pct",
        "S3    |    Worst overall DEL change (%)",
        "Minimum power (% of Pmax). Lower DEL is better.",
        [0.99],
    )
    draw(
        [0.548, 0.137, 0.41, 0.258],
        "fairlead",
        "FTmax_peak_pct",
        "S4    |    Worst FTmax change (%)",
        "Minimum power (% of Pmax). Structural cap fixed at 1.025.",
        [0.99],
    )
    notes = [
        "T = Tampen_full (11 turbines)     /     S = Staggered (12 turbines)     /     Changes use each turbine’s own Greedy reference. Negative values indicate reductions.",
        "The first-rotor test ruled out the six caps below 1.000 on the 0.01° grid. At 1T and a 99.75% S4 floor, no feasible command was found (n/a).",
        "Each column uses a separate constraint. Secondary settings share candidates and local refinement. These predictions still require FAST.Farm validation.",
    ]
    for j, line in enumerate(notes):
        fig.text(0.055, 0.084 - 0.026 * j, line, fontsize=10, color=SUB)
    fig.savefig(out / "Chapter5_spectrum.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    convergence(a.analysis, a.out)
    spectrum(a.results, a.out)
    overview(a.results, a.out)
