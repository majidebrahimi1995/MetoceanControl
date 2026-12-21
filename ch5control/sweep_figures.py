"""Render Chapter 5 sweep curves from exported scalar replay results."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter

CASES = ("1T", "3T", "4T", "5T", "1S", "3S", "4S", "5S")
CAPS = (1.000, 1.010, 1.025, 1.050)
FLOORS = np.array([94, 97, 98, 98.25, 98.5, 98.75, 99, 99.25, 99.5, 99.75, 100])
TAUS = np.arange(970, 1071, 5) / 1000
INK = "#162f48"
SUB = "#47627b"
COLORS = ("#046c73", "#b3551d", "#3455a4", "#98345f")
MARKERS = ("o", "s", "^", "D")
STATUS = {
    "verified": (".", "#597688", "Verified"),
    "no_feasible_command_found": ("x", "#c85a18", "No feasible command found"),
    "excluded_by_upstream_bound": ("_", "#494956", "Excluded by first-turbine bound"),
}


def _series(rows, key, grid, metric):
    """Align values by the requested constraint, leaving gaps even for absent rows."""
    tick = np.rint(rows[key] * 10000).astype(int)
    aligned = rows.set_index(tick).reindex(np.rint(grid * 10000).astype(int))
    status = aligned.status.fillna("missing").to_numpy()
    values = aligned[metric].where(status == "verified").to_numpy(dtype=float)
    if not np.isfinite(values[status == "verified"]).all():
        raise ValueError(f"Missing {metric} in a verified sweep row")
    return values, status


def _bounds(rows, metric, reference):
    """Use the same vertical limits in the corresponding A and D panels."""
    data = rows.loc[rows.status == "verified", metric]
    low = min(reference, data.min())
    high = max(reference, data.max())
    margin = max(0.1, 0.1 * (high - low))
    return low - margin, high + margin


def _style(i):
    return {
        "color": COLORS[i],
        "marker": MARKERS[i],
        "ms": 4.3,
        "markeredgecolor": "white",
        "markeredgewidth": 0.5,
        "lw": 1.8,
        "ls": ("-", "--", "-.", ":")[i],
    }


def _figure(table, goal, model=None):
    power, fairlead = goal == "power", goal == "fairlead"
    metric = {
        "power": "retained_pct",
        "all": "overall_peak_pct",
        "fairlead": "FTmax_peak_pct",
    }[goal]
    data = table.loc[table.objective == goal]
    if power:
        title = "S1 and S2    |    Maximum farm power under a common load limit"
        subtitle = "The search maximizes absolute farm power. S1 and S2 set the common ratio cap to 1.010 and 1.025."
        ylabel = "Retained power (% of Pmax)"
    elif fairlead:
        title = f"S4    |    Maximum fairlead fatigue under four structural limits     /     Model {model}"
        subtitle = "For each power floor, minimize the largest turbine FTmax ratio. FTmax is the maximum of the three line means in each state."
        ylabel = "Worst FTmax change (%)"
    else:
        title = "S3    |    Worst local fatigue at each minimum power level"
        subtitle = "Minimize the largest Greedy-normalized DEL ratio across all turbines and all four channels. Negative values indicate reductions."
        ylabel = "Worst overall DEL change (%)"

    fig = Figure(figsize=(15, 9.5), facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.04, 0.935, title, size=20, weight="bold", color=INK)
    fig.text(0.04, 0.891, subtitle, size=11.7, color=SUB)
    labels = [f"{cap:.3f}" for cap in CAPS] if fairlead else ["A", "D"]
    handles = [
        Line2D([], [], **_style(i), label=f"Cap {v}" if fairlead else f"Model {v}")
        for i, v in enumerate(labels)
    ]
    handles += [
        Line2D(
            [],
            [],
            marker=mark,
            ms=7,
            markeredgewidth=1.6,
            ls="",
            color=color,
            label=label,
        )
        for mark, color, label in STATUS.values()
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.032, 0.845),
        ncol=len(handles),
        frameon=False,
        labelcolor=INK,
        fontsize=10.4,
        columnspacing=1.8,
        handlelength=2.2,
    )

    x = TAUS if power else FLOORS
    limits = (0.966, 1.074) if power else (93.76, 100.24)
    ticks = (
        [0.97, 1.0, 1.01, 1.025, 1.05, 1.07] if power else [94, 95, 96, 97, 98, 99, 100]
    )
    reference = 100 if power else 0
    for j, case in enumerate(CASES):
        row, col = divmod(j, 4)
        left = 0.073 + 0.235 * col
        bottom = 0.553 - 0.361 * row
        width = 0.198
        chart = fig.add_axes([left, bottom, width, 0.208])
        band = fig.add_axes([left, bottom - 0.068, width, 0.058])
        rows = data.loc[data.case == case]
        chart.set_ylim(*_bounds(rows, metric, reference))
        chart.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        chart.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        chart.grid(axis="y", color="#dce4ec", lw=0.8)
        chart.axhline(reference, color="#7f93a5", ls="--", lw=1)
        chart.set_axisbelow(True)
        for pos in [1.01, 1.025] if power else [99]:
            chart.axvline(pos, color="#acbdcd", ls=":", lw=1)
        if col == 0:
            chart.set_ylabel(ylabel, size=10, color=SUB)
        layout = "Tampen_full" if row == 0 else "Staggered"
        chart.set_title(
            f"{case}     {layout}", loc="left", color=INK, weight="bold", pad=9, size=12
        )
        chart.set_xticks([])
        band.set_yticks(range(len(labels)), labels)
        band.set_ylim(len(labels) - 0.45, -0.55)
        band.set_xticks(ticks, [f"{v:g}" for v in ticks])
        band.set_facecolor("#f1f5f8")
        for ax in (band, chart):
            ax.set_xlim(limits)
            ax.tick_params(length=0, pad=5, colors=SUB, labelsize=9.4)
            ax.spines[:].set_visible(False)

        for i, label in enumerate(labels):
            if fairlead:
                group = rows[(rows.model == model) & (rows.structural_cap == CAPS[i])]
            else:
                group = rows[rows.model == label]
            values, status = _series(
                group,
                "tau" if power else "power_floor",
                x if power else x / 100,
                metric,
            )
            chart.plot(x, values, **_style(i))
            for state, (marker, color, _) in STATUS.items():
                points = x[status == state]
                band.plot(
                    points,
                    np.full(len(points), i),
                    marker=marker,
                    ls="",
                    color=color,
                    ms=5 if state == "verified" else 6,
                    markeredgewidth=1.4,
                )
    xlabel = (
        "Common cap on every local DEL ratio"
        if power
        else "Minimum retained power (% of archived Pmax)"
    )
    fig.text(0.52, 0.063, xlabel, size=11, weight="bold", ha="center", color=INK)
    note = (
        "Local DEL changes use the same turbine and channel at Greedy."
        if not power
        else "Power uses the archived Pmax reference."
    )
    fig.text(
        0.04,
        0.016,
        f"Reduced-model predictions. {note} The strips show search status at each tested setting. Lines connect adjacent verified points only.",
        size=10.2,
        color=SUB,
    )
    return fig


def make_figures(out: Path):
    """Write all four figures from a completed sweep. No model evaluation is needed."""
    out = Path(out)
    table = pd.read_csv(out / "strategies.csv")
    dest = out / "figures"
    dest.mkdir(exist_ok=True)
    for goal, model, name in (
        ("power", None, "s1_s2_power"),
        ("all", None, "s3_overall"),
        ("fairlead", "A", "s4_A"),
        ("fairlead", "D", "s4_D"),
    ):
        fig = _figure(table, goal, model)
        fig.savefig(dest / f"{name}.png", dpi=180)
        fig.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "out", type=Path, help="Sweep output directory containing strategies.csv"
    )
    make_figures(parser.parse_args().out)
