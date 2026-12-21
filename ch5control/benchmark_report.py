"""Summarize independent restarts. Comparisons are before any local refinement."""

from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
import json

from benchmark import PROBLEMS, SEEDS
from optimize import check_assets
from strategies import policy_name, file_digest
from strategy_search import HERE, MAIN, MODELS, scores
import numpy as np
import pandas as pd

GROUP = ["case", "model", "strategy"]
CHECKS = [50, 100, 150, 200]


def metadata(folder):
    cfg = json.loads((folder / "benchmark.json").read_text())
    if (
        cfg["assets_sha256"] != check_assets()
        or cfg["seeds"] != list(SEEDS)
        or cfg["generations"] != 200
        or cfg["warm_start_sha256"] is not None
        or cfg["policies"] != {n: list(v) for n, v in MAIN.items()}
    ):
        raise ValueError(f"Incompatible benchmark {folder}")
    for name, digest in cfg["sources"].items():
        if file_digest(HERE / name) != digest:
            raise ValueError(f"{name} has changed since running {folder}")
    return cfg


def read_histories(folder):
    cfg = metadata(folder)
    method = cfg["method"]
    frames = []
    for case in cfg["cases"]:
        for k in cfg["populations"]:
            for index, seed in enumerate(SEEDS):
                file = folder / f"{case}_{method}_{k}_{seed}.npz"
                with np.load(file, allow_pickle=False) as data:
                    z = data["z"]
                    n = data["n"]
                    pmax = float(data["pmax"])
                    if (
                        z.shape != (201, 8, 10)
                        or not np.isfinite(z).all()
                        or not np.all(np.diff(n) == 8 * k)
                    ):
                        raise ValueError(f"Invalid checkpoint {file}")
                for j, (m, p) in enumerate(PROBLEMS):
                    part = z[:, j]
                    v, obj = scores(part, m, p, pmax)
                    loss = 100 * (1 + obj / pmax) if p[0] == "power" else 100 * (obj - 1)
                    if np.any(v > 0) or (np.diff(loss) > 1e-8).any():
                        raise ValueError(f"Nonmonotone or infeasible history in {file}")
                    a = 1 + 4 * MODELS.index(m)
                    frames.append(
                        pd.DataFrame(
                            dict(
                                case=case,
                                model=m,
                                strategy=policy_name(p),
                                method=method,
                                population=k,
                                restart=index + 1,
                                seed=seed,
                                generation=np.arange(len(n)),
                                proposals=n,
                                power_MW=part[:, 0],
                                retained_pct=100 * part[:, 0] / pmax,
                                peak_pct=100 * (part[:, a : a + 4].max(axis=1) - 1),
                                FTmax_pct=100 * (part[:, a + 3] - 1),
                                loss_pp=loss,
                            )
                        )
                    )
    return pd.concat(frames, ignore_index=True)


def checkpoint_summary(df):
    # For power, smaller loss means more MW. For S3/S4 smaller is a lower maximum ratio.
    checkpoints = df[df.generation.isin(CHECKS)]
    group = ["method", "population", "generation"]
    rows = []
    for r in [4, 8]:
        sub = checkpoints[checkpoints.restart <= r]
        winners = sub.groupby(GROUP + group, as_index=False).agg(
            loss_pp=("loss_pp", "min"), proposals=("proposals", "sum")
        )
        winners["restarts"] = r
        rows.append(winners)
    detail = pd.concat(rows, ignore_index=True)
    detail["gap_pp"] = detail.loss_pp - detail.groupby(GROUP).loss_pp.transform("min")
    summary = detail.groupby(group + ["restarts"], as_index=False).agg(
        problems=("gap_pp", "size"),
        mean_gap_pp=("gap_pp", "mean"),
        median_gap_pp=("gap_pp", "median"),
        max_gap_pp=("gap_pp", "max"),
        within_001pp=("gap_pp", lambda v: (v <= 0.01).sum()),
        proposals_per_case=("proposals", "mean"),
    )
    per_strategy = detail.groupby(group + ["restarts", "strategy"], as_index=False).agg(
        mean_gap_pp=("gap_pp", "mean"), max_gap_pp=("gap_pp", "max")
    )
    return detail, summary, per_strategy


def rank_de(df):
    detail, summary, strat = checkpoint_summary(df[df.method == "DE"])
    order = summary.query("generation==200 and restarts==8").sort_values(
        ["max_gap_pp", "mean_gap_pp", "population"]
    )
    return int(order.iloc[0].population), detail, summary, strat


def seed_report(df):
    """Use every subset of four among eight, and every leave-one-out set."""
    full = df[df.generation == 200]
    rows = []
    for key, g in full.groupby(GROUP + ["method", "population"]):
        g = g.sort_values("restart")
        if list(g.seed) != list(SEEDS):
            raise ValueError("Missing or duplicated seed")
        v = g.loss_pp.to_numpy()
        gaps = np.array([v[list(t)].min() - v.min() for t in combinations(range(8), 4)])
        rows.append(
            dict(
                zip(GROUP + ["method", "population"], key),
                seed_range_pp=v.max() - v.min(),
                first4_to_8_pp=v[:4].min() - v.min(),
                second4_to_8_pp=v[4:].min() - v.min(),
                first7_to_8_pp=v[:7].min() - v.min(),
                worst_leave_one_out_pp=np.sort(v)[1] - v.min(),
                median_four_gap_pp=np.median(gaps),
                worst_four_gap_pp=gaps.max(),
                four_within_001pp_pct=100 * (gaps <= 0.01).mean(),
            )
        )
    return pd.DataFrame(rows)


def matched_comparison(de, pso):
    # Identical cases, restart seeds, initial populations and total evaluation budgets.
    ab = ["case", "model", "strategy", "seed", "generation", "population"]
    df = de[de.population == 56].merge(pso, on=ab, validate="one_to_one", suffixes=("_DE", "_PSO"))
    if (
        len(df) != len(pso)
        or len(df) != sum(de.population == 56)
        or (df.proposals_DE != df.proposals_PSO).any()
    ):
        raise ValueError("Unmatched PSO comparison")
    init = df.generation == 0
    for v in ["power_MW", "peak_pct", "FTmax_pct"]:
        np.testing.assert_allclose(
            df.loc[init, v + "_DE"], df.loc[init, v + "_PSO"], rtol=0, atol=1.0e-9
        )
    q = (
        df[df.generation.isin(CHECKS)]
        .groupby(GROUP + ["generation"], as_index=False)[["loss_pp_DE", "loss_pp_PSO"]]
        .min()
    )
    q["advantage_DE_pp"] = q.loss_pp_PSO - q.loss_pp_DE
    return q


def report(tune, out, pso=None, transfer=None):
    de = read_histories(tune)
    k, detail, summary, strat = rank_de(de)
    print(summary.round(6).to_string(index=False), flush=True)
    print(f"Selected DE population {k}", flush=True)
    out.mkdir(parents=True, exist_ok=False)
    detail.to_csv(out / "de_by_problem.csv", index=False)
    summary.to_csv(out / "de_budgets.csv", index=False)
    strat.to_csv(out / "de_by_strategy.csv", index=False)
    selected = de[de.population == k]
    frames = [de]
    if pso:
        other = read_histories(pso)
        matched_comparison(de, other).to_csv(out / "paired_pso.csv", index=False)
        frames.append(other)
    if transfer:
        held = read_histories(transfer)
        if (
            set(held.case) & set(de.case)
            or set(held.population) != {k}
            or set(held.method) != {"DE"}
        ):
            raise ValueError("Expected disjoint transfer cases with the chosen DE budget")
        frames.append(held)
        selected = pd.concat([selected, held], ignore_index=True)
    all_data = pd.concat(frames, ignore_index=True)
    all_data.to_csv(out / "histories.csv.gz", index=False, compression="gzip")
    seed_report(all_data).to_csv(out / "all_seed_checks.csv", index=False)
    seed_report(selected).to_csv(out / "selected_seed_checks.csv", index=False)
    progress = selected.groupby(GROUP + ["generation"], as_index=False).agg(
        best_loss_pp=("loss_pp", "min"), proposals=("proposals", "sum")
    )
    progress["remaining_to_200_pp"] = progress.best_loss_pp - progress.groupby(
        GROUP
    ).best_loss_pp.transform("min")
    progress.to_csv(out / "selected_convergence.csv", index=False)
    (out / "decision.json").write_text(
        json.dumps(
            dict(
                population=k,
                generations=200,
                seeds=SEEDS,
                tuning_cases=sorted(de.case.unique()),
                criterion="Minimize worst observed DE gap in percentage points at 200 generations and eight restarts. Break ties by mean gap, then smaller population.",
                precision_deg=0.01,
                note="Generation checkpoints precede polishing. Gaps are empirical, with no global guarantee.",
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tune", type=Path, required=True)
    parser.add_argument("--pso", type=Path)
    parser.add_argument("--transfer", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    report(a.tune, a.out, a.pso, a.transfer)
