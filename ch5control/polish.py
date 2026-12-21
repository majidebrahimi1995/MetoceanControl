"""Re-evaluate and locally refine pooled benchmark finalists with frozen PyWake and DELs."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import json

from benchmark import PROBLEMS, SEEDS
from benchmark_report import metadata
from optimize import Farm, cases, check_parity, describe
from strategies import file_digest, policy_name, replay, settings, trace, verify_case, write_outputs
from strategy_search import (
    Budget,
    Campaign,
    HERE,
    MAIN,
    MODELS,
    POLICIES,
    STRUCTURAL_CAP,
    best,
    initial,
    scores,
)
from front_bound import assess
import numpy as np
import pandas as pd

EXTRA = [(g, i / 10000) for g in ("all", "fairlead") for i in (9825, 9850, 9875, 9925, 9975)]
ALL = POLICIES + EXTRA


def neighbors(f, x):
    """All valid nonzero 0.01-degree joint changes at one turbine at a time."""
    step = np.asarray([ab for ab in product([-1, 0, 1], repeat=2) if any(ab)]) / 100
    trial = np.tile(x, (f.n, len(step), 1))
    for j in range(f.n):
        trial[j][:, [j, j + f.n]] += step
    grid = trial.reshape(-1, len(x)).round(2)
    return grid[((grid >= f.low) & (grid <= f.high)).all(axis=1)]


def tighten(c, max_rounds=500):
    """Use cross-model and cross-strategy moves until none changes a primary incumbent."""
    x, z = c.pool()
    ids = [best(z, m, p, c.pmax) for m, p in PROBLEMS]
    if None in ids:
        raise ValueError("Missing a feasible primary design")
    x, z = x[ids], z[ids]
    for iteration in range(1, max_rounds + 1):
        grids = [neighbors(c.f, a) for a in x]
        batch = np.unique(np.vstack(grids), axis=0)
        x1, z1 = c.trial(batch)
        xx = np.vstack([x, x1])
        zz = np.vstack([z, z1])
        ids = [best(zz, m, p, c.pmax) for m, p in PROBLEMS]
        # An exact objective tie can move between equivalent commands. Retain the
        # incumbent when both its objective and its tie-breaking power are unchanged.
        for j, (m, p) in enumerate(PROBLEMS):
            _, obj = scores(zz[[j, ids[j]]], m, p, c.pmax)
            if obj[0] == obj[1] and zz[j, 0] == zz[ids[j], 0]:
                ids[j] = j
        if np.array_equal(xx[ids], x):
            return iteration, [len(a) for a in grids]
        x, z = xx[ids], zz[ids]
    raise RuntimeError(f"{c.f.key}: still improving after {max_rounds} local rounds")


def rows_for(c, bounds):
    f = c.f
    limits = {r["model"]: r["lower_bound"] for r in bounds}
    x, z = c.pool()
    rows, tables, seen = [], [], {}
    for m in MODELS:
        for policy in ["Greedy", "Pmax"] + ALL:
            if isinstance(policy, str):
                name = policy
                policy = None
            else:
                name = policy_name(policy) if policy in POLICIES else f"{policy[0]}_{policy[1]:.4f}"
            goal, v = policy or ("reference", None)
            info = dict(
                case=f.key,
                model=m,
                strategy=name,
                objective=goal,
                tau=v if goal == "power" else None,
                power_floor=v if goal in ("all", "fairlead") else None,
                structural_cap=STRUCTURAL_CAP if goal == "fairlead" else None,
                upstream_bound=limits[m],
            )
            if policy is None:
                cmd = f.zero if name == "Greedy" else f.pmax
            else:
                i = best(z, m, policy, c.pmax)
                if i is None:
                    excluded = goal == "power" and v < limits[m] - 1.0e-9
                    info["status"] = (
                        "excluded_by_upstream_bound" if excluded else "no_feasible_command_found"
                    )
                    rows.append(info)
                    continue
                cmd = x[i]
            key = tuple(cmd)
            if key not in seen:
                uid = f"{f.key}_{len(seen) + 1:03d}"
                record = describe(f, name, cmd, STRUCTURAL_CAP, "polished")
                seen[key] = (uid, record)
                tables.append(record[1].drop(columns="selection").assign(command_id=uid))
            uid, record = seen[key]
            report = replay(f, cmd, m, policy, record)
            if 1 + report["overall_peak_pct"] / 100 < limits[m] - 1.0e-9:
                raise RuntimeError("First-rotor bound contradicted by replay")
            rows.append(dict(**info, status="verified", command_id=uid, **report))
    return rows, pd.concat(tables, ignore_index=True)


def solve(task):
    key, folders, prior = task
    f = Farm(key)
    check_parity(f)
    c = Campaign(f)
    history, counts = [], []
    c.trial(initial(f, prior))
    history.extend(trace(c, "anchors"))
    finalists = []
    for folder, cfg in folders:
        if key not in cfg["cases"]:
            continue
        for k, seed in product(cfg["populations"], cfg["seeds"]):
            source = folder / f"{key}_{cfg['method']}_{k}_{seed}.npz"
            with np.load(source, allow_pickle=False) as data:
                cmds = np.vstack([data["x"][-1], data["finalists"]])
                if (
                    not np.array_equal(cmds, cmds.round(2))
                    or not np.all((cmds >= f.low) & (cmds <= f.high))
                    or not np.isclose(data["pmax"], c.pmax, atol=1.0e-8, rtol=0.0)
                ):
                    raise ValueError(f"Bad checkpoint {source}")
                finalists.append(cmds)
                counts.append(
                    dict(
                        case=key,
                        method=cfg["method"],
                        population=k,
                        seed=seed,
                        proposals=int(data["n"][-1]),
                        clipped=int(data["clipped"]),
                    )
                )
    if not finalists:
        raise ValueError(f"Missing benchmark data for {key}")
    c.trial(np.unique(np.vstack(finalists), axis=0))
    history.extend(trace(c, "pooled"))
    # Refine the full common cap grid and the power-floor spectrum.
    c.refine(ALL, 3, sweep=True)
    c.refine(MAIN.values(), 8)
    history.extend(trace(c, "refined"))
    rounds, local_counts = tighten(c)
    final = trace(c, "final")
    for row, count in zip(final, local_counts):
        row.update(neighbor_tests=count, rounds=rounds)
    history.extend(final)
    counts.append(dict(case=key, method="refinement", proposals=c.proposals, clipped=c.clipped))
    bounds = assess(key)
    rows, table = rows_for(c, bounds)
    print(
        key,
        "local rounds",
        rounds,
        "neighbor tests",
        sum(local_counts),
        "scalar checks",
        len(table) // f.n,
        flush=True,
    )
    return rows, table, history, counts, bounds


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--folders", type=Path, nargs="+", required=True)
    parser.add_argument("--prior", type=Path, help="Optional prior decisions in warm-start format")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.workers < 1:
        parser.error("At least one worker is required")
    folders = [(p, metadata(p)) for p in a.folders]
    keys = [key for key in cases() if any(key in cfg["cases"] for _, cfg in folders)]
    if not keys:
        parser.error("No cases supplied")
    cfg = settings(keys, list(SEEDS), Budget(56, 200, 8), a.prior, True)
    del cfg["population"]
    cfg["sources"]["polish.py"] = file_digest(HERE / "polish.py")
    cfg["sources"]["benchmark_report.py"] = file_digest(HERE / "benchmark_report.py")
    cfg["experiments"] = [
        dict(
            method=g["method"],
            populations=g["populations"],
            cases=g["cases"],
            settings_hash=file_digest(p / "benchmark.json"),
        )
        for p, g in folders
    ]
    cfg["additional_floor_policies"] = EXTRA
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "settings.json").write_text(json.dumps(cfg, indent=2) + "\n")
    with ProcessPoolExecutor(min(a.workers, len(keys))) as pool:
        parts = list(pool.map(solve, [(key, folders, a.prior) for key in keys]))
        write_outputs(a.out, parts)
        checks = list(pool.map(verify_case, [(key, a.out) for key in keys]))
    solved, unique = map(sum, zip(*checks))
    print("Verified", solved, "main selections and", unique, "distinct commands")
    (a.out / "run.json").write_text(
        json.dumps(
            dict(
                completed=True,
                verified=solved,
                requested=8 * len(keys),
                unique_commands=unique,
                workers=a.workers,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
