"""Run S1–S4 and sensitivity checks, or replay a saved campaign from the CSVs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import re
import time

# optimize sets numerical thread limits before importing NumPy and PyWake.
from optimize import Farm, cases, check_assets, check_parity, describe, CHANNELS, MODELS
import numpy as np
import pandas as pd

from strategy_search import (
    Budget,
    Campaign,
    COLUMNS,
    HERE,
    MAIN,
    POLICIES,
    STRUCTURAL_CAP,
    best,
    initial,
    read_command,
)

NAMES = {p: s for s, p in MAIN.items()}
SEEDS = [1103, 2207, 3301, 4409]


def policy_name(policy):
    goal, v = policy
    return NAMES.get(policy, f"{goal}_{v:.3f}")


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def settings(keys, seeds, budget, warm, bound):
    files = [
        "strategies.py",
        "strategy_search.py",
        "front_bound.py",
        "farm.py",
        "model.py",
        "optimize.py",
        "../chapter4/pmax/optimize.py",
        "../chapter4/selected_pywake.py",
        "../chapter4/joint_pywake.py",
        "../pywake/calibration/calibrate_pywake_t2.py",
        "example_runs/grid_2dp/setpoints_A.csv",
        "example_runs/grid_2dp/setpoints_D.csv",
    ]
    return dict(
        cases=keys,
        seeds=seeds,
        **asdict(budget),
        precision_deg=0.01,
        policies={policy_name(p): list(p) for p in POLICIES},
        structural_cap=STRUCTURAL_CAP,
        upstream_check=bound,
        assets_sha256=check_assets(),
        sources={name: file_digest(HERE / name) for name in files},
        warm_start_sha256=file_digest(warm) if warm else None,
        python=sys.version.split()[0],
        packages={s: version(s) for s in ("py-wake", "numpy", "scipy", "pandas", "xarray", "h5py")},
        note="Reduced-model estimates. Archived Pmax is fixed. No FAST.Farm runs.",
    )


def restart(task):
    key, seed, budget, warm, cache = task
    path = cache / f"{key}_{seed}.npz"
    if path.exists():
        return
    t0 = time.monotonic()
    f = Farm(key)
    check_parity(f)
    c = Campaign(f)
    c.evolve(seed, budget, warm)
    de = c.finalists(MAIN.values())
    c.refine(MAIN.values(), budget.local_passes)
    final = c.finalists()
    seconds = time.monotonic() - t0
    temp = path.with_suffix(".partial.npz")
    np.savez(temp, de=de, x=final, proposals=c.proposals, clipped=c.clipped, seconds=seconds)
    temp.replace(path)
    print(f"{key} seed {seed} completed, {c.proposals} proposals in {seconds:.1f} s", flush=True)


def trace(c, stage, seed=None):
    x, z = c.pool()
    rows = []
    for m in MODELS:
        for name, policy in MAIN.items():
            row = dict(case=c.f.key, stage=stage, seed=seed, model=m, strategy=name)
            i = best(z, m, policy, c.pmax)
            if i is not None:
                j = 1 + 4 * MODELS.index(m)
                row.update(
                    power_MW=z[i, 0],
                    worst_change_pct=100 * (z[i, j : j + 4].max() - 1),
                    ftmax_change_pct=100 * (z[i, j + 3] - 1),
                    yaw_deg=json.dumps(x[i, : c.f.n].tolist()),
                    pitch_deg=json.dumps(x[i, c.f.n :].tolist()),
                )
            rows.append(row)
    return rows


def replay(f, cmd, model, policy, record=None):
    """Check each design directly on scalar turbine loads, independently of DE scoring."""
    if record is None:
        record = describe(f, "replay", cmd, STRUCTURAL_CAP, "replay")
    row, turbines = record
    if not row["domain_ok"]:
        raise RuntimeError(f"{f.key}: out-of-domain replay")
    h = turbines[[model + "_" + k + "_ratio" for k in CHANNELS]].to_numpy()
    retention = row["power_MW"] / f.refs["power"][1]
    if policy is not None:
        goal, v = policy
        if (
            (goal == "power" and h.max() > v)
            or (goal in ("all", "fairlead") and retention < v)
            or (goal == "fairlead" and h[:, :3].max() > STRUCTURAL_CAP)
        ):
            raise RuntimeError(f"{f.key} {model} {policy}: failed scalar design check")
    index = np.unravel_index(h.argmax(), h.shape)
    return dict(
        power_MW=row["power_MW"],
        retained_pct=100 * retention,
        gain_vs_greedy_pct=row["gain_vs_greedy_pct"],
        structural_peak_pct=100 * (h[:, :3].max() - 1),
        FTmax_peak_pct=100 * (h[:, 3].max() - 1),
        overall_peak_pct=100 * (h.max() - 1),
        worst_turbine=index[0] + 1,
        worst_component=CHANNELS[index[1]],
        FTmax_turbine=int(h[:, 3].argmax()) + 1,
        A_above_1025=row["A_over_limit"],
        D_above_1025=row["D_over_limit"],
        A_peak_pct=row["A_max_change_pct"],
        D_peak_pct=row["D_max_change_pct"],
        D_individual_line_peak_pct=turbines[[f"D_F{i}_change_pct" for i in (1, 2, 3)]].max().max(),
        matches_greedy=np.array_equal(cmd, f.zero),
        matches_pmax=np.array_equal(cmd, f.pmax),
    )


def select(task):
    key, seeds, budget, warm, cache, bound = task
    f = Farm(key)
    check_parity(f)
    bounds = []
    if bound:
        from front_bound import assess

        bounds = assess(key)
    limits = {r["model"]: r["lower_bound"] for r in bounds}
    history, counts = [], []
    finalists = [initial(f, warm)]
    for seed in seeds:
        with np.load(cache / f"{key}_{seed}.npz", allow_pickle=False) as data:
            for field in ("de", "x"):
                x = data[field]
                if not np.array_equal(x, x.round(2)):
                    raise ValueError(f"{key}: off-grid checkpoint")
                c = Campaign(f)
                c.trial(x)
                history.extend(trace(c, "DE" if field == "de" else "local", seed))
            finalists.append(data["x"])
            counts.append(
                dict(
                    case=key,
                    seed=seed,
                    proposals=int(data["proposals"]),
                    clipped=int(data["clipped"]),
                    seconds=float(data["seconds"]),
                )
            )
    c = Campaign(f)
    t0 = time.monotonic()
    c.trial(np.unique(np.vstack(finalists), axis=0))
    c.refine(POLICIES, 3, sweep=True)
    c.refine(MAIN.values(), budget.local_passes)
    history.extend(trace(c, "pooled"))
    counts.append(
        dict(
            case=key,
            seed="pooled",
            proposals=c.proposals,
            clipped=c.clipped,
            seconds=time.monotonic() - t0,
        )
    )
    x, z = c.pool()
    rows, tables, seen = [], [], {}
    for m in MODELS:
        for name, policy in [("Greedy", None), ("Pmax", None)] + [
            (policy_name(p), p) for p in POLICIES
        ]:
            goal, v = policy or ("reference", None)
            entry = dict(
                case=key,
                model=m,
                strategy=name,
                objective=goal,
                tau=v if goal == "power" else None,
                power_floor=v if goal in ("all", "fairlead") else None,
                structural_cap=STRUCTURAL_CAP if goal == "fairlead" else None,
                upstream_bound=limits.get(m),
            )
            if policy is None:
                cmd = f.zero if name == "Greedy" else f.pmax
            else:
                i = best(z, m, policy, c.pmax)
                if i is None:
                    ruled_out = goal == "power" and m in limits and v < limits[m] - 1e-9
                    entry["status"] = (
                        "excluded_by_upstream_bound" if ruled_out else "no_feasible_command_found"
                    )
                    rows.append(entry)
                    continue
                cmd = x[i]
            key1 = tuple(cmd)
            if key1 not in seen:
                uid = f"{key}_{len(seen) + 1:03d}"
                record = describe(f, name, cmd, STRUCTURAL_CAP, "pooled")
                seen[key1] = uid, record
                tables.append(record[1].drop(columns="selection").assign(command_id=uid))
            uid, record = seen[key1]
            report = replay(f, cmd, m, policy, record)
            if 1 + report["overall_peak_pct"] / 100 < limits.get(m, 0.0) - 1.0e-9:
                raise RuntimeError("Contradiction with upstream bound")
            rows.append(dict(**entry, status="verified", command_id=uid, **report))
    print(f"{key}: {len(seen)} distinct scalar replays including references and sweep", flush=True)
    return rows, pd.concat(tables, ignore_index=True), history, counts, bounds


def pilot_stage(case, model, strategy):
    if case not in ("1T", "5S"):
        return 0
    if strategy == "S2":
        return 1
    if model == "D":
        return 2 if strategy == "S1" else 3
    return 0


def write_outputs(out, parts):
    def combined(i):
        return pd.DataFrame([r for result in parts for r in result[i]])

    df = combined(0)
    turbines = pd.concat([r[1] for r in parts], ignore_index=True)
    valid = df[df.status == "verified"]
    for _, g in valid.groupby(["case", "model"]):
        for goal, parameter, result in [
            ("power", "tau", "power_MW"),
            ("all", "power_floor", "overall_peak_pct"),
            ("fairlead", "power_floor", "FTmax_peak_pct"),
        ]:
            values = g[g.objective == goal].sort_values(parameter)[result]
            if (np.diff(values) < -1.0e-8).any():
                raise RuntimeError(f"Inconsistent pooled {goal} sweep")
    df.to_csv(out / "strategies.csv", index=False)
    turbines.to_csv(out / "turbines.csv", index=False)
    for i, name in [(2, "convergence"), (3, "counts"), (4, "bounds")]:
        table = combined(i)
        if not table.empty:
            table.to_csv(out / f"{name}.csv", index=False)
    main = df[df.strategy.isin(MAIN)].copy()
    main["stage"] = [pilot_stage(r.case, r.model, r.strategy) for r in main.itertuples()]
    main.to_csv(out / "screening.csv", index=False)
    selected = main[main.status == "verified"]
    pilot = selected[selected.stage > 0].sort_values(["stage", "case", "model", "strategy"])
    pilot.to_csv(out / "pilot.csv", index=False)
    cmds = out / "commands"
    cmds.mkdir(exist_ok=True)
    for uid in selected.command_id.unique():
        turbines.loc[turbines.command_id == uid, COLUMNS].to_csv(cmds / f"{uid}.csv", index=False)


def verify_case(task):
    key, out = task
    f = Farm(key)
    check_parity(f)
    screen = pd.read_csv(out / "screening.csv", float_precision="round_trip")
    q = screen[screen.case == key]
    if len(q) != 8 or set(zip(q.model, q.strategy)) != {(m, s) for m in MODELS for s in MAIN}:
        raise ValueError(f"{key}: incomplete strategy table")
    details = pd.read_csv(out / "turbines.csv", float_precision="round_trip")
    cache = {}
    for row in q.itertuples():
        if row.status != "verified":
            if row.status != "no_feasible_command_found" or not pd.isna(row.command_id):
                raise ValueError(f"{key}: unexpected missing command")
            continue
        if not re.fullmatch(key + r"_\d{3}", str(row.command_id)):
            raise ValueError(f"{key}: invalid command ID")
        if row.command_id not in cache:
            path = out / "commands" / f"{row.command_id}.csv"
            x = read_command(pd.read_csv(path, float_precision="round_trip"), f)
            original = read_command(details[details.command_id == row.command_id], f)
            if not np.array_equal(x, original):
                raise ValueError(f"{row.command_id}: command differs from stored turbine table")
            cache[row.command_id] = (x, describe(f, "export", x, STRUCTURAL_CAP, "export"))
        cmd, record = cache[row.command_id]
        checked = replay(f, cmd, row.model, MAIN[row.strategy], record)
        for field, value in checked.items():
            saved = getattr(row, field)
            if isinstance(value, str):
                if saved != value:
                    raise RuntimeError(f"{key}: inconsistent {field}")
            else:
                np.testing.assert_allclose(value, saved, rtol=0.0, atol=1e-8, err_msg=field)
    return int((q.status == "verified").sum()), len(cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New campaign directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--resume", action="store_true", help="Reuse compatible independent restart files"
    )
    mode.add_argument(
        "--verify-only", action="store_true", help="Check existing exported S1–S4 commands"
    )
    parser.add_argument("--cases", nargs="+", choices=list(cases()), default=list(cases()))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument(
        "--population", type=int, default=56, help="Members per objective and model"
    )
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--local-passes", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--warm-start", type=Path, help="Optional CSV of earlier decisions with id column"
    )
    parser.add_argument(
        "--skip-bound", action="store_true", help="Leave unsuccessful caps unresolved"
    )
    a = parser.parse_args()
    if (
        a.workers < 1
        or min(a.seeds) < 0
        or len(set(a.seeds)) != len(a.seeds)
        or len(set(a.cases)) != len(a.cases)
    ):
        parser.error(
            "Choose positive workers, distinct cases and distinct nonnegative search seeds"
        )
    root = a.out
    config_path = root / "settings.json"
    if a.verify_only:
        config = json.loads(config_path.read_text())
        if (
            config["policies"] != {policy_name(p): list(p) for p in POLICIES}
            or config["structural_cap"] != STRUCTURAL_CAP
        ):
            raise ValueError("Different strategy definitions")
        if config["assets_sha256"] != check_assets():
            raise ValueError("Asset mismatch")
        keys = config["cases"]
    else:
        keys = a.cases
        budget = Budget(a.population, a.generations, a.local_passes)
        config = settings(keys, a.seeds, budget, a.warm_start, not a.skip_bound)
        cache = root / "checkpoints"
        if a.resume:
            if (root / "run.json").exists():
                parser.error("Already complete. Use --verify-only or a new output directory.")
            if config != json.loads(config_path.read_text()):
                parser.error("Settings, model, environment or inputs changed. Use a new directory.")
        else:
            root.mkdir(parents=True, exist_ok=False)
            config_path.write_text(json.dumps(config, indent=2) + "\n")
        cache.mkdir(exist_ok=True)
        jobs = [(k, s, budget, a.warm_start, cache) for s in a.seeds for k in keys]
        with ProcessPoolExecutor(min(a.workers, len(jobs))) as pool:
            list(pool.map(restart, jobs))
        tasks = [(k, a.seeds, budget, a.warm_start, cache, not a.skip_bound) for k in keys]
        with ProcessPoolExecutor(min(a.workers, len(keys))) as pool:
            write_outputs(root, list(pool.map(select, tasks)))
    with ProcessPoolExecutor(min(a.workers, len(keys))) as pool:
        checks = list(pool.map(verify_case, [(k, root) for k in keys]))
    solved, unique = map(sum, zip(*checks))
    print(f"Verified {solved}/{8 * len(keys)} main selections, {unique} distinct case commands")
    if not a.verify_only:
        (root / "run.json").write_text(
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
