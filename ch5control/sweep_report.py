"""Strict scalar verification, pooled monotone selections and candidate exports."""

from collections import Counter

from cluster72 import run_tasks
from optimize import CHANNELS, describe
from strategies import replay
from strategy_search import COLUMNS, MAIN, MODELS
from sweep72 import (
    CAPS,
    EXCLUDED,
    FLOORS,
    OPEN,
    TAUS,
    VERIFIED,
    farm_for,
    fields,
    keys,
    loss,
    winners,
)
from sweep_de import score
import numpy as np
import pandas as pd


def _scalar(task):
    k, i, x = task
    f = farm_for(k)
    # 1.025 here is a uniform diagnostic reported for both forecasts. Candidate
    # feasibility is recomputed below for its own cap and its own floor.
    record = describe(f, "sweep", x, 1.025, "scalar")
    r, t = record
    if not r["domain_ok"]:
        raise ValueError(f"{k} selected a clipped setpoint")
    results = {m: replay(f, x, m, None, record) for m in MODELS}
    z = [r["power_MW"]]
    for m in MODELS:
        z.extend(t[f"{m}_{ch}_ratio"].max() for ch in CHANNELS)
    z.append(0.0)
    return (k, i), (np.array(z), results, t.drop(columns="selection"))


def verified_pool(pools, workers):
    # Re-rank after replacing each winning batch value by its scalar value.
    # This also handles a scalar command touching a constraint by one last bit.
    records = {}
    while True:
        picked = winners(pools)
        tasks = sorted(
            {(k, j) for (k, _, _), j in picked.items() if j is not None}
            - records.keys()
        )
        if not tasks:
            return picked, records
        jobs = [(k, i, pools[k][0][i]) for k, i in tasks]
        for (k, i), record in run_tasks(
            _scalar, jobs, workers, "Final scalar verification"
        ):
            z = pools[k][1]
            np.testing.assert_allclose(z[i], record[0], rtol=0, atol=1.0e-8)
            z[i] = record[0]
            records[k, i] = record


def check_curves(values):
    """Check all adjacent inclusions, including the second axis of S4."""
    if set(values) != set(keys()):
        raise ValueError("Incomplete grid")
    checks = 0

    def increasing(seq):
        nonlocal checks
        for a, b in zip(seq, seq[1:]):
            if values[a] > values[b] + 1.0e-8:
                raise ValueError(
                    f"Relaxing a constraint worsened the best objective: {a}, {b}"
                )
            checks += 1

    for k, m in sorted({(k, m) for k, m, _ in values}):
        # Loss increases as constraints tighten. Unresolved points have infinite loss.
        increasing([(k, m, ("power", v, None)) for v in reversed(TAUS)])
        increasing([(k, m, ("all", v, None)) for v in FLOORS])
        for c in CAPS:
            increasing([(k, m, ("fairlead", v, c)) for v in FLOORS])
        for v in FLOORS:
            increasing([(k, m, ("fairlead", v, c)) for c in reversed(CAPS)])
    return checks


def _trial_tables(out, groups):
    summary, trace = [], []
    for name, group in groups:
        for key, rows in group.items():
            for a in rows:
                meta = dict(**fields(key), stage_group=name, seed=a["seed"])
                summary.append(
                    dict(
                        **meta,
                        proposals=a["proposals"],
                        clipped=a["clipped"],
                        violation=a["history"][-1]["violation"],
                        objective_min=a["history"][-1]["objective"],
                    )
                )
                for h in a["history"]:
                    # Keep the objective family separate from the minimization score.
                    trace.append(
                        dict(
                            **meta,
                            **{
                                ("objective_min" if c == "objective" else c): v
                                for c, v in h.items()
                            },
                        )
                    )
    pd.DataFrame(summary).to_csv(out / "restarts.csv", index=False)
    pd.DataFrame(trace).to_csv(out / "histories.csv.gz", index=False)
    return sum(int(a["proposals"]) for a in summary)


def pilot(frame):
    """Proposed pairs only. No high-fidelity simulation is submitted."""
    proposed = []
    for case in ("1T", "5S", "1S"):
        for m in MODELS:
            proposed.append(("initial", case, m, "S2"))
    for case, strategy in [
        ("1T", "S3"),
        ("1T", "S4"),
        ("5S", "fairlead_0.9875_cap1.025"),
        ("5S", "S4"),
    ]:
        proposed.append(("reserve", case, "D", strategy))
    df = pd.DataFrame(proposed, columns=["phase", "case", "model", "strategy"])
    df = df.merge(
        frame, on=["case", "model", "strategy"], how="left", validate="one_to_one"
    )
    if df.status.isna().any():
        raise ValueError("Unknown validation setting")
    df["matched_seeds"] = 5
    eligible = (
        (df.status == VERIFIED)
        & ~df.command_id.duplicated()
        & ~df.matches_greedy.eq(True)
        & ~df.matches_pmax.eq(True)
    )
    df["new_runs_if_references_reusable"] = np.where(eligible, 5, 0)
    return df


def report(out, workers, pools, prior, limits, archived, primary, additional, reasons):
    selected, records = verified_pool(pools, workers)
    table, commands, values = [], {}, {}
    for key in keys():
        k, m, p = key
        x, z, pmax = pools[k]
        i = selected[key]
        old = archived[key]
        excluded = prior.get(key) == EXCLUDED
        row = dict(
            **fields(key),
            archive_status=prior.get(key, "new"),
            archive_feasible=old is not None,
            upstream_bound=limits[k, m],
            primary_restarts=len(primary.get(key, ())),
            extra_restarts=len(additional.get(key, ())),
            extra_reasons="|".join(sorted(reasons.get(key, ()))),
        )
        values[key] = np.inf
        if i is None:
            if old is not None:
                raise ValueError(f"Lost a feasible archived result {key}")
            row.update(status=EXCLUDED if excluded else OPEN)
        else:
            if excluded:
                raise ValueError(f"Contradicted first-rotor proof {key}")
            actual, models, t = records[k, i]
            if float(score(actual, m, p, pmax)[0]) != 0:
                raise ValueError(f"Failed scalar replay {key}")
            values[key] = float(loss(actual, m, p, pmax))
            if old is not None:
                before = float(loss(z[old], m, p, pmax))
                if not np.isfinite(before) or before + 1e-8 < values[key]:
                    raise ValueError(f"Feasible archive result lost {key}")
                row["gain_vs_archive_screen_pp"] = before - values[key]
            uid = f"{k}_{i + 1:05d}"
            commands[uid] = t
            other = "A" if m == "D" else "D"
            row.update(
                status=VERIFIED,
                command_id=uid,
                **models[m],
                loss_pp=values[key],
                other_model=other,
                other_model_feasible=bool(score(actual, other, p, pmax)[0] == 0),
                other_structural_peak_pct=models[other]["structural_peak_pct"],
                other_FTmax_peak_pct=models[other]["FTmax_peak_pct"],
            )
        table.append(row)
    checks = check_curves(values)
    frame = pd.DataFrame(table)
    folder = out / "commands"
    folder.mkdir(exist_ok=True)
    for uid, t in commands.items():
        t[COLUMNS].to_csv(folder / f"{uid}.csv", index=False, float_format="%.2f")
    pd.concat([t.assign(command_id=uid) for uid, t in commands.items()]).to_csv(
        out / "turbines.csv", index=False
    )
    frame.to_csv(out / "strategies.csv", index=False)
    frame[frame.strategy.isin(MAIN)].to_csv(out / "screening.csv", index=False)
    pilot(frame).to_csv(out / "validation_candidates.csv", index=False)
    proposals = _trial_tables(out, [("initial", primary), ("follow_up", additional)])
    result = dict(
        settings=len(frame),
        statuses=dict(Counter(frame.status)),
        unique_commands=len(commands),
        primary_settings=len(primary),
        additional_settings=len(additional),
        monotonicity_checks=checks,
        logical_proposals=proposals,
        note="Reduced-model scalar verification only. No FAST.Farm runs.",
    )
    print(result, flush=True)
    return result
