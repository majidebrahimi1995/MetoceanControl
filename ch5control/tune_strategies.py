"""Compare DE budgets with common seeds, before pooling any prior campaign winners."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import time

from optimize import Farm, cases, check_assets, check_parity, describe
import numpy as np
import pandas as pd
from strategy_search import Budget, Campaign, MAIN, MODELS, best

BUDGETS = {
    "small": Budget(32, 40),
    "reference": Budget(56, 60),
    "wide": Budget(84, 40),
    "long": Budget(56, 100),
}


def run(task):
    key, label, seed = task
    f = Farm(key)
    check_parity(f)
    c = Campaign(f)
    t0 = time.monotonic()
    c.evolve(seed, BUDGETS[label])
    c.refine(MAIN.values(), BUDGETS[label].local_passes)
    elapsed = time.monotonic() - t0
    x, z = c.pool()
    results = []
    for m in MODELS:
        for name, p in MAIN.items():
            i = best(z, m, p, c.pmax)
            r = dict(
                case=key,
                model=m,
                strategy=name,
                budget=label,
                seed=seed,
                proposals=c.proposals,
                seconds=elapsed,
                feasible=i is not None,
            )
            if i is not None:
                row, t = describe(f, name, x[i], 1.025, "tuning")
                mw = row["power_MW"]
                h = (
                    t[[m + "_" + ch + "_ratio" for ch in ("TB", "BR", "TT", "FTmax")]]
                    .max()
                    .to_numpy()
                )
                if (
                    not row["domain_ok"]
                    or (p[0] == "power" and h.max() > p[1])
                    or (p[0] != "power" and mw / c.pmax < p[1])
                    or (name == "S4" and h[:3].max() > 1.025)
                ):
                    raise RuntimeError(f"Scalar replay failed for {key} {label} {m} {name}")
                # Minimization regret is in percentage points within each objective.
                score = (
                    -100 * mw / c.pmax
                    if p[0] == "power"
                    else 100 * ((h.max() if name == "S3" else h[3]) - 1)
                )
                r.update(
                    score_pp=score,
                    power_MW=mw,
                    worst_change_pct=100 * (h.max() - 1),
                    ftmax_change_pct=100 * (h[3] - 1),
                    yaw_deg=json.dumps(x[i, : f.n].tolist()),
                    pitch_deg=json.dumps(x[i, f.n :].tolist()),
                )
            results.append(r)
    print(key, label, seed, c.proposals, round(elapsed, 2), flush=True)
    return results


def summarize(df, out):
    group = ["case", "model", "strategy"]
    if not df.feasible.any():
        raise ValueError("No feasible trials")
    df["gap_pp"] = df.score_pp - df.groupby(group).score_pp.transform("min")
    df.to_csv(out / "trials.csv", index=False)
    rows = []
    for keys, g in df.groupby(group + ["budget"]):
        r = dict(zip(group + ["budget"], keys))
        valid = g[g.feasible]
        r.update(
            solved=len(valid),
            attempts=len(g),
            best_gap_pp=valid.gap_pp.min(),
            restart_spread_pp=valid.score_pp.max() - valid.score_pp.min(),
            proposals=g.proposals.sum(),
            worker_seconds=g.seconds.sum(),
        )
        for col in ("yaw_deg", "pitch_deg"):
            if len(valid):
                r["max_range_" + col] = np.ptp(
                    np.array(valid[col].map(json.loads).tolist()), axis=0
                ).max()
        rows.append(r)
    paired = pd.DataFrame(rows)
    paired.to_csv(out / "by_problem.csv", index=False)
    report = paired.groupby("budget").agg(
        problems=("solved", "size"),
        solved=("best_gap_pp", "count"),
        seed_solutions=("solved", "sum"),
        mean_gap_pp=("best_gap_pp", "mean"),
        max_gap_pp=("best_gap_pp", "max"),
        max_seed_spread_pp=("restart_spread_pp", "max"),
        proposals_per_case=("proposals", "mean"),
        worker_seconds_per_case=("worker_seconds", "mean"),
    )
    report.to_csv(out / "budgets.csv")
    print(report.round(5).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=list(cases()), default=["1T", "4T", "5S"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1103, 2207])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if (
        a.workers < 1
        or min(a.seeds) < 0
        or len(set(a.seeds)) != len(a.seeds)
        or len(set(a.cases)) != len(a.cases)
        or len(a.seeds) < 2
    ):
        parser.error(
            "Choose positive workers, unique cases and at least two distinct nonnegative seeds"
        )
    settings = dict(
        cases=a.cases,
        seeds=a.seeds,
        budgets={k: asdict(v) for k, v in BUDGETS.items()},
        assets_sha256=check_assets(),
    )
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "settings.json").write_text(json.dumps(settings, indent=2))
    jobs = [(k, b, s) for b in BUDGETS for k in a.cases for s in a.seeds]
    with ProcessPoolExecutor(min(len(jobs), a.workers)) as pool:
        results = list(pool.map(run, jobs))
    summarize(pd.DataFrame([r for batch in results for r in batch]), a.out)
