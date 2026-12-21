"""Follow-up searches for unresolved sweep settings and seed-sensitive objectives."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

from optimize import Farm, cases, check_parity, check_assets
from polish import ALL
from strategies import file_digest
from strategy_search import Budget, Campaign, COLUMNS, MAIN, MODELS, best, scores
import numpy as np
import pandas as pd

EXTRA_SEEDS = (9901, 10103, 11213, 12323, 13441, 14551, 15661, 16763)


def plan(primary, analysis):
    table = pd.read_csv(primary / "strategies.csv", float_precision="round_trip")
    checks = pd.read_csv(analysis / "selected_seed_checks.csv")
    jobs = {}
    for r in table[table.status == "no_feasible_command_found"].itertuples():
        p = (r.objective, r.tau if r.objective == "power" else r.power_floor)
        jobs.setdefault(r.case, set()).add(p)
    for r in checks[checks.worst_leave_one_out_pp > 0.01].itertuples():
        jobs.setdefault(r.case, set()).add(MAIN[r.strategy])
    return {key: sorted(items) for key, items in jobs.items()}


def run(task):
    key, policies, seed, warm, out = task
    f = Farm(key)
    check_parity(f)
    c = Campaign(f)
    c.evolve(seed, Budget(84, 200), warm=warm, policies=policies)
    c.refine(policies, 5)
    x, z = c.pool()
    rows = []
    for m in MODELS:
        for p in policies:
            i = best(z, m, p, c.pmax, guide=True)
            v, obj = scores(z[i : i + 1], m, p, c.pmax)
            rows.append(
                dict(
                    case=key,
                    seed=seed,
                    model=m,
                    goal=p[0],
                    level=p[1],
                    sampled_feasible=bool(v[0] == 0),
                    best_violation=float(v[0]),
                    objective=float(obj[0]) if v[0] == 0 else None,
                )
            )
    selected = c.finalists(ALL)
    np.savez_compressed(out / f"{key}_{seed}.npz", x=selected)
    print(key, seed, c.proposals, flush=True)
    return rows, dict(case=key, seed=seed, proposals=c.proposals, clipped=c.clipped)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    if a.workers < 1:
        parser.error("Choose at least one worker")
    if json.loads((a.primary / "settings.json").read_text())["assets_sha256"] != check_assets():
        raise ValueError("Recheck the primary campaign assets")
    targets = plan(a.primary, a.analysis)
    a.out.mkdir(parents=True, exist_ok=False)
    warm = a.out / "primary_decisions.csv"
    prior = pd.read_csv(a.primary / "turbines.csv", float_precision="round_trip").rename(
        columns={"command_id": "id"}
    )[["id"] + COLUMNS]
    prior.to_csv(warm, index=False)
    settings = dict(
        targets=targets,
        seeds=EXTRA_SEEDS,
        primary_sha256=file_digest(warm),
        assets_sha256=check_assets(),
        population=84,
        generations=200,
        local_passes=5,
        source_sha256=file_digest(Path(__file__)),
    )
    (a.out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    tasks = [(key, targets[key], seed, warm, a.out) for key in targets for seed in EXTRA_SEEDS]
    if not tasks:
        prior.to_csv(a.out / "prior.csv", index=False)
        return
    with ProcessPoolExecutor(min(a.workers, len(tasks))) as pool:
        results = list(pool.map(run, tasks))
    pd.DataFrame([r for part, _ in results for r in part]).to_csv(
        a.out / "outcomes.csv", index=False
    )
    pd.DataFrame([ct for _, ct in results]).to_csv(a.out / "counts.csv", index=False)
    frames = [prior]
    for key in targets:
        turbine = prior[prior.case == key].turbine.max()
        farm = cases()[key].farm
        arrays = []
        for seed in EXTRA_SEEDS:
            with np.load(a.out / f"{key}_{seed}.npz", allow_pickle=False) as d:
                arrays.append(d["x"])
        for j, x in enumerate(np.unique(np.vstack(arrays), axis=0)):
            frames.append(
                pd.DataFrame(
                    dict(
                        id=f"{key}_challenge_{j}",
                        case=key,
                        farm=farm,
                        turbine=np.arange(1, turbine + 1),
                        yaw_deg=x[:turbine],
                        pitch_offset_deg=x[turbine:],
                    )
                )
            )
    pd.concat(frames, ignore_index=True).to_csv(a.out / "prior.csv", index=False)


if __name__ == "__main__":
    main()
