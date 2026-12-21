"""Restart-level convergence histories with no access to prior campaign finalists."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import time

from optimize import Farm, cases, check_parity
from strategies import file_digest, settings
from strategy_search import Budget, Campaign, HERE, MAIN, MODELS, best, paired
import numpy as np

SEEDS = (1103, 2207, 3301, 4409, 5519, 6619, 7723, 8831)
TUNING = ("1T", "4T", "5S")
PROBLEMS = paired(MAIN.values())


def record(c, generation, rows, cursor):
    """Update feasible incumbents from every proposal since the previous callback."""
    batch = c.archive[cursor:]
    x, z = (np.vstack(v) for v in zip(*batch))
    if rows:
        x = np.vstack((rows[-1][2], x))
        z = np.vstack((rows[-1][3], z))
    ids = [best(z, m, policy, c.pmax) for m, policy in PROBLEMS]
    if None in ids:
        raise RuntimeError("No feasible starting candidate for a primary objective")
    rows.append((generation, c.proposals, x[ids], z[ids]))
    return len(c.archive)


def run(task):
    key, seed, k, method, generations, folder = task
    out = folder / f"{key}_{method}_{k}_{seed}.npz"
    if out.exists():
        with np.load(out, allow_pickle=False) as data:
            if len(data["n"]) != generations + 1 or not np.isfinite(data["z"]).all():
                raise RuntimeError(f"Incomplete restart in {out}")
        return
    start = time.monotonic()
    f = Farm(key)
    check_parity(f)
    c = Campaign(f)
    rows = []
    cursor = 0

    def callback(g):
        nonlocal cursor
        cursor = record(c, g, rows, cursor)

    if method == "DE":
        c.evolve(seed, Budget(k, generations), policies=MAIN.values(), callback=callback)
    else:
        from swarm import swarm

        swarm(c, seed, k, generations, callback)
    g, n, x, z = map(np.array, zip(*rows))
    if not np.array_equal(g, np.arange(generations + 1)) or not np.all(
        np.diff(n) == k * len(PROBLEMS)
    ):
        raise RuntimeError("Unexpected proposal budget")
    # Preserve the best sampled decisions at secondary levels for later pooling.
    finalists = c.finalists()
    seconds = time.monotonic() - start
    tmp = out.with_suffix(".partial.npz")
    np.savez_compressed(
        tmp,
        x=x,
        z=z,
        n=n,
        finalists=finalists,
        seconds=seconds,
        clipped=c.clipped,
        pmax=c.pmax,
        greedy=float(f.refs["power"][0]),
    )
    tmp.replace(out)
    print(key, method, k, seed, n[-1], round(seconds, 1), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", choices=list(cases()), default=list(TUNING))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--populations", type=int, nargs="+", default=[56, 84, 112])
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--method", choices=["DE", "PSO"], default="DE")
    args = parser.parse_args()
    if args.workers < 1 or min(args.seeds) < 0 or min(args.populations) < 8 or args.generations < 1:
        parser.error("Invalid worker count, seed, population or generation count")
    if any(len(set(vals)) != len(vals) for vals in (args.cases, args.seeds, args.populations)):
        parser.error("Use unique cases, search seeds and populations")
    cfg = settings(
        args.cases, args.seeds, Budget(args.populations[0], args.generations), None, False
    )
    cfg.pop("local_passes")
    cfg.pop("population")
    cfg.update(
        method=args.method,
        populations=args.populations,
        policies={n: list(v) for n, v in MAIN.items()},
    )
    cfg["sources"]["benchmark.py"] = file_digest(Path(__file__))
    if args.method == "PSO":
        cfg["sources"]["swarm.py"] = file_digest(HERE / "swarm.py")
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = args.out / "benchmark.json"
    if metadata.exists():
        if json.loads(metadata.read_text()) != cfg:
            parser.error("Different settings or sources. Choose a new directory.")
    else:
        if any(args.out.iterdir()):
            parser.error("Use an empty directory.")
        metadata.write_text(json.dumps(cfg, indent=2) + "\n")
    jobs = [
        (key, s, k, args.method, args.generations, args.out)
        for k in args.populations
        for key in args.cases
        for s in args.seeds
    ]
    with ProcessPoolExecutor(min(args.workers, len(jobs))) as pool:
        list(pool.map(run, jobs))


if __name__ == "__main__":
    main()
