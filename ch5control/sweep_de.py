"""Constrained best/1/bin DE for a single point on a Chapter 5 sweep.

One farm evaluation per generation covers several independent restarts.
Only the active populations, local trials and checkpoint scores are retained.
"""

import numpy as np
from strategy_search import MODELS, STEPS, Budget, donors, metrics


def score(z, model, policy, pmax):
    """Return violation and minimization objective, with power as final tie-break.

    z has the column order from strategy_search.metrics. A policy is
    (goal, common cap or power floor, structural cap for S4 only).
    """
    goal, level, cap = policy
    if not (np.isfinite(pmax) and pmax > 0 and np.isfinite(level) and level >= 0):
        raise ValueError("Invalid reference power or policy level")
    start = 1 + 4 * MODELS.index(model)
    ratios = z[..., start : start + 4]
    power = z[..., 0]
    if goal == "power":
        violation, objective = ratios.max(axis=-1) - level, -power
    elif goal == "all":
        violation, objective = level - power / pmax, ratios.max(axis=-1)
    elif goal == "fairlead":
        if cap is None or not np.isfinite(cap) or cap <= 0:
            raise ValueError("A positive structural cap is required for S4")
        violation = np.maximum(level - power / pmax, ratios[..., :3].max(axis=-1) - cap)
        objective = ratios[..., 3]
    else:
        raise ValueError(f"Unknown sweep objective {goal}")
    return np.where(z[..., -1] != 0, np.inf, np.maximum(violation, 0.0)), objective


def reference_metrics(f, commands):
    """Use scalar reference power only at exactly matching archived commands.

    Pinning these two values avoids summation roundoff across batch sizes.
    In particular, Pmax remains eligible for the exact 100% floor. Other
    commands receive no numerical relaxation of the constraints.
    """
    z = metrics(f.evaluate(commands))
    for i, ref in enumerate((f.zero, f.pmax)):
        z[np.all(commands == ref, axis=1), 0] = f.refs["power"][i]
    return z


def _initialize(rng, f, top, k):
    elite = max(2, round(k * 12 / 56))
    size = k - 2 * elite
    base = top[rng.integers(min(len(top), elite // 2), size=size)]
    scale = rng.choice([0.001, 0.005, 0.03, 0.10], size=(size, 1))
    return np.vstack(
        (
            top[np.arange(elite) % len(top)],
            base + rng.normal(size=base.shape) * scale * (f.high - f.low),
            rng.uniform(f.low, f.high, (elite, len(f.low))),
        )
    )


def _trial(rng, population, leader):
    k, d = population.shape
    a, b = donors(rng, np.array([[leader]]), k)
    weight = rng.uniform(0.4, 0.95)
    mutant = population[leader] + weight * (population[a[0]] - population[b[0]])
    cross = rng.random(population.shape) < rng.uniform(0.18, 0.88)
    cross[np.arange(k), rng.integers(d, size=k)] = True
    return np.where(cross, mutant, population)


def _near(f, x, dy, dp):
    """Joint single-turbine moves, resets and moves towards reference commands."""
    delta = [(a, b) for a in (-dy, 0.0, dy) for b in (-dp, 0.0, dp) if a or b]
    grid = np.tile(x, (f.n, len(delta) + 3, 1))
    for i in range(f.n):
        j = i + f.n
        grid[i, :-3, :][:, [i, j]] += delta
        grid[i, -3:, i] = [0.0, x[i], 0.0]
        grid[i, -3:, j] = [x[j], 0.0, 0.0]
    rows = np.vstack(
        (
            grid.reshape(-1, len(x)),
            x + np.geomspace(0.0001, 0.9, 18)[:, None] * (f.pmax - x),
            x * np.linspace(0.96, 1.04, 13)[:, None],
        )
    )
    grid = np.unique(np.clip(rows, f.low, f.high).round(2), axis=0)
    return grid[np.any(grid != x, axis=1)]


def solve_many(farm, model, policy, anchors, seeds, *, population=84, generations=200):
    """Return one best sampled command per seed in order, even if unresolved.

    Violation takes priority over objective. Only zero violation is feasible.
    No restart can use another restart's samples. Proposal counts include each
    shared starting command once per logical run.
    """
    budget = Budget(population, generations)
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply unique optimizer seeds")
    f = farm
    pmax = float(f.refs["power"][1])
    rngs = [np.random.default_rng(s) for s in seeds]
    m, k = len(seeds), budget.population
    rows = np.arange(m)
    anchors = np.asarray(anchors, dtype=float)
    if anchors.ndim != 2 or anchors.shape[1] != 2 * f.n:
        raise ValueError("Expected one yaw and one pitch per turbine")
    x0 = np.unique(np.vstack((f.zero, f.pmax, anchors)), axis=0)
    if (
        not np.isfinite(x0).all()
        or not np.array_equal(x0, x0.round(2))
        or np.any((x0 < f.low) | (x0 > f.high))
    ):
        raise ValueError("Invalid warm start or control grid")
    z0 = reference_metrics(f, x0)
    v0, obj0 = score(z0, model, policy, pmax)
    order = np.lexsort((-z0[:, 0], obj0, v0))
    top = x0[order[np.isfinite(v0[order])]]
    if not len(top):
        raise ValueError("All anchors fell outside the predictor domain")
    proposals = np.full(m, len(x0), dtype=int)
    clipped = np.full(m, np.count_nonzero(z0[:, -1]), dtype=int)
    histories = [[] for _ in seeds]

    def evaluate(group):
        x = np.clip(group, f.low, f.high).round(2)
        z = reference_metrics(f, x.reshape(-1, 2 * f.n)).reshape(m, k, -1)
        proposals[:] += k
        clipped[:] += np.count_nonzero(z[..., -1], axis=1)
        return x, z, *score(z, model, policy, pmax)

    def record(generation, stage, best_z):
        violation, objective = score(best_z, model, policy, pmax)
        if not np.isfinite(violation).all():
            raise ValueError("No in-domain incumbent")
        for i in rows:
            histories[i].append(
                {
                    "generation": int(generation),
                    "stage": stage,
                    "violation": float(violation[i]),
                    "objective": float(objective[i]),
                    "power_MW": float(best_z[i, 0]),
                    "proposals": int(proposals[i]),
                }
            )

    x, z, v, obj = evaluate(np.stack([_initialize(rng, f, top, k) for rng in rngs]))
    leader = np.lexsort((-z[..., 0], obj, v), axis=1)[:, 0]
    record(0, "de", z[rows, leader])
    for g in range(1, generations + 1):
        tx, tz, tv, to = evaluate(
            np.stack([_trial(rngs[i], x[i], leader[i]) for i in rows])
        )
        better = (tv < v) | (
            (tv == v) & ((to < obj) | ((to == obj) & (tz[..., 0] >= z[..., 0])))
        )
        for old, new in ((x, tx), (z, tz), (v, tv), (obj, to)):
            old[better] = new[better]
        leader = np.lexsort((-z[..., 0], obj, v), axis=1)[:, 0]
        if g % 50 == 0 or g == generations:
            record(g, "de", z[rows, leader])

    # Refine the feasible incumbent or least-violating guide on each path.
    # Place the incumbent first so exact ties stop the local pass.
    bx, bz = x[rows, leader], z[rows, leader]
    for dy, dp in STEPS:
        active = list(rows)
        for _ in range(budget.local_passes):
            trials = [_near(f, bx[i], dy, dp) for i in active]
            batch = np.vstack(trials)
            if not len(batch):
                break
            values = reference_metrics(f, batch)
            moving = []
            offset = 0
            for i, t in zip(active, trials):
                part = values[offset : offset + len(t)]
                offset += len(t)
                proposals[i] += len(t)
                clipped[i] += np.count_nonzero(part[:, -1])
                candidates = np.vstack((bz[i], part))
                vi, oi = score(candidates, model, policy, pmax)
                winner = np.lexsort((-candidates[:, 0], oi, vi))[0]
                if winner:
                    bx[i], bz[i] = t[winner - 1], candidates[winner]
                    moving.append(i)
            if not moving:
                break
            active = moving
    record(generations, "polish", bz)
    return [
        {
            "x": bx[i].copy(),
            "z": bz[i].copy(),
            "proposals": int(proposals[i]),
            "clipped": int(clipped[i]),
            "history": histories[i],
        }
        for i in rows
    ]


def solve(farm, model, policy, anchors, seed, *, population=84, generations=200):
    """One restart with the same seed stream as its batched counterpart."""
    return solve_many(
        farm,
        model,
        policy,
        anchors,
        [seed],
        population=population,
        generations=generations,
    )[0]
