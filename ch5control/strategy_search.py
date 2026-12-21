"""Constrained DE on static yaw and pitch offsets. All proposals compete under A and D."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from farm import MODELS

HERE = Path(__file__).resolve().parent
TAUS = tuple(i / 1000 for i in range(970, 1071, 5))
FLOORS = (0.980, 0.990, 0.995)
STRUCTURAL_CAP = 1.025
MAIN = {
    "S1": ("power", 1.010),
    "S2": ("power", 1.025),
    "S3": ("all", 0.990),
    "S4": ("fairlead", 0.990),
}
POLICIES = (
    [("power", t) for t in TAUS]
    + [(g, v) for g in ("all", "fairlead") for v in FLOORS]
    + [("all", 0.0)]
)
# Extra DE populations seed the sensitivity curves, including a no-floor diagnostic.
TARGETS = list(MAIN.values()) + [
    ("power", 1.070),
    ("all", 0.0),
    ("fairlead", 0.980),
    ("fairlead", 0.995),
]
STEPS = ((3.0, 0.5), (1.0, 0.2), (0.30, 0.05), (0.06, 0.02), (0.01, 0.01))
COLUMNS = ["case", "farm", "turbine", "yaw_deg", "pitch_offset_deg"]


@dataclass(frozen=True)
class Budget:
    population: int
    generations: int
    local_passes: int = 5

    def __post_init__(self):
        if self.population < 8 or self.generations < 1 or self.local_passes < 1:
            raise ValueError("Need population >= 8 and positive generations and local passes")


def metrics(result):
    """Columns are absolute MW, four turbine maxima per model, and a clipping flag."""
    z = np.column_stack(
        [result["power"]] + [result[m]["ratios"].max(axis=1) for m in MODELS] + [result["clipped"]]
    )
    if not np.isfinite(z).all() or (z[:, :9] <= 0).any():
        raise ValueError("Invalid farm power or load prediction")
    return z


def scores(z, m, policy, pmax):
    """Return violation and minimization objective, compared lexicographically."""
    goal, v = policy
    start = 1 + 4 * MODELS.index(m)
    ratios = z[:, start : start + 4]
    if goal == "power":
        violation, objective = ratios.max(axis=1) - v, -z[:, 0]
    elif goal in ("all", "fairlead"):
        violation = v - z[:, 0] / pmax
        objective = ratios.max(axis=1)
        if goal == "fairlead":
            violation = np.maximum(violation, ratios[:, :3].max(axis=1) - STRUCTURAL_CAP)
            objective = ratios[:, 3]
    else:
        raise ValueError(f"Unknown objective {goal}")
    return np.where(z[:, -1] != 0, np.inf, np.maximum(0.0, violation)), objective


def best(z, m, policy, pmax, *, guide=False):
    """Feasible winners only. Infeasible guides can steer DE but are never exported."""
    violation, obj = scores(z, m, policy, pmax)
    low = violation.min()
    if not np.isfinite(low) or (low > 0 and not guide):
        return None
    ids = np.flatnonzero(violation == low)
    tied = ids[obj[ids] == obj[ids].min()]
    return int(tied[z[tied, 0].argmax()])


def read_command(df, farm):
    g = df.sort_values("turbine")
    x = np.r_[g.yaw_deg, g.pitch_offset_deg].astype(float)
    if (
        not np.array_equal(g.turbine, np.arange(1, farm.n + 1))
        or not (g.case == farm.key).all()
        or not (g.farm == farm.case.farm).all()
        or not np.isfinite(x).all()
        or not np.array_equal(x, x.round(2))
        or (x < farm.low).any()
        or (x > farm.high).any()
    ):
        raise ValueError(f"Invalid turbine order, farm, bounds or command precision in {farm.key}")
    return x


def initial(f, warm=None):
    """Warm starts contain decisions only. Recompute all power and loads here."""
    anchors = [f.zero, f.pmax]
    if not np.array_equal(f.pmax.round(2), f.pmax):
        raise ValueError("Archived Pmax is not on the command grid")
    for m in MODELS:
        df = pd.read_csv(HERE / f"example_runs/grid_2dp/setpoints_{m}.csv")
        anchors.append(read_command(df[df.case == f.key], f))
    if warm is not None:
        df = pd.read_csv(warm, usecols=COLUMNS + ["id"])
        if df.isna().any().any():
            raise ValueError("Incomplete warm starts")
        for _, grp in df[df.case == f.key].groupby("id", sort=True):
            anchors.append(read_command(grp, f))
    uniform = [
        [a] * f.n + [b] * f.n
        for a in np.arange(-20.0, 21.0, 2.5)
        for b in np.arange(0.0, 3.01, 0.5)
    ]
    return np.unique(
        np.vstack([anchors, np.linspace(f.zero, f.pmax, 101), uniform]).round(2), axis=0
    )


def donors(rng, leaders, count):
    """For best/1/bin, exclude the parent, leader and other difference index."""
    parent = np.arange(count)[None, :]
    arrays = []
    for _ in range(2):
        idx = rng.integers(count, size=(len(leaders), count))
        while True:
            bad = (idx == parent) | (idx == leaders)
            if arrays:
                bad |= idx == arrays[0]
            if not bad.any():
                break
            idx[bad] = rng.integers(count, size=bad.sum())
        arrays.append(idx)
    return arrays


def paired(policies):
    return [(m, p) for m in MODELS for p in policies]


class Campaign:
    """One case and independent restart. Keep compact decision and metric arrays."""

    def __init__(self, farm):
        self.f = farm
        self.pmax = float(farm.refs["power"][1])
        self.archive = []
        self.proposals = self.clipped = 0

    def trial(self, x):
        x = np.clip(x, self.f.low, self.f.high).round(2)
        z = metrics(self.f.evaluate(x))
        self.archive.append((x, z))
        self.proposals += len(x)
        self.clipped += int(z[:, -1].sum())
        return x, z

    def pool(self):
        return tuple(np.vstack(parts) for parts in zip(*self.archive))

    def finalists(self, policies=POLICIES):
        x, z = self.pool()
        ids = [best(z, m, p, self.pmax) for m, p in paired(policies)]
        return np.unique(x[[i for i in ids if i is not None]], axis=0)

    def initialize(self, rng, population, guides, warm=None):
        """Generate the same starts for DE and the independent swarm search."""
        f = self.f
        k, d = population, len(f.zero)
        nt = len(guides)
        x0, z0 = self.trial(initial(f, warm))
        pop = np.empty((nt, k, d))
        elite = max(2, round(k * 12 / 56))
        perturbed = k - 2 * elite
        for row, (m, policy) in enumerate(guides):
            v, obj = scores(z0, m, policy, self.pmax)
            top = x0[np.lexsort((-z0[:, 0], obj, v))[:elite]]
            pop[row, :elite] = top[np.arange(elite) % len(top)]
            base = top[rng.integers(min(len(top), max(1, elite // 2)), size=perturbed)]
            scales = rng.choice([0.001, 0.005, 0.03, 0.10], size=(perturbed, 1))
            pop[row, elite:-elite] = base + rng.normal(size=base.shape) * scales * (f.high - f.low)
            pop[row, -elite:] = rng.uniform(f.low, f.high, (elite, d))

        return pop

    def evolve(self, seed, budget, warm=None, *, policies=TARGETS, callback=None):
        k, d = budget.population, len(self.f.zero)
        rng = np.random.default_rng(seed)
        guides = paired(policies)
        nt = len(guides)
        pop = self.initialize(rng, k, guides, warm)

        def evaluate(group):
            x, z = self.trial(group.reshape(-1, d))
            measures = [
                scores(part, m, policy, self.pmax)
                for (m, policy), part in zip(guides, np.split(z, nt))
            ]
            return (
                x.reshape(nt, k, d).copy(),
                np.asarray(measures).transpose(1, 0, 2),
                z[:, 0].reshape(nt, k).copy(),
            )

        pop, (v, obj), power = evaluate(pop)
        group, member = np.arange(nt)[:, None], np.arange(k)[None, :]
        if callback is not None:
            callback(0)
        for generation in range(1, budget.generations + 1):
            leader = np.lexsort((-power, obj, v), axis=1)[:, :1]
            a, b = donors(rng, leader, k)
            weight = rng.uniform(0.4, 0.95, (nt, 1, 1))
            mutant = pop[group, leader] + weight * (pop[group, a] - pop[group, b])
            cross = rng.random(pop.shape) < rng.uniform(0.18, 0.88, (nt, 1, 1))
            cross[group, member, rng.integers(d, size=(nt, k))] = True
            trial, (tv, to), tp = evaluate(np.where(cross, mutant, pop))
            better = (tv < v) | ((tv == v) & ((to < obj) | ((to == obj) & (tp >= power))))
            for old, new in ((pop, trial), (v, tv), (obj, to), (power, tp)):
                old[better] = new[better]
            if callback is not None:
                callback(generation)

    def refine(self, policies, passes, *, sweep=False):
        f = self.f
        full_x, full_z = self.pool()
        targets = paired(policies)
        if sweep:
            targets = [(m, p) for m, p in targets if best(full_z, m, p, self.pmax) is not None]
        if not targets:
            return

        def leaders(x, z):
            ids = [best(z, m, p, self.pmax, guide=True) for m, p in targets]
            return x[ids], z[ids]

        x, z = leaders(full_x, full_z)
        steps = ((0.5, 0.1), (0.1, 0.03), (0.02, 0.01), (0.01, 0.01)) if sweep else STEPS
        for dy, dp in steps:
            delta = np.array(
                [
                    (a, b)
                    for a in (-dy, 0.0, dy)
                    for b in (-dp, 0.0, dp)
                    if (a or b) and not (sweep and a and b)
                ]
            )
            for _ in range(passes):
                rows = []
                for current in np.unique(x, axis=0):
                    group = np.tile(current, (f.n, len(delta) + (0 if sweep else 3), 1))
                    for i in range(f.n):
                        j = i + f.n
                        group[i, : len(delta)][:, [i, j]] += delta
                        if not sweep:
                            group[i, -3:, i] = [0.0, current[i], 0.0]
                            group[i, -3:, j] = [current[j], 0.0, 0.0]
                    rows.append(group.reshape(-1, len(current)))
                    rows.append(
                        current + np.geomspace(0.0001, 0.9, 18)[:, None] * (f.pmax - current)
                    )
                    if not sweep:
                        rows.append(current * np.linspace(0.96, 1.04, 13)[:, None])
                trial = np.unique(np.clip(np.vstack(rows), f.low, f.high).round(2), axis=0)
                xx, zz = self.trial(trial)
                nx, nz = leaders(np.vstack([x, xx]), np.vstack([z, zz]))
                if np.array_equal(nx, x):
                    break
                x, z = nx, nz
