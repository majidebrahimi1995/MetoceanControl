"""Archive-aware epsilon-constraint sweep. No controller or FAST.Farm calls."""

from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from zipfile import ZipFile

from cluster72 import atomic_json, run_tasks
from optimize import Farm, cases, check_assets, check_parity, HERE
from strategies import file_digest
from strategy_search import MAIN, MODELS, TAUS, read_command
from sweep_de import reference_metrics, score, solve_many

import numpy as np
import pandas as pd

FLOORS = (0.94, 0.97, 0.98, 0.9825, 0.985, 0.9875, 0.99, 0.9925, 0.995, 0.9975, 1.0)
CAPS = (1.0, 1.01, 1.025, 1.05)
GRID = tuple(
    [("power", t, None) for t in TAUS]
    + [("all", p, None) for p in FLOORS]
    + [("fairlead", p, cap) for cap in CAPS for p in FLOORS]
)
# Fresh streams, separate from sensitivity and the original campaign.
SEEDS = (
    20101,
    21211,
    22303,
    23417,
    24509,
    25609,
    26701,
    27803,
    30103,
    31219,
    32303,
    33409,
    34501,
    35603,
    36709,
    37811,
)
TOLERANCE = 0.01
VERIFIED, EXCLUDED, OPEN = (
    "verified",
    "excluded_by_upstream_bound",
    "no_feasible_command_found",
)
BOUND_DIGEST = "6e218385c5bf1950ed5e2caf0d936d7025e49cc99be16441cbe2f2d222b7f3c6"


def design():
    return dict(
        cases=list(cases()),
        models=MODELS,
        power_caps=TAUS,
        floors=FLOORS,
        structural_caps=CAPS,
        points_per_case_model=len(GRID),
        points=len(GRID) * len(cases()) * len(MODELS),
        population=84,
        primary_seeds=SEEDS[:8],
        follow_up_seeds=SEEDS[8:],
        tolerance_pp=TOLERANCE,
        precision_deg=0.01,
    )


def identifier(p):
    goal, v, cap = p
    if cap in (None, 1.025):
        for name, pair in MAIN.items():
            if pair == p[:2]:
                return name
    return f"{goal}_{v:.4f}" + ("" if cap is None else f"_cap{cap:.3f}")


def fields(key):
    case, model, p = key
    goal, v, cap = p
    return dict(
        case=case,
        model=model,
        strategy=identifier(p),
        objective=goal,
        tau=v if goal == "power" else None,
        power_floor=v if goal != "power" else None,
        structural_cap=cap,
    )


def keys():
    return [(k, m, p) for k in cases() for m in MODELS for p in GRID]


def archive_tables(path):
    with ZipFile(path) as src:
        cfg = json.loads(src.read("final/settings.json"))
        if cfg["assets_sha256"] != check_assets() or cfg["precision_deg"] != 0.01:
            raise ValueError("Check the frozen campaign assets and grid")
        for name in (
            "front_bound.py",
            "model.py",
            "farm.py",
            "../chapter4/pmax/optimize.py",
            "../chapter4/selected_pywake.py",
            "../chapter4/joint_pywake.py",
            "../pywake/calibration/calibrate_pywake_t2.py",
        ):
            if file_digest(HERE / name) != cfg["sources"][name]:
                raise ValueError(f"{name} differs from the frozen archive")
        if hashlib.sha256(src.read("final/bounds.csv")).hexdigest() != BOUND_DIGEST:
            raise ValueError(
                "The first-rotor proof differs from Chapter5_convergence.zip"
            )

        def table(name):
            return pd.read_csv(
                src.open("final/" + name + ".csv"), float_precision="round_trip"
            )

        t, d, b = table("turbines"), table("strategies"), table("bounds")
    limits = {(r.case, r.model): r.lower_bound for r in b.itertuples()}
    prior = {}
    known = set(cases())
    for r in d.itertuples():
        if r.objective == "reference" or r.power_floor == 0:
            continue
        p = (
            r.objective,
            r.tau if r.objective == "power" else r.power_floor,
            r.structural_cap if r.objective == "fairlead" else None,
        )
        key = (r.case, r.model, p)
        if (
            p not in GRID
            or key in prior
            or r.case not in known
            or r.model not in MODELS
        ):
            raise ValueError(f"Unknown or duplicate archived setting {key}")
        excluded = p[0] == "power" and p[1] < limits[key[:2]] - 1e-9
        if excluded != (r.status == EXCLUDED):
            raise ValueError("Inconsistent upstream proof")
        prior[key] = r.status
    if (
        Counter(prior.values()) != Counter({VERIFIED: 510, EXCLUDED: 74, OPEN: 8})
        or t.command_id.nunique() != 373
        or t.command_id.isna().any()
        or set(t.case) != known
    ):
        raise ValueError(
            "Expected the archived final tables with 373 case-command pairs"
        )
    return t, prior, limits


@lru_cache(maxsize=1)
def farm_for(key):
    f = Farm(key)
    check_parity(f)
    # Match the scalar reference even for a floor of exactly 100%.
    for i, cmd in enumerate((f.zero, f.pmax)):
        ref = f.replay(cmd, f.evaluate(cmd))
        f.refs["power"][i] = ref["power"][0]
    return f


def batch(f, x):
    return np.vstack(
        [reference_metrics(f, x[i : i + 512]) for i in range(0, len(x), 512)]
    )


def _screen_case(task):
    k, t = task
    f = farm_for(k)
    x = np.array([read_command(g, f) for _, g in t.groupby("command_id", sort=True)])
    if len(np.unique(x, axis=0)) != len(x) or any(
        not (x == r).all(axis=1).any() for r in (f.zero, f.pmax)
    ):
        raise ValueError(f"{k} missing references or duplicate setpoints")
    return k, (x, batch(f, x), float(f.refs["power"][1]))


def rank(pool, model, p):
    x, z, pmax = pool
    v, o = score(z, model, p, pmax)
    ids = np.lexsort((-z[:, 0], o, v))
    return ids, v, o


def winners(pools):
    selected = {}
    for key in keys():
        k, m, p = key
        ids, v, _ = rank(pools[k], m, p)
        selected[key] = int(ids[0]) if v[ids[0]] == 0 else None
    return selected


def screen(archive, workers):
    t, prior, limits = archive_tables(archive)
    pools = dict(
        run_tasks(
            _screen_case,
            [(k, t[t.case == k]) for k in cases()],
            workers,
            "Archive replay",
        )
    )
    best = winners(pools)
    for key, status in prior.items():
        if (
            status == VERIFIED
            and best[key] is None
            or status == EXCLUDED
            and best[key] is not None
        ):
            raise ValueError(f"Archived feasibility mismatch for {key}")
    new = [k for k in best if k not in prior]
    n = sum(best[k] is not None for k in new)
    print(
        f"373 commands | {len(best)} settings | {len(new)} new ({n} with a feasible start, {len(new) - n} open) | 8 previously unresolved",
        flush=True,
    )
    return pools, prior, limits


def _add(pools, extras, workers):
    tasks = []
    for k, cmds in extras.items():
        if len(cmds):
            x, z, _ = pools[k]
            seen = set(map(tuple, x))
            new = np.array(
                [a for a in np.unique(np.array(cmds), axis=0) if tuple(a) not in seen]
            )
            if len(new):
                tasks.append((k, new))
    for k, xn, zn in run_tasks(_evaluate, tasks, workers, "Cross-model pool"):
        x, z, pmax = pools[k]
        pools[k] = (np.vstack((x, xn)), np.vstack((z, zn)), pmax)


def _evaluate(task):
    k, x = task
    return k, x, batch(farm_for(k), x)


def _warm(task):
    k, table = task
    f = farm_for(k)
    return k, [read_command(g, f) for _, g in table.groupby("id")]


def neighbours(p):
    goal, v, cap = p
    axis = TAUS if goal == "power" else FLOORS
    i = axis.index(v)
    for j in (i - 1, i + 1):
        if 0 <= j < len(axis):
            yield goal, axis[j], cap
    if cap is not None:
        i = CAPS.index(cap)
        for j in (i - 1, i + 1):
            if 0 <= j < len(CAPS):
                yield goal, v, CAPS[j]


def phase(p):
    """Checkerboard order lets the second half use solved adjacent settings."""
    goal, v, cap = p
    return (
        (TAUS if goal == "power" else FLOORS).index(v)
        + (CAPS.index(cap) if cap is not None else 0)
    ) % 2


def starts(pool, key, selected):
    k, m, p = key
    x, z, _ = pool
    ids, v, _ = rank(pool, m, p)
    take = list(ids[np.isfinite(v[ids])][:12])
    for q in neighbours(p):
        j = selected[k, m, q]
        if j is not None:
            take.append(j)
    return x[list(dict.fromkeys(take))]


def _job(task):
    key, anchors, seeds, generations, path = task
    k, m, p = key
    signature = dict(
        **fields(key),
        seeds=list(seeds),
        generations=generations,
        anchors_sha256=hashlib.sha256(anchors.tobytes()).hexdigest(),
    )
    if not path.exists():
        a = solve_many(
            farm_for(k), m, p, anchors, seeds, population=84, generations=generations
        )
        rows = [
            dict(r, x=r["x"].tolist(), z=r["z"].tolist(), seed=seed)
            for seed, r in zip(seeds, a)
        ]
        atomic_json(path, dict(signature=signature, rows=rows))
    data = json.loads(path.read_text())
    rows = data["rows"]
    if data["signature"] != signature or [a["seed"] for a in rows] != list(seeds):
        raise ValueError(f"Incompatible restart {path}")
    for a in rows:
        x = np.asarray(a["x"])
        if (
            x.shape != (anchors.shape[1],)
            or not np.isfinite(x).all()
            or not np.array_equal(x, x.round(2))
            or a["history"][-1]["stage"] != "polish"
            or a["history"][-1]["generation"] != generations
        ):
            raise ValueError(f"Invalid restart {path}")
    return key, rows


def _wave(out, name, targets, pools, workers, seeds, generations):
    folder = out / "restarts" / name
    folder.mkdir(exist_ok=True, parents=True)
    selected = winners(pools)
    tasks = []
    for key in targets:
        k, m, p = key
        tasks.append(
            (
                key,
                starts(pools[k], key, selected),
                seeds,
                generations,
                folder / f"{k}_{m}_{identifier(p)}.json",
            )
        )
    rows = dict(run_tasks(_job, tasks, workers, name))
    extras = defaultdict(list)
    for key, results in rows.items():
        extras[key[0]].extend(a["x"] for a in results)
    _add(pools, extras, workers)
    # Validate resumed scores against a new evaluation of the actual decisions.
    lookup = {k: {tuple(a): b for a, b in zip(x, z)} for k, (x, z, _) in pools.items()}
    for key, results in rows.items():
        for r in results:
            true = lookup[key[0]][tuple(r["x"])]
            np.testing.assert_allclose(r["z"], true, atol=1e-8, rtol=0)
            r["z"] = true.tolist()
    return rows


def loss(z, model, p, pmax):
    v, o = score(np.asarray(z), model, p, pmax)
    values = 100 * (1 + o / pmax) if p[0] == "power" else 100 * (o - 1)
    return np.where(v == 0, values, np.inf)


def follow_up(pools, prior, primary, flags):
    reasons = defaultdict(set)
    selected = winners(pools)
    for key, j in selected.items():
        if prior.get(key) == EXCLUDED:
            continue
        k, m, p = key
        _, z, pmax = pools[k]
        if j is None:
            reasons[key].add("unresolved")
        if key in primary:
            rows = primary[key]
            scores = loss([a["z"] for a in rows], m, p, pmax)
            if not np.isfinite(scores).all():
                reasons[key].add("inconsistent_feasibility")
            elif (
                max(scores[:4].min() - scores.min(), np.sort(scores)[1] - scores.min())
                > TOLERANCE
            ):
                reasons[key].add("seed_sensitive")
            # Compare best feasible raw scores across the seed bank.
            first, last = [], []
            for row in rows:
                trace = row["history"]
                old = next(
                    h for h in trace if h["generation"] == trace[-1]["generation"] - 100
                )
                if old["violation"] == 0:
                    first.append(old["objective"])
                if trace[-2]["violation"] == 0:
                    last.append(trace[-2]["objective"])
            scale = 100 / pmax if p[0] == "power" else 100
            if last and (not first or (min(first) - min(last)) * scale > TOLERANCE):
                reasons[key].add("late_gain")
        if (k, m, identifier(p)) in flags:
            reasons[key].add("sensitivity")
        if j is None or p[0] == "power":
            continue
        value = float(loss(z[j], m, p, pmax))
        if abs(value) <= TOLERANCE:
            reasons[key].add("near_zero")
        for q in neighbours(p):
            other = selected[k, m, q]
            if other is not None and value * float(loss(z[other], m, q, pmax)) < 0:
                reasons[key].add("sign_change")
                reasons[k, m, q].add("sign_change")
    return reasons


def run(out, workers, archive, sensitivity, generations):
    from sweep_report import report

    pools, prior, limits = screen(archive, workers)
    archived = winners(pools)
    atomic_json(out / "design.json", design())
    flags = set()
    if sensitivity:
        bank = pd.read_csv(sensitivity / "warm.csv", float_precision="round_trip")
        if bank.id.nunique() != 128:
            raise ValueError("Expected 128 bank finalists")
        _add(
            pools,
            dict(
                run_tasks(
                    _warm,
                    [(k, bank[bank.case == k]) for k in cases()],
                    workers,
                    "Sensitivity starts",
                )
            ),
            workers,
        )
        df = pd.read_csv(sensitivity / "recommendations.csv")
        flags = {
            (r.case, r.model, r.strategy)
            for r in df.itertuples()
            if not r.plateau_confirmed or r.seed_sensitive
        }
    targets = [k for k in keys() if k not in prior or prior[k] == OPEN]
    if len(targets) != 632:
        raise ValueError("Unexpected primary sweep size")
    primary = {}
    for parity in (0, 1):
        wave = [k for k in targets if phase(k[2]) == parity]
        primary.update(
            _wave(
                out,
                f"primary_{parity + 1}",
                wave,
                pools,
                workers,
                SEEDS[:8],
                generations,
            )
        )
    reasons = follow_up(pools, prior, primary, flags)
    extra = [k for k in keys() if k in reasons]
    print(f"Targeted extra restarts | {len(extra)} settings", flush=True)
    additional = (
        _wave(out, "follow_up", extra, pools, workers, SEEDS[8:], generations)
        if extra
        else {}
    )
    return report(
        out, workers, pools, prior, limits, archived, primary, additional, reasons
    )
