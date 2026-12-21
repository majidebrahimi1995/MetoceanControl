"""Paired DE generation and seed sensitivity for the four Chapter 5 designs.

The first eight restarts are a subset of the sixteen. Checkpoints share the
same DE trajectory. Local refinements never feed back into the DE population.
"""

import json
from pathlib import Path

from benchmark import PROBLEMS, record
from benchmark import SEEDS as FIRST_SEEDS

# isort: split
import numpy as np
import pandas as pd

from challenge import EXTRA_SEEDS
from optimize import Farm, cases, check_assets, check_parity
from strategies import file_digest, policy_name, replay
from strategy_search import MAIN, Budget, Campaign, best, scores

SEEDS = FIRST_SEEDS + EXTRA_SEEDS
CHECKPOINTS = (100, 200, 300, 400, 500)
BANKS = (8, 16)
POPULATION = 84
PASSES = 8
TOLERANCE = 0.01
GROUP = ["case", "model", "strategy"]


def _save(path, **items):
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **items)
    tmp.replace(path)


def _csv(path, table):
    tmp = path.with_suffix(".partial.csv")
    table.to_csv(tmp, index=False)
    tmp.replace(path)


def _loss(z, model, policy, pmax):
    """Power loss in points of Pmax, or peak DEL change in points of Greedy."""
    violation, obj = scores(z, model, policy, pmax)
    if (violation != 0).any() or not np.isfinite(obj).all():
        raise ValueError("Missing or infeasible sensitivity winner")
    return 100 * (1 + obj / pmax) if policy[0] == "power" else 100 * (obj - 1)


def _de(task):
    key, seed, folder = task
    path = folder / f"{key}_{seed}.npz"
    farm = Farm(key)
    check_parity(farm)
    pmax = float(farm.refs["power"][1])
    end = CHECKPOINTS[-1]
    if not path.exists():
        campaign = Campaign(farm)
        rows = []

        def capture(g):
            record(campaign, g, rows, 0)
            # record carries the eight incumbents forward. Keep no full archive.
            campaign.archive.clear()

        campaign.evolve(
            seed, Budget(POPULATION, end), policies=MAIN.values(), callback=capture
        )
        g, n, x, z = map(np.array, zip(*rows))
        if not np.array_equal(g, np.arange(end + 1)):
            raise ValueError("Missing generation callback")
        _save(
            path,
            case=key,
            seed=seed,
            n=n,
            x=x,
            z=z,
            pmax=pmax,
            clipped=campaign.clipped,
        )
    with np.load(path, allow_pickle=False) as data:
        x, z, n = data["x"], data["z"], data["n"]
        size = len(PROBLEMS)
        if (
            str(data["case"]) != key
            or int(data["seed"]) != seed
            or not np.isclose(float(data["pmax"]), pmax, rtol=0, atol=1e-8)
            or x.shape != (end + 1, size, 2 * farm.n)
            or z.shape != (end + 1, size, 10)
            or n.shape != (end + 1,)
            or not (np.diff(n) == POPULATION * size).all()
            or not np.array_equal(x, x.round(2))
            or not ((x >= farm.low) & (x <= farm.high)).all()
            or not np.isfinite(z).all()
        ):
            raise ValueError(f"Bad restart data in {path}")
        clipped = int(data["clipped"])
    losses = np.column_stack(
        [_loss(z[:, j], m, p, pmax) for j, (m, p) in enumerate(PROBLEMS)]
    )
    if (np.diff(losses, axis=0) > 1e-8).any():
        raise ValueError(f"Worsening DE history in {path}")
    idx = list(CHECKPOINTS)
    return key, seed, x[idx], z[idx], losses[idx], n[idx], clipped


def _polish(task):
    """Refine the eight leaders for a single checkpoint and one bank of seeds."""
    key, generation, bank, folder, x, z = task
    farm = Farm(key)
    check_parity(farm)
    c = Campaign(farm)
    path = folder / f"{key}_{generation}_{bank}.npz"
    x = x.reshape(-1, 2 * farm.n)
    z = z.reshape(-1, 10)
    _, checked = c.trial(x)
    np.testing.assert_allclose(checked, z, rtol=0, atol=1e-8)
    raw = [best(checked, m, p, c.pmax) for m, p in PROBLEMS]
    if None in raw:
        raise ValueError("Missing feasible checkpoint incumbent")
    if not path.exists():
        c.refine(MAIN.values(), PASSES)
        xx, zz = c.pool()
        ids = [best(zz, m, p, c.pmax) for m, p in PROBLEMS]
        _save(
            path, inputs=x, commands=xx[ids], proposals=c.proposals, clipped=c.clipped
        )
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["inputs"], x)
        commands = data["commands"]
        if commands.shape != (len(PROBLEMS), 2 * farm.n) or not np.array_equal(
            commands, commands.round(2)
        ):
            raise ValueError(f"Bad local commands in {path}")
        proposals, clipped = int(data["proposals"]), int(data["clipped"])
    rows, controls = [], []
    for j, (model, policy) in enumerate(PROBLEMS):
        strategy = policy_name(policy)
        xj = commands[j]
        uid = f"sens_{key}_{model}_{strategy}_{generation}_{bank}"
        report = replay(farm, xj, model, policy)
        raw_score = _loss(checked[[raw[j]]], model, policy, c.pmax)[0]
        refined_score = {
            "power": 100 - report["retained_pct"],
            "all": report["overall_peak_pct"],
            "fairlead": report["FTmax_peak_pct"],
        }[policy[0]]
        if not np.isfinite(refined_score) or refined_score > raw_score + 1e-8:
            raise ValueError(f"Scalar replay disagrees with refinement in {path}")
        rows.append(
            dict(
                case=key,
                model=model,
                strategy=strategy,
                generation=generation,
                restarts=bank,
                raw_pp=raw_score,
                refined_pp=refined_score,
                id=uid,
                **report,
            )
        )
        for t in range(farm.n):
            controls.append(
                {
                    "id": uid,
                    "case": key,
                    "farm": farm.case.farm,
                    "turbine": t + 1,
                    "yaw_deg": xj[t],
                    "pitch_offset_deg": xj[t + farm.n],
                }
            )
    count = {
        "case": key,
        "generation": generation,
        "restarts": bank,
        "proposals": proposals,
        "clipped": clipped,
    }
    return rows, controls, count


def _summarize(table):
    """Compare nested budgets. Keep original refined scores even when they worsen."""
    table = table.sort_values(GROUP + ["restarts", "generation"]).reset_index(drop=True)
    by_bank = table.groupby(GROUP + ["restarts"])
    table["cumulative_pp"] = by_bank.refined_pp.cummin()
    for col in ("raw_pp", "refined_pp", "cumulative_pp"):
        table[f"gain_{col}"] = -by_bank[col].diff()
    table["late_gain_flag"] = (
        table[["gain_raw_pp", "gain_cumulative_pp"]].max(axis=1) > TOLERANCE
    )
    stability, recommendations = [], []
    for names, part in table.groupby(GROUP):
        labels = dict(zip(GROUP, names))
        banks = {}
        for bank in BANKS:
            b = part[part.restarts == bank]
            if tuple(b.generation) != CHECKPOINTS:
                raise ValueError("Incomplete paired sensitivity table")
            banks[bank] = b[["raw_pp", "cumulative_pp"]].to_numpy()
        if (banks[16][:, 0] > banks[8][:, 0] + 1e-8).any():
            raise ValueError("Nested raw seed banks worsened")
        # A conservative retrospective rule. For generation G check the full
        # gain from G-100 to 500, across raw and best refined scores in both banks.
        remaining = np.stack([a - a[-1] for a in banks.values()]).max(axis=(0, 2))
        acceptable = [
            g for g, gain in zip(CHECKPOINTS[1:], remaining[:-1]) if gain <= TOLERANCE
        ]
        for j, g in enumerate(CHECKPOINTS):
            raw, refined = banks[8][j] - banks[16][j]
            stability.append(
                dict(
                    **labels,
                    generation=g,
                    raw_8_to_16_pp=raw,
                    cumulative_8_to_16_pp=refined,
                    seed_sensitive=max(raw, abs(refined)) > TOLERANCE,
                    worst_remaining_pp=remaining[j],
                )
            )
        recommendations.append(
            dict(
                **labels,
                generations=acceptable[0] if acceptable else CHECKPOINTS[-1],
                plateau_confirmed=bool(acceptable),
                last_interval_max_pp=remaining[-2],
                seed_sensitive=stability[-1]["seed_sensitive"],
            )
        )
    return table, pd.DataFrame(stability), pd.DataFrame(recommendations)


def run(out: Path, workers: int):
    """Run after the cluster driver has checked the frozen inputs and resume stamp."""
    from cluster72 import run_tasks

    check_assets()
    keys = list(cases())
    if len(set(SEEDS)) != 16 or len(SEEDS) != 16 or workers < 1:
        raise ValueError("Expected 16 distinct seeds and at least one worker")
    de, local = out / "histories", out / "refinements"
    for folder in (de, local):
        folder.mkdir(parents=True, exist_ok=True)
    marker = out / "decision.json"
    marker.unlink(missing_ok=True)
    jobs = [(key, seed, de) for seed in SEEDS for key in keys]
    paths = run_tasks(_de, jobs, workers, "sensitivity DE")
    data = {}
    detail, counts = [], []
    for key, seed, x, z, losses, n, clipped in paths:
        data[key, seed] = x, z
        counts.append(
            {"case": key, "seed": seed, "proposals": n[-1], "clipped": clipped}
        )
        for i, g in enumerate(CHECKPOINTS):
            for j, (m, p) in enumerate(PROBLEMS):
                detail.append(
                    {
                        "case": key,
                        "seed": seed,
                        "model": m,
                        "strategy": policy_name(p),
                        "generation": g,
                        "loss_pp": losses[i, j],
                        "power_MW": z[i, j, 0],
                    }
                )
    _csv(out / "per_seed.csv", pd.DataFrame(detail))
    _csv(out / "de_counts.csv", pd.DataFrame(counts))
    jobs = []
    for bank in BANKS:
        for i, g in enumerate(CHECKPOINTS):
            for key in keys:
                x, z = [
                    np.stack([data[key, s][j][i] for s in SEEDS[:bank]]) for j in (0, 1)
                ]
                jobs.append((key, g, bank, local, x, z))
    batches = run_tasks(_polish, jobs, workers, "sensitivity local replay")
    table, stability, recommendations = _summarize(
        pd.DataFrame([r for batch, _, _ in batches for r in batch])
    )
    if len(recommendations) != len(keys) * len(PROBLEMS):
        raise ValueError("Incomplete sensitivity report")
    # Retain the best command for each strategy and bank, preferring higher
    # power among exact objective ties. Full tables allow independent replay.
    selected = table.sort_values(
        ["refined_pp", "power_MW", "generation"], ascending=[True, False, True]
    ).drop_duplicates(GROUP + ["restarts"])
    controls = pd.DataFrame([r for _, batch, _ in batches for r in batch])
    _csv(out / "local_counts.csv", pd.DataFrame([r for _, _, r in batches]))
    _csv(out / "sensitivity.csv", table)
    _csv(out / "stability.csv", stability)
    _csv(out / "recommendations.csv", recommendations)
    _csv(out / "commands.csv", controls)
    _csv(out / "warm.csv", controls[controls.id.isin(selected.id)])
    decision = {
        "population": POPULATION,
        "seeds": SEEDS,
        "checkpoints": CHECKPOINTS,
        "local_passes": PASSES,
        "generations": int(recommendations.generations.max()),
        "tolerance_pp": TOLERANCE,
        "problems": len(recommendations),
        "unconfirmed_count": int((~recommendations.plateau_confirmed).sum()),
        "plateau_confirmed": bool(recommendations.plateau_confirmed.all()),
        "seed_sensitive_count": int(recommendations.seed_sensitive.sum()),
        "warm_sha256": file_digest(out / "warm.csv"),
        "criterion": (
            "Use the maximum recommended budget across problems. Choose the first G >= 200 "
            "with <= 0.01 pp gain from G-100 to 500 for both raw DE and cumulative refined "
            "scores in both restart banks. Otherwise use 500 and flag unconfirmed."
        ),
        "note": (
            "Empirical budget check for S1–S4 only. Seed sensitivity compares 8 and 16 "
            "at 500. No global optimum or FAST.Farm validation is implied."
        ),
    }
    tmp = marker.with_suffix(".partial.json")
    tmp.write_text(json.dumps(decision, indent=2) + "\n")
    tmp.replace(marker)
    print(json.dumps(decision, indent=2), flush=True)
    return decision
