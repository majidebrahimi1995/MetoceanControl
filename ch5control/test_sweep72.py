"""Plan, continuation and restart tests using synthetic predictions only."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import sweep72 as sweep


def prediction(power, structural=1.0, fairlead=1.0, clipped=False):
    loads = [structural, 1.0, 1.0, fairlead]
    return np.array([power, *loads, *loads, float(clipped)])


def toy_pool():
    # The two lower-power commands give opposite signs at adjacent floors.
    z = np.stack(
        [
            prediction(98.75, 1.020, 0.998),
            prediction(99.0, 1.015, 1.002),
            prediction(100.0, 1.000, 1.005),
            prediction(101.0, 1.000, 0.900, True),
        ]
    )
    x = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    return {"toy": (x, z, 100.0)}


def records(values, earlier=None):
    rows = []
    for i, value in enumerate(values):
        z = prediction(value)
        earlier_power = value if earlier is None else earlier[i]
        rows.append(
            {
                "z": z.tolist(),
                "history": [
                    {
                        "generation": generation,
                        "stage": stage,
                        "violation": 0.0,
                        "objective": -power,
                    }
                    for generation, stage, power in (
                        (100, "de", earlier_power),
                        (200, "de", value),
                        (200, "polish", value),
                    )
                ],
            }
        )
    return rows


class SweepPlan(unittest.TestCase):
    def test_exact_grid_and_identifiers(self):
        plan = sweep.design()
        self.assertEqual(
            set(plan["cases"]), {"1T", "3T", "4T", "5T", "1S", "3S", "4S", "5S"}
        )
        self.assertEqual(set(plan["models"]), {"A", "D"})
        self.assertEqual(plan["points"], 1216)
        self.assertEqual(plan["points_per_case_model"], 76)
        self.assertEqual(len(set(sweep.keys())), 1216)
        self.assertEqual(set(sweep.TAUS), {i / 1000 for i in range(970, 1071, 5)})
        self.assertEqual(
            set(sweep.FLOORS),
            {0.94, 0.97, *[i / 10000 for i in range(9800, 10001, 25)]},
        )
        self.assertEqual(set(sweep.CAPS), {1.0, 1.01, 1.025, 1.05})
        self.assertEqual(
            Counter(p[0] for p in sweep.GRID), {"power": 21, "all": 11, "fairlead": 44}
        )
        names = {sweep.identifier(p): p for p in sweep.GRID}
        self.assertEqual(len(names), 76)
        self.assertEqual(names["S1"], ("power", 1.01, None))
        self.assertEqual(names["S2"], ("power", 1.025, None))
        self.assertEqual(names["S3"], ("all", 0.99, None))
        self.assertEqual(names["S4"], ("fairlead", 0.99, 1.025))
        self.assertEqual(len(set(sweep.SEEDS)), 16)

    def test_grid_adjacency_and_two_phases(self):
        edges = 0
        for p in sweep.GRID:
            adjacent = list(sweep.neighbours(p))
            self.assertEqual(len(set(adjacent)), len(adjacent))
            for q in adjacent:
                self.assertIn(q, sweep.GRID)
                self.assertIn(p, list(sweep.neighbours(q)))
                self.assertEqual(p[0], q[0])
                self.assertEqual(sum(a != b for a, b in zip(p, q)), 1)
                self.assertEqual(sweep.phase(p), 1 - sweep.phase(q))
                edges += 1
        self.assertEqual(edges, 2 * (20 + 10 + 4 * 10 + 3 * 11))
        self.assertEqual(
            set(sweep.neighbours(("fairlead", 0.99, 1.025))),
            {
                ("fairlead", 0.9875, 1.025),
                ("fairlead", 0.9925, 1.025),
                ("fairlead", 0.99, 1.01),
                ("fairlead", 0.99, 1.05),
            },
        )

    def test_primary_and_extra_scheduling(self):
        all_keys = sweep.keys()
        prior_keys = [
            key
            for key in all_keys
            if key[2][0] == "power"
            or (0.98 <= key[2][1] < 1.0 and key[2][2] in (None, 1.025))
        ]
        self.assertEqual(len(prior_keys), 592)
        prior = {
            key: sweep.OPEN if i < 8 else sweep.VERIFIED
            for i, key in enumerate(prior_keys)
        }
        waves = []

        def capture(out, name, targets, pools, workers, seeds, generations):
            waves.append((name, set(targets), tuple(seeds), generations))
            return {key: [] for key in targets}

        report = Mock(return_value={"complete": True})
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, sweep_report=SimpleNamespace(report=report)),
            patch.object(sweep, "screen", return_value=({}, prior, {})),
            patch.object(sweep, "winners", return_value={}),
            patch.object(sweep, "_wave", side_effect=capture),
            patch.object(
                sweep, "follow_up", return_value={prior_keys[0]: {"unresolved"}}
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            sweep.run(Path(tmp), 72, None, None, 300)
        report.assert_called_once()
        self.assertEqual(len(waves), 3)
        primary = waves[0][1] | waves[1][1]
        self.assertEqual(len(primary), 632)
        self.assertFalse(waves[0][1] & waves[1][1])
        self.assertEqual(
            primary, (set(sweep.keys()) - set(prior)) | set(prior_keys[:8])
        )
        for i, (_, targets, seeds, generations) in enumerate(waves[:2]):
            self.assertEqual({sweep.phase(p) for _, _, p in targets}, {i})
            self.assertEqual(seeds, sweep.SEEDS[:8])
            self.assertEqual(generations, 300)
        self.assertEqual(waves[2][1:], ({prior_keys[0]}, sweep.SEEDS[8:], 300))


@patch.object(sweep, "cases", lambda: {"toy": None})
class SweepContinuation(unittest.TestCase):
    def test_exact_pmax_survives_batch_roundoff_with_strict_caps(self):
        from sweep_de import reference_metrics, solve

        def evaluate(x):
            z = np.where(x[:, 0] == 0.0, 95.0, 100.0)
            # All non-reference commands miss the floor by one ulp.
            power = np.nextafter(z, 0.0)
            loads = {"ratios": np.ones((len(x), 1, 4))}
            return {
                "power": power,
                "A": loads,
                "D": loads,
                "clipped": np.zeros(len(x), bool),
            }

        farm = SimpleNamespace(
            n=1,
            zero=np.zeros(2),
            pmax=np.array([1.0, 0.0]),
            low=np.array([-2.0, 0.0]),
            high=np.array([2.0, 1.0]),
            evaluate=evaluate,
            refs={"power": [95.0, 100.0]},
        )
        x = np.array([farm.zero, farm.pmax, [0.99, 0.0]])
        z = reference_metrics(farm, x)
        np.testing.assert_array_equal(z, sweep.batch(farm, x))
        np.testing.assert_array_equal(z[:, 0], [95.0, 100.0, np.nextafter(100.0, 0.0)])
        run = solve(
            farm, "D", ("fairlead", 1.0, 1.0), x, 912, population=8, generations=2
        )
        np.testing.assert_array_equal(run["x"], farm.pmax)
        self.assertEqual(run["history"][-1]["violation"], 0.0)

    def test_monotonicity_rejects_reversals_on_both_s4_axes(self):
        from sweep_report import check_curves

        # Infinite loss denotes an unresolved setting. Relaxation must not
        # lose feasibility or worsen an available command.
        _, z, pmax = toy_pool()["toy"]
        selected = sweep.winners(toy_pool())
        values = {
            key: float(sweep.loss(z[j], key[1], key[2], pmax))
            if j is not None
            else np.inf
            for key, j in selected.items()
        }
        self.assertEqual(check_curves(values), 2 * (20 + 10 + 40 + 33))
        for policy in (
            ("power", 1.07, None),
            ("all", 0.94, None),
            ("fairlead", 0.94, 1.05),
            ("fairlead", 1.0, 1.05),
        ):
            broken = values.copy()
            broken["toy", "D", policy] = np.inf
            with self.assertRaises(ValueError):
                check_curves(broken)

    def test_adjacent_winner_can_enter_beyond_top_twelve(self):
        key = ("toy", "A", ("power", 1.01, None))
        x = np.column_stack((np.arange(15), np.zeros(15)))
        z = np.stack([prediction(100 - i) for i in range(15)])
        selected = {("toy", "A", q): 14 for q in sweep.neighbours(key[2])}
        start = sweep.starts((x, z, 100.0), key, selected)
        np.testing.assert_array_equal(start, x[[*range(12), 14]])

    def test_relief_crossings_and_exclusions(self):
        pools = toy_pool()
        excluded = ("toy", "A", ("power", 0.97, None))
        unknown = ("toy", "A", ("power", 0.975, None))
        lower = ("toy", "A", ("fairlead", 0.9875, 1.025))
        upper = ("toy", "A", ("fairlead", 0.99, 1.025))
        strict = ("toy", "A", ("fairlead", 0.9875, 1.01))
        chosen = sweep.winners(pools)
        self.assertEqual([chosen[k] for k in (lower, upper, strict)], [0, 1, 2])
        flags = {("toy", "A", "S4")}
        reasons = sweep.follow_up(pools, {excluded: sweep.EXCLUDED}, {}, flags)
        self.assertNotIn(excluded, reasons)
        self.assertEqual(reasons[unknown], {"unresolved"})
        for key in (lower, upper, strict):
            self.assertIn("sign_change", reasons[key])
        self.assertIn("sensitivity", reasons[upper])
        pools["toy"][1][1, 4] = 1.00005
        self.assertIn("near_zero", sweep.follow_up(pools, {}, {}, set())[upper])

    def test_restart_instability_and_late_best_gain(self):
        key = ("toy", "D", ("power", 1.025, None))

        def flags(rows):
            return sweep.follow_up(toy_pool(), {}, {key: rows}, set()).get(key, set())

        self.assertFalse(flags(records([99.0] * 8)))
        self.assertIn("seed_sensitive", flags(records([99.0] * 7 + [99.1])))
        self.assertIn("late_gain", flags(records([99.0] * 8, [98.9] * 8)))
        self.assertNotIn("late_gain", flags(records([99.0] * 8, [99.0] * 7 + [98.9])))
        rows = records([99.0] * 8)
        rows[0]["z"][5] = 1.2
        self.assertIn("inconsistent_feasibility", flags(rows))

    def test_cached_batch_and_replayed_scores(self):
        pools = toy_pool()
        x, z, _ = pools["toy"]
        key = ("toy", "D", ("power", 1.025, None))
        seeds = sweep.SEEDS[:8]
        fake = [
            dict(r, x=x[2], z=z[2], proposals=100, clipped=0)
            for r in records([100.0] * 8)
        ]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sweep, "farm_for"),
            patch.object(sweep, "solve_many", return_value=fake) as search,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            args = (Path(tmp), "primary_1", [key], pools, 1, seeds, 200)
            first = sweep._wave(*args)
            self.assertEqual(first, sweep._wave(*args))
            search.assert_called_once()
            self.assertEqual([a["seed"] for a in first[key]], list(seeds))
            (path,) = (Path(tmp) / "restarts" / "primary_1").glob("*.json")
            anchors = search.call_args.args[3]
            for a, s, g in (
                (anchors[::-1], seeds, 200),
                (anchors, seeds[::-1], 200),
                (anchors, seeds, 300),
            ):
                with self.assertRaises(ValueError):
                    sweep._job((key, a, s, g, path))
            data = json.loads(path.read_text())
            data["rows"][0]["z"][0] += 0.01
            path.write_text(json.dumps(data))
            with self.assertRaises((AssertionError, ValueError)):
                sweep._wave(*args)
            data["rows"][0]["x"][0] += 0.001
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                sweep._job((key, anchors, seeds, 200, path))
            search.assert_called_once()


if __name__ == "__main__":
    unittest.main()
