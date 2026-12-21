"""Model-free checks for the dedicated sweep search and seed batching."""

import json
import unittest

import numpy as np
from strategy_search import MAIN, metrics, scores
from sweep_de import score, solve, solve_many


class ToyFarm:
    n = 2
    low = np.array([-20.0, -20.0, 0.0, 0.0])
    high = np.array([20.0, 20.0, 3.0, 3.0])
    zero = np.zeros(4)
    pmax = np.array([10.0, 7.0, 1.0, 1.0])

    def __init__(self):
        self.refs = {"power": [98.49, 100.0]}
        self.batch_sizes = []

    def evaluate(self, x):
        assert np.array_equal(x, x.round(2))
        assert np.all((x >= self.low) & (x <= self.high))
        self.batch_sizes.append(len(x))
        power = 100.0 - ((x - self.pmax) ** 2).sum(axis=1) / 100
        clipped = (x[:, :2] < -7.0).any(axis=1)
        power[clipped] = 1000.0  # Best apparent power must be rejected.
        ratios = np.ones((len(x), self.n, 4))
        ratios[:, :, 0] += x[:, :2] / 500
        ratios[:, :, 3] -= x[:, 2:] / 100
        return {
            "power": power,
            "clipped": clipped,
            "A": {"ratios": ratios},
            "D": {"ratios": ratios * 1.01},
        }


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.f = ToyFarm()
        self.x = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [3.0, 1.0, 0.8, 0.1],
                [12.0, 10.0, 1.5, 2.0],
                [-10.0, -4.0, 1.0, 2.0],
            ]
        )

    def test_main_problem_scores_match_existing(self):
        z = metrics(self.f.evaluate(self.x))
        for model in ("A", "D"):
            for p in MAIN.values():
                cap = 1.025 if p[0] == "fairlead" else None
                np.testing.assert_array_equal(
                    score(z, model, (*p, cap), 100.0), scores(z, model, p, 100.0)
                )

    def test_exact_floors_and_structure(self):
        z = metrics(self.f.evaluate(self.x))
        z[0, 0] = 100
        z[1, 0] = np.nextafter(100.0, 0.0)
        z[1, 1] = 1.0
        z[2, 0] = 100
        z[2, 1] = np.nextafter(1.0, 2.0)
        z[3, 0] = 101
        z[3, 1:4] = 1.025
        violation, objective = score(z, "A", ("fairlead", 1.0, 1.0), 100.0)
        self.assertEqual(violation[0], 0.0)
        self.assertTrue(np.all(violation[1:] > 0.0))
        self.assertTrue(np.isinf(violation[-1]))
        self.assertEqual(score(z, "A", ("fairlead", 1.0, 1.025), 100.0)[0][3], 0.0)
        np.testing.assert_array_equal(objective, z[:, 4])
        with self.assertRaises(ValueError):
            score(z, "A", ("fairlead", 1.0, None), 100.0)

    def test_batched_search_matches_single_restarts_and_order(self):
        f, policy = self.f, ("fairlead", 0.99, 1.025)
        seeds = (3, 44, 5)
        budget = {"population": 8, "generations": 51}
        runs = solve_many(f, "A", policy, self.x, seeds, **budget)
        self.assertEqual(f.batch_sizes[1:53], [8 * len(seeds)] * 52)
        for seed, run in zip(seeds, runs):
            other = solve(f, "A", policy, self.x, seed, **budget)
            for k in ("x", "z"):
                np.testing.assert_array_equal(other[k], run[k])
            np.testing.assert_array_equal(
                metrics(f.evaluate(run["x"][None]))[0], run["z"]
            )
            for k in ("proposals", "clipped", "history"):
                self.assertEqual(other[k], run[k])
            self.assertEqual(run["z"][-1], 0.0)
            self.assertGreater(run["clipped"], 0)
            history = run["history"]
            json.dumps(history, allow_nan=False)
            self.assertEqual([x["generation"] for x in history], [0, 50, 51, 51])
            self.assertEqual(
                [x["stage"] for x in history], ["de", "de", "de", "polish"]
            )
            self.assertEqual(history[-1]["proposals"], run["proposals"])
            self.assertTrue(all(x["violation"] == 0 for x in history))
            keys = [(x["violation"], x["objective"], -x["power_MW"]) for x in history]
            self.assertEqual(keys, sorted(keys, reverse=True))

    def test_unresolved_guide_and_reference_points(self):
        anchors = np.empty((0, 4))
        run = solve(
            self.f, "D", ("power", 0.97, None), anchors, 8, population=8, generations=2
        )
        self.assertAlmostEqual(run["history"][-1]["violation"], 0.04)
        self.assertEqual(run["z"][-1], 0.0)
        run = solve(
            self.f, "A", ("all", 1.0, None), anchors, 8, population=8, generations=2
        )
        np.testing.assert_array_equal(run["x"], self.f.pmax)
        self.assertEqual(run["history"][-1]["violation"], 0.0)

    def test_reject_clipped_winners_and_all_clipped_anchors(self):
        opts = {"population": 8, "generations": 2}
        run = solve(self.f, "A", ("power", 1.07, None), self.x, 3, **opts)
        np.testing.assert_array_equal(run["x"], self.f.pmax)
        self.assertEqual(run["z"][0], 100.0)
        self.assertGreater(run["clipped"], 0)

        def clipped(x):
            z = ToyFarm().evaluate(x)
            z["clipped"][:] = True
            return z

        self.f.evaluate = clipped
        with self.assertRaisesRegex(ValueError, "All anchors"):
            solve(self.f, "A", ("power", 1.07, None), self.x, 3, **opts)

    def test_invalid_inputs(self):
        for seeds in ([], [20, 20]):
            with self.assertRaises(ValueError):
                solve_many(self.f, "A", ("power", 1.0, None), self.x, seeds)
        for val in (0.001, -20.01, np.nan):
            self.x[0, 0] = val
            with self.assertRaises(ValueError):
                solve(self.f, "A", ("power", 1.0, None), self.x, 3)


if __name__ == "__main__":
    unittest.main()
