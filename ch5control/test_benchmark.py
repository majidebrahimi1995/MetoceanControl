"""Small single-process regressions for search histories and grid polishing."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from benchmark import PROBLEMS, SEEDS, run  # Sets numerical thread limits before NumPy.
from challenge import EXTRA_SEEDS, plan

# isort: split
import numpy as np
from optimize import Farm
from polish import neighbors, tighten
from strategy_search import MAIN, Campaign, initial, metrics, scores


class BenchmarkTests(unittest.TestCase):
    def test_follow_up_only_unresolved_or_sensitive_pairs(self):
        self.assertEqual(len(set(EXTRA_SEEDS)), 8)
        self.assertTrue(set(SEEDS).isdisjoint(EXTRA_SEEDS))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "strategies.csv").write_text(
                "case,status,objective,tau,power_floor\n"
                "1T,no_feasible_command_found,fairlead,,0.9975\n"
                "4S,no_feasible_command_found,power,0.990,\n"
                "4T,excluded_by_upstream_bound,power,0.970,\n"
                "5S,verified,power,1.010,\n"
            )
            (folder / "selected_seed_checks.csv").write_text(
                "case,strategy,worst_leave_one_out_pp\n"
                "5S,S1,0.02\n5S,S1,0.03\n4T,S2,0.01\n"
            )
            self.assertEqual(
                plan(folder, folder),
                {"1T": [("fairlead", 0.9975)], "4S": [("power", 0.99)], "5S": [MAIN["S1"]]},
            )

    @classmethod
    def setUpClass(cls):
        cls.farm = Farm("1T")
        cls.histories = {}
        with tempfile.TemporaryDirectory() as tmp:
            for generations in (1, 3):
                folder = Path(tmp) / str(generations)
                folder.mkdir()
                for method in ("DE", "PSO"):
                    run(("1T", 1103, 8, method, generations, folder))
                    path = folder / f"1T_{method}_8_1103.npz"
                    with np.load(path, allow_pickle=False) as data:
                        cls.histories[method, generations] = {k: data[k] for k in ("x", "z", "n")}

    def test_paired_starts_and_repeatable_prefix(self):
        for name in ("x", "z", "n"):
            de = self.histories["DE", 3][name]
            pso = self.histories["PSO", 3][name]
            np.testing.assert_array_equal(de[0], pso[0])
            for method, full in (("DE", de), ("PSO", pso)):
                np.testing.assert_array_equal(self.histories[method, 1][name], full[:2])

    def test_history_budget_feasibility_and_replay(self):
        f = self.farm
        expected = len(initial(f)) + np.arange(1, 5) * 8 * len(PROBLEMS)
        for method in ("DE", "PSO"):
            data = self.histories[method, 3]
            x, z = data["x"], data["z"]
            np.testing.assert_array_equal(data["n"], expected)
            np.testing.assert_array_equal(x, x.round(2))
            replayed = metrics(f.evaluate(x.reshape(-1, 2 * f.n)))
            np.testing.assert_allclose(z.reshape(replayed.shape), replayed, rtol=0, atol=1e-9)
            for i, (model, policy) in enumerate(PROBLEMS):
                violation, objective = scores(z[:, i], model, policy, f.refs["power"][1])
                self.assertTrue((violation == 0).all())
                self.assertTrue((np.diff(objective) <= 0).all())

    def test_neighbors_at_interior_edges_and_corners(self):
        f = self.farm
        for x, count in ((f.high / 2, 8), (f.zero, 5), (f.low, 3), (f.high, 3)):
            grid = neighbors(f, x)
            self.assertEqual(len(np.unique(grid, axis=0)), count * f.n)
            self.assertTrue(((grid >= f.low) & (grid <= f.high)).all())
            delta = np.round(100 * (grid - x)).astype(int)
            np.testing.assert_allclose(grid, x + delta / 100, rtol=0, atol=1e-12)
            self.assertTrue((abs(delta) <= 1).all())
            changed = (delta[:, : f.n] != 0) | (delta[:, f.n :] != 0)
            self.assertTrue((changed.sum(axis=1) == 1).all())

    def test_tightening_requires_a_stationary_round(self):
        def evaluate(x):
            loss = ((x - [0.02, 0.01]) ** 2).sum(axis=1)
            loads = {"ratios": np.broadcast_to(1 + loss[:, None, None], (len(x), 1, 4))}
            return {"power": 1 - loss, "clipped": np.zeros(len(x), bool), "A": loads, "D": loads}

        farm = SimpleNamespace(
            key="toy",
            n=1,
            low=np.array([-1.0, 0.0]),
            high=np.ones(2),
            refs={"power": [1.0, 1.0]},
            evaluate=evaluate,
        )
        campaign = Campaign(farm)
        campaign.trial(np.zeros((1, 2)))
        with self.assertRaises(RuntimeError):
            tighten(campaign, max_rounds=1)
        iterations, counts = tighten(campaign)
        self.assertEqual(iterations, 2)
        self.assertEqual(counts, [8] * len(PROBLEMS))
        np.testing.assert_array_equal(campaign.finalists(MAIN.values()), [[0.02, 0.01]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
