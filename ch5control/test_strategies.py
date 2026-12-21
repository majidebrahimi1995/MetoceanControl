"""Small deterministic tests for strategy definitions, search and exported commands."""

import tempfile
import unittest
from pathlib import Path

from strategies import Farm, pilot_stage, policy_name, replay
from strategy_search import (
    Budget,
    Campaign,
    MAIN,
    POLICIES,
    TAUS,
    best,
    donors,
    metrics,
    read_command,
    scores,
)
import numpy as np
import pandas as pd


class Objectives(unittest.TestCase):
    def setUp(self):
        # MW, peak TB/BR/TT/FTmax predictions for A then D, clipping
        self.z = np.array(
            [
                [100, 1, 1, 1, 1.025, 1, 1, 1, 1.2, 0],
                [99, 1.010, 1, 1, 1, 1, 1, 1, 1, 0],
                [99.2, 1.025, 1, 1, 0.95, 1, 1, 1, 1.1, 0],
                [98.999, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0],
                [105, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 1],
                [99.2, 1, 1.025001, 1, 0.7, 1, 1, 1, 1.1, 0],
            ]
        )

    def test_exact_limits_and_objectives(self):
        self.assertEqual([best(self.z, "A", p, 100.0) for p in MAIN.values()], [1, 0, 1, 2])
        self.assertEqual(best(self.z, "D", MAIN["S2"], 100.0), 1)
        self.assertEqual(scores(self.z, "A", MAIN["S2"], 100.0)[1][0], -100.0)
        self.assertIsNone(best(self.z, "D", ("power", 0.70), 100.0))
        self.assertIsNone(best(self.z[4:5], "A", MAIN["S2"], 100.0, guide=True))

    def test_distinct_design_constraints(self):
        z = self.z[:1].copy()
        z[0, 4] = 1.10
        self.assertIsNone(best(z, "A", MAIN["S2"], 100.0))
        self.assertEqual(best(z, "A", MAIN["S3"], 100.0), 0)
        self.assertEqual(best(z, "A", MAIN["S4"], 100.0), 0)
        z[0, 3] = 1.03
        self.assertEqual(best(z, "A", MAIN["S3"], 100.0), 0)
        self.assertIsNone(best(z, "A", MAIN["S4"], 100.0))

    def test_load_tie_prefers_more_power(self):
        z = self.z[[0, 0]].copy()
        z[0, 0] = 99
        for s in ("S3", "S4"):
            self.assertEqual(best(z, "A", MAIN[s], 100.0), 1)

    def test_sweep_and_pilot(self):
        self.assertEqual(len(TAUS), 21)
        np.testing.assert_allclose(TAUS, np.linspace(0.97, 1.07, 21))
        self.assertEqual(len({policy_name(p) for p in POLICIES}), 28)
        self.assertEqual([pilot_stage("5S", "D", s) for s in MAIN], [2, 1, 3, 3])
        self.assertEqual(pilot_stage("4T", "A", "S2"), 0)
        with self.assertRaises(ValueError):
            Budget(3, 60)

    def test_donors(self):
        rng = np.random.default_rng(42)
        leaders = np.array([[0], [1], [2]])
        a, b = donors(rng, leaders, 8)
        self.assertTrue((a != b).all())
        for x in (a, b):
            self.assertTrue(((x != leaders) & (x != np.arange(8))).all())


class Regression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = Farm("5S")

    def test_grid_and_reference_precedence(self):
        f = self.f
        c = Campaign(f)
        c.evolve(3, Budget(8, 1))
        x, z = c.pool()
        np.testing.assert_array_equal(x.round(2), x)
        for ref in (f.zero, f.pmax):
            self.assertTrue(np.all(x == ref, axis=1).any())
        for m in ("A", "D"):
            for policy in MAIN.values():
                i = best(z, m, policy, c.pmax)
                if i is not None:
                    report = replay(f, x[i], m, policy)
                    self.assertAlmostEqual(report["power_MW"], z[i, 0], places=8)
        bad = f.evaluate(f.zero)
        bad["D"]["ratios"][0, 0, 2] = np.nan
        with self.assertRaises(ValueError):
            metrics(bad)

    def test_csv_integrity(self):
        f = self.f
        df = pd.DataFrame(
            dict(
                case=f.key,
                farm=f.case.farm,
                turbine=np.arange(1, f.n + 1),
                yaw_deg=f.pmax[: f.n],
                pitch_offset_deg=f.pmax[f.n :],
            )
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.csv"
            df.iloc[::-1].to_csv(path, index=False)
            np.testing.assert_array_equal(read_command(pd.read_csv(path), f), f.pmax)
        for bad in (
            df.iloc[1:],
            df.assign(turbine=1),
            df.assign(case="1T"),
            df.assign(yaw_deg=0.001),
            df.assign(pitch_offset_deg=4.0),
        ):
            with self.assertRaises(ValueError):
                read_command(bad, f)
        with self.assertRaises(RuntimeError):
            replay(f, f.pmax, "D", MAIN["S2"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
